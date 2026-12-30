#include "CudaUtils.cuh"
#include "DensityLaunch.cuh"
#include "kernel/common/Quaternion.h"
#include "kernel/common/Sampling.h"
#include "kernel/Density.h"

namespace zsplat::kernel::cuda {

namespace {
__global__ void classify(int n,
                         const float* alpha,
                         const float* radius,
                         const float* grad,
                         const float* count,
                         float min_alpha,
                         float max_radius,
                         float threshold,
                         DensityPolicy policy,
                         uint64_t seed,
                         int64_t* live,
                         int* ids,
                         double* keys,
                         int* candidates) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ids[i] = i;
    live[i] = alpha[i] >= min_alpha && (!max_radius || radius[i] <= max_radius);
    double key = CUDART_INF;
    if (live[i] && count[i] > 0) {
        float score = grad[i] / count[i];
        if (isfinite(score) && score >= threshold) {
            if (policy == DensityPolicy::Weighted) {
                if (score > 0) key = common::race(i, seed, score);
            } else {
                key = policy == DensityPolicy::TopK
                          ? -static_cast<double>(score)
                          : 0.;
            }
        }
    }
    keys[i] = key;
    if (isfinite(key)) atomicAdd(candidates, 1);
}
__global__ void choose(int n,
                       int cap,
                       const int64_t* live,
                       const int* order,
                       const double* keys,
                       int64_t* selected) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank < n)
        selected[order[rank]] =
            rank < cap - live[n - 1] && isfinite(keys[rank]);
}
struct PlanRows {
    int64_t* index;
    bool* keep;
    float* offsets;
    float* shrink;
};
__global__ void populate(int n,
                         const int64_t* live,
                         const int64_t* growth,
                         const float* scales,
                         const float* rotations,
                         float limit,
                         bool random_split,
                         uint64_t seed,
                         PlanRows rows,
                         int* splits) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || live[i] == (i ? live[i - 1] : 0)) return;
    auto parent = live[i] - 1;
    rows.index[parent] = i;
    rows.keep[parent] = true;
    if (growth[i] == (i ? growth[i - 1] : 0)) return;
    auto child = live[n - 1] + growth[i] - 1;
    rows.index[child] = i;
    rows.keep[child] = false;
    int axis = 0;
    for (int j = 1; j < 3; ++j)
        if (scales[3 * i + j] > scales[3 * i + axis]) axis = j;
    float scale = expf(scales[3 * i + axis]);
    if (scale <= limit) return;
    atomicAdd(splits, 1);
    rows.keep[parent] = false;
    rows.shrink[parent] = rows.shrink[child] = -logf(1.6F);
    float q[4] = {}, r[3][3];
    common::normalize_quaternion(rotations + 4 * i, q);
    common::quaternion_matrix(q, r);
    if (random_split) {
        // Two independent local normal samples, rotated into world space.
        for (int k = 0; k < 2; ++k) {
            float local[3];
            for (int j = 0; j < 3; ++j) {
                auto key =
                    seed + uint64_t(2 * (3 * k + j)) * 0xd1342543de82ef95ULL;
                double radius =
                    sqrt(2 * common::race(static_cast<int>(i), key, 1));
                double phase =
                    2 * CUDART_PI *
                    exp(-common::race(
                        static_cast<int>(i), key + 0xd1342543de82ef95ULL, 1));
                local[j] = expf(scales[3 * i + j]) * float(radius * cos(phase));
            }
            for (int j = 0; j < 3; ++j)
                rows.offsets[3 * (k ? child : parent) + j] =
                    r[j][0] * local[0] + r[j][1] * local[1] +
                    r[j][2] * local[2];
        }
        return;
    }
    for (int j = 0; j < 3; ++j) {
        float delta = 0.5F * scale * r[j][axis];
        rows.offsets[3 * parent + j] = delta;
        rows.offsets[3 * child + j] = -delta;
    }
}
}  // namespace

DensityPlan plan_density(const TrainingOptions& config,
                         const zt::Tensor& alpha,
                         const zt::Tensor& scales,
                         const zt::Tensor& rotations,
                         const zt::Tensor& gradient,
                         const zt::Tensor& observations,
                         const zt::Tensor& radius,
                         TrainingStep& result,
                         bool grow,
                         AppendBudget budget) {
    const zt::CUDAScopedDevice guard(alpha.device());
    const auto stream = zt::cuda::GetStream();
    const int n = static_cast<int>(alpha.numel());
    if (!n) return {};
    auto opt = alpha.options();
    auto live = zt::empty({n}, opt.dtype(zt::kLong));
    auto selected = zt::empty_like(live);
    auto ids = zt::empty({n}, opt.dtype(zt::kInt));
    auto order = zt::empty_like(ids);
    auto keys = zt::empty({n}, opt.dtype(zt::kDouble));
    auto sorted = zt::empty_like(keys);
    auto candidates = zt::zeros({1}, opt.dtype(zt::kInt));
    classify<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        alpha.data_ptr<float>(),
        radius.data_ptr<float>(),
        gradient.data_ptr<float>(),
        observations.data_ptr<float>(),
        config.min_opacity,
        static_cast<float>(config.max_screen_radius),
        config.densify_grad_threshold,
        config.density_policy,
        config.seed + result.iteration,
        live.data_ptr<int64_t>(),
        ids.data_ptr<int>(),
        keys.data_ptr<double>(),
        candidates.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("classify");
    live = live.cumsum(0);
    // Stable ordering breaks ties by source row. Scatter the winners back
    // before scanning so the output layout stays independent of rank.
    stable_radix_sort(opt,
                      keys.data_ptr<double>(),
                      sorted.data_ptr<double>(),
                      ids.data_ptr<int>(),
                      order.data_ptr<int>(),
                      n,
                      64,
                      stream);
    auto survivors = live[n - 1].item<int64_t>();
    result.candidates = candidates.item<int>();
    result.pruned = n - survivors;
    int requested =
        grow ? int(std::min(
                   result.candidates,
                   std::max<int64_t>(0, config.max_gaussians - survivors)))
             : 0;
    int allowed = budget.limit(result, requested, int(result.pruned));
    choose<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        int(survivors) + allowed,
        live.data_ptr<int64_t>(),
        order.data_ptr<int>(),
        sorted.data_ptr<double>(),
        selected.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("choose");
    selected = selected.cumsum(0);
    auto growth = selected[n - 1].item<int64_t>();
    result.refilled = std::min(result.pruned, growth);
    result.appended = growth - result.refilled;
    auto size = survivors + growth;
    if (!growth && !result.pruned) return {};
    DensityPlan plan{zt::empty({size}, opt.dtype(zt::kLong)),
                     zt::empty({size, 1}, opt.dtype(zt::kBool)),
                     growth ? zt::zeros({size, 3}, opt) : zt::Tensor{},
                     growth ? zt::zeros({size, 1}, opt) : zt::Tensor{}};
    if (!size) return plan;

    auto splits = zt::zeros({1}, opt.dtype(zt::kInt));
    PlanRows rows{plan.index.data_ptr<int64_t>(),
                  plan.keep.data_ptr<bool>(),
                  growth ? plan.offsets.data_ptr<float>() : nullptr,
                  growth ? plan.shrink.data_ptr<float>() : nullptr};
    populate<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        live.data_ptr<int64_t>(),
        selected.data_ptr<int64_t>(),
        scales.data_ptr<float>(),
        rotations.data_ptr<float>(),
        config.scene_extent * config.clone_scale_fraction,
        config.preset == TrainingPreset::Vanilla,
        config.seed + result.iteration,
        rows,
        splits.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("populate");
    result.split = splits.item<int>();
    result.cloned = growth - result.split;
    return plan;
}

}  // namespace zsplat::kernel::cuda
