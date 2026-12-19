#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "CudaUtils.cuh"
#include "Density.h"

namespace zsplat::density_cuda {
using cuda_detail::normalize_quaternion;
using cuda_detail::quaternion_matrix;
using cuda_detail::stable_radix_sort;

namespace {
constexpr int kBlockSize = 256;

int blocks_for(int count) { return 1 + (count - 1) / kBlockSize; }

// Exponential races give weighted sampling without replacement. The draw
// depends only on the checkpointed seed, iteration and source row.
__device__ double race(int i, uint64_t seed, float score) {
    uint64_t x = seed + 0x9e3779b97f4a7c15ULL * (i + 1ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return -log((static_cast<double>(x >> 12) + 0.5) * 0x1p-52) / score;
}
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
                if (score > 0) key = race(i, seed, score);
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
    normalize_quaternion(rotations + 4 * i, q);
    quaternion_matrix(q, r);
    if (random_split) {
        // Two independent local normal samples, rotated into world space.
        for (int k = 0; k < 2; ++k) {
            float local[3];
            for (int j = 0; j < 3; ++j) {
                auto key =
                    seed + uint64_t(2 * (3 * k + j)) * 0xd1342543de82ef95ULL;
                double radius = sqrt(2 * race(static_cast<int>(i), key, 1));
                double phase =
                    2 * CUDART_PI *
                    exp(-race(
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

int64_t free_bytes(const zt::Device& device) {
    const zt::CUDAScopedDevice guard(device);
    size_t available, total;
    ZT_CUDA_CHECK(cudaMemGetInfo(&available, &total));
    return static_cast<int64_t>(available);
}
void synchronize_refine(const zt::Device& device) {
    const zt::CUDAScopedDevice guard(device);
    ZT_CUDA_CHECK(cudaStreamSynchronize(zt::cuda::GetStream()));
}

// Gather a parameter or Adam buffer directly into its reserved active prefix.
// Each lane writes one scalar. Scale deltas can be isotropic or per axis.
__global__ void gather_density(int64_t count,
                               int width,
                               const int64_t* index,
                               const bool* keep,
                               const float* delta,
                               bool isotropic,
                               const float* source,
                               float* dest) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto row = i / width;
    float value =
        keep && !keep[row] ? 0.F : source[index[row] * width + i % width];
    if (delta) value += delta[isotropic ? row : i];
    dest[i] = value;
}

void write_density_rows(const DensityPlan& plan,
                        size_t group,
                        const zt::Tensor& source,
                        zt::Tensor& destination,
                        bool moment) {
    if (!destination.numel()) return;
    if (!moment && group == 3 && plan.logits.defined()) {
        destination.copy_(plan.logits);
        return;
    }
    const zt::CUDAScopedDevice guard(source.device());
    const auto& delta = group == 0 ? plan.offsets : plan.shrink;
    bool adjust = !moment && group < 2 && delta.defined();
    auto count = destination.numel();
    gather_density<<<(count + kBlockSize - 1) / kBlockSize,
                     kBlockSize,
                     0,
                     zt::cuda::GetStream()>>>(
        count,
        int(count / plan.index.numel()),
        plan.index.data_ptr<int64_t>(),
        moment ? plan.keep.data_ptr<bool>() : nullptr,
        adjust ? delta.data_ptr<float>() : nullptr,
        adjust && delta.size(1) == 1,
        source.data_ptr<float>(),
        destination.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("write density rows");
}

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
namespace {
__global__ void pixel_maps(int n,
                           int width,
                           const float* image,
                           const float* target,
                           const float* contrast,
                           float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float error = 0, edge = 0;
    for (int c = 0; c < 3; c++) {
        int p = i + c * n;
        error += contrast ? contrast[p] : fabsf(image[p] - target[p]);
        if (contrast) {
            // A narrow ridge has opposite signed differences on its two sides.
            float ridge = 0;
            if (i % width && i % width + 1 < width)
                ridge = fabsf(2 * target[p] - target[p - 1] - target[p + 1]);
            if (i >= width && i < n - width)
                ridge = fmaxf(ridge,
                              fabsf(2 * target[p] - target[p - width] -
                                    target[p + width]));
            error += .5F * contrast[p] * ridge;
        }
        if (i % width) edge += fabsf(target[p] - target[p - 1]);
        if (i >= width) edge += fabsf(target[p] - target[p - width]);
    }
    out[i] = error / 3;
    out[i + n] = edge / 6;
}
// Zeros (including inactive rows) sort before all positive observations.
__global__ void igs_values(
    int n, const float* scores, int column, const int* dead, float* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = scores[2 * i + column];
    values[i] = (!dead || !dead[i]) && isfinite(v) && v > 0 ? v : 0;
}
__global__ void igs_statistics(
    int n, const float* sorted, int top, float* median, float* cutoff) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (sorted[mid] > 0)
            hi = mid;
        else
            lo = mid + 1;
    }
    *median = lo < n ? fmaxf(1e-9F, sorted[lo + (n - lo) / 2]) : 1;
    if (cutoff) *cutoff = top ? sorted[n - top] : CUDART_INF_F;
}
void igs_statistics_for(const zt::Tensor& scores,
                        int column,
                        const int* dead,
                        float* median,
                        int top = 0,
                        float* cutoff = nullptr) {
    int n = int(scores.size(0));
    auto stream = zt::cuda::GetStream();
    auto values = zt::empty({n}, scores.options()),
         sorted = zt::empty_like(values);
    igs_values<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n, scores.data_ptr<float>(), column, dead, values.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("IGS+ values");
    size_t bytes = 0;
    auto sort = [&](void* scratch) {
        ZT_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(scratch,
                                                     bytes,
                                                     values.data_ptr<float>(),
                                                     sorted.data_ptr<float>(),
                                                     n,
                                                     0,
                                                     32,
                                                     stream));
    };
    sort(nullptr);
    auto scratch =
        zt::empty({int64_t(bytes)}, scores.options().dtype(zt::kByte));
    sort(scratch.data_ptr());
    igs_statistics<<<1, 1, 0, stream>>>(
        n, sorted.data_ptr<float>(), top, median, cutoff);
    ZT_CUDA_GET_LAST_ERROR("IGS+ statistics");
}

__global__ void fold_views(int n,
                           const float* old,
                           const float* stats,
                           const float* scores,
                           int stride,
                           const int* radius,
                           const float* edge_median,
                           float diameter_scale,
                           float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // MCMC only needs the largest per-view blended error since Refine.
    if (stride == 1) {
        out[i] = fmaxf(old[i], scores[2 * i]);
        return;
    }
    if (stride == 2) {
        float e = scores[2 * i], b = scores[2 * i + 1];
        out[2 * i] = isfinite(e) ? fmaxf(old[2 * i], e) : old[2 * i];
        out[2 * i + 1] =
            old[2 * i + 1] + (isfinite(b) && b > 0 ? b / *edge_median : 0);
        return;
    }
    auto w = out + stride * i;
    for (int j = 0; j < stride; j++) w[j] = old[stride * i + j];
    if (stride == 11) w[3] *= exp2f(-1.F / 800);
    float weight = stats[5 * i + 3];
    if (weight > 0) {
        if (stride == 11) {
            if (scores[2 * i] > 0) {
                w[0] += powf(scores[2 * i], .2F);
                w[8] += 1;
            }
            w[9] += 1;
            w[10] = fmaxf(w[10], radius[i] * diameter_scale);
        } else
            w[0] += scores[2 * i] / weight;
        w[1] += scores[2 * i + 1] / weight;
        w[2] += weight;
        w[3] = fmaxf(w[3], stats[5 * i + 4]);
        w[4] += 1;
    }
}
struct Inputs {
    const float *window, *logits, *scales, *rotations, *radius;
    DensityPolicy policy;
    float threshold, radius_limit, large;
    uint64_t seed;
    int stride;
    float history, view_floor, remaining, mean_error;
    int warmup;
    bool shrink_screen;
};
__device__ int longest(const float* s) {
    int a = s[1] > s[0] ? 1 : 0;
    return s[2] > s[a] ? 2 : a;
}
__device__ float opacity(float l) { return 1 / (1 + expf(-l)); }
__device__ bool covered(Inputs in, int i) {
    auto w = in.window + in.stride * i;
    auto s = in.scales + 3 * i;
    if (in.stride == 11)
        return w[9] >= 30 && w[3] < .5F * opacity(in.logits[i]) &&
               expf(s[longest(s)]) >= in.large;
    return in.policy == DensityPolicy::Mrnf &&
           w[3] < .1F * opacity(in.logits[i]) &&
           expf(s[longest(s)]) >= in.large;
}
__global__ void classify_igs(
    int n, Inputs in, bool recovery, int* ids, int* dead, int* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ids[i] = i;
    bool low = opacity(in.logits[i]) < in.threshold;
    dead[i] = (!recovery && low) ||
              (in.radius_limit > 0 && in.radius[i] > in.radius_limit);
    if (dead[i]) atomicAdd(counts, 1);
}

// Disjoint key ranges preserve all successful draws when the next tier
// has to fill a shortfall. Each surviving row enters exactly one race.
__global__ void rank_igs(int n,
                         Inputs in,
                         const int* dead,
                         const float* stats,
                         double* keys,
                         int* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = CUDART_INF;
    if (dead[i]) return;
    float e = in.window[2 * i], b = in.window[2 * i + 1];
    double edge = isfinite(b) && b > 0 ? double(b) / stats[1] : 0;
    double score = isfinite(e) && e > 0 && e >= stats[2]
                       ? double(e) / stats[0] * (1 + .25 * edge)
                       : 0;
    int tier = score > 0 ? 0 : edge > 0 ? 1 : 2;
    if (tier < 2) atomicAdd(counts + tier + 1, 1);
    double weight = tier == 0 ? score : tier == 1 ? edge : 1;
    // log of the exponential race is monotonic and stays well within
    // +/- 512 for finite float inputs, including subnormal values.
    keys[i] = 1024. * tier + log(race(i, in.seed, 1)) - log(weight);
}

// A row can donate one child. Zero scores never enter the race.
__global__ void rank_sources(
    int n, Inputs in, int* ids, double* keys, int* counts, int* dead) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto w = in.window + in.stride * i;
    float views = fmaxf(w[4], 1), error = w[0] / views, edge = w[1] / views;
    float score = error;
    if (in.policy == DensityPolicy::Edge) score = edge;
    if (in.policy == DensityPolicy::Igs || in.policy == DensityPolicy::Mrnf)
        score *= 1 + 4 * edge;
    if (in.stride == 11) {
        float need = fminf(20.F, (w[0] / fmaxf(w[8], 1)) / in.mean_error);
        score = need * need * need * (1 + 4 * edge);
    }
    if (in.policy == DensityPolicy::Mcmc) score = opacity(in.logits[i]);
    bool remove = (opacity(in.logits[i]) < in.threshold && !covered(in, i)) ||
                  (in.radius_limit > 0 && in.radius[i] > in.radius_limit);
    ids[i] = i;
    dead[i] = remove;
    if (remove) atomicAdd(counts, 1);
    bool valid = !remove && score > 0 && isfinite(score) && w[4] > 0;
    if (valid) atomicAdd(counts + 1, 1);
    keys[i] = valid ? race(i, in.seed, score) : CUDART_INF;
}
// Place ordinary holes first. Protect potential donors, large occluded
// surfaces and the first two complete windows after a split.
__global__ void rank_victims(int n,
                             Inputs in,
                             const int* order,
                             int protected_count,
                             const int* dead,
                             double* keys,
                             int* eligible,
                             bool retire) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= n) return;
    int i = order[rank];
    auto w = in.window + in.stride * i;
    double cost = CUDART_INF;
    if (dead[i])
        cost = -1;
    else if (in.stride != 2 && rank >= protected_count && w[5] >= in.warmup &&
             !covered(in, i) && (in.stride != 11 || w[9] >= 30)) {
        if (retire)
            cost = (w[3] < .01F ? 0. : 1.) +
                   fminf(1, w[3] / fmaxf(1e-12F, opacity(in.logits[i])));
        else if (in.stride == 11)
            cost = (w[2] + in.history * w[6]) /
                   fmaxf(in.view_floor, w[4] + in.history * w[7]);
        else
            cost = w[2] / fmaxf(w[4], 1);
        atomicAdd(eligible, 1);
    }
    keys[i] = cost;
}
// For partial refill compact only the unfilled holes. With a full refill
// every surviving source keeps its original slot.
__global__ void mark_slots(int n,
                           const int* victims,
                           int holes,
                           int births,
                           int64_t* mapping,
                           int* donor,
                           const int* order,
                           int* dead) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    mapping[victims[r]] = r >= holes || r < births;
    if (r < holes) dead[victims[r]] = 1;
    donor[order[r]] = r < births ? r : -1;
}
__global__ void prepare_mrnf(
    int n, Inputs in, int* ids, double* keys, float* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto s = in.scales + 3 * i;
    auto w = in.window + in.stride * i;
    ids[i] = i;
    keys[i] = s[longest(s)];
    errors[i] = w[0] / fmaxf(1, w[8]);
}
__global__ void mark_retired(int n, const int* victims, int* dead) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dead[victims[i]] = 1;
}
__device__ double normal_draw(int i, int axis, uint64_t seed) {
    uint64_t key = seed + uint64_t(2 * axis + 1) * 0xd1342543de82ef95ULL;
    return sqrt(2 * race(i, key, 1)) *
           cos(2 * CUDART_PI * exp(-race(i, key + 0xd1342543de82ef95ULL, 1)));
}
__global__ void diffuse(int n,
                        float* points,
                        const float* logits,
                        const float* scales,
                        const float* window,
                        float lr,
                        uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || window[11 * i + 4] <= 0) return;
    float sigma = 50 * lr * powf(1 / (1 + expf(logits[i])), 150);
    if (sigma < 1e-12F) return;
    auto s = scales + 3 * i;
    float bound = expf(s[longest(s)]);
    for (int j = 0; j < 3; j++) {
        double normal = normal_draw(i, j, seed);
        points[3 * i + j] += fminf(bound, fmaxf(-bound, float(normal) * sigma));
    }
}

__global__ void mcmc_weights(
    int n, Inputs in, bool error, int64_t* dead, float* weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float alpha = opacity(in.logits[i]);
    dead[i] = !(alpha >= in.threshold) ||
              (in.radius_limit > 0 && in.radius[i] > in.radius_limit);
    float w = error ? in.window[i] : alpha;
    weights[i] = !dead[i] && isfinite(w) && w > 0 ? w : 0;
}

// ztensor scans int64 on device. Bound the total even for INT_MAX rows.
__global__ void quantize_weights(int n,
                                 const float* weights,
                                 const float* peak,
                                 const int64_t* dead,
                                 int64_t* mass) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (*peak == 0)
        mass[i] = 1 - dead[i];
    else
        mass[i] = weights[i] > 0
                      ? 1 + int64_t(double(weights[i]) / *peak * 0xffffffffU)
                      : 0;
}

__global__ void sample_mcmc(int n,
                            int size,
                            const int64_t* dead,
                            const int64_t* cdf,
                            uint64_t seed,
                            int64_t* index,
                            int* hits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    if (i < n && !dead[i]) {
        index[i] = i;
        return;
    }
    // Each destination gets an independent draw from the pre-refine rows.
    double u = exp(-race(i, seed, 1));
    int64_t target = min(int64_t(u * double(cdf[n - 1])), cdf[n - 1] - 1);
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (cdf[mid] <= target)
            lo = mid + 1;
        else
            hi = mid;
    }
    index[i] = lo;
    atomicAdd(hits + lo, 1);
}

__global__ void correct_mcmc(int size,
                             const float* logits,
                             const int64_t* index,
                             const int* hits,
                             bool* keep,
                             float* adjusted,
                             float* shrink) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int src = int(index[i]), copies = 1 + hits[src];
    keep[i] = copies == 1;
    adjusted[i] = logits[src];
    shrink[i] = 0;
    if (copies == 1) return;
    // Integral of 1-(1-p exp(-x²/2))^copies in units of sqrt(2 pi).
    // Bound optical depth at float saturation to limit cancellation.
    double alpha = fmin(1. - 0x1p-24, 1. / (1. + exp(-double(logits[src]))));
    if (alpha == 0) return;
    double p = -expm1(log1p(-alpha) / copies);
    double term = copies * p, integral = term;
    for (int k = 2; k <= copies; ++k) {
        term *= -p * (copies - k + 1) / k;
        integral += term / sqrt(double(k));
        if (fabs(term) < 1e-14 * alpha) break;
    }
    adjusted[i] = float(log(p / (1 - p)));
    shrink[i] = float(log(alpha / integral));
}

DensityPlan refine_mcmc(const TrainingOptions& config,
                        Inputs in,
                        const zt::Tensor& logits,
                        TrainingStep& step,
                        bool grow,
                        AppendBudget budget) {
    auto opt = logits.options();
    auto stream = zt::cuda::GetStream();
    int n = int(logits.numel());
    auto dead = zt::empty({n}, opt.dtype(zt::kLong));
    auto weights = zt::empty({n}, opt);
    mcmc_weights<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        in,
        config.mcmc_sampling == McmcSampling::Error,
        dead.data_ptr<int64_t>(),
        weights.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("MCMC weights");
    int removed = int(dead.sum().item<int64_t>());
    DensityPlan plan;
    step.candidates = weights.gt(0).to(zt::kLong).sum().item<int64_t>();
    if (!step.candidates) step.candidates = n - removed;
    int extra =
        grow ? std::min(std::max(1, int(double(n) * config.grow_fraction)),
                        std::max(0, int(config.max_gaussians) - n))
             : 0;
    if (removed == n) extra = 0;
    extra = budget.limit(step, extra, 0);
    int size = n + extra;
    plan.window = zt::zeros({size, in.stride}, opt);
    if (removed == n || (!extra && !removed)) return plan;
    auto peak = weights.max();
    step.pruned = step.refilled = step.relocated = removed;
    step.appended = extra;
    auto mass = zt::empty_like(dead);
    quantize_weights<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        weights.data_ptr<float>(),
        peak.data_ptr<float>(),
        dead.data_ptr<int64_t>(),
        mass.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("MCMC distribution");
    auto cdf = mass.cumsum(0);
    auto hits = zt::zeros({n}, opt.dtype(zt::kInt));
    plan.index = zt::empty({size}, opt.dtype(zt::kLong));
    plan.keep = zt::empty({size, 1}, opt.dtype(zt::kBool));
    plan.shrink = zt::empty({size, 1}, opt);
    plan.logits = zt::empty({size, 1}, opt);
    sample_mcmc<<<blocks_for(size), kBlockSize, 0, stream>>>(
        n,
        size,
        dead.data_ptr<int64_t>(),
        cdf.data_ptr<int64_t>(),
        in.seed,
        plan.index.data_ptr<int64_t>(),
        hits.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("MCMC sampling");
    correct_mcmc<<<blocks_for(size), kBlockSize, 0, stream>>>(
        size,
        in.logits,
        plan.index.data_ptr<int64_t>(),
        hits.data_ptr<int>(),
        plan.keep.data_ptr<bool>(),
        plan.logits.data_ptr<float>(),
        plan.shrink.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("MCMC correction");
    return plan;
}

__global__ void covariance_noise(int n,
                                 float* means,
                                 const float* logits,
                                 const float* scales,
                                 const float* rotations,
                                 float lr,
                                 uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float factor = 5e5F * lr / (1 + expf(100 * opacity(logits[i]) - .5F));
    if (!factor) return;
    float q[4] = {}, r[3][3];
    if (!normalize_quaternion(rotations + 4 * i, q)) return;
    quaternion_matrix(q, r);
    // Rotate independent standard normals scaled by the eigenvalues of Sigma.
    for (int j = 0; j < 3; ++j) {
        double z = normal_draw(i, j, seed);
        float delta = factor * expf(2 * scales[3 * i + j]) * float(z);
        for (int k = 0; k < 3; ++k) means[3 * i + k] += r[k][j] * delta;
    }
}

struct Outputs {
    int64_t* index;
    bool* keep;
    float *offsets, *shrink, *logits, *window;
};
__global__ void emit_rows(int n,
                          Inputs in,
                          const int* victims,
                          int holes,
                          const int64_t* slots,
                          const int* donor,
                          const int* dead,
                          bool full,
                          bool noise,
                          Outputs out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || dead[i]) return;
    auto w = in.window + in.stride * i;
    int rank = donor[i];
    bool split = rank >= 0;
    auto s = in.scales + 3 * i;
    int a = longest(s);
    float alpha = opacity(in.logits[i]);
    bool decay =
        in.policy == DensityPolicy::Mrnf && !covered(in, i) && w[4] > 0;
    float adjusted = alpha * (decay ? .996F : 1.F);
    float shrink = 0;
    if (in.stride == 11) {
        float reach =
            covered(in, i) ? fminf(1, w[3] / fmaxf(alpha, 1e-12F)) : 1;
        float strength = w[4] > 0 ? in.remaining * reach : 0;
        decay = w[4] > 0 && strength > 0;
        adjusted = decay ? fmaxf(1e-8F, alpha - .004F * strength) : alpha;
        shrink = log1pf(-.002F * strength);
        if (in.shrink_screen && w[10] > .586511F)
            shrink -= .847085F * logf(w[10] / .586511F) * reach;
    }
    bool relocate = in.policy == DensityPolicy::Mcmc;
    bool igs_split = split && in.stride == 2;
    if (igs_split) adjusted *= .6F;
    bool conserve = split && !igs_split && (full || relocate);
    if (conserve) adjusted = adjusted / (1 + sqrtf(1 - adjusted));
    float q[4] = {}, r[3][3];
    normalize_quaternion(in.rotations + 4 * i, q);
    quaternion_matrix(q, r);
    for (int k = 0; k <= (split ? 1 : 0); k++) {
        int64_t dst = k ? (rank < holes ? slots[victims[rank]] - 1
                                        : slots[n - 1] + rank - holes)
                        : slots[i] - 1;
        out.index[dst] = i;
        out.keep[dst] = !split;
        auto next = out.window + dst * in.stride;
        if (!split && in.stride != 2) {
            next[5] = w[5] + 1;
            if (in.stride == 11) {
                next[3] = w[3];
                next[6] = in.history * w[6] + w[2];
                next[7] = in.history * w[7] + w[4];
                next[9] = w[9];
            }
        }
        float p = fminf(.99999994F, fmaxf(1e-12F, adjusted));
        out.logits[dst] =
            (decay || conserve || igs_split) ? logf(p / (1 - p)) : in.logits[i];
        for (int j = 0; j < 3; j++) {
            float delta = 0,
                  scale = in.stride == 11 ? shrink : (decay ? logf(.998F) : 0);
            if (split) {
                if (relocate) {
                    // Match the 1D integral of two coincident alpha-composited
                    // copies.
                    scale += logf(alpha / (2 * p - p * p * .70710678F));
                } else {
                    if (igs_split)
                        scale += logf(j == a ? .5F : .85F);
                    else if (full && in.stride == 11) {
                        int b = (a + 1) % 3, c = (a + 2) % 3;
                        if (j == a || j == (s[b] < s[c] ? b : c))
                            scale += logf(.7F);
                    } else if (j == a)
                        scale -= logf(1.6F);
                    delta = (k ? -.5F : .5F) * expf(s[a]) * r[j][a];
                }
                if (noise) {
                    float draw = float(
                        exp(-race(i, in.seed + 1237ULL * (1 + j + 3 * k), 1)));
                    delta += (draw - .5F) * .2F * expf(s[a]) * (1 - alpha);
                }
            }
            out.offsets[3 * dst + j] = delta;
            out.shrink[3 * dst + j] = scale;
        }
    }
}
}  // namespace
zt::Tensor mcmc_noise(const zt::Tensor& means,
                      const zt::Tensor& logits,
                      const zt::Tensor& scales,
                      const zt::Tensor& rotations,
                      float lr,
                      uint64_t seed) {
    const zt::CUDAScopedDevice guard(means.device());
    auto out = means.clone();
    int n = int(means.size(0));
    if (n) {
        covariance_noise<<<blocks_for(n),
                           kBlockSize,
                           0,
                           zt::cuda::GetStream()>>>(n,
                                                    out.data_ptr<float>(),
                                                    logits.data_ptr<float>(),
                                                    scales.data_ptr<float>(),
                                                    rotations.data_ptr<float>(),
                                                    lr,
                                                    seed);
        ZT_CUDA_GET_LAST_ERROR("MCMC noise");
    }
    return out;
}
zt::Tensor perturb(const zt::Tensor& means,
                   const zt::Tensor& logits,
                   const zt::Tensor& scales,
                   const zt::Tensor& window,
                   float lr,
                   uint64_t seed) {
    const zt::CUDAScopedDevice guard(means.device());
    auto out = means.clone();
    int n = static_cast<int>(means.size(0));
    if (n) {
        diffuse<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
            n,
            out.data_ptr<float>(),
            logits.data_ptr<float>(),
            scales.data_ptr<float>(),
            window.data_ptr<float>(),
            lr,
            seed);
        ZT_CUDA_GET_LAST_ERROR("MRNF noise");
    }
    return out;
}
zt::Tensor density_maps(const zt::Tensor& image,
                        const zt::Tensor& target,
                        const zt::Tensor& contrast) {
    const zt::CUDAScopedDevice guard(image.device());
    ZT_CHECK(image.numel() <= std::numeric_limits<int>::max(),
             "density map exceeds CUDA index range");
    int n = static_cast<int>(image.numel() / 3);
    auto maps = zt::empty({2, image.size(1), image.size(2)}, image.options());
    pixel_maps<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        static_cast<int>(image.size(2)),
        image.data_ptr<float>(),
        target.data_ptr<float>(),
        contrast.defined() ? contrast.data_ptr<float>() : nullptr,
        maps.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("pixel maps");
    return maps;
}
zt::Tensor accumulate(const zt::Tensor& previous,
                      const zt::Tensor& stats,
                      const zt::Tensor& scores,
                      const zt::Tensor& radius,
                      float diameter_scale) {
    const zt::CUDAScopedDevice guard(previous.device());
    int n = static_cast<int>(previous.size(0));
    if (previous.size(1) == 11)
        ZT_CHECK(radius.defined() && radius.device() == previous.device() &&
                     radius.numel() == n && radius.is_contiguous() &&
                     radius.scalar_type() == zt::kInt,
                 "MRNF requires projected radii");
    auto out = zt::empty_like(previous);
    zt::Tensor median;
    if (previous.size(1) == 2) {
        median = zt::empty({1}, previous.options());
        igs_statistics_for(scores, 1, nullptr, median.data_ptr<float>());
    }
    fold_views<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        previous.data_ptr<float>(),
        stats.data_ptr<float>(),
        scores.data_ptr<float>(),
        static_cast<int>(previous.size(1)),
        radius.defined() ? radius.data_ptr<int>() : nullptr,
        median.defined() ? median.data_ptr<float>() : nullptr,
        diameter_scale,
        out.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("fold views");
    return out;
}
DensityPlan refine(const TrainingOptions& config,
                   const zt::Tensor& window,
                   const zt::Tensor& logits,
                   const zt::Tensor& scales,
                   const zt::Tensor& rotations,
                   const zt::Tensor& radius,
                   TrainingStep& step,
                   bool grow,
                   uint64_t first_cap,
                   int64_t initial_rows,
                   AppendBudget budget) {
    const zt::CUDAScopedDevice guard(logits.device());
    auto stream = zt::cuda::GetStream();
    auto opt = logits.options();
    int n = static_cast<int>(logits.numel());
    if (!n) return {};
    const bool adaptive = config.adaptive_mrnf();
    ZT_CHECK(window.size(1) == config.window_width(),
             "unexpected density history width");
    const float views =
        static_cast<float>(std::max<uint64_t>(1, config.training_views));
    Inputs in{
        window.data_ptr<float>(),
        logits.data_ptr<float>(),
        scales.data_ptr<float>(),
        rotations.data_ptr<float>(),
        radius.data_ptr<float>(),
        config.density_policy,
        config.min_opacity,
        float(config.max_screen_radius),
        config.scene_extent * config.clone_scale_fraction,
        config.seed + step.iteration,
        config.window_width(),
        std::max(0.F, 1 - static_cast<float>(config.densify_interval) / views),
        std::max(1.F, .05F * views),
        adaptive ? 1 - float(step.iteration) / float(config.total_steps) : 1,
        1,
        2,
        !grow};
    if (config.multi_mcmc())
        return refine_mcmc(config, in, logits, step, grow, budget);
    auto ints = opt.dtype(zt::kInt);
    auto ids = zt::empty({n}, ints), order = zt::empty_like(ids),
         dead = zt::empty_like(ids), victims = zt::empty_like(ids),
         donor = zt::empty_like(ids);
    auto keys = zt::empty({n}, opt.dtype(zt::kDouble)),
         sorted = zt::empty_like(keys);
    auto counts = zt::zeros({3}, ints);
    int blocks = blocks_for(n);
    auto sort = [&](zt::Tensor& dest) {
        stable_radix_sort(opt,
                          keys.data_ptr<double>(),
                          sorted.data_ptr<double>(),
                          ids.data_ptr<int>(),
                          dest.data_ptr<int>(),
                          n,
                          64,
                          stream);
    };
    if (adaptive) {
        in.warmup = std::max(2,
                             int(std::ceil(double(config.training_views) /
                                           double(std::max<uint64_t>(
                                               1, config.densify_interval)))));
        auto errors = zt::empty({n}, opt);
        prepare_mrnf<<<blocks, kBlockSize, 0, stream>>>(
            n,
            in,
            ids.data_ptr<int>(),
            keys.data_ptr<double>(),
            errors.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("prepare MRNF");
        sort(order);
        in.large = 6 * std::exp(float(sorted[n / 2].item<double>()));
        in.mean_error = std::max(1e-12F, errors.mean().item<float>());
    }
    const bool igs = config.scheduled_igs();
    int requested = 0;
    if (igs) {
        const auto period = config.opacity_reset_interval;
        // A reset is applied after the Refine on the same step.
        const auto elapsed =
            period && step.iteration ? (step.iteration - 1) % period + 1 : 0;
        step.igs_recovery = elapsed && step.iteration > elapsed &&
                            elapsed <= config.densify_interval;
        classify_igs<<<blocks, kBlockSize, 0, stream>>>(n,
                                                        in,
                                                        step.igs_recovery,
                                                        ids.data_ptr<int>(),
                                                        dead.data_ptr<int>(),
                                                        counts.data_ptr<int>());
        ZT_CUDA_GET_LAST_ERROR("classify IGS+");
        int live = n - counts[0].item<int>();
        step.igs_target = grow ? igs_target(config,
                                            initial_rows < 0 ? n : initial_rows,
                                            step.iteration)
                               : live;
        requested = int(std::clamp<int64_t>(step.igs_target - live, 0, live));
        requested = budget.limit(step, requested, n - live);
        auto stats = zt::empty({3}, opt);
        auto ptr = stats.data_ptr<float>();
        igs_statistics_for(window,
                           0,
                           dead.data_ptr<int>(),
                           ptr,
                           int(std::min<int64_t>(n, 4LL * requested)),
                           ptr + 2);
        igs_statistics_for(window, 1, dead.data_ptr<int>(), ptr + 1);
        rank_igs<<<blocks, kBlockSize, 0, stream>>>(n,
                                                    in,
                                                    dead.data_ptr<int>(),
                                                    ptr,
                                                    keys.data_ptr<double>(),
                                                    counts.data_ptr<int>());
    } else
        rank_sources<<<blocks, kBlockSize, 0, stream>>>(n,
                                                        in,
                                                        ids.data_ptr<int>(),
                                                        keys.data_ptr<double>(),
                                                        counts.data_ptr<int>(),
                                                        dead.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("rank sources");
    sort(order);
    auto host = counts.cpu();
    int removed = host.data_ptr<int>()[0], candidates = host.data_ptr<int>()[1];
    step.candidates = candidates;
    if (igs) {
        int missing = std::max(0, requested - candidates);
        step.edge_fallback = std::min(missing, host.data_ptr<int>()[2]);
        step.uniform_fallback = missing - step.edge_fallback;
        candidates = n - removed;
    }
    const int cap = grow ? static_cast<int>(config.max_gaussians) : 0;
    const bool near_cap = adaptive && grow && n <= cap && n >= .98 * cap;
    if (near_cap && !first_cap) first_cap = step.iteration;
    const double progress = double(step.iteration) /
                            double(std::max<uint64_t>(1, config.grow_until));
    // Protect the prefix reserved for donors before either victim pass.
    auto victims_by_cost = [&](int protect, bool retirement) {
        auto eligible = zt::zeros({1}, ints);
        rank_victims<<<blocks, kBlockSize, 0, stream>>>(
            n,
            in,
            order.data_ptr<int>(),
            protect,
            dead.data_ptr<int>(),
            keys.data_ptr<double>(),
            eligible.data_ptr<int>(),
            retirement);
        ZT_CUDA_GET_LAST_ERROR("rank victims");
        sort(victims);
        return eligible.item<int>();
    };
    const int increment =
        adaptive ? int(std::round(double(candidates) * config.grow_fraction))
                 : n / 20;
    auto growth_count = [&](int freed) {
        int limit = adaptive
                        ? std::max(freed, increment)
                        : freed + std::min(n - freed, std::max(1, increment));
        return std::min({candidates, std::max(0, cap - (n - freed)), limit});
    };
    auto exchange_budget = [&](int freed) {
        if (!near_cap || n - freed < .98 * cap) return 0;
        return std::max(
            0,
            int(.025 * (1 + std::cos(CUDART_PI * progress)) * (n - freed)) -
                freed / 2);
    };
    if (near_cap && first_cap < config.grow_until) {
        double taper = double(config.grow_until - step.iteration) /
                       double(config.grow_until - first_cap);
        int budget = std::min(candidates - growth_count(removed),
                              int(.015 * taper * (n - removed)));
        if (budget > 0) {
            int eligible = victims_by_cost(
                growth_count(removed) + budget +
                    std::min(candidates - growth_count(removed) - budget,
                             exchange_budget(removed)),
                true);
            int retired = std::min(budget, eligible);
            if (retired) {
                mark_retired<<<blocks_for(retired), kBlockSize, 0, stream>>>(
                    retired,
                    victims.data_ptr<int>() + removed,
                    dead.data_ptr<int>());
                ZT_CUDA_GET_LAST_ERROR("retire");
                removed += retired;
                step.retired = retired;
            }
        }
    }
    step.pruned = removed;
    const int growth =
        igs ? requested : budget.limit(step, growth_count(removed), removed);
    int quota = exchange_budget(removed);
    if (!adaptive && config.density_policy == DensityPolicy::Mrnf && n == cap) {
        quota = std::max(0, std::max(1, n / 100) - removed);
    }
    quota = std::min(candidates - growth, quota);
    int exchange = std::min(quota, victims_by_cost(growth + quota, false));
    int holes = removed + exchange, births = growth + exchange,
        size = n - holes + births;
    step.exchanged = exchange;
    step.refilled = std::min(holes, births);
    step.appended = births - step.refilled;
    if (config.density_policy == DensityPolicy::Mcmc)
        step.relocated = births;
    else
        step.split = births;
    auto slots = zt::empty({n}, opt.dtype(zt::kLong));
    mark_slots<<<blocks, kBlockSize, 0, stream>>>(n,
                                                  victims.data_ptr<int>(),
                                                  holes,
                                                  births,
                                                  slots.data_ptr<int64_t>(),
                                                  donor.data_ptr<int>(),
                                                  order.data_ptr<int>(),
                                                  dead.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("mark slots");
    slots = slots.cumsum(0);
    DensityPlan plan{zt::empty({size}, opt.dtype(zt::kLong)),
                     zt::empty({size, 1}, opt.dtype(zt::kBool)),
                     zt::empty({size, 3}, opt),
                     zt::empty({size, 3}, opt)};
    plan.logits = zt::empty({size, 1}, opt);
    plan.first_cap = first_cap;
    plan.window = zt::zeros({size, config.window_width()}, opt);
    if (size) {
        Outputs out{plan.index.data_ptr<int64_t>(),
                    plan.keep.data_ptr<bool>(),
                    plan.offsets.data_ptr<float>(),
                    plan.shrink.data_ptr<float>(),
                    plan.logits.data_ptr<float>(),
                    plan.window.data_ptr<float>()};
        emit_rows<<<blocks, kBlockSize, 0, stream>>>(n,
                                                     in,
                                                     victims.data_ptr<int>(),
                                                     holes,
                                                     slots.data_ptr<int64_t>(),
                                                     donor.data_ptr<int>(),
                                                     dead.data_ptr<int>(),
                                                     near_cap || size >= cap,
                                                     config.position_noise,
                                                     out);
        ZT_CUDA_GET_LAST_ERROR("emit density rows");
    }
    return plan;
}

}  // namespace zsplat::density_cuda
