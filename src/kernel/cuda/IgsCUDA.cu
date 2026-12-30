#include "density/Density.h"
#include "kernel/common/Sampling.h"
#include "Topology.cuh"

namespace zsplat::kernel::cuda {
namespace {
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

__global__ void classify_igs(
    int n, Inputs in, bool recovery, int* ids, int* dead, int* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ids[i] = i;
    bool low = common::opacity(in.logits[i]) < in.threshold;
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
    keys[i] = 1024. * tier + log(common::race(i, in.seed, 1)) - log(weight);
}

struct IgsSplit : StandardSplit {
    __device__ static Adjustment adjust(
        Inputs, int, float alpha, bool split, bool) {
        return {split ? alpha * .6F : alpha, 0, split};
    }
    // IGS+ clears both window columns at every Refine.
    __device__ static void retain(Inputs, const float*, float*) {}
    __device__ static float scale(
        Inputs, const float*, int a, int j, bool, float, float) {
        return logf(j == a ? .5F : .85F);
    }
};
__global__ void fold_igs(int n,
                         const float* old,
                         const float* scores,
                         float* out,
                         const float* edge_median) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float e = scores[2 * i], b = scores[2 * i + 1];
    out[2 * i] = isfinite(e) ? fmaxf(old[2 * i], e) : old[2 * i];
    out[2 * i + 1] =
        old[2 * i + 1] + (isfinite(b) && b > 0 ? b / *edge_median : 0);
}

}  // namespace

zt::Tensor accumulate_igs(const zt::Tensor& previous,
                          const zt::Tensor& scores) {
    int n = static_cast<int>(previous.size(0));
    auto out = zt::empty_like(previous);
    auto median = zt::empty({1}, previous.options());
    igs_statistics_for(scores, 1, nullptr, median.data_ptr<float>());
    fold_igs<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        previous.data_ptr<float>(),
        scores.data_ptr<float>(),
        out.data_ptr<float>(),
        median.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("fold igs views");
    return out;
}

DensityPlan refine_igs(const MapRequest& request) {
    Workspace work(request.logits);
    auto& step = request.step;
    const auto& config = request.config;
    auto& window = request.window;
    const auto initial_rows = request.initial_rows;
    int n = work.n;
    int blocks = blocks_for(n);
    auto stream = zt::cuda::GetStream();
    const auto period = config.opacity_reset_interval;
    // A reset is applied after the Refine on the same step.
    const auto elapsed =
        period && step.iteration ? (step.iteration - 1) % period + 1 : 0;
    step.igs_recovery = elapsed && step.iteration > elapsed &&
                        elapsed <= config.densify_interval;
    classify_igs<<<blocks, kBlockSize, 0, stream>>>(
        n,
        request.in,
        step.igs_recovery,
        work.ids.data_ptr<int>(),
        work.dead.data_ptr<int>(),
        work.counts.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("classify IGS+");
    int live = n - work.counts[0].item<int>();
    step.igs_target =
        request.grow
            ? igs_target(
                  config, initial_rows < 0 ? n : initial_rows, step.iteration)
            : live;
    int requested = int(std::clamp<int64_t>(step.igs_target - live, 0, live));
    requested = request.budget.limit(step, requested, n - live);
    auto stats = zt::empty({3}, work.opt);
    auto ptr = stats.data_ptr<float>();
    igs_statistics_for(window,
                       0,
                       work.dead.data_ptr<int>(),
                       ptr,
                       int(std::min<int64_t>(n, 4LL * requested)),
                       ptr + 2);
    igs_statistics_for(window, 1, work.dead.data_ptr<int>(), ptr + 1);
    rank_igs<<<blocks, kBlockSize, 0, stream>>>(n,
                                                request.in,
                                                work.dead.data_ptr<int>(),
                                                ptr,
                                                work.keys.data_ptr<double>(),
                                                work.counts.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("rank IGS+");
    work.sort(work.order);
    auto host = work.counts.cpu();
    int removed = host.data_ptr<int>()[0], candidates = host.data_ptr<int>()[1];
    step.candidates = candidates;
    int missing = std::max(0, requested - candidates);
    step.edge_fallback = std::min(missing, host.data_ptr<int>()[2]);
    step.uniform_fallback = missing - step.edge_fallback;
    work.ordinary_holes();
    return finish_plan<IgsSplit>(
        request, work, removed, requested, 0, false, request.first_cap);
}

}  // namespace zsplat::kernel::cuda
