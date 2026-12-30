#include "CudaUtils.cuh"
#include "density/Density.h"
#include "DensityLaunch.cuh"
#include "kernel/common/Quaternion.h"
#include "kernel/common/Sampling.h"
#include "Map.h"

namespace zsplat::kernel::cuda {
namespace {
__global__ void mcmc_weights(
    int n, Inputs in, bool error, int64_t* dead, float* weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float alpha = common::opacity(in.logits[i]);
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
    double u = exp(-common::race(i, seed, 1));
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

__global__ void covariance_noise(int n,
                                 float* means,
                                 const float* logits,
                                 const float* scales,
                                 const float* rotations,
                                 float lr,
                                 uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float factor =
        5e5F * lr / (1 + expf(100 * common::opacity(logits[i]) - .5F));
    if (!factor) return;
    float q[4] = {}, r[3][3];
    if (!common::normalize_quaternion(rotations + 4 * i, q)) return;
    common::quaternion_matrix(q, r);
    // Rotate independent standard normals scaled by the eigenvalues of Sigma.
    for (int j = 0; j < 3; ++j) {
        double z = common::normal_draw(i, j, seed);
        float delta = factor * expf(2 * scales[3 * i + j]) * float(z);
        for (int k = 0; k < 3; ++k) means[3 * i + k] += r[k][j] * delta;
    }
}

__global__ void fold_mcmc(int n,
                          const float* old,
                          const float* scores,
                          float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // MCMC only needs the largest per-view blended error since Refine.
    out[i] = fmaxf(old[i], scores[2 * i]);
}

}  // namespace

zt::Tensor accumulate_mcmc(const zt::Tensor& previous,
                           const zt::Tensor& scores) {
    int n = static_cast<int>(previous.size(0));
    auto out = zt::empty_like(previous);
    fold_mcmc<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        previous.data_ptr<float>(),
        scores.data_ptr<float>(),
        out.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("fold mcmc views");
    return out;
}

DensityPlan refine_mcmc(const MapRequest& request) {
    const auto& logits = request.logits;
    const auto& config = request.config;
    const auto& in = request.in;
    auto& step = request.step;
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
        request.grow
            ? std::min(std::max(1, int(double(n) * config.grow_fraction)),
                       std::max(0, int(config.max_gaussians) - n))
            : 0;
    if (removed == n) extra = 0;
    extra = request.budget.limit(step, extra, 0);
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

}  // namespace zsplat::kernel::cuda
