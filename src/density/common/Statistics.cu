#include "density/common/Map.h"
#include "density/common/Sampling.cuh"
#include "density/Density.h"

namespace zsplat::density_cuda {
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
__global__ void fold_views(int n,
                           const float* old,
                           const float* stats,
                           const float* scores,
                           float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr int stride = 6;
    auto w = out + stride * i;
    for (int j = 0; j < stride; j++) w[j] = old[stride * i + j];
    float weight = stats[5 * i + 3];
    if (weight > 0) {
        w[0] += scores[2 * i] / weight;
        w[1] += scores[2 * i + 1] / weight;
        w[2] += weight;
        w[3] = fmaxf(w[3], stats[5 * i + 4]);
        w[4] += 1;
    }
}

}  // namespace

zt::Tensor density_maps(zt::Tensor image,
                        const zt::Tensor& target,
                        const zt::Tensor& contrast) {
    const zt::CUDAScopedDevice guard(image.device());
    ZT_CHECK(image.numel() <= std::numeric_limits<int>::max(),
             "density map exceeds CUDA index range");
    int n = static_cast<int>(image.numel() / 3);
    // Each thread reads only its own RGB triplet before writing both
    // planes. All neighbour reads come from the distinct target storage.
    const bool reuse =
        image.is_contiguous() && image.GetBlob().use_count() == 2;
    auto maps =
        reuse ? image.narrow(0, 0, 2)
              : zt::empty({2, image.size(1), image.size(2)}, image.options());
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
    // The column count is part of the checkpoint contract.
    switch (previous.size(1)) {
        case 1:
            return accumulate_mcmc(previous, scores);
        case 2:
            return accumulate_igs(previous, scores);
        case 11:
            return accumulate_mrnf(
                previous, stats, scores, radius, diameter_scale);
        default:
            ZT_CHECK(previous.size(1) == 6, "unexpected density history width");
    }
    int n = static_cast<int>(previous.size(0));
    auto out = zt::empty_like(previous);
    fold_views<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        previous.data_ptr<float>(),
        stats.data_ptr<float>(),
        scores.data_ptr<float>(),
        out.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("fold views");
    return out;
}

}  // namespace zsplat::density_cuda
