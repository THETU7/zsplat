#include "ztensor/zt/cuda/Guard.h"

#include "JpegDecoder.h"

namespace zsplat::detail {
namespace {
__global__ void normalize_jpeg(int64_t count,
                               const uint8_t* input,
                               float* output) {
    const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = float(input[i]) / 255.F;
}
}  // namespace
zt::Tensor jpeg_target(const zt::Tensor& pixels) {
    ZT_CHECK(pixels.device().is_cuda() && pixels.is_contiguous() &&
                 pixels.scalar_type() == zt::kByte && pixels.dim() == 3 &&
                 pixels.size(0) == 3,
             "expected contiguous planar RGB JPEG bytes on CUDA");
    const zt::CUDAScopedDevice guard(pixels.device());
    auto target = zt::empty(pixels.sizes(), pixels.options().dtype(zt::kFloat));
    if (pixels.numel()) {
        normalize_jpeg<<<(pixels.numel() + 255) / 256,
                         256,
                         0,
                         zt::cuda::GetStream()>>>(pixels.numel(),
                                                  pixels.data_ptr<uint8_t>(),
                                                  target.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("normalize JPEG training target");
    }
    return target;
}
}  // namespace zsplat::detail
