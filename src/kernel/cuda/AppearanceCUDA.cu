#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"

#include "kernel/Appearance.h"
#include "kernel/common/Appearance.h"

namespace zsplat::kernel {
namespace {
template<bool backward>
__global__ void apply_isp(isp::Pixel pixel, float* data, float* adjoint) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float partial[isp::base]{};
    if (i < pixel.width * pixel.height)
        pixel.run<backward>(
            i, data, partial, backward ? adjoint + isp::base : nullptr);
    if constexpr (backward) {
        // Reduce dense frame and camera gradients before global accumulation.
        for (int j = 0; j < isp::base; j++) {
            float g = partial[j];
            for (int k = 16; k; k /= 2) g += __shfl_down_sync(0xffffffff, g, k);
            if (threadIdx.x % 32 == 0) atomicAdd(adjoint + j, g);
        }
    }
}
}  // namespace
void appearance_cuda(const zt::Tensor& input,
                     const zt::Tensor& target,
                     const zt::Tensor& params,
                     bool combined,
                     zt::Tensor& data,
                     zt::Tensor& adjoint) {
    const zt::CUDAScopedDevice guard(input.device());
    isp::Pixel pixel{static_cast<int>(input.size(2)),
                     static_cast<int>(input.size(1)),
                     input.data_ptr<float>(),
                     target.defined() ? target.data_ptr<float>() : nullptr,
                     params.data_ptr<float>(),
                     combined,
                     params.numel() > isp::base};
    int blocks = (input.numel() / 3 + 127) / 128;
    if (adjoint.defined())
        apply_isp<true><<<blocks, 128, 0, zt::cuda::GetStream()>>>(
            pixel, data.data_ptr<float>(), adjoint.data_ptr<float>());
    else
        apply_isp<false><<<blocks, 128, 0, zt::cuda::GetStream()>>>(
            pixel, data.data_ptr<float>(), nullptr);
    ZT_CUDA_GET_LAST_ERROR("training appearance");
}
}  // namespace zsplat::kernel
