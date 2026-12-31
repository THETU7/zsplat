#pragma once
#include "ztensor/zt/Tensor.h"
namespace zsplat::kernel {
#ifdef BUILD_CUDA_MODULE
// Input and target are contiguous CHW, params are packed frame/camera/grid.
// With a defined adjoint, data is the in-place image gradient.
void appearance_cuda(const zt::Tensor& input,
                     const zt::Tensor& target,
                     const zt::Tensor& params,
                     bool combined,
                     zt::Tensor& data,
                     zt::Tensor& adjoint);
#endif
}  // namespace zsplat::kernel
