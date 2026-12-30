#pragma once
#include "zsplat/Training.h"

namespace zsplat::kernel {
inline constexpr int kBlurRadius = 5;
// Tensor reference for validated inputs and the CUDA parity tests.
zt::Tensor photometric_tensor(
    const zt::Tensor&, const zt::Tensor&, float, zt::Tensor&, zt::Tensor*);
zt::Tensor training_photometric(const zt::Tensor&,
                                const zt::Tensor&,
                                float,
                                zt::Tensor&,
                                zt::Tensor*,
                                const zt::Tensor&);
// Clamped RGB prediction and target. Returns global and target-edge MSE.
std::array<float, 2> evaluation_mse(const zt::Tensor&, const zt::Tensor&);
zt::Tensor evaluation_dssim(const zt::Tensor&, const zt::Tensor&);

#ifdef BUILD_CUDA_MODULE
namespace cuda {
decltype(kernel::evaluation_mse) evaluation_mse;
zt::Tensor photometric(const zt::Tensor& prediction,
                       const zt::Tensor& target,
                       float weight,
                       zt::Tensor* gradient,
                       zt::Tensor* contrast,
                       const float* weights,
                       const zt::Tensor& scratch);
}  // namespace cuda
#endif
}  // namespace zsplat::kernel
