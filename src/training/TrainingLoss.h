#pragma once
#include "zsplat/Training.h"

namespace zsplat::detail {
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
#ifdef BUILD_CUDA_MODULE
// Clamped RGB prediction and target. Returns global and target-edge MSE.
std::array<float, 2> evaluation_mse(const zt::Tensor&, const zt::Tensor&);
zt::Tensor evaluation_dssim(const zt::Tensor&, const zt::Tensor&);
zt::Tensor photometric_cuda(const zt::Tensor&,
                            const zt::Tensor&,
                            float,
                            zt::Tensor*,
                            zt::Tensor*,
                            const float* weights,
                            const zt::Tensor& scratch = {});
#endif

// Add weighted derivatives to the existing image, filtered geometry or
// raw parameter gradients. All tensors stay on the training device.
float exposure_backward(const zt::Tensor& corrected,
                        float log_gain,
                        float weight,
                        zt::Tensor& gradient,
                        TrainingStep&);
void structure_loss(const zt::Tensor& residual,
                    const TrainingOptions&,
                    zt::Tensor& gradient,
                    TrainingStep&);
void depth_loss(const GaussianCloud&,
                const PinholeCamera&,
                const RenderContext&,
                float extent,
                float weight,
                RenderGradients&,
                TrainingStep&);
void regularize(const GaussianCloud& raw,
                const TrainingOptions&,
                RenderGradients&,
                TrainingStep&);
}  // namespace zsplat::detail
