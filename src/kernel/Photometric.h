#pragma once
#include "zsplat/Training.h"

namespace zsplat::kernel {
struct LogScalePrior {
    float coefficient, floor;
    bool radius;
};
LogScalePrior log_scale_prior(const TrainingOptions&, int64_t rows);

// log_scale averages over axes. log_radius averages over Gaussians.
// A missing gradient defers the derivative to fused geometry Adam.
// When masked, initialize culled rows before adding the prior.
float log_scale_loss(const zt::Tensor& logs,
                     LogScalePrior prior,
                     zt::Tensor& gradient,
                     const zt::Tensor* radii);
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
// Pass the clamped corrected image and the original render. Propagate
// corrected_gradient through the ISP, then add raw_gradient to its result.
// On CUDA raw_gradient and contrast may borrow disjoint scratch slices.
// Consume both before the next operation that writes scratch.
zt::Tensor correction_photometric(const zt::Tensor& corrected,
                                  const zt::Tensor& raw,
                                  const zt::Tensor& target,
                                  float dssim_weight,
                                  zt::Tensor& corrected_gradient,
                                  zt::Tensor& raw_gradient,
                                  zt::Tensor* contrast,
                                  const zt::Tensor& scratch);
struct CorrectionScale {
    float l1, dssim, hinge;
};
// Clamped RGB prediction and target. Returns global and target-edge MSE.
std::array<float, 2> evaluation_mse(const zt::Tensor&, const zt::Tensor&);
// With valid=true average only complete 11-tap windows on each axis
// large enough to contain one. Shorter axes retain zero padding.
zt::Tensor evaluation_dssim(const zt::Tensor&,
                            const zt::Tensor&,
                            bool valid = false);

#ifdef BUILD_CUDA_MODULE
namespace cuda {
decltype(kernel::log_scale_loss) log_scale_loss;
decltype(kernel::evaluation_mse) evaluation_mse;
zt::Tensor valid_dssim(const zt::Tensor&,
                       const zt::Tensor&,
                       const float* weights,
                       int border_x,
                       int border_y);
zt::Tensor correction_photometric(const zt::Tensor&,
                                  const zt::Tensor&,
                                  const zt::Tensor&,
                                  CorrectionScale,
                                  zt::Tensor&,
                                  zt::Tensor&,
                                  zt::Tensor*,
                                  const float*,
                                  const zt::Tensor&);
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
