#pragma once
#include "zsplat/Training.h"

namespace zsplat::detail {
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
                TrainingStep&,
                const zt::Tensor* masked_radii = nullptr);
}  // namespace zsplat::detail
