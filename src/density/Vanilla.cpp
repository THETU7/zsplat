#include "density/Density.h"

namespace zsplat::density {
void accumulate_gradient(const TrainingOptions& options,
                         const RenderGradients& grads,
                         const zt::Tensor& radius,
                         const PinholeIntrinsics& intrinsics,
                         zt::Tensor& sum,
                         zt::Tensor& observations) {
    const auto& screen =
        options.abs_gradient ? grads.density_stats : grads.means2D;
    const auto dx = screen.slice(1, 0, 1).reshape({radius.numel()}) *
                    (0.5F * static_cast<float>(intrinsics.width));
    const auto dy = screen.slice(1, 1, 2).reshape({radius.numel()}) *
                    (0.5F * static_cast<float>(intrinsics.height));

    const auto visible = radius.gt(0).to(zt::kFloat);
    sum = sum + (dx * dx + dy * dy).sqrt();
    observations = observations + visible;
}
}  // namespace zsplat::density
