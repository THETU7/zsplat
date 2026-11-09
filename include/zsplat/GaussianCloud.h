#pragma once

#include <cstdint>

#include "ztensor/zt/Tensor.h"

namespace zsplat {

// One row per Gaussian. Parameters share their input tensors' storage and
// strides. Construction checks shapes, float32 dtype and device type/index.
// Parameter values remain in their raw representation.
class GaussianCloud {
public:
    GaussianCloud(zt::Tensor means,
                  zt::Tensor log_scales,
                  zt::Tensor rotations,
                  zt::Tensor opacity_logits,
                  zt::Tensor sh_dc);

    int64_t size() const { return means_.size(0); }

    // [N, 3] world-space centers, in xyz order.
    const zt::Tensor& means() const { return means_; }
    // [N, 3] log standard deviations along the Gaussian's local axes.
    const zt::Tensor& log_scales() const { return log_scales_; }
    // [N, 4] unnormalized local-to-world quaternions, in wxyz order.
    const zt::Tensor& rotations() const { return rotations_; }
    // [N, 1] scalar opacity before the sigmoid.
    const zt::Tensor& opacity_logits() const { return opacity_logits_; }
    // [N, 3] degree-zero spherical harmonic coefficients, in RGB order.
    const zt::Tensor& sh_dc() const { return sh_dc_; }

private:
    zt::Tensor means_;
    zt::Tensor log_scales_;
    zt::Tensor rotations_;
    zt::Tensor opacity_logits_;
    zt::Tensor sh_dc_;
};

}  // namespace zsplat
