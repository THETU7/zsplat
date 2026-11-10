#pragma once

#include <cstdint>

#include "ztensor/zt/Tensor.h"

namespace zsplat {

// Number of higher-order spherical harmonic coefficients per color channel
// for degrees 0..3 (0, 3, 8 and 15); the total across RGB is three times
// this value. Throws for degrees outside 0..3.
inline int64_t sh_rest_count(int sh_degree) {
    ZT_CHECK(sh_degree >= 0 && sh_degree <= 3,
             "sh_degree must be in 0..3, got {}",
             sh_degree);
    return static_cast<int64_t>(sh_degree) * (sh_degree + 2);
}

// One row per Gaussian. Parameters share their input tensors' storage and
// strides. Construction checks shapes, float32 dtype and device type/index.
// Parameter values remain in their raw representation: log scales, opacity
// logits and unnormalized quaternions are stored as written by training and
// as exchanged through PLY files.
class GaussianCloud {
public:
    GaussianCloud(zt::Tensor means,
                  zt::Tensor log_scales,
                  zt::Tensor rotations,
                  zt::Tensor opacity_logits,
                  zt::Tensor sh_dc,
                  zt::Tensor sh_rest,
                  int sh_degree);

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
    // [N, K, 3] higher-order spherical harmonic coefficients with K =
    // sh_rest_count(sh_degree), channel last (RGB). Empty for degree 0.
    const zt::Tensor& sh_rest() const { return sh_rest_; }
    // Spherical harmonic degree the coefficient tensors are sized for (0..3).
    int sh_degree() const { return sh_degree_; }

private:
    zt::Tensor means_;
    zt::Tensor log_scales_;
    zt::Tensor rotations_;
    zt::Tensor opacity_logits_;
    zt::Tensor sh_dc_;
    zt::Tensor sh_rest_;
    int sh_degree_ = 0;
};

}  // namespace zsplat
