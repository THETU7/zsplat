#pragma once

#include "zsplat/Training.h"

namespace zsplat::detail {

// If supplied, zero radii imply zero gradient without accessing that row.
// For partial SH, gradient contains the compact active prefix of every row.
// Staging preserves the old storage for snapshots and trainer copies.
void compact_adam_cuda(zt::Tensor& parameter,
                       zt::Tensor& first,
                       zt::Tensor& second,
                       const zt::Tensor& gradient,
                       int active,
                       bool factored,
                       float rate,
                       uint64_t iteration,
                       bool stage,
                       const zt::Tensor* radii);
void adam_cuda(zt::Tensor& parameter,
               zt::Tensor& first,
               zt::Tensor& second,
               const zt::Tensor& gradient,
               float rate,
               uint64_t iteration,
               bool stage,
               const zt::Tensor* radii = nullptr);

// Degree-three storage, with active coefficients in {3, 8, 15}.
// Each [N, 6] row holds the RGB derivative and view direction.
void adam_sh_cuda(zt::Tensor& parameter,
                  zt::Tensor& first,
                  zt::Tensor& second,
                  const zt::Tensor& factors,
                  int active,
                  float rate,
                  uint64_t iteration,
                  bool stage,
                  const zt::Tensor* radii = nullptr);

}  // namespace zsplat::detail
