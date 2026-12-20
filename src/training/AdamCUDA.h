#pragma once

#include "zsplat/Training.h"

namespace zsplat::detail {

// For partial SH, gradient contains the compact active prefix of every row.
// Staging preserves the old storage for snapshots and density gathers.
void adam_cuda(zt::Tensor& parameter,
               zt::Tensor& first,
               zt::Tensor& second,
               const zt::Tensor& gradient,
               float rate,
               uint64_t iteration,
               bool stage);

}  // namespace zsplat::detail
