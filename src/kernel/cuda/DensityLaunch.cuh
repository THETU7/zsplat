#pragma once
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

namespace zsplat::kernel::cuda {
constexpr int kBlockSize = 256;

inline int blocks_for(int count) { return 1 + (count - 1) / kBlockSize; }

}  // namespace zsplat::kernel::cuda
