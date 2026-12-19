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

namespace zsplat::density_cuda {
constexpr int kBlockSize = 256;

inline int blocks_for(int count) { return 1 + (count - 1) / kBlockSize; }

// Exponential races give weighted sampling without replacement. The draw
// depends only on the checkpointed seed, iteration and source row.
__device__ inline double race(int i, uint64_t seed, float score) {
    uint64_t x = seed + 0x9e3779b97f4a7c15ULL * (i + 1ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return -log((static_cast<double>(x >> 12) + 0.5) * 0x1p-52) / score;
}
__device__ inline double normal_draw(int i, int axis, uint64_t seed) {
    uint64_t key = seed + uint64_t(2 * axis + 1) * 0xd1342543de82ef95ULL;
    return sqrt(2 * race(i, key, 1)) *
           cos(2 * CUDART_PI * exp(-race(i, key + 0xd1342543de82ef95ULL, 1)));
}
__device__ inline int longest(const float* s) {
    int a = s[1] > s[0] ? 1 : 0;
    return s[2] > s[a] ? 2 : a;
}
__device__ inline float opacity(float l) { return 1 / (1 + expf(-l)); }

}  // namespace zsplat::density_cuda
