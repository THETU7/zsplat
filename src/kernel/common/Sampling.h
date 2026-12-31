#pragma once

#include <cmath>
#include <cstdint>

#include "Platform.h"

namespace zsplat::kernel::common {
constexpr double kPi = 3.1415926535897931;

ZSPLAT_HOST_DEVICE inline uint64_t sample_seed(uint64_t seed, uint64_t index) {
    uint64_t x = seed + 0x9e3779b97f4a7c15ULL * index;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Midpoints of 52-bit bins exclude both endpoints, including log(0).
ZSPLAT_HOST_DEVICE inline double uniform_draw(int i, uint64_t seed) {
    const auto x = sample_seed(seed, i + 1ULL);
    return (static_cast<double>(x >> 12) + 0.5) * 0x1p-52;
}

// Exponential races give weighted sampling without replacement. The draw
// depends only on the checkpointed seed, iteration and source row.
ZSPLAT_HOST_DEVICE inline double race(int i, uint64_t seed, float score) {
    return -log(uniform_draw(i, seed)) / score;
}
ZSPLAT_HOST_DEVICE inline double normal_draw(int i, int axis, uint64_t seed) {
    // Box-Muller uses the second uniform directly for the angle.
    constexpr uint64_t stride = 0xd1342543de82ef95ULL;
    const auto key = seed + uint64_t(2 * axis + 1) * stride;
    return sqrt(2 * race(i, key, 1)) *
           cos(2 * kPi * uniform_draw(i, key + stride));
}
ZSPLAT_HOST_DEVICE inline int longest(const float* s) {
    int a = s[1] > s[0] ? 1 : 0;
    return s[2] > s[a] ? 2 : a;
}
ZSPLAT_HOST_DEVICE inline float opacity(float l) { return 1 / (1 + expf(-l)); }

}  // namespace zsplat::kernel::common
