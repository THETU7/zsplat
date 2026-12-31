#pragma once
#include "Platform.h"

namespace zsplat::kernel::isp {
// Frame: EV + eight projective chromaticity coordinates. Camera: three
// independent optical centers, radial polynomials and response curves.
constexpr int frame_size = 9, camera_size = 27;
constexpr int base = frame_size + camera_size;
constexpr int side = 16, levels = 8, grid_size = side * side * levels * 9;
constexpr float ln2 = .69314718056F;
// The same limits are enforced during Adam updates and checkpoint import.
ZSPLAT_HOST_DEVICE inline float limit(bool camera, int i) {
    if (!camera) return i % 9 == 0 ? 4.F : .25F;
    if (i < 15) return i % 5 < 2 ? .25F : 2.F;
    return i % 4 == 3 ? .35F : 1.F;
}

struct RGB {
    float v[3];
    ZSPLAT_HOST_DEVICE float& operator[](int i) { return v[i]; }
    ZSPLAT_HOST_DEVICE float sum() const { return v[0] + v[1] + v[2]; }
};

ZSPLAT_HOST_DEVICE inline float bound(float x, float low, float high) {
    return fminf(high, fmaxf(low, x));
}

ZSPLAT_HOST_DEVICE inline float correction_limit(bool lens, int i) {
    return lens ? limit(true, i) : (i % 9 == 0 ? 16.F : 3.F);
}
}  // namespace zsplat::kernel::isp
