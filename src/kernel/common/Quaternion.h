#pragma once

#include <cmath>

#include "Platform.h"

namespace zsplat::kernel::common {
ZSPLAT_HOST_DEVICE inline float normalize_quaternion(const float* raw,
                                                     float (&q)[4]) {
    const float norm = sqrtf(raw[0] * raw[0] + raw[1] * raw[1] +
                             raw[2] * raw[2] + raw[3] * raw[3]);
    if (norm != 0.0F) {
        for (int i = 0; i < 4; ++i) {
            q[i] = raw[i] / norm;
        }
    }
    return norm;
}

ZSPLAT_HOST_DEVICE inline void quaternion_matrix(const float (&q)[4],
                                                 float (&rot)[3][3]) {
    const float w = q[0];
    const float qx = q[1];
    const float qy = q[2];
    const float qz = q[3];
    const float matrix[3][3] = {{1.0F - 2.0F * (qy * qy + qz * qz),
                                 2.0F * (qx * qy - w * qz),
                                 2.0F * (qx * qz + w * qy)},
                                {2.0F * (qx * qy + w * qz),
                                 1.0F - 2.0F * (qx * qx + qz * qz),
                                 2.0F * (qy * qz - w * qx)},
                                {2.0F * (qx * qz - w * qy),
                                 2.0F * (qy * qz + w * qx),
                                 1.0F - 2.0F * (qx * qx + qy * qy)}};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            rot[i][j] = matrix[i][j];
        }
    }
}

}  // namespace zsplat::kernel::common
