#pragma once

#include <cmath>
#include <cstdint>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/TensorFactories.h"

#include <cub/device/device_radix_sort.cuh>

namespace zsplat::cuda_detail {
__device__ inline float normalize_quaternion(const float* raw, float (&q)[4]) {
    const float norm = sqrtf(raw[0] * raw[0] + raw[1] * raw[1] +
                             raw[2] * raw[2] + raw[3] * raw[3]);
    if (norm != 0.0F) {
        for (int i = 0; i < 4; ++i) {
            q[i] = raw[i] / norm;
        }
    }
    return norm;
}

__device__ inline void quaternion_matrix(const float (&q)[4],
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

template<typename Key>
void stable_radix_sort(const zt::TensorOptions& options,
                       const Key* keys,
                       Key* sorted_keys,
                       const int* points,
                       int* sorted_points,
                       int count,
                       int end_bit,
                       cudaStream_t stream,
                       void* workspace = nullptr,
                       size_t available = 0) {
    size_t bytes = 0;
    ZT_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  bytes,
                                                  keys,
                                                  sorted_keys,
                                                  points,
                                                  sorted_points,
                                                  count,
                                                  0,
                                                  end_bit,
                                                  stream));
    zt::Tensor scratch;
    if (!workspace || bytes > available) {
        scratch =
            zt::empty({static_cast<int64_t>(bytes)}, options.dtype(zt::kByte));
        workspace = scratch.data_ptr();
    }
    ZT_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(workspace,
                                                  bytes,
                                                  keys,
                                                  sorted_keys,
                                                  points,
                                                  sorted_points,
                                                  count,
                                                  0,
                                                  end_bit,
                                                  stream));
}

}  // namespace zsplat::cuda_detail
