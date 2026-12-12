#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace zsplat::viewer {

struct ModelField {
    const float* data;
    int64_t row_stride;
    int64_t column_stride;
};

struct ModelFields {
    ModelField means, scales, rotations, opacity, dc, rest;
    int64_t rest_channel_stride;
};

cudaError_t pack_model(float* destination,
                       ModelFields fields,
                       uint32_t count,
                       uint32_t coefficients,
                       cudaStream_t stream);

}  // namespace zsplat::viewer
