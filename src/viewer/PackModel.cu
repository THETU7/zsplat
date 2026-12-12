#include <cuda_runtime.h>

#include "PackModel.h"

namespace zsplat::viewer {
namespace {

__device__ void copy_field(float* destination,
                           ModelField field,
                           uint32_t row,
                           int width) {
    const float* source = field.data + row * field.row_stride;
    for (int i = 0; i < width; ++i) {
        destination[i] = source[i * field.column_stride];
    }
}

__global__ void pack_rows(float* destination,
                          ModelFields fields,
                          uint32_t count,
                          uint32_t coefficients) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    float* output = destination + uint64_t{row} * (11 + 3 * coefficients);
    copy_field(output, fields.means, row, 3);
    copy_field(output + 3, fields.scales, row, 3);
    copy_field(output + 6, fields.rotations, row, 4);
    copy_field(output + 10, fields.opacity, row, 1);
    copy_field(output + 11, fields.dc, row, 3);
    for (uint32_t k = 1; k < coefficients; ++k) {
        const float* rgb = fields.rest.data + row * fields.rest.row_stride +
                           (k - 1) * fields.rest.column_stride;
        for (int c = 0; c < 3; ++c) {
            output[11 + 3 * k + c] = rgb[c * fields.rest_channel_stride];
        }
    }
}

}  // namespace

cudaError_t pack_model(float* destination,
                       ModelFields fields,
                       uint32_t count,
                       uint32_t coefficients,
                       cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    constexpr uint32_t block = 128;
    pack_rows<<<1 + (count - 1) / block, block, 0, stream>>>(
        destination, fields, count, coefficients);
    return cudaGetLastError();
}

}  // namespace zsplat::viewer
