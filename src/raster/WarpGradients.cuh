#pragma once

#include <cuda_runtime.h>

namespace zsplat::raster_cuda {

// All 32 lanes must participate, with zeros for inactive pixels. Channels
// 0..7 are RGB, projected center and conic. Channel 8 is opacity.
__device__ __forceinline__ void accumulate_warp_gradients(
    int lane,
    float (&values)[9],
    float* rgb,
    float* center,
    float* conic_opacity) {
    constexpr unsigned mask = 0xffffffffu;
    // Split channels between partner lanes while folding pixels. At each
    // stage the high lane keeps the upper half of the remaining channels.
    // Always add low + high, preserving the original 16,8,4,2,1 sum tree.
#pragma unroll
    for (int half = 4; half > 0; half >>= 1) {
        const int offset = 4 * half;
        const bool upper = (lane & offset) != 0;
#pragma unroll
        for (int c = 0; c < half; ++c) {
            const float low = values[c];
            const float high = values[c + half];
            const float partner =
                __shfl_xor_sync(mask, upper ? low : high, offset);
            values[c] = upper ? partner + high : low + partner;
        }
    }
    // Each four-lane group now holds one channel. Reduce opacity separately.
#pragma unroll
    for (int step = 2; step > 0; step >>= 1) {
        values[0] += __shfl_down_sync(mask, values[0], step, 4);
    }
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        values[8] += __shfl_down_sync(mask, values[8], step);
    }
    if (lane % 4 == 0) {
        const int channel = lane / 4;
        float* dst = channel < 3   ? rgb + channel
                     : channel < 5 ? center + (channel - 3)
                                   : conic_opacity + (channel - 5);
        atomicAdd(dst, values[0]);
    }
    if (lane == 0) atomicAdd(conic_opacity + 3, values[8]);
}

}  // namespace zsplat::raster_cuda
