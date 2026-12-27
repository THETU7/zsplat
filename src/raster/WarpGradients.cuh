#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace zsplat::raster_cuda {

// Choose the output channel once per warp lane, outside the splat loop.
// Lane 1 is free after the RGB reduction and writes opacity.
struct WarpOutput {
    float* base;
    int stride;

    __device__ WarpOutput(int lane,
                          float* rgb,
                          float* center,
                          float* conic_opacity) {
        const int channel = lane == 1 ? 8 : lane / 4;
        base = channel < 3   ? rgb + channel
               : channel < 5 ? center + (channel - 3)
                             : conic_opacity + (channel - 5);
        stride = channel < 3 ? 3 : channel < 5 ? 2 : 4;
    }
};

// All 32 lanes must participate, with zeros for inactive pixels. Channels
// 0..7 are RGB, projected center and conic. Channel 8 is opacity.
__device__ __forceinline__ void accumulate_warp_gradients(int lane,
                                                          float (&values)[9],
                                                          WarpOutput output,
                                                          int64_t id) {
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
    for (int step = 16; step > 1; step >>= 1) {
        values[8] += __shfl_down_sync(mask, values[8], step);
    }
    // Lane 1 has the odd half. Add the even half first to preserve
    // the original lane-0 sum and issue one warp-wide atomic instruction.
    const float even = __shfl_xor_sync(mask, values[8], 1);
    if (lane % 4 == 0 || lane == 1) {
        atomicAdd(output.base + id * output.stride,
                  lane == 1 ? even + values[8] : values[0]);
    }
}

// All lanes replay the same splat. Inactive pixels (including the edge
// of a partial tile) contribute zero to all three sums and the peak.
__device__ __forceinline__ void accumulate_mrnf(int lane,
                                                float weight,
                                                float error,
                                                float edge,
                                                float* scores,
                                                float* stats) {
    constexpr unsigned mask = 0xffffffffu;
    float peak = weight;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        weight += __shfl_down_sync(mask, weight, offset);
        error += __shfl_down_sync(mask, error, offset);
        edge += __shfl_down_sync(mask, edge, offset);
        peak = fmaxf(peak, __shfl_down_sync(mask, peak, offset));
    }
    if (lane == 0) {
        atomicAdd(scores, error);
        atomicAdd(scores + 1, edge);
        atomicAdd(stats + 3, weight);
        atomicMax(reinterpret_cast<unsigned*>(stats + 4),
                  __float_as_uint(peak));
    }
}

}  // namespace zsplat::raster_cuda
