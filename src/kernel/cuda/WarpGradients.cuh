#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace zsplat::kernel::cuda {

// Choose the output channel once per warp lane, outside the splat loop.
// Lane 1 is free after the RGB reduction and writes opacity.
struct WarpOutput {
    float* base;
    int stride;

    __device__ WarpOutput(int lane,
                          float* rgb,
                          float* center,
                          float* conic_opacity,
                          float* scores = nullptr,
                          float* stats = nullptr) {
        // The four eight-lane groups put their extra sum in lane one.
        if (scores && lane % 8 == 1 && lane != 1) {
            base = lane == 9 ? scores : lane == 17 ? scores + 1 : stats + 3;
            stride = lane == 25 ? 5 : 2;
            return;
        }
        const int channel = lane == 1 ? 8 : lane / 4;
        base = channel < 3   ? rgb + channel
               : channel < 5 ? center + (channel - 3)
                             : conic_opacity + (channel - 5);
        stride = channel < 3 ? 3 : channel < 5 ? 2 : 4;
    }
};

// All 32 lanes must participate, with zeros for inactive pixels. Channels
// 0..7 are RGB, projected center and conic. Channel 8 is opacity.
template<bool Mrnf = false>
__device__ __forceinline__ void accumulate_warp_gradients(
    int lane,
    float (&values)[9],
    WarpOutput output,
    int64_t id,
    float weight = 0,
    float error = 0,
    float edge = 0,
    float* stats = nullptr) {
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
    // Fold opacity with the three MRNF sums. Each exchange halves the
    // number of channels, retaining the same low + high addition tree.
    if constexpr (Mrnf) {
        float peak = weight;
#if __CUDA_ARCH__ >= 800
        peak = __uint_as_float(__reduce_max_sync(mask, __float_as_uint(peak)));
#else
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            peak = fmaxf(peak, __shfl_down_sync(mask, peak, offset));
#endif
        if (lane == 0)
            atomicMax(reinterpret_cast<unsigned*>(stats + 5 * id + 4),
                      __float_as_uint(peak));
        float extra[4] = {values[8], error, edge, weight};
#pragma unroll
        for (int half = 2; half > 0; half >>= 1) {
            const int offset = 8 * half;
            const bool upper = (lane & offset) != 0;
#pragma unroll
            for (int c = 0; c < half; ++c) {
                const float low = extra[c], high = extra[c + half];
                const float partner =
                    __shfl_xor_sync(mask, upper ? low : high, offset);
                extra[c] = upper ? partner + high : low + partner;
            }
        }
        values[8] = extra[0];
    }
#pragma unroll
    for (int step = 2; step > 0; step >>= 1)
        values[0] += __shfl_down_sync(mask, values[0], step, 4);
#pragma unroll
    for (int step = Mrnf ? 4 : 16; step > 1; step >>= 1)
        values[8] += __shfl_down_sync(mask, values[8], step);
    const float even = __shfl_xor_sync(mask, values[8], 1);
    const bool extra = Mrnf ? lane % 8 == 1 : lane == 1;
    if (lane % 4 == 0 || extra)
        atomicAdd(output.base + id * output.stride,
                  extra ? even + values[8] : values[0]);
}
}  // namespace zsplat::kernel::cuda
