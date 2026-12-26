#include <cstring>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "raster/WarpGradients.cuh"

#include <gtest/gtest.h>

namespace {

// Isolate the warp sum from nondeterministic inter-warp atomic ordering.
// Include every singleton lane, empty/full warps and sparse signed inputs
// with varying exponents so changing the addition order is observable.
__global__ void compare_reductions(float* expected, float* actual) {
    const int lane = threadIdx.x % 32;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned bits = (warp * 32u + lane) * 2654435761u;
    const bool active = warp < 32    ? lane == warp
                        : warp == 32 ? false
                                     : warp == 33 || (bits >> 29) < (warp % 8u);
    float values[9];
    float reference[9];
    for (int c = 0; c < 9; ++c) {
        bits = 1664525u * bits + 1013904223u;
        const float value = __uint_as_float((bits & 0x8fffffffu) | 0x30000000u);
        values[c] = reference[c] = active ? value : 0.F;
    }
    for (int step = 16; step > 0; step >>= 1) {
        for (int c = 0; c < 9; ++c) {
            reference[c] += __shfl_down_sync(0xffffffffu, reference[c], step);
        }
    }
    if (lane == 0) {
        for (int c = 0; c < 9; ++c) expected[9 * warp + c] = reference[c];
    }
    auto* row = actual + 9 * warp;
    zsplat::raster_cuda::accumulate_warp_gradients(
        lane, values, {lane, row, row + 3, row + 5}, 0);
}

TEST(RasterBackward, DistributedWarpSumsMatchOriginalTreeBitwise) {
    constexpr int warps = 4096;
    const auto options = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    for (int threads : {64, 256}) {
        SCOPED_TRACE(threads);
        auto expected = zt::empty({warps, 9}, options);
        auto actual = zt::zeros({warps, 9}, options);
        compare_reductions<<<warps * 32 / threads,
                             threads,
                             0,
                             zt::cuda::GetStream()>>>(
            expected.data_ptr<float>(), actual.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("compare warp gradient sums");
        const auto a = expected.cpu();
        const auto b = actual.cpu();
        EXPECT_EQ(
            std::memcmp(a.data_ptr(), b.data_ptr(), warps * 9 * sizeof(float)),
            0);
    }
}

}  // namespace
