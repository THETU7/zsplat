#include <cstring>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "kernel/cuda/WarpGradients.cuh"

#include <gtest/gtest.h>

namespace {
constexpr int warps = 4096;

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
    float reference[13];
    for (int c = 0; c < 9; ++c) {
        bits = 1664525u * bits + 1013904223u;
        const float value = __uint_as_float((bits & 0x8fffffffu) | 0x30000000u);
        values[c] = reference[c] = active ? value : 0.F;
    }
    const float error = fabsf(values[0]), edge = fabsf(values[3]),
                mass = fabsf(values[8]);
    reference[9] = error;
    reference[10] = edge;
    reference[11] = reference[12] = mass;
    for (int step = 16; step > 0; step >>= 1) {
        reference[12] = fmaxf(
            reference[12], __shfl_down_sync(0xffffffffu, reference[12], step));
        for (int c = 0; c < 12; ++c) {
            reference[c] += __shfl_down_sync(0xffffffffu, reference[c], step);
        }
    }
    // Planar outputs exercise nonzero row offsets and untouched columns.
    if (lane == 0) {
        for (int c = 0; c < 3; c++) expected[3 * warp + c] = reference[c];
        for (int c = 0; c < 2; c++)
            expected[3 * warps + 2 * warp + c] = reference[3 + c];
        for (int c = 0; c < 4; c++)
            expected[5 * warps + 4 * warp + c] = reference[5 + c];
        for (int c = 0; c < 2; c++)
            expected[9 * warps + 2 * warp + c] = reference[9 + c];
        for (int c = 0; c < 2; c++)
            expected[11 * warps + 5 * warp + 3 + c] = reference[11 + c];
        for (int c = 0; c < 9; c++)
            expected[16 * warps + 9 * warp + c] = reference[c];
    }
    float original[9];
    for (int c = 0; c < 9; ++c) original[c] = values[c];
    auto scores = actual + 9 * warps;
    auto stats = actual + 11 * warps;
    zsplat::kernel::cuda::accumulate_warp_gradients<true>(
        lane,
        values,
        {lane, actual, actual + 3 * warps, actual + 5 * warps, scores, stats},
        warp,
        mass,
        error,
        edge,
        stats);
    auto* row = actual + 16 * warps + 9 * warp;
    zsplat::kernel::cuda::accumulate_warp_gradients(
        lane, original, {lane, row, row + 3, row + 5}, 0);
}

TEST(RasterBackward, DistributedWarpSumsMatchOriginalTreeBitwise) {
    const auto options = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    for (int threads : {64, 256}) {
        SCOPED_TRACE(threads);
        auto expected = zt::zeros({warps, 25}, options);
        auto actual = zt::zeros({warps, 25}, options);
        compare_reductions<<<warps * 32 / threads,
                             threads,
                             0,
                             zt::cuda::GetStream()>>>(
            expected.data_ptr<float>(), actual.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("compare warp gradient sums");
        const auto a = expected.cpu();
        const auto b = actual.cpu();
        EXPECT_EQ(
            std::memcmp(a.data_ptr(), b.data_ptr(), warps * 25 * sizeof(float)),
            0);
    }
}

}  // namespace
