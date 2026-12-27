#pragma once

#include <cuda_fp16.h>

#include "ztensor/zt/Tensor.h"

#include "AdamStep.cuh"

namespace zsplat::cuda_detail {
// Store BF16 moments but evaluate Adam in FP32. Nearest rounding would
// freeze v when beta2=0.999. Use reproducible stochastic rounding keyed by
// the original update, including when replaying deferred steps.
__device__ inline unsigned sh_noise(int64_t i, uint64_t step) {
    unsigned x = unsigned(i) ^ (unsigned(step) * 0x9e3779b9U);
    x = (x ^ (x >> 16)) * 0x7feb352dU;
    x = (x ^ (x >> 15)) * 0x846ca68bU;
    return x ^ (x >> 16);
}

struct CompactBuffers {
    __half* sh;
    uint16_t* first;
    uint16_t* second;

    // Stochastic rounding prevents late Adam increments below half an ULP
    // from being lost. Use nearest for FP16 subnormals.
    __device__ static __half round_parameter(float x, unsigned noise) {
        if (fabsf(x) < 0x1p-14F) return __float2half_rn(x);
        const auto bits = __float_as_uint(x) + ((noise * 0x9e3779b9U) >> 19);
        return __float2half_rz(__uint_as_float(bits));
    }

    // Keep all three values in registers through a replay, rounding each
    // intermediate step exactly like a separate launch.
    __device__ float update(int64_t i,
                            float p,
                            float grad,
                            const AdamStep* steps,
                            uint64_t iteration,
                            int age = 0) const {
        uint16_t m16 = first[i], v16 = second[i];
        __half value;
        do {
            float m = __uint_as_float(unsigned(m16) << 16);
            float v = __uint_as_float(unsigned(v16) << 16);
            const auto next = adam_update(p, m, v, grad, steps[age]);
            const auto noise = sh_noise(i, iteration - age);
            m16 = uint16_t((__float_as_uint(m) + (noise & 65535U)) >> 16);
            v16 = uint16_t((__float_as_uint(v) + (noise >> 16)) >> 16);
            value = round_parameter(next, noise);
            p = __half2float(value);
        } while (--age >= 0);
        first[i] = m16;
        second[i] = v16;
        sh[i] = value;
        return p;
    }
};
inline CompactBuffers compact_buffers(zt::Tensor& sh,
                                      zt::Tensor& m,
                                      zt::Tensor& v) {
    ZT_CHECK(sh.scalar_type() == zt::kHalf &&
                 m.scalar_type() == zt::kBFloat16 &&
                 v.scalar_type() == zt::kBFloat16 && m.sizes() == sh.sizes() &&
                 v.sizes() == sh.sizes() && sh.is_contiguous() &&
                 m.is_contiguous() && v.is_contiguous() &&
                 m.device() == sh.device() && v.device() == sh.device(),
             "invalid compact SH storage");
    return {static_cast<__half*>(sh.data_ptr()),
            static_cast<uint16_t*>(m.data_ptr()),
            static_cast<uint16_t*>(v.data_ptr())};
}
}  // namespace zsplat::cuda_detail
