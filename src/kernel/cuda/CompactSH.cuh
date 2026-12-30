#pragma once

#include <cuda_fp16.h>

#include "ztensor/zt/Tensor.h"

#include "kernel/common/AdamStep.h"

namespace zsplat::kernel::cuda {
// Evaluate Adam in FP32 before encoding the moments. Nearest rounding would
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
    void* first;
    void* second;
    bool packed;

    // V16: v is unsigned E6M2 with a biased exponent range tailored to
    // small SH gradients. Zero means an uninitialized or reset cell.
    // Store the sign and sqrt(abs(m/sqrt(v))) to resolve small updates.
    // Cauchy-Schwarz bounds the exact ratio by 7.28 for our Adam betas.
    static constexpr unsigned base = 4 * (127 - 53);
    __device__ static float variance(unsigned code) {
        return code ? __uint_as_float((code + base) << 21) : 0.F;
    }
    __device__ static float momentum(unsigned code, float v) {
        const float x = float(code & 127U);
        return (code & 128U ? -1.F : 1.F) * x * x * (1.F / 2048.F) * sqrtf(v);
    }
    __device__ static unsigned encode_variance(float v, unsigned noise) {
        const unsigned bits = (__float_as_uint(v) + (noise & 0x1fffffU)) >> 21;
        return bits > base ? min(bits - base, 255U) : 0U;
    }
    __device__ static unsigned encode_momentum(float m,
                                               float v,
                                               unsigned noise) {
        if (v == 0.F) return 0;
        const float x = sqrtf(fabsf(m) * rsqrtf(v) * 2048.F);
        const unsigned q =
            unsigned(fminf(127.F, x + float(noise >> 21) * 0x1p-11F));
        return q | (m < 0.F ? 128U : 0U);
    }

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
                            const common::AdamStep* steps,
                            uint64_t iteration,
                            int age = 0) const {
        unsigned a = packed ? static_cast<uint8_t*>(first)[i]
                            : static_cast<uint16_t*>(first)[i];
        unsigned b = packed ? static_cast<uint8_t*>(second)[i]
                            : static_cast<uint16_t*>(second)[i];
        __half value;
        do {
            float v = packed ? variance(b) : __uint_as_float(b << 16);
            float m = packed ? momentum(a, v) : __uint_as_float(a << 16);
            const auto next = common::adam_update(p, m, v, grad, steps[age]);
            const auto noise = sh_noise(i, iteration - age);
            if (packed) {
                b = encode_variance(v, noise);
                a = b ? encode_momentum(m, v, noise) : 0U;
            } else {
                a = (__float_as_uint(m) + (noise & 65535U)) >> 16;
                b = (__float_as_uint(v) + (noise >> 16)) >> 16;
            }
            value = round_parameter(next, noise);
            p = __half2float(value);
        } while (--age >= 0);
        if (packed) {
            static_cast<uint8_t*>(first)[i] = uint8_t(a);
            static_cast<uint8_t*>(second)[i] = uint8_t(b);
        } else {
            static_cast<uint16_t*>(first)[i] = uint16_t(a);
            static_cast<uint16_t*>(second)[i] = uint16_t(b);
        }
        sh[i] = value;
        return p;
    }
};
inline CompactBuffers compact_buffers(zt::Tensor& sh,
                                      zt::Tensor& m,
                                      zt::Tensor& v) {
    ZT_CHECK(sh.scalar_type() == zt::kHalf &&
                 (m.scalar_type() == zt::kBFloat16 ||
                  m.scalar_type() == zt::kByte) &&
                 v.scalar_type() == m.scalar_type() &&
                 m.sizes() == sh.sizes() && v.sizes() == sh.sizes() &&
                 sh.is_contiguous() && m.is_contiguous() && v.is_contiguous() &&
                 m.device() == sh.device() && v.device() == sh.device(),
             "invalid compact SH storage");
    return {static_cast<__half*>(sh.data_ptr()),
            m.data_ptr(),
            v.data_ptr(),
            m.scalar_type() == zt::kByte};
}
}  // namespace zsplat::kernel::cuda
