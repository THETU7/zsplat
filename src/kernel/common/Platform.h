#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ZSPLAT_HOST_DEVICE __host__ __device__
#else
#define ZSPLAT_HOST_DEVICE
#endif

namespace zsplat::kernel::common {

// Preserve individual FP32 rounding even when the caller allows contraction.
// The portable fallback materializes the result before the next operation.
ZSPLAT_HOST_DEVICE inline float mul_rn(float x, float y) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(x, y);
#else
    volatile float result = x * y;
    return result;
#endif
}

ZSPLAT_HOST_DEVICE inline float add_rn(float x, float y) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(x, y);
#else
    volatile float result = x + y;
    return result;
#endif
}

ZSPLAT_HOST_DEVICE inline float fma_rn(float x, float y, float z) {
#ifdef __CUDA_ARCH__
    return __fmaf_rn(x, y, z);
#else
    return fmaf(x, y, z);
#endif
}

}  // namespace zsplat::kernel::common
