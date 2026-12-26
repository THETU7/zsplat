#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace zsplat::cuda_detail {
constexpr float kBeta1 = 0.9F;
constexpr float kBeta2 = 0.999F;

struct AdamStep {
    float step_size, correction2;
};

inline AdamStep adam_step(float rate, uint64_t iteration) {
    const auto step = static_cast<double>(iteration);
    const auto c1 = static_cast<float>(1 - std::pow(kBeta1, step));
    const auto c2 = static_cast<float>(1 - std::pow(kBeta2, step));
    return {rate / c1, c2};
}

// The rasterizer permits contraction; preserve each FP32 rounding of Adam.
__device__ inline float adam_update(
    float parameter, float& m, float& v, float grad, AdamStep step) {
    m = __fadd_rn(__fmul_rn(kBeta1, m), __fmul_rn(1.F - kBeta1, grad));
    v = __fadd_rn(__fmul_rn(kBeta2, v),
                  __fmul_rn(1.F - kBeta2, __fmul_rn(grad, grad)));
    return parameter -
           __fmul_rn(step.step_size, m) / (sqrtf(v / step.correction2) + 1e-8F);
}
}  // namespace zsplat::cuda_detail
