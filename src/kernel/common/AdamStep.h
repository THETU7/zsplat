#pragma once

#include <cmath>
#include <cstdint>

#include "Platform.h"

namespace zsplat::kernel::common {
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
ZSPLAT_HOST_DEVICE inline float adam_update(float parameter,
                                            float& m,
                                            float& v,
                                            float grad,
                                            AdamStep step,
                                            float epsilon = 1e-8F) {
    m = add_rn(mul_rn(kBeta1, m), mul_rn(1.F - kBeta1, grad));
    v = add_rn(mul_rn(kBeta2, v), mul_rn(1.F - kBeta2, mul_rn(grad, grad)));
    return parameter -
           mul_rn(step.step_size, m) / (sqrtf(v / step.correction2) + epsilon);
}
}  // namespace zsplat::kernel::common
