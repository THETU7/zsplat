#pragma once

#include "kernel/Photometric.h"

namespace zsplat::kernel::cuda {

// Normalize the axis variances by their maximum before summing. The
// derivative of log(RMS) allocates the gradient by variance share, so an
// already thin axis feels little pressure. The fused update only needs
// the derivative and can discard the final logarithm.
__device__ inline float log_radius(const float* logs,
                                   LogScalePrior prior,
                                   float* gradient) {
    const float peak =
        fmaxf(prior.floor, fmaxf(logs[0], fmaxf(logs[1], logs[2])));
    if (peak <= prior.floor) return 0.F;
    float variance[3], sum = 0.F;
    for (int i = 0; i < 3; ++i) {
        variance[i] = expf(2.F * (fmaxf(logs[i], prior.floor) - peak));
        sum += variance[i];
    }
    if (gradient) {
        for (int i = 0; i < 3; ++i) {
            // Keep rounding identical in the fused and staged Adam paths,
            // which have different FMA contraction settings.
            if (logs[i] > prior.floor)
                gradient[i] += __fmul_rn(prior.coefficient, variance[i] / sum);
        }
    }
    return (peak - prior.floor) + .5F * logf(sum / 3.F);
}

}  // namespace zsplat::kernel::cuda
