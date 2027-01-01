#pragma once
#include "kernel/Density.h"

namespace zsplat::kernel::cuda {
struct Inputs {
    const float *window, *logits, *scales, *rotations, *radius;
    DensityPolicy policy;
    float threshold, radius_limit, large;
    uint64_t seed;
    int stride;
    // MRNF fills these before ranking and uses the same values for emission.
    float history = 0, view_floor = 1, remaining = 1, mean_error = 1;
    int warmup = 2;
    bool shrink_screen = false;
    bool compact_split = false;
};

// Device pointers remain valid for the duration of one decision on this stream.
struct MapRequest {
    const TrainingOptions& config;
    const zt::Tensor& window;
    const zt::Tensor& logits;
    TrainingStep& step;
    bool grow;
    uint64_t first_cap;
    int64_t initial_rows;
    AppendBudget budget;
    Inputs in;
};
DensityPlan refine_mrnf(MapRequest);
DensityPlan refine_igs(const MapRequest&);
DensityPlan refine_legacy(const MapRequest&);
DensityPlan refine_mcmc(const MapRequest& request);

zt::Tensor accumulate_igs(const zt::Tensor&, const zt::Tensor&);
zt::Tensor accumulate_mcmc(const zt::Tensor&, const zt::Tensor&);
zt::Tensor accumulate_mrnf(const zt::Tensor&,
                           const zt::Tensor&,
                           const zt::Tensor&,
                           const zt::Tensor&,
                           float);

}  // namespace zsplat::kernel::cuda
