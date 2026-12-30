#pragma once
#include "DensityPlan.h"

namespace zsplat {
struct DensityStep {
    bool maps, contrast, perturb_before, noise_after;
    void after_refine(DensityParameters&, float lr, uint64_t seed) const;
};
DensityStep density_step(const TrainingOptions&,
                         uint64_t iteration,
                         bool collecting);

namespace density {
void configure_mrnf(TrainingOptions&, int64_t cap);
void configure_igs(TrainingOptions&);
void configure_mcmc(TrainingOptions&);
void accumulate_gradient(const TrainingOptions&,
                         const RenderGradients&,
                         const zt::Tensor& radius,
                         const PinholeIntrinsics&,
                         zt::Tensor& sum,
                         zt::Tensor& observations);
}  // namespace density
// One-based scheduled Refine. The last growth round targets the cap.
int64_t igs_target(const TrainingOptions&, int64_t initial, uint64_t iteration);
}  // namespace zsplat
