#pragma once
#include "DensityPlan.h"

namespace zsplat {
struct DensityStep {
    bool maps, contrast, perturb_before, noise_after;
#ifdef BUILD_CUDA_MODULE
    void before_refine(DensityParameters&,
                       const zt::Tensor& window,
                       float lr,
                       uint64_t seed) const;
    void after_refine(DensityParameters&, float lr, uint64_t seed) const;
#endif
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
namespace density_cuda {
int64_t free_bytes(const zt::Device&);
void synchronize_refine(const zt::Device&);
// Staged Adam outputs must be disjoint from the destination prefix.
void write_density_rows(const DensityPlan&,
                        size_t group,
                        const zt::Tensor& source,
                        zt::Tensor& destination,
                        bool moment);
zt::Tensor density_maps(const zt::Tensor& image,
                        const zt::Tensor& target,
                        const zt::Tensor& contrast = {});
zt::Tensor accumulate(const zt::Tensor& previous,
                      const zt::Tensor& stats,
                      const zt::Tensor& scores,
                      const zt::Tensor& radius = {},
                      float diameter_scale = 0);
zt::Tensor mcmc_noise(const zt::Tensor& means,
                      const zt::Tensor& logits,
                      const zt::Tensor& scales,
                      const zt::Tensor& rotations,
                      float lr,
                      uint64_t seed);
zt::Tensor perturb(const zt::Tensor& means,
                   const zt::Tensor& logits,
                   const zt::Tensor& scales,
                   const zt::Tensor& window,
                   float lr,
                   uint64_t seed);
DensityPlan refine(const TrainingOptions&,
                   const zt::Tensor& window,
                   const zt::Tensor& logits,
                   const zt::Tensor& scales,
                   const zt::Tensor& rotations,
                   const zt::Tensor& radius,
                   TrainingStep&,
                   bool grow = true,
                   uint64_t first_cap = 0,
                   int64_t initial_rows = -1,
                   AppendBudget budget = {});

DensityPlan plan_density(const TrainingOptions& config,
                         const zt::Tensor& alpha,
                         const zt::Tensor& scales,
                         const zt::Tensor& rotations,
                         const zt::Tensor& gradient,
                         const zt::Tensor& observations,
                         const zt::Tensor& radius,
                         TrainingStep& result,
                         bool grow = true,
                         AppendBudget budget = {});
}  // namespace density_cuda
}  // namespace zsplat
