#pragma once
#include "DensityPlan.h"

namespace zsplat {
struct DensityStep {
    bool maps, contrast, perturb_before, noise_after;
#ifdef BUILD_CUDA_MODULE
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
// Only compressed SH with a proven Refill or Compact mapping may alias.
void write_density_rows(const DensityPlan&,
                        size_t group,
                        const zt::Tensor& source,
                        zt::Tensor& destination,
                        bool moment);
// Moving the last reference to a contiguous prediction lets the kernel
// reuse its first two planes. Passing an lvalue preserves the prediction.
zt::Tensor density_maps(zt::Tensor image,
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
// Exclusive active prefixes only. Fold the current view before applying
// noise to post-Adam means. A zero rate disables noise.
void update_mrnf(zt::Tensor& window,
                 zt::Tensor& max_radius,
                 DensityParameters& parameters,
                 const RenderGradients& grads,
                 const zt::Tensor& radius,
                 float diameter_scale,
                 float lr,
                 uint64_t seed,
                 const zt::Tensor& index = {});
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
