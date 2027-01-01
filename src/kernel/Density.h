#pragma once
#include "density/DensityPlan.h"
namespace zsplat::kernel {

int64_t free_bytes(const zt::Device& device);
void synchronize_refine(const zt::Device& device);
// Permute the complete MRNF output plan, including reset flags and history.
void order_mrnf(DensityPlan& plan, const zt::Tensor& means, float extent);
// Only compressed SH with a proven Refill or Compact mapping may alias.
void write_density_rows(const DensityPlan& plan,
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
DensityPlan refine(const TrainingOptions& config,
                   const zt::Tensor& window,
                   const zt::Tensor& logits,
                   const zt::Tensor& scales,
                   const zt::Tensor& rotations,
                   const zt::Tensor& radius,
                   TrainingStep& step,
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
#ifdef BUILD_CUDA_MODULE
namespace cuda {
decltype(kernel::free_bytes) free_bytes;
decltype(kernel::synchronize_refine) synchronize_refine;
decltype(kernel::order_mrnf) order_mrnf;
decltype(kernel::write_density_rows) write_density_rows;
decltype(kernel::density_maps) density_maps;
decltype(kernel::accumulate) accumulate;
decltype(kernel::mcmc_noise) mcmc_noise;
decltype(kernel::update_mrnf) update_mrnf;
decltype(kernel::refine) refine;
decltype(kernel::plan_density) plan_density;
}  // namespace cuda
#endif

}  // namespace zsplat::kernel
