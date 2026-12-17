#pragma once
#include "zsplat/Training.h"

namespace zsplat {
// Each output row gathers a source, optionally resets both moments, and
// applies additive position and log-scale changes.
using DensityParameters = std::array<zt::Tensor, 6>;
struct DensityPlan {
    zt::Tensor index, keep, offsets, shrink;
    zt::Tensor logits{}, window{};
    uint64_t first_cap = 0;
    // Parentless rows appended after the gather, in Trainer parameter order.
    // An undefined index preserves existing rows, an empty one removes all.
    DensityParameters seeds{};
};
void apply_density_plan(const DensityPlan& plan,
                        DensityParameters& parameters,
                        DensityParameters& first,
                        DensityParameters& second);

// One-based scheduled Refine. The last growth round targets the cap.
int64_t igs_target(const TrainingOptions&, int64_t initial, uint64_t iteration);
namespace raster_cuda {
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
                   int64_t initial_rows = -1);

DensityPlan plan_density(const TrainingOptions& config,
                         const zt::Tensor& alpha,
                         const zt::Tensor& scales,
                         const zt::Tensor& rotations,
                         const zt::Tensor& gradient,
                         const zt::Tensor& observations,
                         const zt::Tensor& radius,
                         TrainingStep& result,
                         bool grow = true);
}  // namespace raster_cuda
}  // namespace zsplat
