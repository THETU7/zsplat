#pragma once
#include "zsplat/Training.h"

namespace zsplat {
// Each output row gathers a source, optionally resets both moments, and
// applies additive position and log-scale changes.
using DensityParameters = std::array<zt::Tensor, 6>;
struct DensityPlan {
    zt::Tensor index, keep, offsets, shrink;
    zt::Tensor logits{}, window{};
    // Parentless rows appended after the gather, in Trainer parameter order.
    // An undefined index preserves existing rows, an empty one removes all.
    DensityParameters seeds{};
};
void apply_density_plan(const DensityPlan& plan,
                        DensityParameters& parameters,
                        DensityParameters& first,
                        DensityParameters& second);

namespace raster_cuda {
zt::Tensor density_maps(const zt::Tensor& image, const zt::Tensor& target);
zt::Tensor accumulate(const zt::Tensor& previous,
                      const zt::Tensor& stats,
                      const zt::Tensor& scores);
DensityPlan refine(const TrainingOptions&,
                   const zt::Tensor& window,
                   const zt::Tensor& logits,
                   const zt::Tensor& scales,
                   const zt::Tensor& rotations,
                   const zt::Tensor& radius,
                   TrainingStep&);

DensityPlan plan_density(const TrainingOptions& config,
                         const zt::Tensor& alpha,
                         const zt::Tensor& scales,
                         const zt::Tensor& rotations,
                         const zt::Tensor& gradient,
                         const zt::Tensor& observations,
                         const zt::Tensor& radius,
                         TrainingStep& result);
}  // namespace raster_cuda
}  // namespace zsplat
