#include "ztensor/zt/cuda/Guard.h"

#include "Map.h"

namespace zsplat::kernel::cuda {
DensityPlan refine(const TrainingOptions& config,
                   const zt::Tensor& window,
                   const zt::Tensor& logits,
                   const zt::Tensor& scales,
                   const zt::Tensor& rotations,
                   const zt::Tensor& radius,
                   TrainingStep& step,
                   bool grow,
                   uint64_t first_cap,
                   int64_t initial_rows,
                   AppendBudget budget) {
    const zt::CUDAScopedDevice guard(logits.device());
    int n = static_cast<int>(logits.numel());
    if (!n) return {};
    ZT_CHECK(window.size(1) == config.window_width(),
             "unexpected density history width");
    Inputs in{window.data_ptr<float>(),
              logits.data_ptr<float>(),
              scales.data_ptr<float>(),
              rotations.data_ptr<float>(),
              radius.data_ptr<float>(),
              config.density_policy,
              config.min_opacity,
              float(config.max_screen_radius),
              config.scene_extent * config.clone_scale_fraction,
              config.seed + step.iteration,
              config.window_width()};
    const MapRequest request{config,
                             window,
                             logits,
                             step,
                             grow,
                             first_cap,
                             initial_rows,
                             budget,
                             in};
    if (config.multi_mcmc()) return refine_mcmc(request);
    if (config.scheduled_igs()) return refine_igs(request);
    if (config.density_policy == DensityPolicy::Mrnf)
        return refine_mrnf(request);
    return refine_legacy(request);
}

}  // namespace zsplat::kernel::cuda
