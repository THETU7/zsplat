#include "kernel/Density.h"

#include <utility>

namespace zsplat::kernel {

int64_t free_bytes(const zt::Device& device) {
#ifdef BUILD_CUDA_MODULE
    if (device.is_cuda()) return cuda::free_bytes(device);
#endif
    ZT_LOG_ERROR("free_bytes: unsupported device {}", device.string());
}

void synchronize_refine(const zt::Device& device) {
#ifdef BUILD_CUDA_MODULE
    if (device.is_cuda()) return cuda::synchronize_refine(device);
#endif
    ZT_LOG_ERROR("synchronize_refine: unsupported device {}", device.string());
}

void order_mrnf(DensityPlan& plan, const zt::Tensor& means, float extent) {
#ifdef BUILD_CUDA_MODULE
    if (means.device().is_cuda()) return cuda::order_mrnf(plan, means, extent);
#endif
    ZT_LOG_ERROR("order_mrnf: unsupported device {}", means.device().string());
}

void write_density_rows(const DensityPlan& plan,
                        size_t group,
                        const zt::Tensor& source,
                        zt::Tensor& destination,
                        bool moment) {
#ifdef BUILD_CUDA_MODULE
    if (source.device().is_cuda())
        return cuda::write_density_rows(
            plan, group, source, destination, moment);
#endif
    ZT_LOG_ERROR("write_density_rows: unsupported device {}",
                 source.device().string());
}

zt::Tensor density_maps(zt::Tensor image,
                        const zt::Tensor& target,
                        const zt::Tensor& contrast) {
#ifdef BUILD_CUDA_MODULE
    if (image.device().is_cuda())
        return cuda::density_maps(std::move(image), target, contrast);
#endif
    ZT_LOG_ERROR("density_maps: unsupported device {}",
                 image.device().string());
}

zt::Tensor accumulate(const zt::Tensor& previous,
                      const zt::Tensor& stats,
                      const zt::Tensor& scores,
                      const zt::Tensor& radius,
                      float diameter_scale) {
#ifdef BUILD_CUDA_MODULE
    if (previous.device().is_cuda())
        return cuda::accumulate(
            previous, stats, scores, radius, diameter_scale);
#endif
    ZT_LOG_ERROR("accumulate: unsupported device {}",
                 previous.device().string());
}

zt::Tensor mcmc_noise(const zt::Tensor& means,
                      const zt::Tensor& logits,
                      const zt::Tensor& scales,
                      const zt::Tensor& rotations,
                      float lr,
                      uint64_t seed) {
#ifdef BUILD_CUDA_MODULE
    if (means.device().is_cuda())
        return cuda::mcmc_noise(means, logits, scales, rotations, lr, seed);
#endif
    ZT_LOG_ERROR("mcmc_noise: unsupported device {}", means.device().string());
}

void update_mrnf(zt::Tensor& window,
                 zt::Tensor& max_radius,
                 DensityParameters& parameters,
                 const RenderGradients& grads,
                 const zt::Tensor& radius,
                 float diameter_scale,
                 float lr,
                 uint64_t seed,
                 const zt::Tensor& index) {
#ifdef BUILD_CUDA_MODULE
    if (window.device().is_cuda())
        return cuda::update_mrnf(window,
                                 max_radius,
                                 parameters,
                                 grads,
                                 radius,
                                 diameter_scale,
                                 lr,
                                 seed,
                                 index);
#endif
    ZT_LOG_ERROR("update_mrnf: unsupported device {}",
                 window.device().string());
}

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
#ifdef BUILD_CUDA_MODULE
    if (logits.device().is_cuda())
        return cuda::refine(config,
                            window,
                            logits,
                            scales,
                            rotations,
                            radius,
                            step,
                            grow,
                            first_cap,
                            initial_rows,
                            budget);
#endif
    ZT_LOG_ERROR("refine: unsupported device {}", logits.device().string());
}

DensityPlan plan_density(const TrainingOptions& config,
                         const zt::Tensor& alpha,
                         const zt::Tensor& scales,
                         const zt::Tensor& rotations,
                         const zt::Tensor& gradient,
                         const zt::Tensor& observations,
                         const zt::Tensor& radius,
                         TrainingStep& result,
                         bool grow,
                         AppendBudget budget) {
#ifdef BUILD_CUDA_MODULE
    if (alpha.device().is_cuda())
        return cuda::plan_density(config,
                                  alpha,
                                  scales,
                                  rotations,
                                  gradient,
                                  observations,
                                  radius,
                                  result,
                                  grow,
                                  budget);
#endif
    ZT_LOG_ERROR("plan_density: unsupported device {}",
                 alpha.device().string());
}

}  // namespace zsplat::kernel
