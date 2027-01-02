#include "kernel/Raster.h"

#include <algorithm>
#include <limits>

#include "ztensor/zt/TensorFactories.h"

namespace zsplat::kernel {

bool supports_raster(const zt::Device& device) {
#ifdef BUILD_CUDA_MODULE
    if (device.is_cuda()) return true;
#endif
    return false;
}

void launch_preprocess(const zt::Tensor& means,
                       const zt::Tensor& log_scales,
                       const zt::Tensor& rotations,
                       const zt::Tensor& opacity_logits,
                       const zt::Tensor& sh_dc,
                       const zt::Tensor& sh_rest,
                       RenderContext& context,
                       const RenderRequest* request,
                       zt::Tensor* optical_z) {
#ifdef BUILD_CUDA_MODULE
    if (means.device().is_cuda())
        return cuda::launch_preprocess(means,
                                       log_scales,
                                       rotations,
                                       opacity_logits,
                                       sh_dc,
                                       sh_rest,
                                       context,
                                       request,
                                       optical_z);
#endif
    ZT_LOG_ERROR("launch_preprocess: unsupported device {}",
                 means.device().string());
}

// Compute the smallest world-space pixel size across training views.
// The view selection and sampling scale are detached from the loss.
zt::Tensor smoothing_variance(const zt::Tensor& means,
                              const std::vector<Camera>& views) {
#ifdef BUILD_CUDA_MODULE
    if (means.device().is_cuda()) {
        return cuda::smoothing_variance(means, views);
    }
#endif
    auto best = zt::full({means.size(0), 1},
                         std::numeric_limits<float>::infinity(),
                         means.options());
    for (const auto& camera : views) {
        const auto& k = camera.intrinsics_as<PinholeIntrinsics>();
        const auto xyz = camera.world_to_camera(means);
        const auto z = xyz.narrow(1, 2, 1);
        const auto u = xyz.narrow(1, 0, 1) * k.fx + z * k.cx;
        const auto v = xyz.narrow(1, 1, 1) * k.fy + z * k.cy;
        const auto visible =
            (z > 0.2F)
                .logical_and(u >= 0.0F)
                .logical_and(v >= 0.0F)
                .logical_and(u < z * static_cast<float>(k.width))
                .logical_and(v < z * static_cast<float>(k.height));
        best = zt::Tensor::where(
            visible, best.minimum(z / std::max(k.fx, k.fy)), best);
    }
    return zt::Tensor::where(best < std::numeric_limits<float>::infinity(),
                             best * best * 0.2F,
                             zt::zeros_like(best));
}

void flush_sh(CompactSH& compact) {
#ifdef BUILD_CUDA_MODULE
    if (compact.parameter.device().is_cuda()) return cuda::flush_sh(compact);
#endif
    ZT_LOG_ERROR("flush_sh: unsupported device {}",
                 compact.parameter.device().string());
}

void compact_color(CompactSH& compact,
                   const GaussianCloud& cloud,
                   RenderContext& context) {
#ifdef BUILD_CUDA_MODULE
    if (compact.parameter.device().is_cuda())
        return cuda::compact_color(compact, cloud, context);
#endif
    ZT_LOG_ERROR("compact_color: unsupported device {}",
                 compact.parameter.device().string());
}

void bin_and_sort(RenderContext& context,
                  RasterWorkspace* work,
                  RasterProfile profile) {
#ifdef BUILD_CUDA_MODULE
    if (context.depths.device().is_cuda())
        return cuda::bin_and_sort(context, work, profile);
#endif
    ZT_LOG_ERROR("bin_and_sort: unsupported device {}",
                 context.depths.device().string());
}

void launch_composite(RenderContext& context,
                      zt::Tensor& image,
                      zt::Tensor& coverage) {
#ifdef BUILD_CUDA_MODULE
    if (image.device().is_cuda())
        return cuda::launch_composite(context, image, coverage);
#endif
    ZT_LOG_ERROR("launch_composite: unsupported device {}",
                 image.device().string());
}

void launch_outputs(RenderContext& context,
                    RenderOutputs& outputs,
                    RasterProfile profile) {
#ifdef BUILD_CUDA_MODULE
    if (context.means2D.device().is_cuda())
        return cuda::launch_outputs(context, outputs, profile);
#endif
    ZT_LOG_ERROR("launch_outputs: unsupported device {}",
                 context.means2D.device().string());
}

void launch_backward(const RenderContext& context,
                     const zt::Tensor& image_grad,
                     const zt::Tensor& means,
                     const zt::Tensor& log_scales,
                     const zt::Tensor& rotations,
                     const zt::Tensor& sh_rest,
                     const zt::Tensor& maps,
                     RenderGradients& grads,
                     zt::Tensor* sh_factors,
                     const zt::Tensor& coverage,
                     RasterBackward::Density density,
                     RasterBackward::Mode mode,
                     RasterWorkspace* work,
                     bool recover_color) {
#ifdef BUILD_CUDA_MODULE
    if (means.device().is_cuda())
        return cuda::launch_backward(context,
                                     image_grad,
                                     means,
                                     log_scales,
                                     rotations,
                                     sh_rest,
                                     maps,
                                     grads,
                                     sh_factors,
                                     coverage,
                                     density,
                                     mode,
                                     work,
                                     recover_color);
#endif
    ZT_LOG_ERROR("launch_backward: unsupported device {}",
                 means.device().string());
}

void backward_sh_adam(RenderContext& context,
                      const zt::Tensor& means,
                      RenderGradients& grads,
                      zt::Tensor& sh,
                      zt::Tensor& first,
                      zt::Tensor& second,
                      float rate,
                      uint64_t iteration,
                      zt::Tensor* pending,
                      const GeometryAdam* geometry) {
#ifdef BUILD_CUDA_MODULE
    if (means.device().is_cuda())
        return cuda::backward_sh_adam(context,
                                      means,
                                      grads,
                                      sh,
                                      first,
                                      second,
                                      rate,
                                      iteration,
                                      pending,
                                      geometry);
#endif
    ZT_LOG_ERROR("backward_sh_adam: unsupported device {}",
                 means.device().string());
}

}  // namespace zsplat::kernel
