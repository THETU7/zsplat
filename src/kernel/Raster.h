#pragma once
#include <vector>

#include "kernel/Photometric.h"
#include "raster/RasterInternal.h"

namespace zsplat::kernel {

bool supports_raster(const zt::Device& device);

inline constexpr int kTileSize = 16;

// Launches the preprocessing kernel, one thread per Gaussian. The input
// tensors are contiguous float32 tensors except sh_rest, which may
// have a larger row stride. The context is allocated on the same device.
void launch_preprocess(const zt::Tensor& means,
                       const zt::Tensor& log_scales,
                       const zt::Tensor& rotations,
                       const zt::Tensor& opacity_logits,
                       const zt::Tensor& sh_dc,
                       const zt::Tensor& sh_rest,
                       RenderContext& context,
                       const RenderRequest* request,
                       zt::Tensor* optical_z);

zt::Tensor smoothing_variance(const zt::Tensor& means,
                              const std::vector<PinholeCamera>& views);

void flush_sh(CompactSH& compact);
void compact_color(CompactSH& compact,
                   const GaussianCloud& cloud,
                   RenderContext& context);
void bin_and_sort(RenderContext& context,
                  RasterWorkspace* work,
                  RasterProfile profile = RasterProfile::Training);
void launch_composite(RenderContext& context,
                      zt::Tensor& image,
                      zt::Tensor& coverage);
void launch_outputs(RenderContext& context,
                    RenderOutputs& outputs,
                    RasterProfile profile);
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
                     bool recover_color);
// DeferredGeometry is private to the borrowed MRNF training pass. It can
// reuse the expired forward RGB storage for the SH direction derivative.
struct GeometryAdam {
    std::array<zt::Tensor, 6>& parameters;
    std::array<zt::Tensor, 6>& first;
    std::array<zt::Tensor, 6>& second;
    const std::array<float, 6>& rates;
    RasterWorkspace& work;
    LogScalePrior log_scale{};
};
// Finish DeferredSH before any other parameter changes. DeferredGeometry
// also updates the five remaining groups after SH on the same stream.
void backward_sh_adam(RenderContext& context,
                      const zt::Tensor& means,
                      RenderGradients& grads,
                      zt::Tensor& sh,
                      zt::Tensor& first,
                      zt::Tensor& second,
                      float rate,
                      uint64_t iteration,
                      zt::Tensor* pending = nullptr,
                      const GeometryAdam* geometry = nullptr);

#ifdef BUILD_CUDA_MODULE
namespace cuda {
decltype(zsplat::normals_from_depth) normals_from_depth;
decltype(zsplat::visualize_normals) visualize_normals;
decltype(zsplat::visualize_depth) visualize_depth;
decltype(kernel::launch_preprocess) launch_preprocess;
decltype(kernel::smoothing_variance) smoothing_variance;
decltype(kernel::flush_sh) flush_sh;
decltype(kernel::compact_color) compact_color;
decltype(kernel::bin_and_sort) bin_and_sort;
decltype(kernel::launch_composite) launch_composite;
decltype(kernel::launch_outputs) launch_outputs;
decltype(kernel::launch_backward) launch_backward;
decltype(kernel::backward_sh_adam) backward_sh_adam;
}  // namespace cuda
#endif

}  // namespace zsplat::kernel
