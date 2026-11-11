// Internal CUDA launchers for the rasterizer. Only meaningful in builds with
// the CUDA module enabled; Raster.cpp guards inclusion accordingly.
#pragma once

#ifdef BUILD_CUDA_MODULE

#include "zsplat/Raster.h"

namespace zsplat {
namespace raster_cuda {

// Launches the preprocessing kernel, one thread per Gaussian. The input
// tensors are contiguous float32 CUDA tensors; the context tensors are
// already allocated on the same device.
void launch_preprocess(const zt::Tensor& means,
                       const zt::Tensor& log_scales,
                       const zt::Tensor& rotations,
                       const zt::Tensor& sh_dc,
                       const zt::Tensor& sh_rest,
                       int sh_degree,
                       const RenderCamera& camera,
                       int64_t tile_grid_x,
                       int64_t tile_grid_y,
                       float scale_modifier,
                       RenderContext& context);

}  // namespace raster_cuda
}  // namespace zsplat

#endif  // BUILD_CUDA_MODULE
