#include <cmath>
#include <limits>

#include "ztensor/zt/utility/Log.h"

#include "kernel/Raster.h"
#include "zsplat/Raster.h"

namespace zsplat {
namespace {

void check_map(const zt::Tensor& map, int channels, const char* name) {
    ZT_CHECK(map.defined(), "{} must be defined", name);
    ZT_CHECK(kernel::supports_raster(map.device()) &&
                 map.scalar_type() == zt::kFloat,
             "{} must be a float32 CUDA tensor",
             name);
    ZT_CHECK(map.dim() == 3 && map.size(0) == channels && map.size(1) > 0 &&
                 map.size(2) > 0,
             "{} must have shape [{}, H, W] with positive H and W",
             name,
             channels);
    ZT_CHECK(map.size(1) <= std::numeric_limits<int>::max() / map.size(2),
             "{} exceeds the 32-bit pixel index limit",
             name);
}

void check_depth(const zt::Tensor& depth, const zt::Tensor& alpha) {
    check_map(depth, 1, "depth");
    check_map(alpha, 1, "alpha");
    ZT_CHECK(alpha.device() == depth.device() &&
                 alpha.size(1) == depth.size(1) &&
                 alpha.size(2) == depth.size(2),
             "depth and alpha must have matching devices and sizes");
}

void check_background(const std::array<float, 3>& background) {
    for (float value : background) {
        ZT_CHECK(std::isfinite(value), "background must be finite");
    }
}

}  // namespace

zt::Tensor normals_from_depth(const zt::Tensor& expected_depth,
                              const zt::Tensor& alpha,
                              const PinholeIntrinsics& intrinsics) {
    check_depth(expected_depth, alpha);
    ZT_CHECK(intrinsics.width == expected_depth.size(2) &&
                 intrinsics.height == expected_depth.size(1),
             "camera dimensions must match depth");
    ZT_CHECK(std::isfinite(intrinsics.fx) && intrinsics.fx > 0 &&
                 std::isfinite(intrinsics.fy) && intrinsics.fy > 0 &&
                 std::isfinite(intrinsics.cx) && std::isfinite(intrinsics.cy),
             "intrinsics must be finite with positive focal lengths");
#ifdef BUILD_CUDA_MODULE
    return kernel::cuda::normals_from_depth(
        expected_depth.contiguous(), alpha.contiguous(), intrinsics);
#else
    ZT_LOG_ERROR("normals_from_depth requires CUDA");
#endif
}

zt::Tensor visualize_normals(const zt::Tensor& normal,
                             std::array<float, 3> background) {
    check_map(normal, 3, "normal");
    check_background(background);
#ifdef BUILD_CUDA_MODULE
    return kernel::cuda::visualize_normals(normal.contiguous(), background);
#else
    ZT_LOG_ERROR("visualize_normals requires CUDA");
#endif
}

zt::Tensor visualize_depth(const zt::Tensor& depth,
                           const zt::Tensor& alpha,
                           const DepthDisplayOptions& options) {
    check_depth(depth, alpha);
    check_background(options.background);
    ZT_CHECK(options.colormap == DepthPalette::Palette ||
                 options.colormap == DepthPalette::Gray ||
                 options.colormap == DepthPalette::Turbo,
             "invalid depth colormap");
    if (!options.auto_range) {
        ZT_CHECK(std::isfinite(options.depth_min) && options.depth_min >= 0 &&
                     std::isfinite(options.depth_max) &&
                     options.depth_max >= options.depth_min,
                 "manual depth range must be finite with 0 <= min <= max");
    }
#ifdef BUILD_CUDA_MODULE
    return kernel::cuda::visualize_depth(
        depth.contiguous(), alpha.contiguous(), options);
#else
    ZT_LOG_ERROR("visualize_depth requires CUDA");
#endif
}
}  // namespace zsplat
