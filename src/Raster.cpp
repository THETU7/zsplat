#include "zsplat/Raster.h"

#include "ztensor/zt/TensorFactories.h"

#ifdef BUILD_CUDA_MODULE
#include "ztensor/zt/cuda/Guard.h"

#include "RasterCUDA.h"
#endif

namespace zsplat {
namespace {

RenderCamera make_render_camera(const PinholeCamera& camera) {
    const PinholeIntrinsics& intrinsics = camera.intrinsics();
    ZT_CHECK(intrinsics.width > 0 && intrinsics.height > 0,
             "camera image extent must be positive, got {}x{}",
             intrinsics.width,
             intrinsics.height);
    ZT_CHECK(intrinsics.fx > 0.0F && intrinsics.fy > 0.0F,
             "camera focal lengths must be positive, got ({}, {})",
             intrinsics.fx,
             intrinsics.fy);

    RenderCamera render_camera;
    render_camera.width = intrinsics.width;
    render_camera.height = intrinsics.height;
    render_camera.fx = intrinsics.fx;
    render_camera.fy = intrinsics.fy;
    render_camera.cx = intrinsics.cx;
    render_camera.cy = intrinsics.cy;
    render_camera.tan_fovx =
        static_cast<float>(intrinsics.width) / (2.0F * intrinsics.fx);
    render_camera.tan_fovy =
        static_cast<float>(intrinsics.height) / (2.0F * intrinsics.fy);
    render_camera.world_to_camera = pose_rotation_matrix(camera.pose());
    render_camera.translation = camera.pose().translation;
    // center = -R^T * t for the row-major world-to-camera rotation.
    for (int row = 0; row < 3; ++row) {
        float sum = 0.0F;
        for (int col = 0; col < 3; ++col) {
            sum += render_camera.world_to_camera[3 * col + row] *
                   render_camera.translation[col];
        }
        render_camera.center[row] = -sum;
    }
    return render_camera;
}

}  // namespace

void raster_preprocess(const GaussianCloud& cloud,
                       const PinholeCamera& camera,
                       const RenderOptions& options,
                       RenderContext& context) {
    const zt::Tensor& means = cloud.means();
    ZT_CHECK(means.device().is_cuda(),
             "raster_preprocess requires CUDA tensors, got {}",
             means.device().string());

#ifdef BUILD_CUDA_MODULE
    const zt::CUDAScopedDevice scoped(means.device());
#endif

    context = RenderContext{};
    context.size = cloud.size();
    context.sh_degree = cloud.sh_degree();
    context.camera = make_render_camera(camera);
    context.tile_grid_x = (context.camera.width + 15) / 16;
    context.tile_grid_y = (context.camera.height + 15) / 16;

    const zt::TensorOptions float_options =
        zt::TensorOptions().dtype(zt::kFloat).device(means.device());
    const int64_t n = cloud.size();
    context.means2D = zt::empty({n, 2}, float_options);
    context.depths = zt::empty({n}, float_options);
    context.cov3D = zt::empty({n, 6}, float_options);
    context.conic = zt::empty({n, 3}, float_options);
    context.rgb = zt::empty({n, 3}, float_options);
    context.clamped = zt::empty(
        {n, 3}, zt::TensorOptions().dtype(zt::kBool).device(means.device()));
    context.radii = zt::empty(
        {n}, zt::TensorOptions().dtype(zt::kInt).device(means.device()));

#ifdef BUILD_CUDA_MODULE
    // Keep contiguous views alive across the (asynchronous) launch.
    const zt::Tensor means_c = cloud.means().contiguous();
    const zt::Tensor log_scales_c = cloud.log_scales().contiguous();
    const zt::Tensor rotations_c = cloud.rotations().contiguous();
    const zt::Tensor sh_dc_c = cloud.sh_dc().contiguous();
    const zt::Tensor sh_rest_c = cloud.sh_rest().contiguous();
    raster_cuda::launch_preprocess(means_c,
                                   log_scales_c,
                                   rotations_c,
                                   sh_dc_c,
                                   sh_rest_c,
                                   cloud.sh_degree(),
                                   context.camera,
                                   context.tile_grid_x,
                                   context.tile_grid_y,
                                   options.scale_modifier,
                                   context);
#else
    (void)options;
    ZT_CHECK(false,
             "zsplat was built without the CUDA module; rebuild with "
             "-DBUILD_CUDA_MODULE=ON");
#endif
}

}  // namespace zsplat
