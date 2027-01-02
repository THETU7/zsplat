#include "zsplat/Raster.h"

#include <cmath>
#include <limits>
#include <utility>

#include "ztensor/zt/TensorFactories.h"

#include "kernel/Raster.h"
#include "RasterInternal.h"
#include "training/TrainingTrace.h"

namespace zsplat {
namespace {

// A partially active SH band is a prefix of each full parameter row.
// The raster kernel reads the row stride explicitly but expects packed RGB
// coefficients.
zt::Tensor sh_rows(const zt::Tensor& rest) {
    if (rest.stride(2) == 1 && rest.stride(1) == 3) {
        return rest;
    }
    return rest.contiguous();
}

RenderCamera make_render_camera(const Camera& camera) {
    ZT_CHECK(camera.model() == CameraModel::Pinhole,
             "CUDA rasterization requires a pinhole camera");
    const auto& intrinsics = camera.intrinsics_as<PinholeIntrinsics>();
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

static void preprocess(const GaussianCloud& cloud,
                       const Camera& camera,
                       const RenderOptions& options,
                       RenderContext& context,
                       bool image_only,
                       const RenderRequest* request = nullptr,
                       zt::Tensor* optical_z = nullptr) {
    ZT_CHECK(std::isfinite(options.mip_variance) && options.mip_variance >= 0,
             "Mip variance must be finite and nonnegative");
    const zt::Tensor& means = cloud.means();
    ZT_CHECK(kernel::supports_raster(means.device()),
             "raster_preprocess: unsupported device {}",
             means.device().string());

    RenderContext next;
    next.size = cloud.size();
    next.sh_degree = cloud.sh_degree();
    next.camera = make_render_camera(camera);
    next.options = options;
    constexpr int max_index = std::numeric_limits<int>::max();
    ZT_CHECK(next.camera.width <= max_index && next.camera.height <= max_index,
             "raster image dimensions exceed the 32-bit index limit");
    constexpr int tile_size = kernel::kTileSize;
    next.tile_grid_x = (next.camera.width + tile_size - 1) / tile_size;
    next.tile_grid_y = (next.camera.height + tile_size - 1) / tile_size;
    ZT_CHECK(next.size <= max_index &&
                 next.tile_grid_x * next.tile_grid_y <= max_index,
             "raster Gaussian or tile count exceeds the 32-bit index limit");

    const zt::TensorOptions float_options =
        zt::TensorOptions().dtype(zt::kFloat).device(means.device());
    const int64_t n = cloud.size();
    next.means2D = zt::empty({n, 2}, float_options);
    next.depths = zt::empty({n}, float_options);
    // Image-only rendering never consumes covariance, the separate conic
    // or the SH clamp flags. Retain conic_opacity for compositing.
    if (!image_only) {
        next.cov3D = zt::empty({n, 6}, float_options);
        next.conic = zt::empty({n, 3}, float_options);
    }
    next.conic_opacity = zt::empty({n, 4}, float_options);
    const bool viewer =
        request && request->profile == RasterProfile::ViewerGeometry;
    const bool rgb = !request || request->rgb;
    if (optical_z) *optical_z = zt::empty({n}, float_options);
    if (!viewer && options.mip_variance > 0)
        next.mip_state = zt::zeros({n, 4}, float_options);
    if (rgb) next.rgb = zt::empty({n, 3}, float_options);
    const auto device_options = zt::TensorOptions().device(means.device());
    if (!image_only)
        next.clamped = zt::empty({n, 3}, device_options.dtype(zt::kBool));
    next.radii = zt::empty({n}, device_options.dtype(zt::kInt));
    next.tiles_touched = zt::empty({n}, device_options.dtype(zt::kLong));

    // Keep contiguous views alive across the (asynchronous) launch.
    kernel::launch_preprocess(means.contiguous(),
                              cloud.log_scales().contiguous(),
                              cloud.rotations().contiguous(),
                              cloud.opacity_logits().contiguous(),
                              rgb ? cloud.sh_dc().contiguous() : cloud.sh_dc(),
                              rgb ? sh_rows(cloud.sh_rest()) : cloud.sh_rest(),
                              next,
                              request,
                              optical_z);
    context = std::move(next);
}

void raster_preprocess(const GaussianCloud& cloud,
                       const Camera& camera,
                       const RenderOptions& options,
                       RenderContext& context) {
    preprocess(cloud, camera, options, context, false);
}

void render(const GaussianCloud& cloud,
            const Camera& camera,
            const RenderOptions& options,
            RenderContext& context,
            zt::Tensor& out_image) {
    RasterForward::run(cloud,
                       camera,
                       options,
                       context,
                       out_image,
                       RasterForward::Storage::Snapshot);
}

RenderOutputs render_outputs(const GaussianCloud& cloud,
                             const Camera& camera,
                             const RenderOptions& options,
                             const RenderRequest& request) {
    const bool depth = request.accumulated_depth || request.expected_depth ||
                       request.median_depth || request.depth_normal;
    ZT_CHECK(request.rgb || request.alpha || depth,
             "Request at least one raster output");
    const bool viewer = request.profile == RasterProfile::ViewerGeometry;
    ZT_CHECK(viewer || request.profile == RasterProfile::Training,
             "Invalid raster profile");
    ZT_CHECK(std::isfinite(request.near_plane) && request.near_plane >= 0.0F &&
                 std::isfinite(request.far_plane) &&
                 (request.far_plane == 0.0F ||
                  request.far_plane > request.near_plane),
             "Raster planes must be finite with near >= 0 and far > near or "
             "far = 0");
    RenderOutputs outputs;
    RenderContext context;
    if (!viewer && !request.alpha && !depth) {
        RasterForward::run(cloud,
                           camera,
                           options,
                           context,
                           outputs.rgb,
                           RasterForward::Storage::ImageOnly);
        return outputs;
    }
    // Both sort paths consume context.depths as the key. For the viewer
    // this is squared distance, so retain optical Z separately only on demand.
    zt::Tensor optical_z;
    preprocess(cloud,
               camera,
               options,
               context,
               true,
               &request,
               viewer && depth ? &optical_z : nullptr);
    kernel::bin_and_sort(context, nullptr, request.profile);
    if (viewer) context.depths = std::move(optical_z);
    context.point_offsets = {};
    context.tiles_touched = {};
    context.radii = {};
    context.mip_state = {};
    if (!depth) context.depths = {};

    const auto h = context.camera.height;
    const auto w = context.camera.width;
    const auto storage = cloud.means().options();
    if (request.rgb) outputs.rgb = zt::empty({3, h, w}, storage);
    if (request.alpha || request.depth_normal) {
        outputs.alpha = zt::empty({1, h, w}, storage);
    }
    if (request.accumulated_depth) {
        outputs.accumulated_depth = zt::empty({1, h, w}, storage);
    }
    if (request.expected_depth || request.depth_normal) {
        outputs.expected_depth = zt::empty({1, h, w}, storage);
    }
    if (request.median_depth) {
        outputs.median_depth = zt::empty({1, h, w}, storage);
    }
    kernel::launch_outputs(context, outputs, request.profile);
    if (request.depth_normal) {
        outputs.depth_normal =
            normals_from_depth(outputs.expected_depth,
                               outputs.alpha,
                               camera.intrinsics_as<PinholeIntrinsics>());
        if (!request.expected_depth) outputs.expected_depth = {};
        if (!request.alpha) outputs.alpha = {};
    }
    return outputs;
}

void RasterForward::run(const GaussianCloud& cloud,
                        const Camera& camera,
                        const RenderOptions& options,
                        RenderContext& context,
                        zt::Tensor& out_image,
                        Storage storage,
                        CompactSH* compact,
                        RasterWorkspace* work) {
    RenderContext next;
    preprocess(cloud, camera, options, next, storage == Storage::ImageOnly);
    const auto device = cloud.means().device();
    // Binning needs geometry only. Queue compact color after the counts
    // readback so the CPU can submit the remaining work sooner.
    ZT_CHECK(
        !work || (storage == Storage::Borrow && options.two_stage_tile_sort),
        "invalid raster workspace mode");
    if (storage == Storage::Borrow) detail::training_phase("sort");
    kernel::bin_and_sort(next, work);
#ifdef ZSPLAT_TRAINING_TRACE
    if (storage == Storage::Borrow)
        detail::training_phase(
            "composite",
            work ? work->visible : 0,
            work && work->scratch.defined() ? work->scratch.numel() : 0);
#endif
    if (storage != Storage::Snapshot) {
        // Binning is the last consumer. Backward uses conic_opacity.
        next.conic = {};
        next.tiles_touched = {};
        next.point_offsets = {};
    }
    if (compact) {
        ZT_CHECK(
            storage != Storage::Snapshot && cloud.sh_degree() == 0 &&
                (storage != Storage::ImageOnly || !compact->pending.defined()),
            "invalid compact SH input");
        kernel::compact_color(*compact, cloud, next);
    }
    if (storage == Storage::ImageOnly) {
        next.depths = {};
        next.radii = {};
        next.mip_state = {};
    }
    const auto device_options = zt::TensorOptions().device(device);
    const auto float_options = device_options.dtype(zt::kFloat);
    const int64_t height = next.camera.height;
    const int64_t width = next.camera.width;
    zt::Tensor image = work && work->sort_image.defined()
                           ? std::move(work->sort_image)
                           : zt::empty({3, height, width}, float_options);
    if (storage == Storage::ImageOnly) {
        kernel::launch_composite(next, image, next.warp_coverage_);
        context = {};
        out_image = std::move(image);
        return;
    }
    if (!next.final_T.defined()) {
        next.final_T = zt::empty({height, width}, float_options);
        next.n_contrib =
            zt::empty({height, width}, device_options.dtype(zt::kInt));
    }
    const auto retain = [storage](const zt::Tensor& input) {
        return storage == Storage::Snapshot ? input.clone()
                                            : input.contiguous();
    };
    next.raw_means_ = retain(cloud.means());
    next.raw_log_scales_ = retain(cloud.log_scales());
    next.raw_rotations_ = retain(cloud.rotations());
    next.raw_sh_rest_ = storage == Storage::Snapshot ? cloud.sh_rest().clone()
                                                     : sh_rows(cloud.sh_rest());
    // Public renders need no replay cache. Only the matching split warp
    // layout can consume these masks.
    if (storage == Storage::Borrow && options.split_backward_tiles &&
        options.warp_reduce_gradients && next.point_list.numel() != 0) {
        const int64_t tiles = next.tile_grid_x * next.tile_grid_y;
        // The tile order precedes the masks. Both passes use the same
        // order while mask offsets remain indexed by the original tile.
        const auto masks = (next.point_list.numel() / 32 + tiles) * 8;
        next.warp_coverage_ =
            zt::empty({tiles + masks}, next.n_contrib.options());
    }
    kernel::launch_composite(next, image, next.warp_coverage_);
    context = std::move(next);
    out_image = std::move(image);
}

void raster_backward(const RenderContext& context,
                     const zt::Tensor& dL_dimage,
                     RenderGradients& out_grads,
                     bool collect_density,
                     const zt::Tensor& maps) {
    using Density = RasterBackward::Density;
    RasterBackward::run(context,
                        dL_dimage,
                        out_grads,
                        collect_density ? Density::Full : Density::None,
                        maps,
                        nullptr);
}

void RasterBackward::run(const RenderContext& context,
                         const zt::Tensor& dL_dimage,
                         RenderGradients& out_grads,
                         Density density,
                         const zt::Tensor& maps,
                         zt::Tensor* sh_factors,
                         Mode mode,
                         RasterWorkspace* work,
                         bool recover_color) {
    const bool collect_density = density != Density::None;
    ZT_CHECK(density != Density::Mrnf || maps.defined(),
             "MRNF statistics require density maps");
    if (maps.defined())
        ZT_CHECK(collect_density && maps.dim() == 3 && maps.size(0) == 2 &&
                     maps.size(1) == context.camera.height &&
                     maps.size(2) == context.camera.width &&
                     maps.device() == dL_dimage.device() &&
                     maps.scalar_type() == zt::kFloat && maps.is_contiguous(),
                 "density maps require contiguous float32 [2,H,W] and density "
                 "statistics");
    ZT_CHECK(context.raw_means_.defined(),
             "raster_backward requires a context from render");
    ZT_CHECK(dL_dimage.defined() && dL_dimage.scalar_type() == zt::kFloat &&
                 dL_dimage.dim() == 3 && dL_dimage.size(0) == 3 &&
                 dL_dimage.size(1) == context.camera.height &&
                 dL_dimage.size(2) == context.camera.width,
             "raster_backward requires a float32 image gradient of shape "
             "[3, {}, {}]",
             context.camera.height,
             context.camera.width);
    const auto device = context.raw_means_.device();
    ZT_CHECK(dL_dimage.device() == device,
             "raster_backward requires the image gradient on {}, got {}",
             device.string(),
             dL_dimage.device().string());

    const auto options = zt::TensorOptions().dtype(zt::kFloat).device(device);
    const int64_t n = context.size;
    RenderGradients next;
    int64_t offset = 0;
    if (work && work->index.defined()) {
        ZT_CHECK(
            (density == Density::Mrnf || density == Density::None) &&
                work->index.numel() == n && work->index.device() == device &&
                work->index.scalar_type() == zt::kInt &&
                work->index.is_contiguous() && work->scratch.defined() &&
                work->scratch.scalar_type() == zt::kFloat &&
                work->scratch.is_contiguous() && work->scratch.dim() == 1 &&
                work->visible > 0 && work->visible <= n &&
                work->scratch.device() == device &&
                work->scratch.numel() >= RasterWorkspace::width * work->visible,
            "invalid MRNF screen workspace");
        const auto v = work->visible;
        // After densification, only conic, center and RGB are live.
        offset = (collect_density ? RasterWorkspace::width : 9) * v;
        auto screen = work->scratch.narrow(0, 0, offset);
        screen.zero_();
        next.means2D = screen.narrow(0, 4 * v, 2 * v).view({v, 2});
        if (collect_density) {
            next.density_scores = screen.narrow(0, 9 * v, 2 * v).view({v, 2});
            next.density_stats = screen.narrow(0, 11 * v, 5 * v).view({v, 5});
        }
    } else {
        work = nullptr;
        next.means2D = zt::zeros({n, 2}, options);
        if (maps.defined()) next.density_scores = zt::zeros({n, 2}, options);
        if (collect_density) next.density_stats = zt::zeros({n, 5}, options);
    }
    // Masked Adam synthesizes zero gradients for culled rows.
    // Empty bins bypass the kernel and still require zero gradients.
    const bool overwrite =
        mode != Mode::Dense && context.point_list.numel() != 0;
    const bool geometry = mode == Mode::DeferredGeometry;
    const bool deferred = mode == Mode::DeferredSH || geometry;
    if (deferred) {
        ZT_CHECK(
            context.sh_degree == 3 && sh_factors == nullptr && overwrite,
            "deferred SH requires nonempty degree-three bins without factors");
    }
    // On large images the expired DSSIM adjoints may leave substantial
    // space after the packed screen rows. Fit complete dense outputs there
    // without increasing the allocation or changing their row layout.
    const auto output = [&](zt::IntArrayRef shape) {
        if (work && overwrite) {
            const auto elements = shape[0] * shape[1];
            if (offset + elements <= work->scratch.numel()) {
                auto view =
                    work->scratch.narrow(0, offset, elements).view(shape);
                offset += elements;
                return view;
            }
        }
        return overwrite ? zt::empty(shape, options)
                         : zt::zeros(shape, options);
    };
    if (geometry) {
        ZT_CHECK(work && recover_color, "deferred geometry requires MRNF");
    } else {
        next.means = output(context.raw_means_.sizes());
        next.log_scales = output(context.raw_log_scales_.sizes());
        next.rotations = output(context.raw_rotations_.sizes());
        next.opacity_logits = output({n, 1});
        next.sh_dc =
            deferred && !work ? zt::zeros({n, 3}, options) : output({n, 3});
    }
    if (sh_factors != nullptr) {
        *sh_factors = output({n, 6});
    } else if (!deferred) {
        next.sh_rest = zt::zeros(context.raw_sh_rest_.sizes(), options);
    }

    if (context.point_list.numel() != 0) {
        kernel::launch_backward(context,
                                dL_dimage.contiguous(),
                                context.raw_means_,
                                context.raw_log_scales_,
                                context.raw_rotations_,
                                context.raw_sh_rest_,
                                maps,
                                next,
                                sh_factors,
                                context.warp_coverage_,
                                density,
                                mode,
                                work,
                                recover_color);
    }
    out_grads = std::move(next);
}

}  // namespace zsplat
