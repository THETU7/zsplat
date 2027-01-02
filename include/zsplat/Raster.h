#pragma once

#include <array>
#include <cstdint>

#include "ztensor/zt/Tensor.h"

#include "zsplat/Camera.h"
#include "zsplat/GaussianCloud.h"

namespace zsplat {

// Per-render options. Defaults use tight culling and two-stage sorting.
struct RenderOptions {
    // Multiplies exp(log_scales) before the covariance is built.
    float scale_modifier = 1.0F;
    // Background RGB weighted by the remaining transmittance.
    std::array<float, 3> background = {0.0F, 0.0F, 0.0F};
    // Cull tiles below the blend alpha threshold within the reference
    // rectangle. Visibility radii and depth ordering stay the same.
    bool tight_tile_culling = true;
    // Sort visible Gaussians by depth before emitting instances, then sort
    // the instances by tile only. Both modes preserve equal-depth order.
    bool two_stage_tile_sort = true;
    // Combine per-pixel gradients for the same Gaussian within each warp.
    bool warp_reduce_gradients = true;
    // Replay each 16x16 tile as four independently scheduled 8x8 blocks.
    bool split_backward_tiles = true;
    // Positive variance (pixel squared) enables the compensated 2D Mip
    // filter. Zero selects the original uncompensated 0.3 dilation.
    float mip_variance = 0.0F;
    // CUDA tight binning: cull against pixel centers and share large
    // instance ranges across a warp. Does not change depth ordering.
    bool stop_the_pop_binning = true;
};

enum class RasterProfile {
    Training,        // Original Z order, projection and blend rules.
    ViewerGeometry,  // Viewer surface projection and radial order.
};

// Request at least one map. All maps share the selected raster rules.
struct RenderRequest {
    bool rgb = false;
    bool alpha = false;
    bool accumulated_depth = false;
    bool expected_depth = false;
    bool median_depth = false;
    RasterProfile profile = RasterProfile::Training;
    // ViewerGeometry accepts near_plane < Z <= far_plane. Zero disables
    // the far plane. Training keeps its fixed Z > 0.2 cutoff.
    float near_plane = 0.2F;
    float far_plane = 0.0F;
    bool depth_normal = false;  // Reconstruct from expected depth and alpha.
};

struct RenderOutputs {
    zt::Tensor rgb;    // [3,H,W] color including the background.
    zt::Tensor alpha;  // [1,H,W] accumulated opacity (1 - final_T).
    // Depth maps are [1,H,W] in camera-space Z units. Only accepted
    // contributions count, with w = transmittance before blending * alpha.
    // ViewerGeometry includes the saturating last term in both depth
    // sums, while RGB and alpha stop just before that term.
    // Missing depths (including a median never reached) are zero.
    zt::Tensor accumulated_depth;  // Sum of w * Z.
    zt::Tensor expected_depth;     // Sum of w * Z divided by sum of w.
    zt::Tensor median_depth;       // First Z at cumulative opacity >= 0.5.
    zt::Tensor depth_normal;       // [3,H,W] as in normals_from_depth.
};

// Forward only. Requires a pinhole camera. Requested maps own fresh contiguous
// float32 storage on the cloud's CUDA device. Other fields are undefined. Uses
// the caller's current ztensor stream with the same bin-count synchronization
// as render(), but retains no inputs or intermediates for backward.
RenderOutputs render_outputs(const GaussianCloud& cloud,
                             const Camera& camera,
                             const RenderOptions& options,
                             const RenderRequest& request);

enum class DepthPalette { Palette, Gray, Turbo };

struct DepthDisplayOptions {
    DepthPalette colormap = DepthPalette::Palette;
    bool auto_range = false;
    float depth_min = 0.1F;
    float depth_max = 100.0F;
    std::array<float, 3> background = {};
};

// These forward-only helpers take float32 CUDA maps on one device. Strided
// inputs are packed as needed. Each returns a fresh contiguous [3,H,W]
// float32 tensor on the same device using the current ztensor stream.
// Depth and alpha are [1,H,W]. Normals are [3,H,W] in COLMAP camera space.
//
// Back-project four neighbors. Return camera-facing unit normals, or zero
// at borders, invalid samples, alpha < 0.02 or depth jumps above 5%.
zt::Tensor normals_from_depth(const zt::Tensor& expected_depth,
                              const zt::Tensor& alpha,
                              const PinholeIntrinsics& intrinsics);

// Encode right/up/toward-camera as RGB. Zero normals use the background.
zt::Tensor visualize_normals(const zt::Tensor& normal,
                             std::array<float, 3> background = {});

// Map depth to RGB using viewer coverage blending. Automatic range uses
// visible depths on device and maps flat surfaces to the palette midpoint.
zt::Tensor visualize_depth(const zt::Tensor& depth,
                           const zt::Tensor& alpha,
                           const DepthDisplayOptions& options = {});

// Camera-side snapshot consumed by the raster kernels: full intrinsics, the
// frustum tangent limits derived from them, the row-major world-to-camera
// rotation with translation, and the camera center in world space
// (-R^T * t).
struct RenderCamera {
    int64_t width = 0;
    int64_t height = 0;
    float fx = 0.0F;
    float fy = 0.0F;
    float cx = 0.0F;
    float cy = 0.0F;
    float tan_fovx = 0.0F;  // width / (2 * fx)
    float tan_fovy = 0.0F;  // height / (2 * fy)
    std::array<float, 9> world_to_camera = {
        1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F};  // row-major
    std::array<float, 3> translation = {0.0F, 0.0F, 0.0F};
    std::array<float, 3> center = {0.0F, 0.0F, 0.0F};
};

// Gradients of the raw GaussianCloud parameters, with matching shapes and
// layout, plus the projected-center gradient [N, 2] in pixel units.
struct RenderGradients {
    zt::Tensor means;
    zt::Tensor log_scales;
    zt::Tensor rotations;
    zt::Tensor opacity_logits;
    zt::Tensor sh_dc;
    zt::Tensor sh_rest;
    zt::Tensor means2D;
    // Optional float32 [N,5]: sum of absolute pixel derivatives (x,y),
    // contributing pixel count, sum and peak of T * alpha.
    zt::Tensor density_stats;
    zt::Tensor density_scores;  // Optional [N,2] blend-weighted map sums.
};

// Intermediates of one forward pass, kept for the explicit backward.
// raster_preprocess fills only the camera/options and per-Gaussian state.
// Readers should treat the tensors as immutable.
//
// Culled Gaussians (behind the near plane, degenerate screen covariance or
// empty tile rectangle) keep radii == 0 with all other outputs zero.
struct RenderContext {
    int64_t size = 0;  // number of Gaussians, == cloud.size()
    int sh_degree = 0;
    RenderCamera camera;
    RenderOptions options;
    int64_t tile_grid_x = 0;  // 16-pixel tile grid covering the image
    int64_t tile_grid_y = 0;

    // [N, 2] projected centers in continuous pixel coordinates (pixel
    // centers at (i + 0.5, j + 0.5)), matching Camera::project.
    zt::Tensor means2D;
    zt::Tensor depths;  // [N] camera-space forward depth of the centers
    zt::Tensor
        cov3D;  // [N, 6] world covariance upper triangle xx xy xz yy yz zz
    zt::Tensor conic;  // [N, 3] inverse screen covariance (a, b, c) of [[a, b],
                       // [b, c]]
    zt::Tensor conic_opacity;  // [N, 4] packed (a, b, c, effective opacity)
    // [N,4] log compensation derivatives (xx, xy matrix entry, yy)
    // and unfiltered opacity. Defined only for compensated filtering.
    zt::Tensor mip_state;
    zt::Tensor rgb;  // [N, 3] view-dependent SH colors, clamped at 0
    zt::Tensor
        clamped;       // [N, 3] Bool: color channel was clamped in the forward
    zt::Tensor radii;  // [N] Int32 screen extent in pixels; 0 when culled
    // [N] Int64 instance count. Tight culling may set it to zero with a
    // positive visibility radius.
    zt::Tensor tiles_touched;

    zt::Tensor point_offsets;  // [N] Int64 inclusive sum of tiles_touched
    zt::Tensor point_list;  // [M] Int32 Gaussian IDs, sorted by tile and depth
    zt::Tensor
        tile_ranges;     // [tile_grid_y * tile_grid_x, 2] Int32 [start, end)
    zt::Tensor final_T;  // [H, W] Float32 remaining transmittance
    // [H, W] Int32 one-based position of the last blended instance in its
    // tile's range (including skipped entries), or zero if none blended.
    zt::Tensor n_contrib;

private:
    // Public render always snapshots the parameter Jacobian inputs.
    // Only the internal training pass may retain aliases through backward.
    zt::Tensor raw_means_;
    zt::Tensor raw_log_scales_;
    zt::Tensor raw_rotations_;
    zt::Tensor raw_sh_rest_;

    // Training only. A bit marks an instance blended by an 8x4 pixel warp.
    zt::Tensor warp_coverage_;

    friend struct RasterForward;
    friend struct RasterBackward;
};

// Runs the per-Gaussian preprocessing stage of the rasterizer on the cloud's
// device using a pinhole camera. World-to-camera transform with near-plane
// culling, full-intrinsics projection of the centers, the world covariance
// built from the raw scale/rotation activations, the EWA screen covariance with
// the chosen low-pass filter and its inverse (conic), the 3-sigma screen radius
// with optional tight tile culling, and the spherical-harmonics color for the
// view direction (clamped at 0, with flags recorded for the backward).
//
// Inputs stay untouched. SH rows may have gaps between packed coefficients
// of successive Gaussians. Other non-contiguous inputs are packed for the
// kernel. Context tensors are freshly allocated on the cloud's
// device. Requires a CUDA device (the first backend); CPU tensors throw.
// Launches on the caller's current zt CUDA stream.
void raster_preprocess(const GaussianCloud& cloud,
                       const Camera& camera,
                       const RenderOptions& options,
                       RenderContext& context);

// Renders a CUDA cloud with a pinhole camera to a fresh contiguous float32 RGB
// image [3, H, W] on the cloud's device and replaces context with the forward
// intermediates. The context retains independent snapshots for backward even if
// the caller updates or releases the source cloud after render returns. Equal
// depths preserve input order. Empty and fully culled clouds produce the
// background image. Runs on the caller's current zt CUDA stream, with one host
// synchronization to read the number of tile instances for binning.
void render(const GaussianCloud& cloud,
            const Camera& camera,
            const RenderOptions& options,
            RenderContext& context,
            zt::Tensor& out_image);

// Backpropagates a float32 [3, H, W] image gradient on the device of a
// completed render. Non-contiguous image gradients are copied. Replaces
// out_grads with fresh contiguous tensors on that device. Culling, sorting,
// tile coverage and blend acceptance are held fixed. Like the reference,
// backward passes the alpha gradient through the 0.99 cap.
// Runs asynchronously on the caller's current zt CUDA stream. When crossing
// streams, synchronize producers with consumers and keep the inputs alive
// until backward completes on the consuming stream.
void raster_backward(const RenderContext& context,
                     const zt::Tensor& dL_dimage,
                     RenderGradients& out_grads,
                     bool collect_density = false,
                     const zt::Tensor& maps = {});

}  // namespace zsplat
