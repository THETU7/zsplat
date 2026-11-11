#pragma once

#include <array>
#include <cstdint>

#include "ztensor/zt/Tensor.h"

#include "zsplat/GaussianCloud.h"
#include "zsplat/PinholeCamera.h"

namespace zsplat {

// Per-render knobs. Defaults mirror the reference implementation's standard
// training configuration.
struct RenderOptions {
    // Multiplies exp(log_scales) before the covariance is built.
    float scale_modifier = 1.0F;
    // Background RGB added wherever transmittance is left over (stage 4.3).
    std::array<float, 3> background = {0.0F, 0.0F, 0.0F};
};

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

// Intermediates of one forward pass, kept for the explicit backward. Stage
// 4.1 fills the per-Gaussian outputs below; later stages append the binning
// and per-pixel state. Written by raster_preprocess; readers should treat the
// tensors as immutable.
//
// Culled Gaussians (behind the near plane, degenerate screen covariance or
// empty tile rectangle) keep radii == 0 with all other outputs zero.
struct RenderContext {
    int64_t size = 0;  // number of Gaussians, == cloud.size()
    int sh_degree = 0;
    RenderCamera camera;
    int64_t tile_grid_x = 0;  // 16-pixel tile grid covering the image
    int64_t tile_grid_y = 0;

    // [N, 2] projected centers in continuous pixel coordinates (pixel
    // centers at (i + 0.5, j + 0.5)), matching PinholeCamera::project.
    zt::Tensor means2D;
    zt::Tensor depths;  // [N] camera-space forward depth of the centers
    zt::Tensor
        cov3D;  // [N, 6] world covariance upper triangle xx xy xz yy yz zz
    zt::Tensor conic;  // [N, 3] inverse screen covariance (a, b, c) of [[a, b],
                       // [b, c]]
    zt::Tensor rgb;    // [N, 3] view-dependent SH colors, clamped at 0
    zt::Tensor
        clamped;       // [N, 3] Bool: color channel was clamped in the forward
    zt::Tensor radii;  // [N] Int32 screen extent in pixels; 0 when culled
};

// Runs the per-Gaussian preprocessing stage of the rasterizer on the cloud's
// device: world-to-camera transform with near-plane culling, full-intrinsics
// projection of the centers, the world covariance built from the raw
// scale/rotation activations, the EWA screen covariance with the 0.3
// low-pass dilation and its inverse (conic), the 3-sigma screen radius with
// tile-rectangle culling, and the spherical-harmonics color for the view
// direction (clamped at 0, with the clamp flags recorded for the backward).
//
// Inputs stay untouched; non-contiguous cloud tensors are copied contiguous
// for the kernel. Context tensors are freshly allocated on the cloud's
// device. Requires a CUDA device (the first backend); CPU tensors throw.
// Launches on the caller's current zt CUDA stream.
void raster_preprocess(const GaussianCloud& cloud,
                       const PinholeCamera& camera,
                       const RenderOptions& options,
                       RenderContext& context);

}  // namespace zsplat
