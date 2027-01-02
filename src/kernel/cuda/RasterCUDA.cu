// CUDA backend of the rasterizer.
// Independent implementation of the 3DGS projection pipeline following EWA
// splatting (Zwicker et al., 2002); the reference rasterizer is used only to
// cross-check behavior, see docs/RASTER.md.

#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "CompactSH.cuh"
#include "CudaUtils.cuh"
#include "kernel/common/AdamStep.h"
#include "kernel/common/Quaternion.h"
#include "kernel/common/SHBasis.h"
#include "kernel/Photometric.h"
#include "kernel/Raster.h"
#include "ScalePrior.cuh"
#include "training/TrainingInternal.h"
#include "WarpGradients.cuh"

#include <cub/device/device_select.cuh>
#include <cuda/iterator>

namespace zsplat::kernel::cuda {

namespace {

// Numerical constants aligned with the reference implementation so that
// behavior can be compared directly.
constexpr float kNearPlane = 0.2F;
constexpr float kLowPassVariance = 0.3F;
constexpr float kFovClamp = 1.3F;
constexpr float kDiscriminantFloor = 0.1F;
constexpr int kBlockSize = kTileSize * kTileSize;
constexpr float kMaxAlpha = 0.99F;
constexpr float kMinAlpha = 1.0F / 255.0F;
constexpr float kViewerMinAlpha = 0.5F / 255.0F;
constexpr float kMinTransmittance = 1e-4F;

int blocks_for(int count) { return 1 + (count - 1) / kBlockSize; }

struct TileRect {
    int x_begin;
    int y_begin;
    int x_end;
    int y_end;
};

__device__ int clamp_tile(float tile, int begin, int end) {
    return static_cast<int>(
        fminf(static_cast<float>(end), fmaxf(static_cast<float>(begin), tile)));
}

__device__ TileRect tile_rect(float2 center,
                              int radius,
                              int grid_x,
                              int grid_y) {
    return {
        clamp_tile(floorf((center.x - radius) / kTileSize), 0, grid_x),
        clamp_tile(floorf((center.y - radius) / kTileSize), 0, grid_y),
        clamp_tile(ceilf((center.x + radius) / kTileSize), 0, grid_x),
        clamp_tile(ceilf((center.y + radius) / kTileSize), 0, grid_y),
    };
}

// A tile spans [0.5, 15.5] in pixel centers. Keep a quarter pixel
// of slack for floating-point error, including near tile boundaries.
template<bool PixelCenters>
constexpr float kSupportPadding = PixelCenters ? -0.25F : 0.25F;

struct TileFootprint {
    TileRect bounds;
    float2 center;
    float2 extent;
    float correlation;
    bool scan_columns;
    bool clip_strips;
};

__device__ int rect_area(TileRect bounds) {
    return (bounds.x_end - bounds.x_begin) * (bounds.y_end - bounds.y_begin);
}

// Return false when the ellipse cannot be safely bounded in pixel space.
// Callers must keep the full reference region in that case.
__device__ bool support_extent(float2 center,
                               float4 conic,
                               float2& extent,
                               float min_alpha = kMinAlpha) {
    const float product = conic.x * conic.z;
    const float det = product - conic.y * conic.y;
    if (!(det > 0.001F * product) || !isfinite(product)) {
        return false;
    }
    // alpha >= min_alpha implies delta^T conic delta <= 2 log(opacity /
    // min). Pad the ellipse for rounding, and fall back to the original
    // rectangle when the conic is ill-conditioned or pixel-coordinate ULPs are
    // large.
    const float limit = 2.0F * logf(conic.w / min_alpha) + 0.02F;
    const float ex = sqrtf(limit * (conic.z / det));
    const float ey = sqrtf(limit * (conic.x / det));
    constexpr float coordinate_limit = 0x1p19F;
    if (!(ex > 0.0F && ey > 0.0F && fabsf(center.x) + ex < coordinate_limit &&
          fabsf(center.y) + ey < coordinate_limit)) {
        return false;
    }
    extent = make_float2(ex, ey);
    return true;
}

// Use the same footprint and span in preprocessing and instance emission.
template<bool PixelCenters>
__device__ TileFootprint tile_footprint(TileRect reference,
                                        float2 center,
                                        float4 conic,
                                        float min_alpha = kMinAlpha) {
    TileFootprint footprint{reference, center, {}, 0.0F, false, false};
    if (!(conic.w >= min_alpha)) {
        footprint.bounds = {};
        return footprint;
    }
    if (!PixelCenters && rect_area(reference) == 1) {
        return footprint;
    }
    float2 extent;
    if (!support_extent(center, conic, extent, min_alpha)) {
        return footprint;
    }
    const float ex = extent.x;
    const float ey = extent.y;
    const float product = conic.x * conic.z;
    TileRect bounds{
        clamp_tile(
            floorf((center.x - ex - kSupportPadding<PixelCenters>) / kTileSize),
            reference.x_begin,
            reference.x_end),
        clamp_tile(
            floorf((center.y - ey - kSupportPadding<PixelCenters>) / kTileSize),
            reference.y_begin,
            reference.y_end),
        clamp_tile(
            ceilf((center.x + ex + kSupportPadding<PixelCenters>) / kTileSize),
            reference.x_begin,
            reference.x_end),
        clamp_tile(
            ceilf((center.y + ey + kSupportPadding<PixelCenters>) / kTileSize),
            reference.y_begin,
            reference.y_end),
    };
    const int cols = bounds.x_end - bounds.x_begin;
    const int rows = bounds.y_end - bounds.y_begin;
    footprint.clip_strips = cols * rows > (PixelCenters ? 1 : 4);
    footprint.scan_columns = footprint.clip_strips && cols < rows;
    footprint.correlation =
        footprint.clip_strips ? -conic.y / sqrtf(product) : 0.0F;
    footprint.extent = make_float2(ex, ey);
    if (footprint.scan_columns) {
        bounds = {bounds.y_begin, bounds.x_begin, bounds.y_end, bounds.x_end};
        footprint.center = make_float2(center.y, center.x);
        footprint.extent = make_float2(ey, ex);
    }
    footprint.bounds = bounds;
    return footprint;
}

template<bool PixelCenters>
__device__ int2 ellipse_span(const TileFootprint& footprint, int strip) {
    const TileRect bounds = footprint.bounds;
    if (!footprint.clip_strips) {
        return make_int2(bounds.x_begin, bounds.x_end);
    }
    // The cross-axis extrema occur at normalized strip positions +/- rho.
    // If an extremum lies outside the strip, the closest strip edge wins.
    const float origin =
        static_cast<float>(strip * kTileSize) - footprint.center.y;
    const float lo =
        (origin - kSupportPadding<PixelCenters>) / footprint.extent.y;
    const float hi = (origin + kTileSize + kSupportPadding<PixelCenters>) /
                     footprint.extent.y;
    const float rho = footprint.correlation;
    const float left = fminf(hi, fmaxf(lo, -rho));
    const float right = fminf(hi, fmaxf(lo, rho));
    const float variance = 1.0F - rho * rho;
    const float x0 =
        rho * left - sqrtf(fmaxf(0.0F, variance * (1.0F - left * left)));
    const float x1 =
        rho * right + sqrtf(fmaxf(0.0F, variance * (1.0F - right * right)));
    const float begin = footprint.center.x + footprint.extent.x * x0 -
                        kSupportPadding<PixelCenters>;
    const float end = footprint.center.x + footprint.extent.x * x1 +
                      kSupportPadding<PixelCenters>;
    const int first =
        clamp_tile(floorf(begin / kTileSize), bounds.x_begin, bounds.x_end);
    return make_int2(first,
                     clamp_tile(ceilf(end / kTileSize), first, bounds.x_end));
}

template<bool PixelCenters>
__device__ int count_tiles(const TileFootprint& footprint) {
    if (!footprint.clip_strips) {
        return rect_area(footprint.bounds);
    }
    int count = 0;
    for (int y = footprint.bounds.y_begin; y < footprint.bounds.y_end; ++y) {
        const int2 span = ellipse_span<PixelCenters>(footprint, y);
        count += span.y - span.x;
    }
    return count;
}

// Camera-side kernel inputs, passed BY VALUE: kernel parameters are copied
// at launch time, so pointing the kernel at host stack arrays in the
// launcher would dangle once the (asynchronous) launch returns.
struct CameraArgs {
    float fx;
    float fy;
    float cx;
    float cy;
    float mip_variance;
    float tan_fovx;
    float tan_fovy;
    float view[9];    // row-major world-to-camera rotation
    float tvec[3];    // world-to-camera translation
    float campos[3];  // camera center in world space
    int grid_x;
    int grid_y;
};

CameraArgs camera_args(const RenderContext& context) {
    const RenderCamera& camera = context.camera;
    CameraArgs cam;
    cam.mip_variance = context.options.mip_variance;
    cam.fx = camera.fx;
    cam.fy = camera.fy;
    cam.cx = camera.cx;
    cam.cy = camera.cy;
    cam.tan_fovx = camera.tan_fovx;
    cam.tan_fovy = camera.tan_fovy;
    for (int i = 0; i < 9; ++i) {
        cam.view[i] = camera.world_to_camera[i];
    }
    for (int i = 0; i < 3; ++i) {
        cam.tvec[i] = camera.translation[i];
        cam.campos[i] = camera.center[i];
    }
    cam.grid_x = static_cast<int>(context.tile_grid_x);
    cam.grid_y = static_cast<int>(context.tile_grid_y);
    return cam;
}

__device__ float3 camera_point(const CameraArgs& cam,
                               float x,
                               float y,
                               float z) {
    return make_float3(
        cam.view[0] * x + cam.view[1] * y + cam.view[2] * z + cam.tvec[0],
        cam.view[3] * x + cam.view[4] * y + cam.view[5] * z + cam.tvec[1],
        cam.view[6] * x + cam.view[7] * y + cam.view[8] * z + cam.tvec[2]);
}

__device__ void squared_scales(const float* log_scales,
                               float scale_modifier,
                               float (&s2)[3]) {
    for (int k = 0; k < 3; ++k) {
        const float s = scale_modifier * expf(log_scales[k]);
        s2[k] = s * s;
    }
}

struct ScreenJacobian {
    float x;
    float xz;
    float y;
    float yz;
    bool clamped_x;
    bool clamped_y;
};

__device__ ScreenJacobian screen_jacobian(const CameraArgs& cam, float3 t) {
    const float limx = kFovClamp * cam.tan_fovx;
    const float limy = kFovClamp * cam.tan_fovy;
    const float x = t.x / t.z;
    const float y = t.y / t.z;
    const float cx = fminf(limx, fmaxf(-limx, x)) * t.z;
    const float cy = fminf(limy, fmaxf(-limy, y)) * t.z;
    return {cam.fx / t.z,
            -cam.fx * cx / (t.z * t.z),
            cam.fy / t.z,
            -cam.fy * cy / (t.z * t.z),
            fabsf(x) > limx,
            fabsf(y) > limy};
}

__device__ float view_direction(
    const CameraArgs& cam, float x, float y, float z, float3& direction) {
    const float dx = x - cam.campos[0];
    const float dy = y - cam.campos[1];
    const float dz = z - cam.campos[2];
    const float length = sqrtf(dx * dx + dy * dy + dz * dz);
    direction = length > 0.0F
                    ? make_float3(dx / length, dy / length, dz / length)
                    : make_float3(0.0F, 0.0F, 0.0F);
    return length;
}

__device__ void project_color(const CameraArgs& cam,
                              float px,
                              float py,
                              float pz,
                              int64_t idx,
                              int degree,
                              int64_t rest_stride,
                              const float* sh_dc,
                              const float* sh_rest,
                              float* out_rgb,
                              bool* out_clamped) {
    // View-dependent SH color: direction from the camera center to the
    // Gaussian, basis in PLY order, +0.5 offset, clamped at 0 with the
    // clamp flags recorded for the backward.
    float3 direction;
    view_direction(cam, px, py, pz, direction);
    float basis[16];
    common::sh_basis(direction.x, direction.y, direction.z, basis);
    const int num_coeffs = (degree + 1) * (degree + 1);
    for (int c = 0; c < 3; ++c) {
        float color = basis[0] * sh_dc[3 * idx + c];
        for (int k = 1; k < num_coeffs; ++k) {
            color += basis[k] * sh_rest[idx * rest_stride + (k - 1) * 3 + c];
        }
        color += 0.5F;
        if (out_clamped) out_clamped[3 * idx + c] = color < 0.0F;
        out_rgb[3 * idx + c] = color < 0.0F ? 0.0F : color;
    }
}

// Match the viewer's project.comp. Project the scaled axes directly so that
// a thin minor axis survives even when the major axis needs to be capped.
constexpr float kViewerRadius = 512.5F;

__device__ float viewer_ratio(float coordinate,
                              float size,
                              float principal,
                              float focal) {
    const float offset = (0.5F * size - principal) / focal;
    const float limit = kFovClamp * size / (2.0F * focal);
    return fminf(offset + limit, fmaxf(offset - limit, coordinate));
}

__device__ bool viewer_conic(const CameraArgs& cam,
                             float3 t,
                             float2 size,
                             const float* rotations,
                             const float* log_scales,
                             float scale_modifier,
                             float opacity,
                             float4& conic) {
    float q[4];
    const float norm = common::normalize_quaternion(rotations, q);
    if (!(norm > 0.0F) || !isfinite(norm)) return false;
    float rot[3][3];
    common::quaternion_matrix(q, rot);
    const float x = viewer_ratio(t.x / t.z, size.x, cam.cx, cam.fx);
    const float y = viewer_ratio(t.y / t.z, size.y, cam.cy, cam.fy);
    const float jx = cam.fx / t.z;
    const float jy = cam.fy / t.z;
    float dx[3], dy[3];
    for (int k = 0; k < 3; ++k) {
        const float scale = expf(fminf(log_scales[k], 20.0F)) * scale_modifier;
        float axis[3];
        for (int row = 0; row < 3; ++row) {
            const float* view = cam.view + 3 * row;
            axis[row] = (view[0] * rot[0][k] + view[1] * rot[1][k] +
                         view[2] * rot[2][k]) *
                        scale;
        }
        dx[k] = jx * axis[0] - jx * x * axis[2];
        dy[k] = jy * axis[1] - jy * y * axis[2];
    }
    const float raw_xx = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    const float raw_yy = dy[0] * dy[0] + dy[1] * dy[1] + dy[2] * dy[2];
    float xy = dx[0] * dy[0] + dx[1] * dy[1] + dx[2] * dy[2];
    if (!isfinite(raw_xx) || !isfinite(raw_yy)) return false;
    const bool mip = cam.mip_variance > 0.0F;
    const float variance = mip ? cam.mip_variance : kLowPassVariance;
    float xx = raw_xx + variance;
    float yy = raw_yy + variance;
    const float peak = fmaxf(raw_xx, raw_yy);
    if (peak > 0.0F) {
        const float a = 0.5F * (raw_xx - raw_yy) / peak;
        const float b = xy / peak;
        const float major =
            0.5F * raw_xx + 0.5F * raw_yy + peak * sqrtf(a * a + b * b);
        // The squared cross product is the Gram determinant. Divide by
        // the major variance before squaring to avoid overflow.
        const float root = sqrtf(major);
        for (int k = 0; k < 3; ++k) dx[k] /= root;
        const float ax = dx[1] * dy[2] - dx[2] * dy[1];
        const float ay = dx[2] * dy[0] - dx[0] * dy[2];
        const float az = dx[0] * dy[1] - dx[1] * dy[0];
        const float minor = fminf(ax * ax + ay * ay + az * az, major);
        if (mip)
            opacity *= sqrtf((major / (major + variance)) *
                             (minor / (minor + variance)));
        const float cap = kViewerRadius * kViewerRadius /
                          (2.0F * fmaxf(4.0F, logf(opacity / kViewerMinAlpha)));
        if (major + variance > cap) {
            const float limited = fminf(minor + variance, cap);
            const float factor =
                major > minor ? (cap - limited) / (major - minor) : 0.0F;
            xx = limited + factor * (raw_xx - minor);
            yy = limited + factor * (raw_yy - minor);
            xy *= factor;
        }
    } else if (mip) {
        return false;
    }
    const float det = xx * yy - xy * xy;
    if (!(opacity > kViewerMinAlpha && det > 0.0F) || !isfinite(det))
        return false;
    conic = make_float4(yy / det, -xy / det, xx / det, opacity);
    return true;
}

template<bool Balanced, bool RGB>
__global__ void viewer_preprocess(int num,
                                  int degree,
                                  int64_t rest_stride,
                                  float scale_modifier,
                                  bool tight_tile_culling,
                                  CameraArgs cam,
                                  float2 size,
                                  float2 planes,
                                  const float* means,
                                  const float* log_scales,
                                  const float* rotations,
                                  const float* opacity_logits,
                                  const float* sh_dc,
                                  const float* sh_rest,
                                  float2* centers,
                                  float* sort_keys,
                                  float* optical_z,
                                  float4* conics,
                                  float* rgb,
                                  int* radii,
                                  int64_t* tiles_touched) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num) return;
    tiles_touched[idx] = 0;
    const float opacity = 1.0F / (1.0F + expf(-opacity_logits[idx]));
    if (!(opacity >= kViewerMinAlpha)) return;
    const float px = means[3 * idx], py = means[3 * idx + 1],
                pz = means[3 * idx + 2];
    const float3 t = camera_point(cam, px, py, pz);
    if (!(t.z > planes.x) || !isfinite(t.z) ||
        (planes.y > 0.0F && t.z > planes.y))
        return;
    const float u = cam.fx * t.x / t.z + cam.cx;
    const float v = cam.fy * t.y / t.z + cam.cy;
    if (!(u >= -0.2F * size.x && u < 1.2F * size.x && v >= -0.2F * size.y &&
          v < 1.2F * size.y))
        return;
    float4 conic;
    if (!viewer_conic(cam,
                      t,
                      size,
                      rotations + 4 * idx,
                      log_scales + 3 * idx,
                      scale_modifier,
                      opacity,
                      conic))
        return;
    const float2 center = make_float2(u, v);
    // The viewer's opacity support may extend beyond 3 sigma. Use the
    // padded support even for rectangular binning, falling back to the
    // maximum radius for ill-conditioned conics.
    float2 extent;
    int radius = 513;
    if (support_extent(center, conic, extent, kViewerMinAlpha)) {
        radius = static_cast<int>(ceilf(
            fminf(513.0F, fmaxf(extent.x, extent.y) + kSupportPadding<false>)));
    }
    const TileRect rect = tile_rect(center, radius, cam.grid_x, cam.grid_y);
    const int count = tight_tile_culling
                          ? count_tiles<Balanced>(tile_footprint<Balanced>(
                                rect, center, conic, kViewerMinAlpha))
                          : rect_area(rect);
    if (!count) return;
    if constexpr (RGB) {
        project_color(cam,
                      px,
                      py,
                      pz,
                      idx,
                      degree,
                      rest_stride,
                      sh_dc,
                      sh_rest,
                      rgb,
                      nullptr);
    }
    const float dx = px - cam.campos[0];
    const float dy = py - cam.campos[1];
    const float dz = pz - cam.campos[2];
    sort_keys[idx] = dx * dx + dy * dy + dz * dz;
    if (optical_z) optical_z[idx] = t.z;
    centers[idx] = center;
    conics[idx] = conic;
    radii[idx] = radius;
    tiles_touched[idx] = count;
}

template<bool Balanced, bool RGB = true>
__global__ void preprocess_kernel(int num,
                                  int degree,
                                  int64_t rest_stride,
                                  float scale_modifier,
                                  bool tight_tile_culling,
                                  CameraArgs cam,
                                  const float* __restrict__ means,
                                  const float* __restrict__ log_scales,
                                  const float* __restrict__ rotations,
                                  const float* __restrict__ opacity_logits,
                                  const float* __restrict__ sh_dc,
                                  const float* __restrict__ sh_rest,
                                  float2* out_means2d,
                                  float* out_depths,
                                  float* out_cov3d,
                                  float* out_conic,
                                  float4* out_conic_opacity,
                                  float4* mip_state,
                                  float* out_rgb,
                                  bool* out_clamped,
                                  int* out_radii,
                                  int64_t* out_tiles_touched) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num) {
        return;
    }

    // Culled Gaussians keep zeroed outputs.
    out_means2d[idx] = make_float2(0.0F, 0.0F);
    out_depths[idx] = 0.0F;
    if (out_cov3d)
        for (int i = 0; i < 6; ++i) {
            out_cov3d[6 * idx + i] = 0.0F;
        }
    for (int i = 0; i < 3; ++i) {
        if (out_conic) out_conic[3 * idx + i] = 0.0F;
        if constexpr (RGB) out_rgb[3 * idx + i] = 0.0F;
        if (out_clamped) out_clamped[3 * idx + i] = false;
    }
    out_radii[idx] = 0;
    out_tiles_touched[idx] = 0;
    out_conic_opacity[idx] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

    const float px = means[3 * idx];
    const float py = means[3 * idx + 1];
    const float pz = means[3 * idx + 2];

    const float3 t = camera_point(cam, px, py, pz);
    const float tx = t.x;
    const float ty = t.y;
    const float tz = t.z;
    if (!(tz > kNearPlane) || !isfinite(tz)) {
        return;
    }

    // Full-intrinsics projection to continuous pixel coordinates.
    const float u = cam.fx * tx / tz + cam.cx;
    const float v = cam.fy * ty / tz + cam.cy;
    if (!isfinite(u) || !isfinite(v)) {
        return;
    }

    // World covariance Sigma = R * diag(s^2) * R^T from the raw activations;
    // the quaternion is normalized before use.
    float s2[3];
    squared_scales(log_scales + 3 * idx, scale_modifier, s2);
    float q[4];
    if (common::normalize_quaternion(rotations + 4 * idx, q) == 0.0F) {
        return;
    }
    float rot[3][3];
    common::quaternion_matrix(q, rot);
    float sigma[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            float sum = 0.0F;
            for (int k = 0; k < 3; ++k) {
                sum += rot[i][k] * s2[k] * rot[j][k];
            }
            sigma[i][j] = sum;
            sigma[j][i] = sum;
        }
    }

    // EWA screen covariance. The Jacobian uses the camera-space center
    // clamped to +-1.3 * tan(fov/2) around the viewing axis; the projected
    // center itself stays unclamped.
    const ScreenJacobian jacobian = screen_jacobian(cam, t);
    const float jx = jacobian.x;
    const float jxz = jacobian.xz;
    const float jy = jacobian.y;
    const float jyz = jacobian.yz;

    // Camera-space covariance Sigma_c = W * Sigma * W^T with W = view.
    float sc[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            float sum = 0.0F;
            for (int k = 0; k < 3; ++k) {
                for (int l = 0; l < 3; ++l) {
                    sum +=
                        cam.view[3 * i + k] * sigma[k][l] * cam.view[3 * j + l];
                }
            }
            sc[i][j] = sum;
            sc[j][i] = sum;
        }
    }

    const float raw_xx =
        jx * jx * sc[0][0] + 2.0F * jx * jxz * sc[0][2] + jxz * jxz * sc[2][2];
    const float cxy = jx * jy * sc[0][1] + jx * jyz * sc[0][2] +
                      jxz * jy * sc[1][2] + jxz * jyz * sc[2][2];
    const float raw_yy =
        jy * jy * sc[1][1] + 2.0F * jy * jyz * sc[1][2] + jyz * jyz * sc[2][2];
    const float variance = mip_state ? cam.mip_variance : kLowPassVariance;
    const float cxx = raw_xx + variance;
    const float cyy = raw_yy + variance;

    // Conic (inverse covariance) and the 3-sigma screen radius from the
    // larger eigenvalue, with the reference's discriminant floor.
    const float det = cxx * cyy - cxy * cxy;
    if (!(det > 0.0F) || !isfinite(det)) {
        return;
    }
    const float det_inv = 1.0F / det;
    const float mid = 0.5F * (cxx + cyy);
    const float root = sqrtf(fmaxf(kDiscriminantFloor, mid * mid - det));
    const float lambda_max = fmaxf(mid + root, mid - root);
    const float extent = ceilf(3.0F * sqrtf(lambda_max));
    if (!(extent > 0.0F && extent < 0x1p31F)) {
        return;
    }
    const int radius = static_cast<int>(extent);

    // Rectangle of 16x16-pixel tiles covered by the 3-sigma disc; an empty
    // rectangle culls the Gaussian.
    const float2 center = make_float2(u, v);
    const TileRect rect = tile_rect(center, radius, cam.grid_x, cam.grid_y);
    const int tile_count = rect_area(rect);
    if (tile_count == 0) {
        return;
    }

    if constexpr (RGB) {
        project_color(cam,
                      px,
                      py,
                      pz,
                      idx,
                      degree,
                      rest_stride,
                      sh_dc,
                      sh_rest,
                      out_rgb,
                      out_clamped);
    }
    out_means2d[idx] = center;
    out_depths[idx] = tz;
    if (out_cov3d) {
        out_cov3d[6 * idx + 0] = sigma[0][0];
        out_cov3d[6 * idx + 1] = sigma[0][1];
        out_cov3d[6 * idx + 2] = sigma[0][2];
        out_cov3d[6 * idx + 3] = sigma[1][1];
        out_cov3d[6 * idx + 4] = sigma[1][2];
        out_cov3d[6 * idx + 5] = sigma[2][2];
    }
    const float raw_opacity = 1.0F / (1.0F + expf(-opacity_logits[idx]));
    float opacity = raw_opacity;
    if (mip_state) {
        const float raw_det = raw_xx * raw_yy - cxy * cxy;
        opacity *= sqrtf(fmaxf(0.0F, raw_det / det));
        // d log(rho)/dC = (inv(C) - inv(C + variance I)) / 2.
        if (opacity >= kMinAlpha) {
            const float inv = 1.0F / raw_det;
            mip_state[idx] = make_float4(0.5F * (raw_yy * inv - cyy * det_inv),
                                         0.5F * cxy * (det_inv - inv),
                                         0.5F * (raw_xx * inv - cxx * det_inv),
                                         raw_opacity);
        }
    }
    const float4 conic =
        make_float4(cyy * det_inv, -cxy * det_inv, cxx * det_inv, opacity);
    if (out_conic) {
        out_conic[3 * idx + 0] = conic.x;
        out_conic[3 * idx + 1] = conic.y;
        out_conic[3 * idx + 2] = conic.z;
    }
    out_conic_opacity[idx] = conic;
    out_radii[idx] = radius;
    out_tiles_touched[idx] =
        tight_tile_culling ? count_tiles<Balanced>(
                                 tile_footprint<Balanced>(rect, center, conic))
                           : tile_count;
}

template<typename Key>
__device__ void write_span(int2 span,
                           int strip,
                           bool columns,
                           int grid_x,
                           uint32_t depth_bits,
                           int idx,
                           int64_t offset,
                           Key* keys,
                           int* points,
                           int lane = 0,
                           int stride = 1) {
    for (int cross = span.x + lane; cross < span.y; cross += stride) {
        const int x = columns ? strip : cross;
        const int y = columns ? cross : strip;
        const int tile = y * grid_x + x;
        const auto slot = offset + (cross - span.x);
        if constexpr (std::is_same_v<Key, uint64_t>) {
            keys[slot] = (static_cast<uint64_t>(tile) << 32) | depth_bits;
        } else {
            keys[slot] = static_cast<Key>(tile);
        }
        points[slot] = idx;
    }
}

constexpr unsigned kWarpMask = 0xffffffffu;

// Long narrow ellipses share one span. Otherwise scan up to 32 strips
// together. The prefix sum assigns disjoint slices of the original range.
template<typename Key>
__device__ void emit_cooperative(const TileFootprint& footprint,
                                 int grid_x,
                                 uint32_t depth_bits,
                                 int idx,
                                 int64_t offset,
                                 Key* keys,
                                 int* points) {
    const int lane = threadIdx.x % 32;
    const auto bounds = footprint.bounds;
    if (bounds.y_end - bounds.y_begin < 8) {
        for (int y = bounds.y_begin; y < bounds.y_end; ++y) {
            const int2 span = ellipse_span<true>(footprint, y);
            write_span(span,
                       y,
                       footprint.scan_columns,
                       grid_x,
                       depth_bits,
                       idx,
                       offset,
                       keys,
                       points,
                       lane,
                       32);
            offset += span.y - span.x;
        }
        return;
    }
    for (int base = bounds.y_begin; base < bounds.y_end; base += 32) {
        const int y = base + lane;
        const int2 span = y < bounds.y_end ? ellipse_span<true>(footprint, y)
                                           : make_int2(0, 0);
        const int length = span.y - span.x;
        int prefix = length;
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            const int previous = __shfl_up_sync(kWarpMask, prefix, delta);
            if (lane >= delta) prefix += previous;
        }
        write_span(span,
                   y,
                   footprint.scan_columns,
                   grid_x,
                   depth_bits,
                   idx,
                   offset + prefix - length,
                   keys,
                   points);
        offset += __shfl_sync(kWarpMask, prefix, 31);
    }
}

template<typename Key, bool Balanced, bool Viewer = false>
__global__ void emit_instances(int count,
                               int grid_x,
                               int grid_y,
                               bool tight_tile_culling,
                               const float2* centers,
                               const float4* conic_opacity,
                               const float* depths,
                               const int* radii,
                               const int* depth_order,
                               const int64_t* offsets,
                               Key* keys,
                               int* points) {
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t start = entry > 0 && entry < count ? offsets[entry - 1] : 0;
    const int64_t length = entry < count ? offsets[entry] - start : 0;
    constexpr int cooperative_threshold = 64;
    unsigned pending = 0;
    if constexpr (Balanced) {
        pending = __ballot_sync(kWarpMask, length >= cooperative_threshold);
    }
    // First process small footprints independently. All lanes, including
    // the tail of a partial warp, then help the remaining owners in turn.
    bool cooperative = false;
    int work = entry;
    while (true) {
        if (cooperative ||
            (length > 0 && (!Balanced || length < cooperative_threshold))) {
            int64_t offset =
                cooperative ? (work == 0 ? 0 : offsets[work - 1]) : start;
            const int idx = depth_order == nullptr ? work : depth_order[work];
            const float2 center = centers[idx];
            const TileRect rect = tile_rect(center, radii[idx], grid_x, grid_y);
            // A nonempty entry confined to one reference tile has exactly
            // one destination. Counting already tested the ellipse.
            const TileFootprint footprint =
                tight_tile_culling && rect_area(rect) > 1
                    ? tile_footprint<Balanced>(
                          rect,
                          center,
                          conic_opacity[idx],
                          Viewer ? kViewerMinAlpha : kMinAlpha)
                    : TileFootprint{rect, center, {}, 0.F, false, false};
            uint32_t depth_bits = 0;
            if constexpr (std::is_same_v<Key, uint64_t>)
                depth_bits = __float_as_uint(depths[idx]);
            if (cooperative) {
                emit_cooperative(
                    footprint, grid_x, depth_bits, idx, offset, keys, points);
            } else {
                for (int y = footprint.bounds.y_begin;
                     y < footprint.bounds.y_end;
                     ++y) {
                    const int2 span = ellipse_span<Balanced>(footprint, y);
                    write_span(span,
                               y,
                               footprint.scan_columns,
                               grid_x,
                               depth_bits,
                               idx,
                               offset,
                               keys,
                               points);
                    offset += span.y - span.x;
                }
            }
        }
        if (!pending) return;
        work = (entry & ~31) + __ffs(pending) - 1;
        pending &= pending - 1;
        cooperative = true;
    }
}

template<typename Key>
__device__ uint32_t tile_from_key(Key key) {
    if constexpr (std::is_same_v<Key, uint64_t>) {
        return static_cast<uint32_t>(key >> 32);
    }
    return static_cast<uint32_t>(key);
}

template<typename Key>
__global__ void identify_tile_ranges(int count,
                                     const Key* sorted_keys,
                                     int2* ranges) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const uint32_t tile = tile_from_key(sorted_keys[idx]);
    if (idx == 0 || tile_from_key(sorted_keys[idx - 1]) != tile) {
        ranges[tile].x = idx;
    }
    if (idx == count - 1 || tile_from_key(sorted_keys[idx + 1]) != tile) {
        ranges[tile].y = idx + 1;
    }
}

__global__ void gather_depth_keys(int count,
                                  const int* ids,
                                  const float* depths,
                                  uint32_t* keys) {
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry < count) {
        keys[entry] = __float_as_uint(depths[ids[entry]]);
    }
}

__global__ void gather_tile_counts(int count,
                                   const int* ids,
                                   const int64_t* tiles_touched,
                                   int64_t* sorted_counts) {
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry < count) {
        sorted_counts[entry] = tiles_touched[ids[entry]];
    }
}

struct Splat {
    float2 center;
    float4 conic_opacity;
    float3 color;
};

__device__ Splat load_splat(int64_t id,
                            const float2* centers,
                            const float4* conic_opacity,
                            const float* rgb) {
    return {centers[id],
            conic_opacity[id],
            make_float3(rgb[3 * id], rgb[3 * id + 1], rgb[3 * id + 2])};
}

__device__ float gaussian_weight(float2 delta, float4 conic) {
    const float dx = delta.x;
    const float dy = delta.y;
    const float power =
        -0.5F * (conic.x * dx * dx + conic.z * dy * dy) - conic.y * dx * dy;
    return power > 0.0F ? 0.0F : expf(power);
}

__device__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Use the number of instances as a cost estimate. Invert the counts
// so the existing ascending radix sort starts with the heaviest tiles.
__global__ void tile_costs(
    int tiles, int instances, const int2* ranges, uint32_t* keys, int* ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles) return;
    keys[i] = instances - (ranges[i].y - ranges[i].x);
    ids[i] = i;
}

// Eight warp masks per 32 entries. Adding the tile index reserves one
// extra chunk per tile for unaligned range beginnings, without a scan.
__device__ int64_t coverage_index(int tile, int begin, int offset, int warp) {
    return gridDim.x +
           (static_cast<int64_t>(tile) + begin / 32 + offset / 32) * 8 + warp;
}

__device__ unsigned warp_union(unsigned bits) {
#if __CUDA_ARCH__ >= 800
    return __reduce_or_sync(0xffffffffu, bits);
#else
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        bits |= __shfl_xor_sync(0xffffffffu, bits, step);
    }
    return bits;
#endif
}

// One bit per 8x4 warp, ordered as four pairs of neighboring columns.
// Compare against the outermost pixel centers plus a quarter pixel of
// slack, as in tight tile binning. This filter never decides acceptance.
__device__ unsigned candidate_regions(const Splat& splat,
                                      int tile_x,
                                      int tile_y) {
    const auto conic = splat.conic_opacity;
    if (!(conic.w >= kMinAlpha)) {
        return 0;
    }
    float2 extent;
    if (!support_extent(splat.center, conic, extent)) {
        return 0xffu;
    }
    const float x = splat.center.x - tile_x * kTileSize;
    const float y = splat.center.y - tile_y * kTileSize;
    const float ex = extent.x + 4.F + kSupportPadding<true>;
    const float ey = extent.y + 2.F + kSupportPadding<true>;
    const unsigned columns =
        (fabsf(x - 4.F) <= ex ? 1u : 0u) | (fabsf(x - 12.F) <= ex ? 2u : 0u);
    unsigned rows = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (fabsf(y - (4 * r + 2)) <= ey) {
            rows |= 1u << (2 * r);
        }
    }
    return rows * columns;
}

// Keep backward state out of forward-only feature kernels and vice versa.
struct ReplayOutput {
    float* final_T;
    int* n_contrib;
};

struct MapOutput {
    float* alpha;
};

struct DepthOutput {
    const float* depths;
    float* alpha;
    float* accumulated;
    float* expected;
    float* median;
};

template<bool Record,
         class Output = ReplayOutput,
         bool RGB = true,
         bool Viewer = false>
__global__ void composite(int width,
                          int height,
                          int grid_x,
                          float3 background,
                          const int2* ranges,
                          const int* points,
                          const float2* centers,
                          const float4* conic_opacity,
                          const float* rgb,
                          float* image,
                          Output output,
                          unsigned* coverage) {
    constexpr bool depth = std::is_same_v<Output, DepthOutput>;
    __shared__ float batch_z[depth ? kBlockSize : 1];
    __shared__ Splat batch[kBlockSize];
    __shared__ unsigned regions[kBlockSize];
    const int tile = Record ? coverage[blockIdx.x] : blockIdx.x;
    const int tile_x = tile % grid_x;
    const int tile_y = tile / grid_x;
    const int lane = threadIdx.y * kTileSize + threadIdx.x;
    // In recording mode use the same 8x4 pixel groups as split backward.
    const int warp = lane / 32;
    const int x =
        tile_x * kTileSize + (Record ? (warp % 2) * 8 + lane % 8 : threadIdx.x);
    const int y = tile_y * kTileSize +
                  (Record ? (warp / 2) * 4 + (lane % 32) / 8 : threadIdx.y);
    const bool inside = x < width && y < height;
    bool done = !inside;
    const int2 range = ranges[tile];
    float transmittance = 1.0F;
    float3 color = make_float3(0.0F, 0.0F, 0.0F);
    float weighted_z = 0.0F;
    float weight_sum = 0.0F;
    float median = 0.0F;
    int last = 0;

    for (int start = range.x; start < range.y;) {
        // Out-of-image and finished pixels still help load the next batch.
        if (__syncthreads_count(done) == kBlockSize) {
            break;
        }
        const int length = min(kBlockSize, range.y - start);
        if (lane < length) {
            const int id = points[start + lane];
            if constexpr (depth) batch_z[lane] = output.depths[id];
            if constexpr (RGB) {
                batch[lane] = load_splat(id, centers, conic_opacity, rgb);
            } else {
                batch[lane] = {centers[id], conic_opacity[id], {}};
            }
            if constexpr (Record) {
                regions[lane] = candidate_regions(batch[lane], tile_x, tile_y);
            }
        }
        __syncthreads();

        constexpr int chunk = Record ? 32 : kBlockSize;
        for (int base = 0; base < length; base += chunk) {
            unsigned bits = 0;
            // All lanes participate, even if their own pixel is done.
            // Keep original indices for n_contrib and the backward mask.
            unsigned candidates = 0;
            if constexpr (Record) {
                const int index = base + lane % 32;
                candidates = __ballot_sync(
                    kWarpMask,
                    index < length && (regions[index] & (1u << warp)));
            }
            int next = base;
            while (!done) {
                int i;
                if constexpr (Record) {
                    if (candidates == 0) break;
                    i = base + __ffs(candidates) - 1;
                    candidates &= candidates - 1;
                } else {
                    if (next == length) break;
                    i = next++;
                }
                const Splat splat = batch[i];
                const float2 delta =
                    make_float2(static_cast<float>(x) + 0.5F - splat.center.x,
                                static_cast<float>(y) + 0.5F - splat.center.y);
                const float opacity =
                    splat.conic_opacity.w *
                    gaussian_weight(delta, splat.conic_opacity);
                if (!(opacity >= (Viewer ? kViewerMinAlpha : kMinAlpha))) {
                    continue;
                }
                const float alpha = fminf(Viewer ? 0.999F : kMaxAlpha, opacity);
                const float remaining = transmittance * (1.0F - alpha);
                if (!Viewer && remaining < kMinTransmittance) {
                    done = true;
                    break;
                }
                const float weight = alpha * transmittance;
                if constexpr (depth) {
                    weighted_z += batch_z[i] * weight;
                    weight_sum += weight;
                    if (transmittance > 0.5F && remaining <= 0.5F) {
                        median = batch_z[i];
                    }
                }
                // Viewer depth includes the saturating contributor, but
                // coverage and RGB keep their previous values.
                if (Viewer && remaining < kMinTransmittance) {
                    done = true;
                    break;
                }
                if constexpr (RGB) {
                    color.x += splat.color.x * weight;
                    color.y += splat.color.y * weight;
                    color.z += splat.color.z * weight;
                }
                transmittance = remaining;
                last = start - range.x + i + 1;
                if constexpr (Record) {
                    bits |= 1u << (i - base);
                }
            }
            if constexpr (Record) {
                // A terminated pixel still participates in this warp reduction.
                bits = warp_union(bits);
                if (lane % 32 == 0) {
                    coverage[coverage_index(
                        tile, range.x, start - range.x + base, warp)] = bits;
                }
            }
        }
        start += length;
    }

    if (inside) {
        const int64_t plane = static_cast<int64_t>(width) * height;
        const int64_t pixel = static_cast<int64_t>(y) * width + x;
        if constexpr (!std::is_same_v<Output, ReplayOutput>) {
            if (output.alpha) output.alpha[pixel] = 1.0F - transmittance;
            if constexpr (depth) {
                if (output.accumulated) output.accumulated[pixel] = weighted_z;
                if (output.expected) {
                    output.expected[pixel] =
                        weight_sum > 0.0F ? weighted_z / weight_sum : 0.0F;
                }
                if (output.median) output.median[pixel] = median;
            }
        } else if (output.final_T) {
            output.final_T[pixel] = transmittance;
            output.n_contrib[pixel] = last;
        }
        if constexpr (RGB) {
            image[pixel] = color.x + transmittance * background.x;
            image[pixel + plane] = color.y + transmittance * background.y;
            image[pixel + 2 * plane] = color.z + transmittance * background.z;
        }
    }
}

struct CompositeGradients {
    const int* index;
    const float* maps;
    float* scores;
    float* stats;
    float2* means2d;
    float4* conic_opacity;  // derivatives of the packed (a, b, c, opacity)
    float* rgb;
};

using Density = RasterBackward::Density;

template<bool Reduce,
         int Side,
         bool Covered = false,
         Density Stats = Density::Full>
__global__ void composite_backward(int width,
                                   int height,
                                   int grid_x,
                                   float3 background,
                                   const int2* ranges,
                                   const int* points,
                                   const float2* centers,
                                   const float4* conic_opacity,
                                   const float* rgb,
                                   const float* final_T,
                                   const int* n_contrib,
                                   const float* image_grad,
                                   CompositeGradients grads,
                                   const unsigned* coverage) {
    constexpr int batch_size = Side * Side;
    constexpr int divisions = kTileSize / Side;
    constexpr unsigned full_warp = 0xffffffffu;
    __shared__ Splat batch[batch_size];
    __shared__ int ids[batch_size];
    // Keep the same grid shape. Issue the four quadrants of each heavy
    // tile consecutively rather than leaving three for later waves.
    constexpr int parts = divisions * divisions;
    const int64_t task = int64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const int tile = Covered ? coverage[task / parts] : blockIdx.x;
    const int part = Covered ? int(task % parts) : int(blockIdx.y);
    const int x =
        (tile % grid_x) * kTileSize + (part % divisions) * Side + threadIdx.x;
    const int y =
        (tile / grid_x) * kTileSize + (part / divisions) * Side + threadIdx.y;
    const int lane = threadIdx.y * Side + threadIdx.x;
    const int2 range = ranges[tile];
    int last = 0;
    float transmittance = 1.0F;
    float2 pixel_scores{};
    float3 pixel_grad = make_float3(0, 0, 0);
    if (x < width && y < height) {
        const int64_t plane = static_cast<int64_t>(width) * height;
        const int64_t pixel = static_cast<int64_t>(y) * width + x;
        if constexpr (Stats == Density::Mrnf)
            pixel_scores =
                make_float2(grads.maps[pixel], grads.maps[pixel + plane]);
        last = n_contrib[pixel];
        transmittance = final_T[pixel];
        pixel_grad = make_float3(image_grad[pixel],
                                 image_grad[pixel + plane],
                                 image_grad[pixel + 2 * plane]);
    }

    // Replay in independent warp batches. No lane may exit early, even
    // outside the image, because the shared loads and reductions need it.
    static_assert(!Covered || (Side == 8 && Reduce));
    static_assert(Stats != Density::Mrnf || Covered);
    constexpr int warp_size = 32;
    const int slot = lane % warp_size;
    const int warp_base = lane - slot;
    int replay_end = last;
#if __CUDA_ARCH__ >= 800
    replay_end = __reduce_max_sync(full_warp, last);
#else
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        replay_end =
            max(replay_end, __shfl_xor_sync(full_warp, replay_end, step));
    }
#endif
    const WarpOutput output(slot,
                            grads.rgb,
                            reinterpret_cast<float*>(grads.means2d),
                            reinterpret_cast<float*>(grads.conic_opacity),
                            Stats == Density::Mrnf ? grads.scores : nullptr,
                            grads.stats);
    // Suffix color contracted with the pixel gradient. Starting it at the
    // background accounts for the dependence of final_T on each alpha.
    float suffix = dot(background, pixel_grad);
    for (int end = replay_end; end > 0;) {
        const int start = (end - 1) & ~(warp_size - 1);
        unsigned bits;
        if constexpr (Covered) {
            // Each 8x8 subtile has two warps. Convert its quadrant and
            // local warp number to the forward tile's row-major 8x4 index.
            const int warp = (part / 2) * 4 + (lane / 32) * 2 + part % 2;
            bits = coverage[coverage_index(tile, range.x, start, warp)];
        } else {
            bits = full_warp >> (warp_size - (end - start));
        }
        end = start;
        if (!bits) {
            continue;
        }
        __syncwarp();
        if (bits & (1u << slot)) {
            const int id = points[range.x + start + slot];
            ids[lane] = grads.index ? grads.index[id] : id;
            batch[lane] = load_splat(id, centers, conic_opacity, rgb);
        }
        __syncwarp();
        while (bits) {
            // Most significant set bit first preserves back-to-front order.
            const int offset = 31 - __clz(bits);
            bits ^= 1u << offset;
            const int position = start + offset;
            const int lane_index = warp_base + offset;
            const int64_t id = ids[lane_index];
            const Splat splat = batch[lane_index];
            const float4 conic = splat.conic_opacity;
            const float2 delta =
                make_float2(static_cast<float>(x) + 0.5F - splat.center.x,
                            static_cast<float>(y) + 0.5F - splat.center.y);
            const float g = gaussian_weight(delta, conic);
            const float opacity = conic.w * g;
            const bool active = position < last && opacity >= kMinAlpha;
            if constexpr (Reduce && !Covered) {
                if (!__any_sync(full_warp, active)) {
                    continue;
                }
            } else if constexpr (!Reduce) {
                if (!active) {
                    continue;
                }
            }

            float values[9] = {};
            float mass = 0.F, error = 0.F, edge = 0.F;
            if (active) {
                const float alpha = fminf(kMaxAlpha, opacity);
                transmittance /= 1.0F - alpha;
                const float weight = transmittance * alpha;
                const float color = dot(splat.color, pixel_grad);
                const float d_alpha = transmittance * (color - suffix);
                suffix = alpha * color + (1.0F - alpha) * suffix;
                // Straight-through gradient at the alpha cap.
                const float d_power = opacity * d_alpha;
                const float dx = delta.x;
                const float dy = delta.y;
                values[0] = weight * pixel_grad.x;
                values[1] = weight * pixel_grad.y;
                values[2] = weight * pixel_grad.z;
                values[3] = d_power * (conic.x * dx + conic.y * dy);
                values[4] = d_power * (conic.y * dx + conic.z * dy);
                values[5] = -0.5F * dx * dx * d_power;
                values[6] = -dx * dy * d_power;
                values[7] = -0.5F * dy * dy * d_power;
                values[8] = g * d_alpha;
                if constexpr (Stats == Density::Mrnf) {
                    mass = weight;
                    error = weight * pixel_scores.x;
                    edge = weight * pixel_scores.y;
                } else if (Stats == Density::Full && grads.maps) {
                    const int64_t p = int64_t(y) * width + x;
                    atomicAdd(grads.scores + 2 * id, weight * grads.maps[p]);
                    atomicAdd(grads.scores + 2 * id + 1,
                              weight * grads.maps[p + int64_t(width) * height]);
                }
                if (Stats == Density::Full && grads.stats) {
                    auto* row = grads.stats + 5 * id;
                    atomicAdd(row, fabsf(values[3]));
                    atomicAdd(row + 1, fabsf(values[4]));
                    atomicAdd(row + 2, 1.F);
                    atomicAdd(row + 3, weight);
                    // All blend weights are positive IEEE floats.
                    atomicMax(reinterpret_cast<unsigned*>(row + 4),
                              __float_as_uint(weight));
                }
            }
            if constexpr (Reduce) {
                accumulate_warp_gradients<Stats == Density::Mrnf>(
                    slot, values, output, id, mass, error, edge, grads.stats);
                continue;
            }
            atomicAdd(grads.rgb + 3 * id, values[0]);
            atomicAdd(grads.rgb + 3 * id + 1, values[1]);
            atomicAdd(grads.rgb + 3 * id + 2, values[2]);
            atomicAdd(&grads.means2d[id].x, values[3]);
            atomicAdd(&grads.means2d[id].y, values[4]);
            atomicAdd(&grads.conic_opacity[id].x, values[5]);
            atomicAdd(&grads.conic_opacity[id].y, values[6]);
            atomicAdd(&grads.conic_opacity[id].z, values[7]);
            atomicAdd(&grads.conic_opacity[id].w, values[8]);
        }
    }
}

__device__ float3 screen_covariance_backward(const CameraArgs& cam,
                                             float3 t,
                                             const ScreenJacobian& jacobian,
                                             const float* cov3d,
                                             float4 conic,
                                             float4 conic_grad,
                                             float4 mip,
                                             float (&cov3d_grad)[3][3]) {
    const float sigma[3][3] = {{cov3d[0], cov3d[1], cov3d[2]},
                               {cov3d[1], cov3d[3], cov3d[4]},
                               {cov3d[2], cov3d[4], cov3d[5]}};
    // For Q = C^-1, dC = -Q * dQ * Q. Split the packed xy derivative
    // evenly between the two off-diagonal entries in the matrix gradient.
    const float b = 0.5F * conic_grad.y;
    const float qg00 = conic.x * conic_grad.x + conic.y * b;
    const float qg01 = conic.x * b + conic.y * conic_grad.z;
    const float qg10 = conic.y * conic_grad.x + conic.z * b;
    const float qg11 = conic.y * b + conic.z * conic_grad.z;
    const float d_log_rho = conic.w * conic_grad.w;
    const float g00 = -(qg00 * conic.x + qg01 * conic.y) + d_log_rho * mip.x;
    const float g01 = -(qg00 * conic.y + qg01 * conic.z) + d_log_rho * mip.y;
    const float g11 = -(qg10 * conic.y + qg11 * conic.z) + d_log_rho * mip.z;

    // With A = J * W, C = A * Sigma * A^T + variance I.
    // dSigma = A^T * dC * A, dA = 2 * dC * A * Sigma, dJ = dA * W^T.
    float a[2][3];
    for (int k = 0; k < 3; ++k) {
        a[0][k] = jacobian.x * cam.view[k] + jacobian.xz * cam.view[6 + k];
        a[1][k] = jacobian.y * cam.view[3 + k] + jacobian.yz * cam.view[6 + k];
    }
    float da[2][3];
    for (int k = 0; k < 3; ++k) {
        const float ga0 = g00 * a[0][k] + g01 * a[1][k];
        const float ga1 = g01 * a[0][k] + g11 * a[1][k];
        for (int l = 0; l < 3; ++l) {
            cov3d_grad[k][l] = ga0 * a[0][l] + ga1 * a[1][l];
        }

        float as0 = 0.0F;
        float as1 = 0.0F;
        for (int l = 0; l < 3; ++l) {
            as0 += a[0][l] * sigma[l][k];
            as1 += a[1][l] * sigma[l][k];
        }
        da[0][k] = 2.0F * (g00 * as0 + g01 * as1);
        da[1][k] = 2.0F * (g01 * as0 + g11 * as1);
    }
    float jx_grad = 0.0F;
    float jxz_grad = 0.0F;
    float jy_grad = 0.0F;
    float jyz_grad = 0.0F;
    for (int k = 0; k < 3; ++k) {
        jx_grad += da[0][k] * cam.view[k];
        jxz_grad += da[0][k] * cam.view[6 + k];
        jy_grad += da[1][k] * cam.view[3 + k];
        jyz_grad += da[1][k] * cam.view[6 + k];
    }

    // Inside the FOV limits J_xz varies as x/z^2. Beyond the limits
    // it varies as 1/z, so only the lateral derivative vanishes.
    const float dx = jacobian.clamped_x ? 0.0F : -jacobian.x * jxz_grad / t.z;
    const float dy = jacobian.clamped_y ? 0.0F : -jacobian.y * jyz_grad / t.z;
    const float dz =
        -(jacobian.x * jx_grad + jacobian.y * jy_grad +
          (jacobian.clamped_x ? 1.0F : 2.0F) * jacobian.xz * jxz_grad +
          (jacobian.clamped_y ? 1.0F : 2.0F) * jacobian.yz * jyz_grad) /
        t.z;
    return make_float3(dx, dy, dz);
}

__device__ void world_covariance_backward(const float (&sigma_grad)[3][3],
                                          float scale_modifier,
                                          const float* log_scales,
                                          const float* rotations,
                                          float* log_scales_grad,
                                          float* rotations_grad) {
    float s2[3];
    squared_scales(log_scales, scale_modifier, s2);
    float q[4];
    const float norm = common::normalize_quaternion(rotations, q);
    float rot[3][3];
    common::quaternion_matrix(q, rot);

    // Sigma = R * diag(s^2) * R^T. Its gradient is symmetric.
    float dr[3][3];
    for (int k = 0; k < 3; ++k) {
        float d_s2 = 0.0F;
        for (int i = 0; i < 3; ++i) {
            float gr = 0.0F;
            for (int j = 0; j < 3; ++j) {
                gr += sigma_grad[i][j] * rot[j][k];
            }
            dr[i][k] = 2.0F * s2[k] * gr;
            d_s2 += rot[i][k] * gr;
        }
        log_scales_grad[k] = 2.0F * s2[k] * d_s2;
    }

    const float w = q[0];
    const float x = q[1];
    const float y = q[2];
    const float z = q[3];
    const float xy = dr[0][1] + dr[1][0];
    const float xz = dr[0][2] + dr[2][0];
    const float yz = dr[1][2] + dr[2][1];
    const float wx = dr[2][1] - dr[1][2];
    const float wy = dr[0][2] - dr[2][0];
    const float wz = dr[1][0] - dr[0][1];
    const float dq[4] = {
        2.0F * (x * wx + y * wy + z * wz),
        2.0F * (w * wx + y * xy + z * xz - 2.0F * x * (dr[1][1] + dr[2][2])),
        2.0F * (w * wy + x * xy + z * yz - 2.0F * y * (dr[0][0] + dr[2][2])),
        2.0F * (w * wz + x * xz + y * yz - 2.0F * z * (dr[0][0] + dr[1][1])),
    };
    // Apply the quaternion normalization Jacobian (I - q*q^T)/norm.
    const float radial =
        q[0] * dq[0] + q[1] * dq[1] + q[2] * dq[2] + q[3] * dq[3];
    for (int k = 0; k < 4; ++k) {
        rotations_grad[k] = (dq[k] - q[k] * radial) / norm;
    }
}

__device__ float3 sh_backward(int rest_width,
                              float3 direction,
                              float length,
                              const float* rgb_grad,
                              const float* sh_rest,
                              float* sh_dc_grad,
                              float* sh_rest_grad,
                              float* factors,
                              float* tile = nullptr) {
    float basis[16];
    common::SHGradient basis_grad[16];
    common::sh_basis(direction.x, direction.y, direction.z, basis, basis_grad);
    // The fused kernel reuses rgb_grad for sh_dc_grad.
    const float dcolor[3] = {rgb_grad[0], rgb_grad[1], rgb_grad[2]};
    for (int c = 0; c < 3; ++c) {
        sh_dc_grad[c] = basis[0] * dcolor[c];
    }

    if (tile) {
        for (int c = 0; c < 3; ++c) tile[c] = dcolor[c];
        for (int k = 0; k < 15; ++k) tile[k + 3] = basis[k + 1];
    }
    if (factors) {
        for (int c = 0; c < 3; ++c) {
            factors[c] = dcolor[c];
        }
        factors[3] = direction.x;
        factors[4] = direction.y;
        factors[5] = direction.z;
    }

    float3 dir_grad = make_float3(0, 0, 0);
    for (int k = 0; k < rest_width; ++k) {
        float d_basis = 0.0F;
        for (int c = 0; c < 3; ++c) {
            d_basis += sh_rest[3 * k + c] * dcolor[c];
            if (sh_rest_grad) {
                sh_rest_grad[3 * k + c] = basis[k + 1] * dcolor[c];
            }
        }
        dir_grad.x += d_basis * basis_grad[k + 1].x;
        dir_grad.y += d_basis * basis_grad[k + 1].y;
        dir_grad.z += d_basis * basis_grad[k + 1].z;
    }
    if (!(length > 0.0F)) {
        return make_float3(0, 0, 0);
    }
    const float radial = dot(direction, dir_grad);
    return make_float3((dir_grad.x - direction.x * radial) / length,
                       (dir_grad.y - direction.y * radial) / length,
                       (dir_grad.z - direction.z * radial) / length);
}

struct ParameterGradients {
    float* means;
    float* log_scales;
    float* rotations;
    float* opacity_logits;
    float* sh_dc;
    float* sh_rest;
    float* factors;
};

__device__ float3 geometry_backward(int64_t idx,
                                    int64_t row,
                                    float scale_modifier,
                                    const CameraArgs& cam,
                                    const float* means,
                                    const float* log_scales,
                                    const float* rotations,
                                    const float* cov3d,
                                    const float4* conic_opacity,
                                    const float4* mip_state,
                                    const CompositeGradients& screen_grads,
                                    float* scales_grad,
                                    float* rotations_grad,
                                    float& opacity_grad) {
    const float4 conic = conic_opacity[idx];
    // Tight culling may reject every tile even with a positive radius.
    const float4 conic_grad =
        row < 0 ? make_float4(0, 0, 0, 0) : screen_grads.conic_opacity[row];
    const float4 mip =
        mip_state ? mip_state[idx] : make_float4(0, 0, 0, conic.w);
    opacity_grad = conic_grad.w * conic.w * (1.0F - mip.w);

    const float* mean = means + 3 * idx;
    const float3 t = camera_point(cam, mean[0], mean[1], mean[2]);
    const ScreenJacobian jacobian = screen_jacobian(cam, t);
    float sigma_grad[3][3];
    float3 dt = screen_covariance_backward(
        cam, t, jacobian, cov3d + 6 * idx, conic, conic_grad, mip, sigma_grad);
    world_covariance_backward(sigma_grad,
                              scale_modifier,
                              log_scales + 3 * idx,
                              rotations + 4 * idx,
                              scales_grad,
                              rotations_grad);

    // Projected centers use the unclamped pinhole projection in pixel units.
    const float2 d_center =
        row < 0 ? make_float2(0, 0) : screen_grads.means2d[row];
    const float dx = jacobian.x * d_center.x;
    const float dy = jacobian.y * d_center.y;
    dt.x += dx;
    dt.y += dy;
    // Fix which product is rounded first. Otherwise the fused and staged
    // kernels can contract opposite terms and diverge in the Adam moments.
    dt.z -= __fmaf_rn(dx, t.x, __fmul_rn(dy, t.y)) / t.z;
    return dt;
}

__device__ void color_gradient(int64_t idx,
                               int64_t row,
                               const float* gradient,
                               const bool* clamped,
                               bool recover_color,
                               float* rgb) {
    if (row >= 0) {
        for (int k = 0; k < 3; ++k) {
            // Apply the same rule before both SH paths. MRNF lets a negative
            // channel recover only when gradient descent would brighten it.
            const float g = gradient[3 * row + k];
            if (!clamped[3 * idx + k] || (recover_color && g < 0.F)) rgb[k] = g;
        }
    }
}

template<bool Deferred>
__global__ void preprocess_backward(int count,
                                    int rest_width,
                                    int64_t rest_stride,
                                    float scale_modifier,
                                    CameraArgs cam,
                                    const float* means,
                                    const float* log_scales,
                                    const float* rotations,
                                    const float* sh_rest,
                                    const int* radii,
                                    const float* cov3d,
                                    const float4* conic_opacity,
                                    const float4* mip_state,
                                    const bool* clamped,
                                    CompositeGradients screen_grads,
                                    ParameterGradients grads,
                                    bool recover_color) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count || radii[idx] == 0) return;
    const int64_t row = screen_grads.index ? screen_grads.index[idx] : idx;
    const auto dt = geometry_backward(idx,
                                      row,
                                      scale_modifier,
                                      cam,
                                      means,
                                      log_scales,
                                      rotations,
                                      cov3d,
                                      conic_opacity,
                                      mip_state,
                                      screen_grads,
                                      grads.log_scales + 3 * idx,
                                      grads.rotations + 4 * idx,
                                      grads.opacity_logits[idx]);
    // Keep the full derivative in registers on the ordinary path.
    // Deferred SH adds its derivative to this rounded geometry later.
    float3 sh_mean_grad{};
    float rgb[3]{};
    color_gradient(idx, row, screen_grads.rgb, clamped, recover_color, rgb);
    if constexpr (Deferred) {
        for (int k = 0; k < 3; ++k) grads.sh_dc[3 * idx + k] = rgb[k];
    } else {
        const float* mean = means + 3 * idx;
        float3 direction;
        const float length =
            view_direction(cam, mean[0], mean[1], mean[2], direction);
        // Input rows can include inactive coefficients. Gradients are compact.
        const int64_t grad_offset = 3 * idx * rest_width;
        sh_mean_grad =
            sh_backward(rest_width,
                        direction,
                        length,
                        rgb,
                        rest_width == 0 ? nullptr : sh_rest + idx * rest_stride,
                        grads.sh_dc + 3 * idx,
                        grads.sh_rest ? grads.sh_rest + grad_offset : nullptr,
                        grads.factors ? grads.factors + 6 * idx : nullptr);
    }
    const auto geometric = [&](int c) {
        return cam.view[c] * dt.x + cam.view[3 + c] * dt.y +
               cam.view[6 + c] * dt.z;
    };
    grads.means[3 * idx] =
        Deferred ? geometric(0) : geometric(0) + sh_mean_grad.x;
    grads.means[3 * idx + 1] =
        Deferred ? geometric(1) : geometric(1) + sh_mean_grad.y;
    grads.means[3 * idx + 2] =
        Deferred ? geometric(2) : geometric(2) + sh_mean_grad.z;
}

struct AdamGroup {
    float *parameter, *first, *second;
    common::AdamStep step;

    template<int Width>
    __device__ void update(int64_t row, const float (&grad)[Width]) const {
        if (step.step_size == 0.F) return;
#pragma unroll
        for (int c = 0; c < Width; ++c) {
            const auto i = row * Width + c;
            float m = first[i], v = second[i];
            parameter[i] =
                common::adam_update(parameter[i], m, v, grad[c], step, 1e-15F);
            first[i] = m;
            second[i] = v;
        }
    }
};

// Each row owns its inputs and both moments. Even a culled row takes the
// full zero-gradient step, including the residual parameter displacement.
__global__ void geometry_adam(int count,
                              float scale_modifier,
                              CameraArgs cam,
                              const int* radii,
                              const float* cov3d,
                              const float4* conic_opacity,
                              const float4* mip_state,
                              CompositeGradients screen,
                              const float* direction_grad,
                              AdamGroup means,
                              AdamGroup scales,
                              AdamGroup rotations,
                              AdamGroup opacity,
                              AdamGroup dc,
                              LogScalePrior prior) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float dm[3]{}, ds[3]{}, dr[4]{}, dop[1]{}, color[3]{};
    if (radii[idx]) {
        const int64_t row = screen.index[idx];
        const auto dt = geometry_backward(idx,
                                          row,
                                          scale_modifier,
                                          cam,
                                          means.parameter,
                                          scales.parameter,
                                          rotations.parameter,
                                          cov3d,
                                          conic_opacity,
                                          mip_state,
                                          screen,
                                          ds,
                                          dr,
                                          dop[0]);
        for (int c = 0; c < 3; ++c) {
            const float g = cam.view[c] * dt.x + cam.view[3 + c] * dt.y +
                            cam.view[6 + c] * dt.z;
            // Preserve the FP32 rounding at the old gradient store.
            dm[c] = __fadd_rn(g, direction_grad[3 * idx + c]);
            if (row >= 0) color[c] = screen.rgb[3 * row + c];
        }
    }
    if (prior.radius) {
        log_radius(scales.parameter + 3 * idx, prior, ds);
    } else if (prior.coefficient > 0.F) {
        for (int c = 0; c < 3; ++c)
            if (scales.parameter[3 * idx + c] > prior.floor)
                ds[c] += prior.coefficient;
    }
    means.update(idx, dm);
    scales.update(idx, ds);
    rotations.update(idx, dr);
    opacity.update(idx, dop);
    dc.update(idx, color);
}

// Each block owns 32 complete degree-three rows. One warp computes
// direction derivatives in coefficient order. The full block streams
// parameters and moments in storage order, including invisible rows.
constexpr int kRows = 32;
constexpr int kShThreads = 128;
struct Replay {
    bool flush_hidden;
    uint8_t* pending;
    uint64_t iteration;
    common::AdamStep previous[kReplayInterval];
};

Replay history(CompactSH& compact) {
    Replay replay{};
    if (!compact.pending.defined()) return replay;
    replay.flush_hidden = compact.flush_hidden;
    replay.pending = compact.pending.data_ptr<uint8_t>();
    replay.iteration = compact.iteration;
    for (uint64_t age = 0; age < kReplayInterval && age < compact.iteration;
         ++age) {
        auto it = compact.iteration - age;
        auto rate = training_schedule(*compact.options, it, 3).rates[kShRest];
        replay.previous[age] = common::adam_step(rate, it);
    }
    return replay;
}

// Replay before evaluating color. An explicit flush also includes hidden
// rows, so a topology change never reassigns pending work to a child.
// Keep optional clamp writes out of the training kernel's control flow.
// Image-only rendering always receives a fully flushed model.
enum class ColorPass { Train, ImageOnly, Flush };
// Dynamic indexing of the previous steps must not copy the entire
// replay history to each thread's stack on devices with grid constants.
#if defined(__grid_constant__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define ZSPLAT_GRID_CONSTANT __grid_constant__
#else
#define ZSPLAT_GRID_CONSTANT
#endif
template<ColorPass Pass>
__global__ void color_kernel(int count,
                             CameraArgs cam,
                             const float* means,
                             const float* dc,
                             const int* radii,
                             float* rgb,
                             bool* clamped,
                             CompactBuffers buffers,
                             const ZSPLAT_GRID_CONSTANT Replay replay) {
    constexpr bool flush = Pass == ColorPass::Flush;
    constexpr bool image_only = Pass == ColorPass::ImageOnly;
    __shared__ float values[kRows * 45];
    __shared__ int ages[kRows];
    const int lane = threadIdx.x;
    const int64_t start = blockIdx.x * kRows;
    const int rows = min(kRows, count - int(start));
    if (lane < rows) {
        const auto idx = start + lane;
        const int age = !image_only && replay.pending ? replay.pending[idx] : 0;
        const bool skip =
            !flush && !radii[idx] && !(replay.flush_hidden && age);
        ages[lane] = skip ? -1 : age;
    }
    // Spatially adjacent rows are often culled together. The barrier
    // also publishes ages before other warps read them.
    if (!__syncthreads_or(lane < rows && ages[lane] >= 0)) return;
    for (int j = lane; j < rows * 45; j += blockDim.x) {
        const int age = ages[j / 45];
        if (age < 0 || (flush && !age)) continue;
        const auto i = start * 45 + j;
        float value = __half2float(buffers.sh[i]);
        if (!image_only && age)
            value = buffers.update(
                i, value, 0.F, replay.previous, replay.iteration, age - 1);
        if constexpr (!flush) values[j] = value;
    }
    __syncthreads();
    if (lane >= rows || ages[lane] < 0) return;
    const int64_t idx = start + lane;
    if (!image_only && ages[lane]) replay.pending[idx] = 0;
    if constexpr (!flush) {
        if (!image_only && replay.flush_hidden && !radii[idx]) return;
        auto p = means + idx * 3;
        float3 dir;
        view_direction(cam, p[0], p[1], p[2], dir);
        float basis[16];
        common::sh_basis(dir.x, dir.y, dir.z, basis);
        for (int c = 0; c < 3; ++c) {
            float color = basis[0] * dc[idx * 3 + c];
            for (int k = 1; k < 16; ++k)
                color += basis[k] * values[lane * 45 + 3 * (k - 1) + c];
            color += .5F;
            if constexpr (!image_only) clamped[idx * 3 + c] = color < 0;
            rgb[idx * 3 + c] = color < 0 ? 0 : color;
        }
    }
}

#undef ZSPLAT_GRID_CONSTANT

template<bool Compact, bool Geometry = false>
__global__ void fused_sh(int count,
                         CameraArgs cam,
                         const float* means,
                         const int* radii,
                         float* dc,
                         float* means_grad,
                         float* sh,
                         float* first,
                         float* second,
                         common::AdamStep step,
                         CompactBuffers buffers,
                         uint64_t iteration,
                         uint8_t* pending,
                         const int* index,
                         const bool* clamped) {
    // Preserve the old coefficients for both the dot products and Adam.
    __shared__ float old[kRows * 45];
    __shared__ float tile[kRows][18];
    __shared__ unsigned visible;
    const int lane = threadIdx.x;
    const int64_t start = blockIdx.x * kRows;
    const int rows = min(kRows, count - int(start));
    // One warp builds a mask for all 45 coefficients of each row. Hidden
    // rows still advance their replay clock even if the whole block exits.
    static_assert(kRows == 32);
    if (lane < kRows) {
        const bool hit = lane < rows && radii[start + lane] != 0;
        const auto bits = __ballot_sync(kWarpMask, hit);
        if (lane == 0) visible = bits;
        if (pending && lane < rows && !hit) ++pending[start + lane];
    }
    __syncthreads();
    const unsigned update = pending ? visible : kWarpMask;
    if (!update) return;
    // Fused geometry uses FP32 moments and pairs with BF16 SH moments.
    if constexpr (Compact && Geometry) buffers.packed = false;
    for (int j = lane; j < rows * 45; j += blockDim.x) {
        if constexpr (Compact) {
            if (update & (1U << (j / 45)))
                old[j] = __half2float(buffers.sh[start * 45 + j]);
        } else
            old[j] = sh[start * 45 + j];
    }
    __syncthreads();
    if (lane < rows) {
        const int64_t idx = start + lane;
        if (visible & (1U << lane)) {
            const float* mean = means + 3 * idx;
            float3 direction;
            float length =
                view_direction(cam, mean[0], mean[1], mean[2], direction);
            // In the fused geometry path the screen RGB slot belongs to
            // this row alone and can become the DC gradient in place.
            const int64_t row = Geometry ? index[idx] : idx;
            float rgb[3]{};
            if constexpr (Geometry)
                color_gradient(idx, row, dc, clamped, true, rgb);
            float* color = Geometry ? rgb : dc + idx * 3;
            const auto grad = sh_backward(15,
                                          direction,
                                          length,
                                          color,
                                          old + lane * 45,
                                          color,
                                          nullptr,
                                          nullptr,
                                          tile[lane]);
            if constexpr (Geometry) {
                if (row >= 0)
                    for (int c = 0; c < 3; ++c) dc[3 * row + c] = rgb[c];
                means_grad[3 * idx] = grad.x;
                means_grad[3 * idx + 1] = grad.y;
                means_grad[3 * idx + 2] = grad.z;
            } else {
                means_grad[3 * idx] += grad.x;
                means_grad[3 * idx + 1] += grad.y;
                means_grad[3 * idx + 2] += grad.z;
            }
        } else if (!pending) {
            // Match the factored Adam path, including signed zero products.
            float basis[16];
            common::sh_basis(0.F, 0.F, 0.F, basis);
            for (int c = 0; c < 3; ++c) tile[lane][c] = 0.F;
            for (int k = 0; k < 15; ++k) tile[lane][k + 3] = basis[k + 1];
        }
    }
    // Consumers may belong to a different warp than the row owner.
    __syncthreads();
    for (int j = lane; j < rows * 45; j += blockDim.x) {
        const auto i = start * 45 + j;
        if (!(update & (1U << (j / 45)))) continue;
        const auto* row = tile[j / 45];
        float grad = __fmul_rn(row[3 + (j % 45) / 3], row[j % 3]);
        if constexpr (Compact) {
            buffers.update(i, old[j], grad, &step, iteration);
            continue;
        }
        float m = first[i], v = second[i];
        sh[i] = common::adam_update(old[j], m, v, grad, step);
        first[i] = m;
        second[i] = v;
    }
}

struct SamplingView {
    float3 rows[3];
    float3 translation;
    float fx, fy, cx, cy, width, height;
};

__global__ void sampling_kernel(int64_t count,
                                const float3* means,
                                const SamplingView* views,
                                int64_t n_views,
                                float* variance) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float3 point = means[idx];
    float best = CUDART_INF_F;
    for (int64_t i = 0; i < n_views; ++i) {
        const auto& view = views[i];
        const float z = dot(view.rows[2], point) + view.translation.z;
        if (!(z > kNearPlane)) continue;
        const float x = dot(view.rows[0], point) + view.translation.x;
        const float y = dot(view.rows[1], point) + view.translation.y;
        const float u = x * view.fx + z * view.cx;
        const float v = y * view.fy + z * view.cy;
        if (u >= 0 && v >= 0 && u < z * view.width && v < z * view.height)
            best = fminf(best, z / fmaxf(view.fx, view.fy));
    }
    variance[idx] = isfinite(best) ? 0.2F * best * best : 0;
}

}  // namespace

zt::Tensor smoothing_variance(const zt::Tensor& means,
                              const std::vector<Camera>& views) {
    const zt::CUDAScopedDevice guard(means.device());
    ZT_CHECK(means.size(0) <= std::numeric_limits<int>::max(),
             "smoothing cloud too large");
    std::vector<SamplingView> packed;
    packed.reserve(views.size());
    for (const auto& camera : views) {
        const auto r = pose_rotation_matrix(camera.pose());
        const auto& t = camera.pose().translation;
        const auto& k = camera.intrinsics_as<PinholeIntrinsics>();
        packed.push_back(
            {{{r[0], r[1], r[2]}, {r[3], r[4], r[5]}, {r[6], r[7], r[8]}},
             {t[0], t[1], t[2]},
             k.fx,
             k.fy,
             k.cx,
             k.cy,
             static_cast<float>(k.width),
             static_cast<float>(k.height)});
    }
    const auto bytes =
        static_cast<int64_t>(packed.size() * sizeof(SamplingView));
    const auto cameras =
        zt::from_blob(
            packed.data(), {bytes}, zt::TensorOptions().dtype(zt::kByte))
            .to(means.device());
    auto result = zt::empty({means.size(0), 1}, means.options());
    const auto points = means.contiguous();
    sampling_kernel<<<blocks_for(static_cast<int>(means.size(0))),
                      kBlockSize,
                      0,
                      zt::cuda::GetStream()>>>(
        means.size(0),
        static_cast<const float3*>(points.data_ptr()),
        static_cast<const SamplingView*>(cameras.data_ptr()),
        views.size(),
        result.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("zsplat sampling kernel launch");
    return result;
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
    const zt::CUDAScopedDevice guard(means.device());
    const int num = static_cast<int>(context.size);
    if (num == 0) {
        return;
    }

    const CameraArgs cam = camera_args(context);

    cudaStream_t stream = zt::cuda::GetStream();
    const bool balanced = context.options.stop_the_pop_binning &&
                          context.options.tight_tile_culling;
    if (request && request->profile == RasterProfile::ViewerGeometry) {
        auto viewer_kernel = balanced ? viewer_preprocess<true, true>
                                      : viewer_preprocess<false, true>;
        if (!request->rgb)
            viewer_kernel = balanced ? viewer_preprocess<true, false>
                                     : viewer_preprocess<false, false>;
        viewer_kernel<<<blocks_for(num), kBlockSize, 0, stream>>>(
            num,
            context.sh_degree,
            sh_rest.stride(0),
            context.options.scale_modifier,
            context.options.tight_tile_culling,
            cam,
            make_float2(static_cast<float>(context.camera.width),
                        static_cast<float>(context.camera.height)),
            make_float2(request->near_plane, request->far_plane),
            means.data_ptr<float>(),
            log_scales.data_ptr<float>(),
            rotations.data_ptr<float>(),
            opacity_logits.data_ptr<float>(),
            request->rgb ? sh_dc.data_ptr<float>() : nullptr,
            request->rgb && sh_rest.numel() ? sh_rest.data_ptr<float>()
                                            : nullptr,
            static_cast<float2*>(context.means2D.data_ptr()),
            context.depths.data_ptr<float>(),
            optical_z ? optical_z->data_ptr<float>() : nullptr,
            static_cast<float4*>(context.conic_opacity.data_ptr()),
            request->rgb ? context.rgb.data_ptr<float>() : nullptr,
            context.radii.data_ptr<int>(),
            context.tiles_touched.data_ptr<int64_t>());
        ZT_CUDA_GET_LAST_ERROR("zsplat viewer_preprocess kernel launch");
        return;
    }
    auto kernel = balanced ? preprocess_kernel<true> : preprocess_kernel<false>;
    if (!context.rgb.defined())
        kernel = balanced ? preprocess_kernel<true, false>
                          : preprocess_kernel<false, false>;
    kernel<<<blocks_for(num), kBlockSize, 0, stream>>>(
        num,
        context.sh_degree,
        sh_rest.stride(0),
        context.options.scale_modifier,
        context.options.tight_tile_culling,
        cam,
        static_cast<const float*>(means.data_ptr()),
        static_cast<const float*>(log_scales.data_ptr()),
        static_cast<const float*>(rotations.data_ptr()),
        static_cast<const float*>(opacity_logits.data_ptr()),
        static_cast<const float*>(sh_dc.data_ptr()),
        sh_rest.size(0) > 0 && sh_rest.size(1) > 0
            ? static_cast<const float*>(sh_rest.data_ptr())
            : nullptr,
        static_cast<float2*>(context.means2D.data_ptr()),
        static_cast<float*>(context.depths.data_ptr()),
        context.cov3D.defined() ? context.cov3D.data_ptr<float>() : nullptr,
        context.conic.defined() ? context.conic.data_ptr<float>() : nullptr,
        static_cast<float4*>(context.conic_opacity.data_ptr()),
        context.mip_state.defined()
            ? static_cast<float4*>(context.mip_state.data_ptr())
            : nullptr,
        context.rgb.defined() ? context.rgb.data_ptr<float>() : nullptr,
        context.clamped.defined() ? context.clamped.data_ptr<bool>() : nullptr,
        static_cast<int*>(context.radii.data_ptr()),
        context.tiles_touched.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("zsplat raster_preprocess kernel launch");
}

// Each sort runs on the training stream. Restart the cursor between
// sorts. Keep CUB's temporary storage aligned like a CUDA allocation.
struct SortScratch {
    explicit SortScratch(RasterWorkspace* work) {
        if (work) {
            data = static_cast<char*>(work->scratch.data_ptr());
            bytes = work->scratch.numel() * sizeof(float);
        }
    }
    void* take(int64_t count,
               size_t element_bytes,
               const zt::TensorOptions& options,
               zt::Tensor& fallback) {
        const size_t padded = (count * element_bytes + 255) & ~size_t(255);
        if (padded > bytes) {
            fallback = zt::empty({count}, options);
            return fallback.data_ptr();
        }
        auto* result = data;
        data += padded;
        bytes -= padded;
        return result;
    }
    char* data = nullptr;
    size_t bytes = 0;
};

template<typename Key>
void sort_tile_instances(RenderContext& context,
                         RasterProfile profile,
                         const zt::Tensor& offsets,
                         const int* depth_order,
                         int count,
                         int instances,
                         int end_bit,
                         cudaStream_t stream,
                         RasterWorkspace* work = nullptr) {
    const auto options = zt::TensorOptions().device(context.depths.device());
    constexpr auto key_type = sizeof(Key) == sizeof(uint64_t)   ? zt::kLong
                              : sizeof(Key) == sizeof(uint32_t) ? zt::kInt
                                                                : zt::kShort;
    SortScratch storage(work);
    zt::Tensor points, keys, sorted_keys;
    // With strip DSSIM the tile sort can exceed the shared scratch size.
    // Composite overwrites all pixels on this stream, including empty tiles.
    // Borrow its two scalar outputs for the inputs, then RGB for sorted keys
    // and CUB. Larger instance lists still use the normal fallbacks.
    const int64_t w = context.camera.width, h = context.camera.height;
    const bool borrow = work && sizeof(Key) <= sizeof(float) &&
                        instances <= w * h && work->scratch.numel() < 9 * w * h;
    int* point_data;
    Key* keys_ptr;
    if (borrow) {
        context.n_contrib = zt::empty({h, w}, options.dtype(zt::kInt));
        context.final_T = zt::empty({h, w}, options.dtype(zt::kFloat));
        point_data = context.n_contrib.data_ptr<int>();
        keys_ptr = static_cast<Key*>(context.final_T.data_ptr());
        work->sort_image = zt::empty({3, h, w}, options.dtype(zt::kFloat));
        storage.data = static_cast<char*>(work->sort_image.data_ptr());
        storage.bytes = work->sort_image.nbytes();
    } else {
        point_data = static_cast<int*>(storage.take(
            instances, sizeof(int), options.dtype(zt::kInt), points));
        keys_ptr = static_cast<Key*>(storage.take(
            instances, sizeof(Key), options.dtype(key_type), keys));
    }
    auto* sorted_keys_ptr = static_cast<Key*>(storage.take(
        instances, sizeof(Key), options.dtype(key_type), sorted_keys));
    if (borrow && storage.bytes < static_cast<size_t>(work->scratch.nbytes()))
        storage = SortScratch(work);
    const bool balanced = context.options.stop_the_pop_binning &&
                          context.options.tight_tile_culling;
    auto kernel =
        balanced ? emit_instances<Key, true> : emit_instances<Key, false>;
    if (profile == RasterProfile::ViewerGeometry)
        kernel = balanced ? emit_instances<Key, true, true>
                          : emit_instances<Key, false, true>;
    kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
        count,
        static_cast<int>(context.tile_grid_x),
        static_cast<int>(context.tile_grid_y),
        context.options.tight_tile_culling,
        static_cast<const float2*>(context.means2D.data_ptr()),
        static_cast<const float4*>(context.conic_opacity.data_ptr()),
        context.depths.data_ptr<float>(),
        context.radii.data_ptr<int>(),
        depth_order,
        offsets.data_ptr<int64_t>(),
        keys_ptr,
        point_data);
    ZT_CUDA_GET_LAST_ERROR("zsplat emit_instances kernel launch");

    stable_radix_sort(options,
                      keys_ptr,
                      sorted_keys_ptr,
                      point_data,
                      context.point_list.data_ptr<int>(),
                      instances,
                      end_bit,
                      stream,
                      storage.data,
                      storage.bytes);
    identify_tile_ranges<<<blocks_for(instances), kBlockSize, 0, stream>>>(
        instances,
        sorted_keys_ptr,
        static_cast<int2*>(context.tile_ranges.data_ptr()));
    ZT_CUDA_GET_LAST_ERROR("zsplat identify_tile_ranges kernel launch");
}

__global__ void invert_visible(int n, const int* ids, int* index) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) index[ids[i]] = i;
}

void bin_and_sort(RenderContext& context,
                  RasterWorkspace* work,
                  RasterProfile profile) {
    const zt::CUDAScopedDevice guard(context.depths.device());
    if (work) *work = {};
    const int count = static_cast<int>(context.size);
    const int64_t tile_count = context.tile_grid_x * context.tile_grid_y;
    const auto options = zt::TensorOptions().device(context.depths.device());
    const auto index_options = options.dtype(zt::kInt);
    const auto long_options = options.dtype(zt::kLong);
    const auto stream = zt::cuda::GetStream();
    const bool two_stage = context.options.two_stage_tile_sort;
    context.point_offsets = context.tiles_touched.cumsum(0);

    int64_t instances = 0;
    int visible_count = 0;
    zt::Tensor visible_ids;
    if (count > 0 && two_stage) {
        visible_ids = zt::empty({count}, index_options);
        auto totals = zt::empty({2}, long_options);
        auto* totals_ptr = totals.data_ptr<int64_t>();
        ZT_CUDA_CHECK(cudaMemcpyAsync(
            totals_ptr,
            context.point_offsets.data_ptr<int64_t>() + count - 1,
            sizeof(int64_t),
            cudaMemcpyDeviceToDevice,
            stream));
        // Stable compaction maintains input order for equal-depth Gaussians.
        const ::cuda::counting_iterator<int> ids(0);
        const auto* flags = context.tiles_touched.data_ptr<int64_t>();
        size_t bytes = 0;
        ZT_CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr,
                                                 bytes,
                                                 ids,
                                                 flags,
                                                 visible_ids.data_ptr<int>(),
                                                 totals_ptr + 1,
                                                 count,
                                                 stream));
        auto scratch =
            zt::empty({static_cast<int64_t>(bytes)}, options.dtype(zt::kByte));
        ZT_CUDA_CHECK(cub::DeviceSelect::Flagged(scratch.data_ptr(),
                                                 bytes,
                                                 ids,
                                                 flags,
                                                 visible_ids.data_ptr<int>(),
                                                 totals_ptr + 1,
                                                 count,
                                                 stream));
        // Read both counts together at the original allocation sync point.
        const auto host_totals = totals.cpu();
        instances = host_totals.data_ptr<int64_t>()[0];
        visible_count = static_cast<int>(host_totals.data_ptr<int64_t>()[1]);
    } else if (count > 0) {
        instances =
            context.point_offsets.narrow(0, count - 1, 1).item<int64_t>();
    }

    ZT_CHECK(instances <= std::numeric_limits<int>::max(),
             "raster tile instance count exceeds the CUDA index limit: {}",
             instances);
    context.point_list = zt::empty({instances}, index_options);
    context.tile_ranges = zt::zeros({tile_count, 2}, index_options);
    if (instances == 0) {
        return;
    }

    const int num_instances = static_cast<int>(instances);
    int tile_bits = 0;
    for (int64_t max_tile = tile_count - 1; max_tile > 0; max_tile >>= 1) {
        ++tile_bits;
    }
    if (!two_stage) {
        sort_tile_instances<uint64_t>(context,
                                      profile,
                                      context.point_offsets,
                                      nullptr,
                                      count,
                                      num_instances,
                                      32 + tile_bits,
                                      stream);
        return;
    }

    if (work) {
        // Borrowed MRNF context only. These outputs have no more readers.
        context.point_offsets = {};
        context.conic = {};
        work->visible = visible_count;
        work->index = zt::empty({count}, index_options);
        auto* index = work->index.data_ptr<int>();
        ZT_CUDA_CHECK(
            cudaMemsetAsync(index, 0xff, sizeof(int) * count, stream));
        invert_visible<<<blocks_for(visible_count), kBlockSize, 0, stream>>>(
            visible_count, visible_ids.data_ptr<int>(), index);
        ZT_CUDA_GET_LAST_ERROR("invert visible rows");
        const int64_t pixels =
            int64_t(context.camera.width) * context.camera.height;
        work->scratch =
            zt::empty({RasterWorkspace::capacity(pixels, count, visible_count)},
                      options.dtype(zt::kFloat));
    }
    auto ordered_ids = zt::empty({visible_count}, index_options);

    {
        SortScratch storage(work);
        zt::Tensor depth_keys, sorted_depth;
        auto* keys_ptr = static_cast<uint32_t*>(storage.take(
            visible_count, sizeof(uint32_t), index_options, depth_keys));
        auto* sorted_ptr = static_cast<uint32_t*>(storage.take(
            visible_count, sizeof(uint32_t), index_options, sorted_depth));
        gather_depth_keys<<<blocks_for(visible_count), kBlockSize, 0, stream>>>(
            visible_count,
            visible_ids.data_ptr<int>(),
            context.depths.data_ptr<float>(),
            keys_ptr);
        ZT_CUDA_GET_LAST_ERROR("zsplat gather_depth_keys kernel launch");
        stable_radix_sort(options,
                          keys_ptr,
                          sorted_ptr,
                          visible_ids.data_ptr<int>(),
                          ordered_ids.data_ptr<int>(),
                          visible_count,
                          31,  // Positive finite depths share a zero sign bit.
                          stream,
                          storage.data,
                          storage.bytes);
    }
    visible_ids = {};
    auto counts = zt::empty({visible_count}, long_options);
    const auto* order = ordered_ids.data_ptr<int>();
    gather_tile_counts<<<blocks_for(visible_count), kBlockSize, 0, stream>>>(
        visible_count,
        order,
        context.tiles_touched.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("zsplat gather_tile_counts kernel launch");
    const auto offsets = counts.cumsum(0);
    counts = {};
    // Instances are emitted into depth-ordered ranges. Stability of the
    // tile-only sort keeps that order within each tile.
    const int end_bit = tile_bits == 0 ? 1 : tile_bits;
    if (tile_bits <= 16) {
        sort_tile_instances<uint16_t>(context,
                                      profile,
                                      offsets,
                                      order,
                                      visible_count,
                                      num_instances,
                                      end_bit,
                                      stream,
                                      work);
    } else {
        sort_tile_instances<uint32_t>(context,
                                      profile,
                                      offsets,
                                      order,
                                      visible_count,
                                      num_instances,
                                      end_bit,
                                      stream,
                                      work);
    }
}

// Only the tile permutation survives the sort. The not-yet-written
// warp masks provide at least eight words per tile for keys, ids and CUB.
static void schedule_tiles(const RenderContext& context,
                           zt::Tensor& coverage,
                           int tiles) {
    const auto stream = zt::cuda::GetStream();
    const int instances = static_cast<int>(context.point_list.numel());
    int* order = coverage.data_ptr<int>();
    if (tiles == 1) {
        ZT_CUDA_CHECK(cudaMemsetAsync(order, 0, sizeof(int), stream));
        return;
    }
    int* ids = order + tiles;
    auto* keys = reinterpret_cast<uint32_t*>(ids + tiles);
    auto* sorted = keys + tiles;
    tile_costs<<<blocks_for(tiles), kBlockSize, 0, stream>>>(
        tiles,
        instances,
        static_cast<const int2*>(context.tile_ranges.data_ptr()),
        keys,
        ids);
    ZT_CUDA_GET_LAST_ERROR("zsplat tile_costs kernel launch");
    int bits = 0;
    for (int n = instances; n; n >>= 1) ++bits;
    // Align the temporary storage to 256 bytes as for the instance sort.
    const auto offset = (4LL * tiles + 63) & ~63LL;
    const auto words = coverage.numel() - offset;
    stable_radix_sort(coverage.options(),
                      keys,
                      sorted,
                      ids,
                      order,
                      tiles,
                      bits,
                      stream,
                      words > 0 ? order + offset : nullptr,
                      words > 0 ? words * sizeof(int) : 0);
}

template<class Output>
void dispatch_composite(RenderContext& context,
                        zt::Tensor& image,
                        zt::Tensor& coverage,
                        Output output,
                        RasterProfile profile = RasterProfile::Training) {
    const zt::CUDAScopedDevice guard(context.means2D.device());
    const auto& background = context.options.background;
    const dim3 block(kTileSize, kTileSize);
    const auto tiles =
        static_cast<unsigned>(context.tile_grid_x * context.tile_grid_y);
    if (coverage.defined()) schedule_tiles(context, coverage, tiles);
    auto kernel = composite<false, Output>;
    if constexpr (!std::is_same_v<Output, ReplayOutput>) {
        if (profile == RasterProfile::ViewerGeometry) {
            kernel = image.defined() ? composite<false, Output, true, true>
                                     : composite<false, Output, false, true>;
        } else if (!image.defined())
            kernel = composite<false, Output, false>;
    } else if (coverage.defined()) {
        kernel = composite<true, Output>;
    }
    kernel<<<tiles, block, 0, zt::cuda::GetStream()>>>(
        static_cast<int>(context.camera.width),
        static_cast<int>(context.camera.height),
        static_cast<int>(context.tile_grid_x),
        make_float3(background[0], background[1], background[2]),
        static_cast<const int2*>(context.tile_ranges.data_ptr()),
        context.point_list.numel() == 0 ? nullptr
                                        : context.point_list.data_ptr<int>(),
        static_cast<const float2*>(context.means2D.data_ptr()),
        static_cast<const float4*>(context.conic_opacity.data_ptr()),
        context.rgb.defined() ? context.rgb.data_ptr<float>() : nullptr,
        image.defined() ? image.data_ptr<float>() : nullptr,
        output,
        coverage.defined() ? static_cast<unsigned*>(coverage.data_ptr())
                           : nullptr);
    ZT_CUDA_GET_LAST_ERROR("zsplat composite kernel launch");
}

void launch_composite(RenderContext& context,
                      zt::Tensor& image,
                      zt::Tensor& coverage) {
    const ReplayOutput replay{
        context.final_T.defined() ? context.final_T.data_ptr<float>() : nullptr,
        context.n_contrib.defined() ? context.n_contrib.data_ptr<int>()
                                    : nullptr};
    dispatch_composite(context, image, coverage, replay);
}

void launch_outputs(RenderContext& context,
                    RenderOutputs& outputs,
                    RasterProfile profile) {
    zt::Tensor coverage;
    if (context.depths.defined()) {
        const auto data = [](zt::Tensor& map) {
            return map.defined() ? map.data_ptr<float>() : nullptr;
        };
        const DepthOutput maps{context.depths.data_ptr<float>(),
                               data(outputs.alpha),
                               data(outputs.accumulated_depth),
                               data(outputs.expected_depth),
                               data(outputs.median_depth)};
        dispatch_composite(context, outputs.rgb, coverage, maps, profile);
        return;
    }
    dispatch_composite(
        context,
        outputs.rgb,
        coverage,
        MapOutput{outputs.alpha.defined() ? outputs.alpha.data_ptr<float>()
                                          : nullptr},
        profile);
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
                     Density density,
                     RasterBackward::Mode mode,
                     RasterWorkspace* work,
                     bool recover_color) {
    const zt::CUDAScopedDevice guard(means.device());
    const bool deferred = mode == RasterBackward::Mode::DeferredSH;
    const auto options =
        zt::TensorOptions().dtype(zt::kFloat).device(means.device());
    zt::Tensor conic_grad = work ? work->scratch.narrow(0, 0, 4 * work->visible)
                                 : zt::zeros({context.size, 4}, options);
    zt::Tensor rgb_grad =
        work ? work->scratch.narrow(0, 6 * work->visible, 3 * work->visible)
        : deferred ? grads.sh_dc
                   : zt::zeros({context.size, 3}, options);
    const CompositeGradients screen_grads{
        work ? work->index.data_ptr<int>() : nullptr,
        maps.defined() ? maps.data_ptr<float>() : nullptr,
        maps.defined() ? grads.density_scores.data_ptr<float>() : nullptr,
        grads.density_stats.defined() ? grads.density_stats.data_ptr<float>()
                                      : nullptr,
        static_cast<float2*>(grads.means2D.data_ptr()),
        static_cast<float4*>(conic_grad.data_ptr()),
        rgb_grad.data_ptr<float>()};
    const auto& background = context.options.background;
    const auto tiles =
        static_cast<unsigned>(context.tile_grid_x * context.tile_grid_y);
    const auto stream = zt::cuda::GetStream();
    const auto launch = [&](auto side_constant) {
        constexpr int side = decltype(side_constant)::value;
        constexpr int divisions = kTileSize / side;
        const dim3 grid(tiles, divisions * divisions);
        const dim3 block(side, side);
        auto kernel = context.options.warp_reduce_gradients
                          ? composite_backward<true, side>
                          : composite_backward<false, side>;
        if constexpr (side == 8) {
            if (context.options.warp_reduce_gradients && coverage.defined()) {
                if (density == Density::Mrnf)
                    kernel =
                        composite_backward<true, side, true, Density::Mrnf>;
                else if (density == Density::None)
                    kernel =
                        composite_backward<true, side, true, Density::None>;
                else
                    kernel = composite_backward<true, side, true>;
            }
        }
        kernel<<<grid, block, 0, stream>>>(
            static_cast<int>(context.camera.width),
            static_cast<int>(context.camera.height),
            static_cast<int>(context.tile_grid_x),
            make_float3(background[0], background[1], background[2]),
            static_cast<const int2*>(context.tile_ranges.data_ptr()),
            context.point_list.data_ptr<int>(),
            static_cast<const float2*>(context.means2D.data_ptr()),
            static_cast<const float4*>(context.conic_opacity.data_ptr()),
            context.rgb.data_ptr<float>(),
            context.final_T.data_ptr<float>(),
            context.n_contrib.data_ptr<int>(),
            image_grad.data_ptr<float>(),
            screen_grads,
            coverage.defined()
                ? static_cast<const unsigned*>(coverage.data_ptr())
                : nullptr);
    };
    if (context.options.split_backward_tiles) {
        launch(std::integral_constant<int, kTileSize / 2>{});
    } else {
        launch(std::integral_constant<int, kTileSize>{});
    }
    ZT_CUDA_GET_LAST_ERROR("zsplat composite_backward kernel launch");
    if (mode == RasterBackward::Mode::DeferredGeometry) return;

    const auto count = static_cast<int>(context.size);
    const auto rest_width = static_cast<int>(sh_rest.size(1));
    const ParameterGradients param_grads{
        grads.means.data_ptr<float>(),
        grads.log_scales.data_ptr<float>(),
        grads.rotations.data_ptr<float>(),
        grads.opacity_logits.data_ptr<float>(),
        grads.sh_dc.data_ptr<float>(),
        rest_width == 0 || sh_factors || deferred
            ? nullptr
            : grads.sh_rest.data_ptr<float>(),
        sh_factors ? sh_factors->data_ptr<float>() : nullptr};
    auto preprocess =
        deferred ? preprocess_backward<true> : preprocess_backward<false>;
    preprocess<<<blocks_for(count), kBlockSize, 0, stream>>>(
        count,
        rest_width,
        sh_rest.stride(0),
        context.options.scale_modifier,
        camera_args(context),
        means.data_ptr<float>(),
        log_scales.data_ptr<float>(),
        rotations.data_ptr<float>(),
        rest_width == 0 ? nullptr : sh_rest.data_ptr<float>(),
        context.radii.data_ptr<int>(),
        context.cov3D.data_ptr<float>(),
        static_cast<const float4*>(context.conic_opacity.data_ptr()),
        context.mip_state.defined()
            ? static_cast<const float4*>(context.mip_state.data_ptr())
            : nullptr,
        context.clamped.data_ptr<bool>(),
        screen_grads,
        param_grads,
        recover_color);
    ZT_CUDA_GET_LAST_ERROR("zsplat preprocess_backward kernel launch");
}

void flush_sh(CompactSH& compact) {
    const int count = int(compact.parameter.size(0));
    if (!count || !compact.pending.defined()) return;
    const zt::CUDAScopedDevice guard(compact.parameter.device());
    color_kernel<ColorPass::Flush>
        <<<1 + (count - 1) / kRows, kShThreads, 0, zt::cuda::GetStream()>>>(
            count,
            CameraArgs{},
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            compact_buffers(compact.parameter, compact.first, compact.second),
            history(compact));
    ZT_CUDA_GET_LAST_ERROR("flush sparse SH");
}

void compact_color(CompactSH& compact,
                   const GaussianCloud& cloud,
                   RenderContext& context) {
    const zt::CUDAScopedDevice guard(compact.parameter.device());
    context.sh_degree = 3;
    const int count = int(context.size);
    if (!count) return;
    ZT_CHECK(compact.parameter.numel() == context.size * 45 &&
                 cloud.means().is_contiguous() && cloud.sh_dc().is_contiguous(),
             "invalid compact color layout");
    auto* clamped =
        context.clamped.defined() ? context.clamped.data_ptr<bool>() : nullptr;
    auto kernel = clamped ? color_kernel<ColorPass::Train>
                          : color_kernel<ColorPass::ImageOnly>;
    kernel<<<1 + (count - 1) / kRows, kShThreads, 0, zt::cuda::GetStream()>>>(
        count,
        camera_args(context),
        cloud.means().data_ptr<float>(),
        cloud.sh_dc().data_ptr<float>(),
        context.radii.data_ptr<int>(),
        context.rgb.data_ptr<float>(),
        clamped,
        compact_buffers(compact.parameter, compact.first, compact.second),
        history(compact));
    ZT_CUDA_GET_LAST_ERROR("compact SH color");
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
    const zt::CUDAScopedDevice guard(means.device());
    ZT_CHECK(context.sh_degree == 3 && context.size > 0 && sh.is_contiguous() &&
                 first.is_contiguous() && second.is_contiguous() &&
                 means.is_contiguous() && sh.numel() == 45 * context.size &&
                 first.sizes() == sh.sizes() && second.sizes() == sh.sizes(),
             "invalid full SH Adam layout");
    const int count = static_cast<int>(context.size);
    const bool compact = sh.scalar_type() == zt::kHalf;
    CompositeGradients screen{};
    if (geometry) {
        ZT_CHECK(!compact || first.scalar_type() == zt::kBFloat16,
                 "fused MRNF geometry requires BF16 compact SH moments");
        auto& work = geometry->work;
        const auto v = work.visible;
        auto* data = work.scratch.data_ptr<float>();
        screen.index = work.index.data_ptr<int>();
        screen.conic_opacity = reinterpret_cast<float4*>(data);
        screen.means2d = reinterpret_cast<float2*>(data + 4 * v);
        screen.rgb = data + 6 * v;
    }
    auto kernel = geometry
                      ? (compact ? fused_sh<true, true> : fused_sh<false, true>)
                      : (compact ? fused_sh<true> : fused_sh<false>);
    kernel<<<1 + (count - 1) / kRows, kShThreads, 0, zt::cuda::GetStream()>>>(
        count,
        camera_args(context),
        means.data_ptr<float>(),
        context.radii.data_ptr<int>(),
        geometry ? screen.rgb : grads.sh_dc.data_ptr<float>(),
        geometry ? context.rgb.data_ptr<float>()
                 : grads.means.data_ptr<float>(),
        compact ? nullptr : sh.data_ptr<float>(),
        compact ? nullptr : first.data_ptr<float>(),
        compact ? nullptr : second.data_ptr<float>(),
        common::adam_step(rate, iteration),
        compact ? compact_buffers(sh, first, second) : CompactBuffers{},
        iteration,
        pending ? pending->data_ptr<uint8_t>() : nullptr,
        screen.index,
        context.clamped.data_ptr<bool>());
    ZT_CUDA_GET_LAST_ERROR("fused SH backward Adam");
    if (!geometry) return;
    const auto group = [&](size_t i) {
        return AdamGroup{geometry->parameters[i].data_ptr<float>(),
                         geometry->first[i].data_ptr<float>(),
                         geometry->second[i].data_ptr<float>(),
                         common::adam_step(geometry->rates[i], iteration)};
    };
    geometry_adam<<<blocks_for(count), kBlockSize, 0, zt::cuda::GetStream()>>>(
        count,
        context.options.scale_modifier,
        camera_args(context),
        context.radii.data_ptr<int>(),
        context.cov3D.data_ptr<float>(),
        static_cast<const float4*>(context.conic_opacity.data_ptr()),
        context.mip_state.defined()
            ? static_cast<const float4*>(context.mip_state.data_ptr())
            : nullptr,
        screen,
        context.rgb.data_ptr<float>(),
        group(kMeans),
        group(kLogScales),
        group(kRotations),
        group(kOpacity),
        group(kShDc),
        geometry->log_scale);
    ZT_CUDA_GET_LAST_ERROR("MRNF geometry backward Adam");
}

}  // namespace zsplat::kernel::cuda
