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

#include "Density.h"
#include "RasterCUDA.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>

namespace zsplat {
namespace raster_cuda {
namespace {

// Real spherical-harmonic normalization constants for degrees 0..3.
constexpr float kShC0 = 0.28209479177387814F;
constexpr float kShC1 = 0.4886025119029199F;

// Numerical constants aligned with the reference implementation so that
// behavior can be compared directly.
constexpr float kNearPlane = 0.2F;
constexpr float kLowPassVariance = 0.3F;
constexpr float kFovClamp = 1.3F;
constexpr float kDiscriminantFloor = 0.1F;
constexpr int kBlockSize = kTileSize * kTileSize;
constexpr float kMaxAlpha = 0.99F;
constexpr float kMinAlpha = 1.0F / 255.0F;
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

// Use the same footprint and span in preprocessing and instance emission.
template<bool PixelCenters>
__device__ TileFootprint tile_footprint(TileRect reference,
                                        float2 center,
                                        float4 conic) {
    TileFootprint footprint{reference, center, {}, 0.0F, false, false};
    if (!(conic.w >= kMinAlpha)) {
        footprint.bounds = {};
        return footprint;
    }
    if (!PixelCenters && rect_area(reference) == 1) {
        return footprint;
    }
    const float product = conic.x * conic.z;
    const float det = product - conic.y * conic.y;
    if (!(det > 0.001F * product) || !isfinite(product)) {
        return footprint;
    }
    // alpha >= 1/255 implies delta^T conic delta <= 2 log(opacity / min).
    // Pad the ellipse for rounding, and fall back to the original rectangle
    // when the conic is ill-conditioned or pixel-coordinate ULPs are large.
    const float limit = 2.0F * logf(conic.w / kMinAlpha) + 0.02F;
    const float ex = sqrtf(limit * (conic.z / det));
    const float ey = sqrtf(limit * (conic.x / det));
    constexpr float coordinate_limit = 0x1p19F;
    if (!(ex > 0.0F && ey > 0.0F && fabsf(center.x) + ex < coordinate_limit &&
          fabsf(center.y) + ey < coordinate_limit)) {
        return footprint;
    }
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

__device__ float normalize_quaternion(const float* raw, float (&q)[4]) {
    const float norm = sqrtf(raw[0] * raw[0] + raw[1] * raw[1] +
                             raw[2] * raw[2] + raw[3] * raw[3]);
    if (norm != 0.0F) {
        for (int i = 0; i < 4; ++i) {
            q[i] = raw[i] / norm;
        }
    }
    return norm;
}

__device__ void quaternion_matrix(const float (&q)[4], float (&rot)[3][3]) {
    const float w = q[0];
    const float qx = q[1];
    const float qy = q[2];
    const float qz = q[3];
    const float matrix[3][3] = {{1.0F - 2.0F * (qy * qy + qz * qz),
                                 2.0F * (qx * qy - w * qz),
                                 2.0F * (qx * qz + w * qy)},
                                {2.0F * (qx * qy + w * qz),
                                 1.0F - 2.0F * (qx * qx + qz * qz),
                                 2.0F * (qy * qz - w * qx)},
                                {2.0F * (qx * qz - w * qy),
                                 2.0F * (qy * qz + w * qx),
                                 1.0F - 2.0F * (qx * qx + qy * qy)}};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            rot[i][j] = matrix[i][j];
        }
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

// Real SH basis for a unit direction, one value per coefficient slot in the
// PLY exchange order (degree-major, 16 slots for degree 3). The degree-2/3
// constant arrays are function-local constexpr: nvcc cannot address
// namespace-scope constexpr arrays from device code.
__device__ void sh_basis(
    float x, float y, float z, float* basis, float3* grad = nullptr) {
    constexpr float c2[5] = {1.0925484305920792F,
                             -1.0925484305920792F,
                             0.31539156525252005F,
                             -1.0925484305920792F,
                             0.5462742152960396F};
    constexpr float c3[7] = {-0.5900435899266435F,
                             2.89061144264055F,
                             -0.4570457994644658F,
                             0.3731763325901154F,
                             -0.4570457994644658F,
                             1.445305721320277F,
                             -0.5900435899266435F};
    basis[0] = kShC0;
    basis[1] = -kShC1 * y;
    basis[2] = kShC1 * z;
    basis[3] = -kShC1 * x;
    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    const float xy = x * y;
    const float yz = y * z;
    const float xz = x * z;
    basis[4] = c2[0] * xy;
    basis[5] = c2[1] * yz;
    basis[6] = c2[2] * (2.0F * zz - xx - yy);
    basis[7] = c2[3] * xz;
    basis[8] = c2[4] * (xx - yy);
    basis[9] = c3[0] * y * (3.0F * xx - yy);
    basis[10] = c3[1] * xy * z;
    basis[11] = c3[2] * y * (4.0F * zz - xx - yy);
    basis[12] = c3[3] * z * (2.0F * zz - 3.0F * xx - 3.0F * yy);
    basis[13] = c3[4] * x * (4.0F * zz - xx - yy);
    basis[14] = c3[5] * z * (xx - yy);
    basis[15] = c3[6] * x * (xx - 3.0F * yy);
    if (grad == nullptr) {
        return;
    }
    grad[1] = make_float3(0, -kShC1, 0);
    grad[2] = make_float3(0, 0, kShC1);
    grad[3] = make_float3(-kShC1, 0, 0);
    grad[4] = make_float3(c2[0] * y, c2[0] * x, 0);
    grad[5] = make_float3(0, c2[1] * z, c2[1] * y);
    grad[6] = make_float3(-2 * c2[2] * x, -2 * c2[2] * y, 4 * c2[2] * z);
    grad[7] = make_float3(c2[3] * z, 0, c2[3] * x);
    grad[8] = make_float3(2 * c2[4] * x, -2 * c2[4] * y, 0);
    grad[9] = make_float3(6 * c3[0] * xy, 3 * c3[0] * (xx - yy), 0);
    grad[10] = make_float3(c3[1] * yz, c3[1] * xz, c3[1] * xy);
    grad[11] = make_float3(
        -2 * c3[2] * xy, c3[2] * (4 * zz - xx - 3 * yy), 8 * c3[2] * yz);
    grad[12] = make_float3(
        -6 * c3[3] * xz, -6 * c3[3] * yz, 3 * c3[3] * (2 * zz - xx - yy));
    grad[13] = make_float3(
        c3[4] * (4 * zz - 3 * xx - yy), -2 * c3[4] * xy, 8 * c3[4] * xz);
    grad[14] = make_float3(2 * c3[5] * xz, -2 * c3[5] * yz, c3[5] * (xx - yy));
    grad[15] = make_float3(3 * c3[6] * (xx - yy), -6 * c3[6] * xy, 0);
}

template<bool Balanced>
__global__ void preprocess_kernel(int num,
                                  int degree,
                                  int rest_width,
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
    for (int i = 0; i < 6; ++i) {
        out_cov3d[6 * idx + i] = 0.0F;
    }
    for (int i = 0; i < 3; ++i) {
        out_conic[3 * idx + i] = 0.0F;
        out_rgb[3 * idx + i] = 0.0F;
        out_clamped[3 * idx + i] = false;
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
    if (normalize_quaternion(rotations + 4 * idx, q) == 0.0F) {
        return;
    }
    float rot[3][3];
    quaternion_matrix(q, rot);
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

    // View-dependent SH color: direction from the camera center to the
    // Gaussian, basis in PLY order, +0.5 offset, clamped at 0 with the clamp
    // flags recorded for the backward.
    float3 direction;
    view_direction(cam, px, py, pz, direction);
    float basis[16];
    sh_basis(direction.x, direction.y, direction.z, basis);
    const int num_coeffs = (degree + 1) * (degree + 1);
    for (int c = 0; c < 3; ++c) {
        float color = basis[0] * sh_dc[3 * idx + c];
        for (int k = 1; k < num_coeffs; ++k) {
            color += basis[k] * sh_rest[(idx * rest_width + (k - 1)) * 3 + c];
        }
        color += 0.5F;
        out_clamped[3 * idx + c] = color < 0.0F;
        out_rgb[3 * idx + c] = color < 0.0F ? 0.0F : color;
    }

    out_means2d[idx] = center;
    out_depths[idx] = tz;
    out_cov3d[6 * idx + 0] = sigma[0][0];
    out_cov3d[6 * idx + 1] = sigma[0][1];
    out_cov3d[6 * idx + 2] = sigma[0][2];
    out_cov3d[6 * idx + 3] = sigma[1][1];
    out_cov3d[6 * idx + 4] = sigma[1][2];
    out_cov3d[6 * idx + 5] = sigma[2][2];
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
    out_conic[3 * idx + 0] = conic.x;
    out_conic[3 * idx + 1] = conic.y;
    out_conic[3 * idx + 2] = conic.z;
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

template<typename Key, bool Balanced>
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
            const TileFootprint footprint =
                tight_tile_culling
                    ? tile_footprint<Balanced>(rect, center, conic_opacity[idx])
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
                          float* final_T,
                          int* n_contrib) {
    __shared__ Splat batch[kBlockSize];
    const int tile_x = blockIdx.x % grid_x;
    const int tile_y = blockIdx.x / grid_x;
    const int x = tile_x * kTileSize + threadIdx.x;
    const int y = tile_y * kTileSize + threadIdx.y;
    const int lane = threadIdx.y * kTileSize + threadIdx.x;
    const bool inside = x < width && y < height;
    bool done = !inside;
    const int2 range = ranges[blockIdx.x];
    float transmittance = 1.0F;
    float3 color = make_float3(0.0F, 0.0F, 0.0F);
    int last = 0;

    for (int start = range.x; start < range.y;) {
        // Out-of-image and finished pixels still help load the next batch.
        if (__syncthreads_count(done) == kBlockSize) {
            break;
        }
        const int length = min(kBlockSize, range.y - start);
        if (lane < length) {
            batch[lane] =
                load_splat(points[start + lane], centers, conic_opacity, rgb);
        }
        __syncthreads();

        for (int i = 0; !done && i < length; ++i) {
            const Splat splat = batch[i];
            const float2 delta =
                make_float2(static_cast<float>(x) + 0.5F - splat.center.x,
                            static_cast<float>(y) + 0.5F - splat.center.y);
            const float opacity = splat.conic_opacity.w *
                                  gaussian_weight(delta, splat.conic_opacity);
            if (!(opacity >= kMinAlpha)) {
                continue;
            }
            const float alpha = fminf(kMaxAlpha, opacity);
            const float remaining = transmittance * (1.0F - alpha);
            if (remaining < kMinTransmittance) {
                done = true;
                break;
            }
            const float weight = alpha * transmittance;
            color.x += splat.color.x * weight;
            color.y += splat.color.y * weight;
            color.z += splat.color.z * weight;
            transmittance = remaining;
            last = start - range.x + i + 1;
        }
        start += length;
    }

    if (inside) {
        const int64_t plane = static_cast<int64_t>(width) * height;
        const int64_t pixel = static_cast<int64_t>(y) * width + x;
        final_T[pixel] = transmittance;
        n_contrib[pixel] = last;
        image[pixel] = color.x + transmittance * background.x;
        image[pixel + plane] = color.y + transmittance * background.y;
        image[pixel + 2 * plane] = color.z + transmittance * background.z;
    }
}

struct CompositeGradients {
    const float* maps;
    float* scores;
    float* stats;
    float2* means2d;
    float4* conic_opacity;  // derivatives of the packed (a, b, c, opacity)
    float* rgb;
};

template<bool Reduce, int Side>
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
                                   CompositeGradients grads) {
    constexpr int batch_size = Side * Side;
    constexpr int divisions = kTileSize / Side;
    constexpr unsigned full_warp = 0xffffffffu;
    __shared__ Splat batch[batch_size];
    __shared__ int ids[batch_size];
    const int x = (blockIdx.x % grid_x) * kTileSize +
                  (blockIdx.y % divisions) * Side + threadIdx.x;
    const int y = (blockIdx.x / grid_x) * kTileSize +
                  (blockIdx.y / divisions) * Side + threadIdx.y;
    const int lane = threadIdx.y * Side + threadIdx.x;
    const int2 range = ranges[blockIdx.x];
    int last = 0;
    float transmittance = 1.0F;
    float3 pixel_grad = make_float3(0, 0, 0);
    if (x < width && y < height) {
        const int64_t plane = static_cast<int64_t>(width) * height;
        const int64_t pixel = static_cast<int64_t>(y) * width + x;
        last = n_contrib[pixel];
        transmittance = final_T[pixel];
        pixel_grad = make_float3(image_grad[pixel],
                                 image_grad[pixel + plane],
                                 image_grad[pixel + 2 * plane]);
    }

    // All lanes in a reducing warp must visit the same Gaussian together.
    // Lanes outside the image or past their cutoff contribute zeros.
    int replay_end = last;
    if constexpr (Reduce) {
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            replay_end =
                max(replay_end, __shfl_xor_sync(full_warp, replay_end, step));
        }
    }

    // Suffix color contracted with the pixel gradient. Starting it at the
    // background accounts for the dependence of final_T on each alpha.
    float suffix = dot(background, pixel_grad);
    for (int end = range.y - range.x; end > 0;) {
        const int length = min(batch_size, end);
        const int start = end - length;
        // Synchronize before replacing the previous batch. Pixels beyond
        // the image and positions beyond the last blend still help load.
        if (__syncthreads_or(last > start)) {
            if (lane < length) {
                const int id = points[range.x + start + lane];
                ids[lane] = id;
                batch[lane] = load_splat(id, centers, conic_opacity, rgb);
            }
            __syncthreads();

            for (int position = min(replay_end, end) - 1; position >= start;
                 --position) {
                const int lane_index = position - start;
                const int64_t id = ids[lane_index];
                const Splat splat = batch[lane_index];
                const float4 conic = splat.conic_opacity;
                const float2 delta =
                    make_float2(static_cast<float>(x) + 0.5F - splat.center.x,
                                static_cast<float>(y) + 0.5F - splat.center.y);
                const float g = gaussian_weight(delta, conic);
                const float opacity = conic.w * g;
                const bool active = position < last && opacity >= kMinAlpha;
                if constexpr (Reduce) {
                    if (!__any_sync(full_warp, active)) {
                        continue;
                    }
                } else if (!active) {
                    continue;
                }

                float values[9] = {};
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
                    if (grads.maps) {
                        int64_t p = int64_t(y) * width + x;
                        atomicAdd(grads.scores + 2 * id,
                                  weight * grads.maps[p]);
                        atomicAdd(
                            grads.scores + 2 * id + 1,
                            weight * grads.maps[p + int64_t(width) * height]);
                    }
                    if (grads.stats) {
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
#pragma unroll
                    for (int step = 16; step > 0; step >>= 1) {
#pragma unroll
                        for (int channel = 0; channel < 9; ++channel) {
                            values[channel] += __shfl_down_sync(
                                full_warp, values[channel], step);
                        }
                    }
                    if (lane % 32 != 0) {
                        continue;
                    }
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
        end = start;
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
    const float norm = normalize_quaternion(rotations, q);
    float rot[3][3];
    quaternion_matrix(q, rot);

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
                              const bool* clamped,
                              const float* rgb_grad,
                              const float* sh_rest,
                              float* sh_dc_grad,
                              float* sh_rest_grad) {
    float basis[16];
    float3 basis_grad[16];
    sh_basis(direction.x, direction.y, direction.z, basis, basis_grad);
    const float dcolor[3] = {clamped[0] ? 0.0F : rgb_grad[0],
                             clamped[1] ? 0.0F : rgb_grad[1],
                             clamped[2] ? 0.0F : rgb_grad[2]};
    for (int c = 0; c < 3; ++c) {
        sh_dc_grad[c] = basis[0] * dcolor[c];
    }

    float3 dir_grad = make_float3(0, 0, 0);
    for (int k = 0; k < rest_width; ++k) {
        float d_basis = 0.0F;
        for (int c = 0; c < 3; ++c) {
            d_basis += sh_rest[3 * k + c] * dcolor[c];
            sh_rest_grad[3 * k + c] = basis[k + 1] * dcolor[c];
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
};

__global__ void preprocess_backward(int count,
                                    int rest_width,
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
                                    ParameterGradients grads) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count || radii[idx] == 0) {
        return;
    }
    const float4 conic = conic_opacity[idx];
    const float4 conic_grad = screen_grads.conic_opacity[idx];
    const float4 mip =
        mip_state ? mip_state[idx] : make_float4(0, 0, 0, conic.w);
    grads.opacity_logits[idx] = conic_grad.w * conic.w * (1.0F - mip.w);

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
                              grads.log_scales + 3 * idx,
                              grads.rotations + 4 * idx);

    // Projected centers use the unclamped pinhole projection in pixel units.
    const float2 d_center = screen_grads.means2d[idx];
    const float dx = jacobian.x * d_center.x;
    const float dy = jacobian.y * d_center.y;
    dt.x += dx;
    dt.y += dy;
    dt.z -= (dx * t.x + dy * t.y) / t.z;

    float3 direction;
    const float length =
        view_direction(cam, mean[0], mean[1], mean[2], direction);
    const int64_t sh_offset = 3 * idx * rest_width;
    const float3 sh_mean_grad =
        sh_backward(rest_width,
                    direction,
                    length,
                    clamped + 3 * idx,
                    screen_grads.rgb + 3 * idx,
                    rest_width == 0 ? nullptr : sh_rest + sh_offset,
                    grads.sh_dc + 3 * idx,
                    rest_width == 0 ? nullptr : grads.sh_rest + sh_offset);
    grads.means[3 * idx] = cam.view[0] * dt.x + cam.view[3] * dt.y +
                           cam.view[6] * dt.z + sh_mean_grad.x;
    grads.means[3 * idx + 1] = cam.view[1] * dt.x + cam.view[4] * dt.y +
                               cam.view[7] * dt.z + sh_mean_grad.y;
    grads.means[3 * idx + 2] = cam.view[2] * dt.x + cam.view[5] * dt.y +
                               cam.view[8] * dt.z + sh_mean_grad.z;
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
                              const std::vector<PinholeCamera>& views) {
    const zt::CUDAScopedDevice guard(means.device());
    ZT_CHECK(means.size(0) <= std::numeric_limits<int>::max(),
             "smoothing cloud too large");
    std::vector<SamplingView> packed;
    packed.reserve(views.size());
    for (const auto& camera : views) {
        const auto r = pose_rotation_matrix(camera.pose());
        const auto& t = camera.pose().translation;
        const auto& k = camera.intrinsics();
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
                       RenderContext& context) {
    const int num = static_cast<int>(context.size);
    if (num == 0) {
        return;
    }

    const CameraArgs cam = camera_args(context);

    cudaStream_t stream = zt::cuda::GetStream();
    auto kernel = context.options.stop_the_pop_binning &&
                          context.options.tight_tile_culling
                      ? preprocess_kernel<true>
                      : preprocess_kernel<false>;
    kernel<<<blocks_for(num), kBlockSize, 0, stream>>>(
        num,
        context.sh_degree,
        static_cast<int>(sh_rest.size(1)),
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
        static_cast<float*>(context.cov3D.data_ptr()),
        static_cast<float*>(context.conic.data_ptr()),
        static_cast<float4*>(context.conic_opacity.data_ptr()),
        context.mip_state.defined()
            ? static_cast<float4*>(context.mip_state.data_ptr())
            : nullptr,
        static_cast<float*>(context.rgb.data_ptr()),
        static_cast<bool*>(context.clamped.data_ptr()),
        static_cast<int*>(context.radii.data_ptr()),
        context.tiles_touched.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("zsplat raster_preprocess kernel launch");
}

template<typename Key>
void stable_radix_sort(const zt::TensorOptions& options,
                       const Key* keys,
                       Key* sorted_keys,
                       const int* points,
                       int* sorted_points,
                       int count,
                       int end_bit,
                       cudaStream_t stream) {
    size_t bytes = 0;
    ZT_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  bytes,
                                                  keys,
                                                  sorted_keys,
                                                  points,
                                                  sorted_points,
                                                  count,
                                                  0,
                                                  end_bit,
                                                  stream));
    auto scratch =
        zt::empty({static_cast<int64_t>(bytes)}, options.dtype(zt::kByte));
    ZT_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch.data_ptr(),
                                                  bytes,
                                                  keys,
                                                  sorted_keys,
                                                  points,
                                                  sorted_points,
                                                  count,
                                                  0,
                                                  end_bit,
                                                  stream));
}

template<typename Key>
void sort_tile_instances(RenderContext& context,
                         const zt::Tensor& offsets,
                         const int* depth_order,
                         int count,
                         int instances,
                         int end_bit,
                         cudaStream_t stream) {
    const auto options = zt::TensorOptions().device(context.depths.device());
    constexpr auto key_type = sizeof(Key) == sizeof(uint64_t)   ? zt::kLong
                              : sizeof(Key) == sizeof(uint32_t) ? zt::kInt
                                                                : zt::kShort;
    auto keys = zt::empty({instances}, options.dtype(key_type));
    auto sorted_keys = zt::empty({instances}, options.dtype(key_type));
    auto points = zt::empty({instances}, options.dtype(zt::kInt));
    auto* keys_ptr = static_cast<Key*>(keys.data_ptr());
    auto* sorted_keys_ptr = static_cast<Key*>(sorted_keys.data_ptr());
    auto kernel = context.options.stop_the_pop_binning &&
                          context.options.tight_tile_culling
                      ? emit_instances<Key, true>
                      : emit_instances<Key, false>;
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
        points.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("zsplat emit_instances kernel launch");

    stable_radix_sort(options,
                      keys_ptr,
                      sorted_keys_ptr,
                      points.data_ptr<int>(),
                      context.point_list.data_ptr<int>(),
                      instances,
                      end_bit,
                      stream);
    identify_tile_ranges<<<blocks_for(instances), kBlockSize, 0, stream>>>(
        instances,
        sorted_keys_ptr,
        static_cast<int2*>(context.tile_ranges.data_ptr()));
    ZT_CUDA_GET_LAST_ERROR("zsplat identify_tile_ranges kernel launch");
}

void bin_and_sort(RenderContext& context) {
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
        const cuda::counting_iterator<int> ids(0);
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
                                      context.point_offsets,
                                      nullptr,
                                      count,
                                      num_instances,
                                      32 + tile_bits,
                                      stream);
        return;
    }

    auto ordered_ids = zt::empty({visible_count}, index_options);
    auto counts = zt::empty({visible_count}, long_options);
    {
        auto depth_keys = zt::empty({visible_count}, index_options);
        auto sorted_depth = zt::empty({visible_count}, index_options);
        auto* keys_ptr = static_cast<uint32_t*>(depth_keys.data_ptr());
        gather_depth_keys<<<blocks_for(visible_count), kBlockSize, 0, stream>>>(
            visible_count,
            visible_ids.data_ptr<int>(),
            context.depths.data_ptr<float>(),
            keys_ptr);
        ZT_CUDA_GET_LAST_ERROR("zsplat gather_depth_keys kernel launch");
        stable_radix_sort(options,
                          keys_ptr,
                          static_cast<uint32_t*>(sorted_depth.data_ptr()),
                          visible_ids.data_ptr<int>(),
                          ordered_ids.data_ptr<int>(),
                          visible_count,
                          32,
                          stream);
    }
    const auto* order = ordered_ids.data_ptr<int>();
    gather_tile_counts<<<blocks_for(visible_count), kBlockSize, 0, stream>>>(
        visible_count,
        order,
        context.tiles_touched.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("zsplat gather_tile_counts kernel launch");
    const auto offsets = counts.cumsum(0);
    // Instances are emitted into depth-ordered ranges. Stability of the
    // tile-only sort keeps that order within each tile.
    const int end_bit = tile_bits == 0 ? 1 : tile_bits;
    if (tile_bits <= 16) {
        sort_tile_instances<uint16_t>(context,
                                      offsets,
                                      order,
                                      visible_count,
                                      num_instances,
                                      end_bit,
                                      stream);
    } else {
        sort_tile_instances<uint32_t>(context,
                                      offsets,
                                      order,
                                      visible_count,
                                      num_instances,
                                      end_bit,
                                      stream);
    }
}

void launch_composite(RenderContext& context, zt::Tensor& image) {
    const auto& background = context.options.background;
    const dim3 block(kTileSize, kTileSize);
    const auto tiles =
        static_cast<unsigned>(context.tile_grid_x * context.tile_grid_y);
    composite<<<tiles, block, 0, zt::cuda::GetStream()>>>(
        static_cast<int>(context.camera.width),
        static_cast<int>(context.camera.height),
        static_cast<int>(context.tile_grid_x),
        make_float3(background[0], background[1], background[2]),
        static_cast<const int2*>(context.tile_ranges.data_ptr()),
        context.point_list.numel() == 0 ? nullptr
                                        : context.point_list.data_ptr<int>(),
        static_cast<const float2*>(context.means2D.data_ptr()),
        static_cast<const float4*>(context.conic_opacity.data_ptr()),
        static_cast<const float*>(context.rgb.data_ptr()),
        image.data_ptr<float>(),
        context.final_T.data_ptr<float>(),
        context.n_contrib.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("zsplat composite kernel launch");
}

void launch_backward(const RenderContext& context,
                     const zt::Tensor& image_grad,
                     const zt::Tensor& means,
                     const zt::Tensor& log_scales,
                     const zt::Tensor& rotations,
                     const zt::Tensor& sh_rest,
                     const zt::Tensor& maps,
                     RenderGradients& grads) {
    const auto options =
        zt::TensorOptions().dtype(zt::kFloat).device(means.device());
    zt::Tensor conic_grad = zt::zeros({context.size, 4}, options);
    zt::Tensor rgb_grad = zt::zeros({context.size, 3}, options);
    const CompositeGradients screen_grads{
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
            screen_grads);
    };
    if (context.options.split_backward_tiles) {
        launch(std::integral_constant<int, kTileSize / 2>{});
    } else {
        launch(std::integral_constant<int, kTileSize>{});
    }
    ZT_CUDA_GET_LAST_ERROR("zsplat composite_backward kernel launch");

    const auto count = static_cast<int>(context.size);
    const auto rest_width = static_cast<int>(sh_rest.size(1));
    const ParameterGradients param_grads{
        grads.means.data_ptr<float>(),
        grads.log_scales.data_ptr<float>(),
        grads.rotations.data_ptr<float>(),
        grads.opacity_logits.data_ptr<float>(),
        grads.sh_dc.data_ptr<float>(),
        rest_width == 0 ? nullptr : grads.sh_rest.data_ptr<float>()};
    preprocess_backward<<<blocks_for(count), kBlockSize, 0, stream>>>(
        count,
        rest_width,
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
        param_grads);
    ZT_CUDA_GET_LAST_ERROR("zsplat preprocess_backward kernel launch");
}

// Exponential races give weighted sampling without replacement. The draw
// depends only on the checkpointed seed, iteration and source row.
__device__ double race(int i, uint64_t seed, float score) {
    uint64_t x = seed + 0x9e3779b97f4a7c15ULL * (i + 1ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return -log((static_cast<double>(x >> 12) + 0.5) * 0x1p-52) / score;
}
__global__ void classify(int n,
                         const float* alpha,
                         const float* radius,
                         const float* grad,
                         const float* count,
                         float min_alpha,
                         float max_radius,
                         float threshold,
                         DensityPolicy policy,
                         uint64_t seed,
                         int64_t* live,
                         int* ids,
                         double* keys,
                         int* candidates) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ids[i] = i;
    live[i] = alpha[i] >= min_alpha && (!max_radius || radius[i] <= max_radius);
    double key = CUDART_INF;
    if (live[i] && count[i] > 0) {
        float score = grad[i] / count[i];
        if (isfinite(score) && score >= threshold) {
            if (policy == DensityPolicy::Weighted) {
                if (score > 0) key = race(i, seed, score);
            } else {
                key = policy == DensityPolicy::TopK
                          ? -static_cast<double>(score)
                          : 0.;
            }
        }
    }
    keys[i] = key;
    if (isfinite(key)) atomicAdd(candidates, 1);
}
__global__ void choose(int n,
                       int cap,
                       const int64_t* live,
                       const int* order,
                       const double* keys,
                       int64_t* selected) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank < n)
        selected[order[rank]] =
            rank < cap - live[n - 1] && isfinite(keys[rank]);
}
struct PlanRows {
    int64_t* index;
    bool* keep;
    float* offsets;
    float* shrink;
};
__global__ void populate(int n,
                         const int64_t* live,
                         const int64_t* growth,
                         const float* scales,
                         const float* rotations,
                         float limit,
                         bool random_split,
                         uint64_t seed,
                         PlanRows rows,
                         int* splits) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || live[i] == (i ? live[i - 1] : 0)) return;
    auto parent = live[i] - 1;
    rows.index[parent] = i;
    rows.keep[parent] = true;
    if (growth[i] == (i ? growth[i - 1] : 0)) return;
    auto child = live[n - 1] + growth[i] - 1;
    rows.index[child] = i;
    rows.keep[child] = false;
    int axis = 0;
    for (int j = 1; j < 3; ++j)
        if (scales[3 * i + j] > scales[3 * i + axis]) axis = j;
    float scale = expf(scales[3 * i + axis]);
    if (scale <= limit) return;
    atomicAdd(splits, 1);
    rows.keep[parent] = false;
    rows.shrink[parent] = rows.shrink[child] = -logf(1.6F);
    float q[4] = {}, r[3][3];
    normalize_quaternion(rotations + 4 * i, q);
    quaternion_matrix(q, r);
    if (random_split) {
        // Two independent local normal samples, rotated into world space.
        for (int k = 0; k < 2; ++k) {
            float local[3];
            for (int j = 0; j < 3; ++j) {
                auto key =
                    seed + uint64_t(2 * (3 * k + j)) * 0xd1342543de82ef95ULL;
                double radius = sqrt(2 * race(static_cast<int>(i), key, 1));
                double phase =
                    2 * CUDART_PI *
                    exp(-race(
                        static_cast<int>(i), key + 0xd1342543de82ef95ULL, 1));
                local[j] = expf(scales[3 * i + j]) * float(radius * cos(phase));
            }
            for (int j = 0; j < 3; ++j)
                rows.offsets[3 * (k ? child : parent) + j] =
                    r[j][0] * local[0] + r[j][1] * local[1] +
                    r[j][2] * local[2];
        }
        return;
    }
    for (int j = 0; j < 3; ++j) {
        float delta = 0.5F * scale * r[j][axis];
        rows.offsets[3 * parent + j] = delta;
        rows.offsets[3 * child + j] = -delta;
    }
}
int64_t free_bytes(const zt::Device& device) {
    const zt::CUDAScopedDevice guard(device);
    size_t available, total;
    ZT_CUDA_CHECK(cudaMemGetInfo(&available, &total));
    return static_cast<int64_t>(available);
}
void synchronize_refine(const zt::Device& device) {
    const zt::CUDAScopedDevice guard(device);
    ZT_CUDA_CHECK(cudaStreamSynchronize(zt::cuda::GetStream()));
}

// Gather a parameter or Adam buffer directly into its reserved active prefix.
// Each lane writes one scalar. Scale deltas can be isotropic or per axis.
__global__ void gather_density(int64_t count,
                               int width,
                               const int64_t* index,
                               const bool* keep,
                               const float* delta,
                               bool isotropic,
                               const float* source,
                               float* dest) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto row = i / width;
    float value =
        keep && !keep[row] ? 0.F : source[index[row] * width + i % width];
    if (delta) value += delta[isotropic ? row : i];
    dest[i] = value;
}

void write_density_rows(const DensityPlan& plan,
                        size_t group,
                        const zt::Tensor& source,
                        zt::Tensor& destination,
                        bool moment) {
    if (!destination.numel()) return;
    if (!moment && group == 3 && plan.logits.defined()) {
        destination.copy_(plan.logits);
        return;
    }
    const zt::CUDAScopedDevice guard(source.device());
    const auto& delta = group == 0 ? plan.offsets : plan.shrink;
    bool adjust = !moment && group < 2 && delta.defined();
    auto count = destination.numel();
    gather_density<<<(count + kBlockSize - 1) / kBlockSize,
                     kBlockSize,
                     0,
                     zt::cuda::GetStream()>>>(
        count,
        int(count / plan.index.numel()),
        plan.index.data_ptr<int64_t>(),
        moment ? plan.keep.data_ptr<bool>() : nullptr,
        adjust ? delta.data_ptr<float>() : nullptr,
        adjust && delta.size(1) == 1,
        source.data_ptr<float>(),
        destination.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("write density rows");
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
    const zt::CUDAScopedDevice guard(alpha.device());
    const auto stream = zt::cuda::GetStream();
    const int n = static_cast<int>(alpha.numel());
    if (!n) return {};
    auto opt = alpha.options();
    auto live = zt::empty({n}, opt.dtype(zt::kLong));
    auto selected = zt::empty_like(live);
    auto ids = zt::empty({n}, opt.dtype(zt::kInt));
    auto order = zt::empty_like(ids);
    auto keys = zt::empty({n}, opt.dtype(zt::kDouble));
    auto sorted = zt::empty_like(keys);
    auto candidates = zt::zeros({1}, opt.dtype(zt::kInt));
    classify<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        alpha.data_ptr<float>(),
        radius.data_ptr<float>(),
        gradient.data_ptr<float>(),
        observations.data_ptr<float>(),
        config.min_opacity,
        static_cast<float>(config.max_screen_radius),
        config.densify_grad_threshold,
        config.density_policy,
        config.seed + result.iteration,
        live.data_ptr<int64_t>(),
        ids.data_ptr<int>(),
        keys.data_ptr<double>(),
        candidates.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("classify");
    live = live.cumsum(0);
    // Stable ordering breaks ties by source row. Scatter the winners back
    // before scanning so the output layout stays independent of rank.
    stable_radix_sort(opt,
                      keys.data_ptr<double>(),
                      sorted.data_ptr<double>(),
                      ids.data_ptr<int>(),
                      order.data_ptr<int>(),
                      n,
                      64,
                      stream);
    auto survivors = live[n - 1].item<int64_t>();
    result.candidates = candidates.item<int>();
    result.pruned = n - survivors;
    int requested =
        grow ? int(std::min(
                   result.candidates,
                   std::max<int64_t>(0, config.max_gaussians - survivors)))
             : 0;
    int allowed = budget.limit(result, requested, int(result.pruned));
    choose<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        int(survivors) + allowed,
        live.data_ptr<int64_t>(),
        order.data_ptr<int>(),
        sorted.data_ptr<double>(),
        selected.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("choose");
    selected = selected.cumsum(0);
    auto growth = selected[n - 1].item<int64_t>();
    result.refilled = std::min(result.pruned, growth);
    result.appended = growth - result.refilled;
    auto size = survivors + growth;
    if (!growth && !result.pruned) return {};
    DensityPlan plan{zt::empty({size}, opt.dtype(zt::kLong)),
                     zt::empty({size, 1}, opt.dtype(zt::kBool)),
                     growth ? zt::zeros({size, 3}, opt) : zt::Tensor{},
                     growth ? zt::zeros({size, 1}, opt) : zt::Tensor{}};
    if (!size) return plan;

    auto splits = zt::zeros({1}, opt.dtype(zt::kInt));
    PlanRows rows{plan.index.data_ptr<int64_t>(),
                  plan.keep.data_ptr<bool>(),
                  growth ? plan.offsets.data_ptr<float>() : nullptr,
                  growth ? plan.shrink.data_ptr<float>() : nullptr};
    populate<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        live.data_ptr<int64_t>(),
        selected.data_ptr<int64_t>(),
        scales.data_ptr<float>(),
        rotations.data_ptr<float>(),
        config.scene_extent * config.clone_scale_fraction,
        config.preset == TrainingPreset::Vanilla,
        config.seed + result.iteration,
        rows,
        splits.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("populate");
    result.split = splits.item<int>();
    result.cloned = growth - result.split;
    return plan;
}
namespace {
__global__ void pixel_maps(int n,
                           int width,
                           const float* image,
                           const float* target,
                           const float* contrast,
                           float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float error = 0, edge = 0;
    for (int c = 0; c < 3; c++) {
        int p = i + c * n;
        error += contrast ? contrast[p] : fabsf(image[p] - target[p]);
        if (contrast) {
            // A narrow ridge has opposite signed differences on its two sides.
            float ridge = 0;
            if (i % width && i % width + 1 < width)
                ridge = fabsf(2 * target[p] - target[p - 1] - target[p + 1]);
            if (i >= width && i < n - width)
                ridge = fmaxf(ridge,
                              fabsf(2 * target[p] - target[p - width] -
                                    target[p + width]));
            error += .5F * contrast[p] * ridge;
        }
        if (i % width) edge += fabsf(target[p] - target[p - 1]);
        if (i >= width) edge += fabsf(target[p] - target[p - width]);
    }
    out[i] = error / 3;
    out[i + n] = edge / 6;
}
// Zeros (including inactive rows) sort before all positive observations.
__global__ void igs_values(
    int n, const float* scores, int column, const int* dead, float* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = scores[2 * i + column];
    values[i] = (!dead || !dead[i]) && isfinite(v) && v > 0 ? v : 0;
}
__global__ void igs_statistics(
    int n, const float* sorted, int top, float* median, float* cutoff) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (sorted[mid] > 0)
            hi = mid;
        else
            lo = mid + 1;
    }
    *median = lo < n ? fmaxf(1e-9F, sorted[lo + (n - lo) / 2]) : 1;
    if (cutoff) *cutoff = top ? sorted[n - top] : CUDART_INF_F;
}
void igs_statistics_for(const zt::Tensor& scores,
                        int column,
                        const int* dead,
                        float* median,
                        int top = 0,
                        float* cutoff = nullptr) {
    int n = int(scores.size(0));
    auto stream = zt::cuda::GetStream();
    auto values = zt::empty({n}, scores.options()),
         sorted = zt::empty_like(values);
    igs_values<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n, scores.data_ptr<float>(), column, dead, values.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("IGS+ values");
    size_t bytes = 0;
    auto sort = [&](void* scratch) {
        ZT_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(scratch,
                                                     bytes,
                                                     values.data_ptr<float>(),
                                                     sorted.data_ptr<float>(),
                                                     n,
                                                     0,
                                                     32,
                                                     stream));
    };
    sort(nullptr);
    auto scratch =
        zt::empty({int64_t(bytes)}, scores.options().dtype(zt::kByte));
    sort(scratch.data_ptr());
    igs_statistics<<<1, 1, 0, stream>>>(
        n, sorted.data_ptr<float>(), top, median, cutoff);
    ZT_CUDA_GET_LAST_ERROR("IGS+ statistics");
}

__global__ void fold_views(int n,
                           const float* old,
                           const float* stats,
                           const float* scores,
                           int stride,
                           const int* radius,
                           const float* edge_median,
                           float diameter_scale,
                           float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // MCMC only needs the largest per-view blended error since Refine.
    if (stride == 1) {
        out[i] = fmaxf(old[i], scores[2 * i]);
        return;
    }
    if (stride == 2) {
        float e = scores[2 * i], b = scores[2 * i + 1];
        out[2 * i] = isfinite(e) ? fmaxf(old[2 * i], e) : old[2 * i];
        out[2 * i + 1] =
            old[2 * i + 1] + (isfinite(b) && b > 0 ? b / *edge_median : 0);
        return;
    }
    auto w = out + stride * i;
    for (int j = 0; j < stride; j++) w[j] = old[stride * i + j];
    if (stride == 11) w[3] *= exp2f(-1.F / 800);
    float weight = stats[5 * i + 3];
    if (weight > 0) {
        if (stride == 11) {
            if (scores[2 * i] > 0) {
                w[0] += powf(scores[2 * i], .2F);
                w[8] += 1;
            }
            w[9] += 1;
            w[10] = fmaxf(w[10], radius[i] * diameter_scale);
        } else
            w[0] += scores[2 * i] / weight;
        w[1] += scores[2 * i + 1] / weight;
        w[2] += weight;
        w[3] = fmaxf(w[3], stats[5 * i + 4]);
        w[4] += 1;
    }
}
struct Inputs {
    const float *window, *logits, *scales, *rotations, *radius;
    DensityPolicy policy;
    float threshold, radius_limit, large;
    uint64_t seed;
    int stride;
    float history, view_floor, remaining, mean_error;
    int warmup;
    bool shrink_screen;
};
__device__ int longest(const float* s) {
    int a = s[1] > s[0] ? 1 : 0;
    return s[2] > s[a] ? 2 : a;
}
__device__ float opacity(float l) { return 1 / (1 + expf(-l)); }
__device__ bool covered(Inputs in, int i) {
    auto w = in.window + in.stride * i;
    auto s = in.scales + 3 * i;
    if (in.stride == 11)
        return w[9] >= 30 && w[3] < .5F * opacity(in.logits[i]) &&
               expf(s[longest(s)]) >= in.large;
    return in.policy == DensityPolicy::Mrnf &&
           w[3] < .1F * opacity(in.logits[i]) &&
           expf(s[longest(s)]) >= in.large;
}
__global__ void classify_igs(
    int n, Inputs in, bool recovery, int* ids, int* dead, int* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ids[i] = i;
    bool low = opacity(in.logits[i]) < in.threshold;
    dead[i] = (!recovery && low) ||
              (in.radius_limit > 0 && in.radius[i] > in.radius_limit);
    if (dead[i]) atomicAdd(counts, 1);
}

// Disjoint key ranges preserve all successful draws when the next tier
// has to fill a shortfall. Each surviving row enters exactly one race.
__global__ void rank_igs(int n,
                         Inputs in,
                         const int* dead,
                         const float* stats,
                         double* keys,
                         int* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = CUDART_INF;
    if (dead[i]) return;
    float e = in.window[2 * i], b = in.window[2 * i + 1];
    double edge = isfinite(b) && b > 0 ? double(b) / stats[1] : 0;
    double score = isfinite(e) && e > 0 && e >= stats[2]
                       ? double(e) / stats[0] * (1 + .25 * edge)
                       : 0;
    int tier = score > 0 ? 0 : edge > 0 ? 1 : 2;
    if (tier < 2) atomicAdd(counts + tier + 1, 1);
    double weight = tier == 0 ? score : tier == 1 ? edge : 1;
    // log of the exponential race is monotonic and stays well within
    // +/- 512 for finite float inputs, including subnormal values.
    keys[i] = 1024. * tier + log(race(i, in.seed, 1)) - log(weight);
}

// A row can donate one child. Zero scores never enter the race.
__global__ void rank_sources(
    int n, Inputs in, int* ids, double* keys, int* counts, int* dead) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto w = in.window + in.stride * i;
    float views = fmaxf(w[4], 1), error = w[0] / views, edge = w[1] / views;
    float score = error;
    if (in.policy == DensityPolicy::Edge) score = edge;
    if (in.policy == DensityPolicy::Igs || in.policy == DensityPolicy::Mrnf)
        score *= 1 + 4 * edge;
    if (in.stride == 11) {
        float need = fminf(20.F, (w[0] / fmaxf(w[8], 1)) / in.mean_error);
        score = need * need * need * (1 + 4 * edge);
    }
    if (in.policy == DensityPolicy::Mcmc) score = opacity(in.logits[i]);
    bool remove = (opacity(in.logits[i]) < in.threshold && !covered(in, i)) ||
                  (in.radius_limit > 0 && in.radius[i] > in.radius_limit);
    ids[i] = i;
    dead[i] = remove;
    if (remove) atomicAdd(counts, 1);
    bool valid = !remove && score > 0 && isfinite(score) && w[4] > 0;
    if (valid) atomicAdd(counts + 1, 1);
    keys[i] = valid ? race(i, in.seed, score) : CUDART_INF;
}
// Place ordinary holes first. Protect potential donors, large occluded
// surfaces and the first two complete windows after a split.
__global__ void rank_victims(int n,
                             Inputs in,
                             const int* order,
                             int protected_count,
                             const int* dead,
                             double* keys,
                             int* eligible,
                             bool retire) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= n) return;
    int i = order[rank];
    auto w = in.window + in.stride * i;
    double cost = CUDART_INF;
    if (dead[i])
        cost = -1;
    else if (in.stride != 2 && rank >= protected_count && w[5] >= in.warmup &&
             !covered(in, i) && (in.stride != 11 || w[9] >= 30)) {
        if (retire)
            cost = (w[3] < .01F ? 0. : 1.) +
                   fminf(1, w[3] / fmaxf(1e-12F, opacity(in.logits[i])));
        else if (in.stride == 11)
            cost = (w[2] + in.history * w[6]) /
                   fmaxf(in.view_floor, w[4] + in.history * w[7]);
        else
            cost = w[2] / fmaxf(w[4], 1);
        atomicAdd(eligible, 1);
    }
    keys[i] = cost;
}
// For partial refill compact only the unfilled holes. With a full refill
// every surviving source keeps its original slot.
__global__ void mark_slots(int n,
                           const int* victims,
                           int holes,
                           int births,
                           int64_t* mapping,
                           int* donor,
                           const int* order,
                           int* dead) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    mapping[victims[r]] = r >= holes || r < births;
    if (r < holes) dead[victims[r]] = 1;
    donor[order[r]] = r < births ? r : -1;
}
__global__ void prepare_mrnf(
    int n, Inputs in, int* ids, double* keys, float* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto s = in.scales + 3 * i;
    auto w = in.window + in.stride * i;
    ids[i] = i;
    keys[i] = s[longest(s)];
    errors[i] = w[0] / fmaxf(1, w[8]);
}
__global__ void mark_retired(int n, const int* victims, int* dead) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dead[victims[i]] = 1;
}
__device__ double normal_draw(int i, int axis, uint64_t seed) {
    uint64_t key = seed + uint64_t(2 * axis + 1) * 0xd1342543de82ef95ULL;
    return sqrt(2 * race(i, key, 1)) *
           cos(2 * CUDART_PI * exp(-race(i, key + 0xd1342543de82ef95ULL, 1)));
}
__global__ void diffuse(int n,
                        float* points,
                        const float* logits,
                        const float* scales,
                        const float* window,
                        float lr,
                        uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || window[11 * i + 4] <= 0) return;
    float sigma = 50 * lr * powf(1 / (1 + expf(logits[i])), 150);
    if (sigma < 1e-12F) return;
    auto s = scales + 3 * i;
    float bound = expf(s[longest(s)]);
    for (int j = 0; j < 3; j++) {
        double normal = normal_draw(i, j, seed);
        points[3 * i + j] += fminf(bound, fmaxf(-bound, float(normal) * sigma));
    }
}

__global__ void mcmc_weights(
    int n, Inputs in, bool error, int64_t* dead, float* weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float alpha = opacity(in.logits[i]);
    dead[i] = !(alpha >= in.threshold) ||
              (in.radius_limit > 0 && in.radius[i] > in.radius_limit);
    float w = error ? in.window[i] : alpha;
    weights[i] = !dead[i] && isfinite(w) && w > 0 ? w : 0;
}

// ztensor scans int64 on device. Bound the total even for INT_MAX rows.
__global__ void quantize_weights(int n,
                                 const float* weights,
                                 const float* peak,
                                 const int64_t* dead,
                                 int64_t* mass) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (*peak == 0)
        mass[i] = 1 - dead[i];
    else
        mass[i] = weights[i] > 0
                      ? 1 + int64_t(double(weights[i]) / *peak * 0xffffffffU)
                      : 0;
}

__global__ void sample_mcmc(int n,
                            int size,
                            const int64_t* dead,
                            const int64_t* cdf,
                            uint64_t seed,
                            int64_t* index,
                            int* hits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    if (i < n && !dead[i]) {
        index[i] = i;
        return;
    }
    // Each destination gets an independent draw from the pre-refine rows.
    double u = exp(-race(i, seed, 1));
    int64_t target = min(int64_t(u * double(cdf[n - 1])), cdf[n - 1] - 1);
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (cdf[mid] <= target)
            lo = mid + 1;
        else
            hi = mid;
    }
    index[i] = lo;
    atomicAdd(hits + lo, 1);
}

__global__ void correct_mcmc(int size,
                             const float* logits,
                             const int64_t* index,
                             const int* hits,
                             bool* keep,
                             float* adjusted,
                             float* shrink) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int src = int(index[i]), copies = 1 + hits[src];
    keep[i] = copies == 1;
    adjusted[i] = logits[src];
    shrink[i] = 0;
    if (copies == 1) return;
    // Integral of 1-(1-p exp(-x²/2))^copies in units of sqrt(2 pi).
    // Bound optical depth at float saturation to limit cancellation.
    double alpha = fmin(1. - 0x1p-24, 1. / (1. + exp(-double(logits[src]))));
    if (alpha == 0) return;
    double p = -expm1(log1p(-alpha) / copies);
    double term = copies * p, integral = term;
    for (int k = 2; k <= copies; ++k) {
        term *= -p * (copies - k + 1) / k;
        integral += term / sqrt(double(k));
        if (fabs(term) < 1e-14 * alpha) break;
    }
    adjusted[i] = float(log(p / (1 - p)));
    shrink[i] = float(log(alpha / integral));
}

DensityPlan refine_mcmc(const TrainingOptions& config,
                        Inputs in,
                        const zt::Tensor& logits,
                        TrainingStep& step,
                        bool grow,
                        AppendBudget budget) {
    auto opt = logits.options();
    auto stream = zt::cuda::GetStream();
    int n = int(logits.numel());
    auto dead = zt::empty({n}, opt.dtype(zt::kLong));
    auto weights = zt::empty({n}, opt);
    mcmc_weights<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        in,
        config.mcmc_sampling == McmcSampling::Error,
        dead.data_ptr<int64_t>(),
        weights.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("MCMC weights");
    int removed = int(dead.sum().item<int64_t>());
    DensityPlan plan;
    step.candidates = weights.gt(0).to(zt::kLong).sum().item<int64_t>();
    if (!step.candidates) step.candidates = n - removed;
    int extra =
        grow ? std::min(std::max(1, int(double(n) * config.grow_fraction)),
                        std::max(0, int(config.max_gaussians) - n))
             : 0;
    if (removed == n) extra = 0;
    extra = budget.limit(step, extra, 0);
    int size = n + extra;
    plan.window = zt::zeros({size, in.stride}, opt);
    if (removed == n || (!extra && !removed)) return plan;
    auto peak = weights.max();
    step.pruned = step.refilled = step.relocated = removed;
    step.appended = extra;
    auto mass = zt::empty_like(dead);
    quantize_weights<<<blocks_for(n), kBlockSize, 0, stream>>>(
        n,
        weights.data_ptr<float>(),
        peak.data_ptr<float>(),
        dead.data_ptr<int64_t>(),
        mass.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("MCMC distribution");
    auto cdf = mass.cumsum(0);
    auto hits = zt::zeros({n}, opt.dtype(zt::kInt));
    plan.index = zt::empty({size}, opt.dtype(zt::kLong));
    plan.keep = zt::empty({size, 1}, opt.dtype(zt::kBool));
    plan.shrink = zt::empty({size, 1}, opt);
    plan.logits = zt::empty({size, 1}, opt);
    sample_mcmc<<<blocks_for(size), kBlockSize, 0, stream>>>(
        n,
        size,
        dead.data_ptr<int64_t>(),
        cdf.data_ptr<int64_t>(),
        in.seed,
        plan.index.data_ptr<int64_t>(),
        hits.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("MCMC sampling");
    correct_mcmc<<<blocks_for(size), kBlockSize, 0, stream>>>(
        size,
        in.logits,
        plan.index.data_ptr<int64_t>(),
        hits.data_ptr<int>(),
        plan.keep.data_ptr<bool>(),
        plan.logits.data_ptr<float>(),
        plan.shrink.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("MCMC correction");
    return plan;
}

__global__ void covariance_noise(int n,
                                 float* means,
                                 const float* logits,
                                 const float* scales,
                                 const float* rotations,
                                 float lr,
                                 uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float factor = 5e5F * lr / (1 + expf(100 * opacity(logits[i]) - .5F));
    if (!factor) return;
    float q[4] = {}, r[3][3];
    if (!normalize_quaternion(rotations + 4 * i, q)) return;
    quaternion_matrix(q, r);
    // Rotate independent standard normals scaled by the eigenvalues of Sigma.
    for (int j = 0; j < 3; ++j) {
        double z = normal_draw(i, j, seed);
        float delta = factor * expf(2 * scales[3 * i + j]) * float(z);
        for (int k = 0; k < 3; ++k) means[3 * i + k] += r[k][j] * delta;
    }
}

struct Outputs {
    int64_t* index;
    bool* keep;
    float *offsets, *shrink, *logits, *window;
};
__global__ void emit_rows(int n,
                          Inputs in,
                          const int* victims,
                          int holes,
                          const int64_t* slots,
                          const int* donor,
                          const int* dead,
                          bool full,
                          bool noise,
                          Outputs out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || dead[i]) return;
    auto w = in.window + in.stride * i;
    int rank = donor[i];
    bool split = rank >= 0;
    auto s = in.scales + 3 * i;
    int a = longest(s);
    float alpha = opacity(in.logits[i]);
    bool decay =
        in.policy == DensityPolicy::Mrnf && !covered(in, i) && w[4] > 0;
    float adjusted = alpha * (decay ? .996F : 1.F);
    float shrink = 0;
    if (in.stride == 11) {
        float reach =
            covered(in, i) ? fminf(1, w[3] / fmaxf(alpha, 1e-12F)) : 1;
        float strength = w[4] > 0 ? in.remaining * reach : 0;
        decay = w[4] > 0 && strength > 0;
        adjusted = decay ? fmaxf(1e-8F, alpha - .004F * strength) : alpha;
        shrink = log1pf(-.002F * strength);
        if (in.shrink_screen && w[10] > .586511F)
            shrink -= .847085F * logf(w[10] / .586511F) * reach;
    }
    bool relocate = in.policy == DensityPolicy::Mcmc;
    bool igs_split = split && in.stride == 2;
    if (igs_split) adjusted *= .6F;
    bool conserve = split && !igs_split && (full || relocate);
    if (conserve) adjusted = adjusted / (1 + sqrtf(1 - adjusted));
    float q[4] = {}, r[3][3];
    normalize_quaternion(in.rotations + 4 * i, q);
    quaternion_matrix(q, r);
    for (int k = 0; k <= (split ? 1 : 0); k++) {
        int64_t dst = k ? (rank < holes ? slots[victims[rank]] - 1
                                        : slots[n - 1] + rank - holes)
                        : slots[i] - 1;
        out.index[dst] = i;
        out.keep[dst] = !split;
        auto next = out.window + dst * in.stride;
        if (!split && in.stride != 2) {
            next[5] = w[5] + 1;
            if (in.stride == 11) {
                next[3] = w[3];
                next[6] = in.history * w[6] + w[2];
                next[7] = in.history * w[7] + w[4];
                next[9] = w[9];
            }
        }
        float p = fminf(.99999994F, fmaxf(1e-12F, adjusted));
        out.logits[dst] =
            (decay || conserve || igs_split) ? logf(p / (1 - p)) : in.logits[i];
        for (int j = 0; j < 3; j++) {
            float delta = 0,
                  scale = in.stride == 11 ? shrink : (decay ? logf(.998F) : 0);
            if (split) {
                if (relocate) {
                    // Match the 1D integral of two coincident alpha-composited
                    // copies.
                    scale += logf(alpha / (2 * p - p * p * .70710678F));
                } else {
                    if (igs_split)
                        scale += logf(j == a ? .5F : .85F);
                    else if (full && in.stride == 11) {
                        int b = (a + 1) % 3, c = (a + 2) % 3;
                        if (j == a || j == (s[b] < s[c] ? b : c))
                            scale += logf(.7F);
                    } else if (j == a)
                        scale -= logf(1.6F);
                    delta = (k ? -.5F : .5F) * expf(s[a]) * r[j][a];
                }
                if (noise) {
                    float draw = float(
                        exp(-race(i, in.seed + 1237ULL * (1 + j + 3 * k), 1)));
                    delta += (draw - .5F) * .2F * expf(s[a]) * (1 - alpha);
                }
            }
            out.offsets[3 * dst + j] = delta;
            out.shrink[3 * dst + j] = scale;
        }
    }
}
}  // namespace
zt::Tensor mcmc_noise(const zt::Tensor& means,
                      const zt::Tensor& logits,
                      const zt::Tensor& scales,
                      const zt::Tensor& rotations,
                      float lr,
                      uint64_t seed) {
    const zt::CUDAScopedDevice guard(means.device());
    auto out = means.clone();
    int n = int(means.size(0));
    if (n) {
        covariance_noise<<<blocks_for(n),
                           kBlockSize,
                           0,
                           zt::cuda::GetStream()>>>(n,
                                                    out.data_ptr<float>(),
                                                    logits.data_ptr<float>(),
                                                    scales.data_ptr<float>(),
                                                    rotations.data_ptr<float>(),
                                                    lr,
                                                    seed);
        ZT_CUDA_GET_LAST_ERROR("MCMC noise");
    }
    return out;
}
zt::Tensor perturb(const zt::Tensor& means,
                   const zt::Tensor& logits,
                   const zt::Tensor& scales,
                   const zt::Tensor& window,
                   float lr,
                   uint64_t seed) {
    const zt::CUDAScopedDevice guard(means.device());
    auto out = means.clone();
    int n = static_cast<int>(means.size(0));
    if (n) {
        diffuse<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
            n,
            out.data_ptr<float>(),
            logits.data_ptr<float>(),
            scales.data_ptr<float>(),
            window.data_ptr<float>(),
            lr,
            seed);
        ZT_CUDA_GET_LAST_ERROR("MRNF noise");
    }
    return out;
}
zt::Tensor density_maps(const zt::Tensor& image,
                        const zt::Tensor& target,
                        const zt::Tensor& contrast) {
    const zt::CUDAScopedDevice guard(image.device());
    ZT_CHECK(image.numel() <= std::numeric_limits<int>::max(),
             "density map exceeds CUDA index range");
    int n = static_cast<int>(image.numel() / 3);
    auto maps = zt::empty({2, image.size(1), image.size(2)}, image.options());
    pixel_maps<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        static_cast<int>(image.size(2)),
        image.data_ptr<float>(),
        target.data_ptr<float>(),
        contrast.defined() ? contrast.data_ptr<float>() : nullptr,
        maps.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("pixel maps");
    return maps;
}
zt::Tensor accumulate(const zt::Tensor& previous,
                      const zt::Tensor& stats,
                      const zt::Tensor& scores,
                      const zt::Tensor& radius,
                      float diameter_scale) {
    const zt::CUDAScopedDevice guard(previous.device());
    int n = static_cast<int>(previous.size(0));
    if (previous.size(1) == 11)
        ZT_CHECK(radius.defined() && radius.device() == previous.device() &&
                     radius.numel() == n && radius.is_contiguous() &&
                     radius.scalar_type() == zt::kInt,
                 "MRNF requires projected radii");
    auto out = zt::empty_like(previous);
    zt::Tensor median;
    if (previous.size(1) == 2) {
        median = zt::empty({1}, previous.options());
        igs_statistics_for(scores, 1, nullptr, median.data_ptr<float>());
    }
    fold_views<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        previous.data_ptr<float>(),
        stats.data_ptr<float>(),
        scores.data_ptr<float>(),
        static_cast<int>(previous.size(1)),
        radius.defined() ? radius.data_ptr<int>() : nullptr,
        median.defined() ? median.data_ptr<float>() : nullptr,
        diameter_scale,
        out.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("fold views");
    return out;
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
    const zt::CUDAScopedDevice guard(logits.device());
    auto stream = zt::cuda::GetStream();
    auto opt = logits.options();
    int n = static_cast<int>(logits.numel());
    if (!n) return {};
    const bool adaptive = config.adaptive_mrnf();
    ZT_CHECK(window.size(1) == config.window_width(),
             "unexpected density history width");
    const float views =
        static_cast<float>(std::max<uint64_t>(1, config.training_views));
    Inputs in{
        window.data_ptr<float>(),
        logits.data_ptr<float>(),
        scales.data_ptr<float>(),
        rotations.data_ptr<float>(),
        radius.data_ptr<float>(),
        config.density_policy,
        config.min_opacity,
        float(config.max_screen_radius),
        config.scene_extent * config.clone_scale_fraction,
        config.seed + step.iteration,
        config.window_width(),
        std::max(0.F, 1 - static_cast<float>(config.densify_interval) / views),
        std::max(1.F, .05F * views),
        adaptive ? 1 - float(step.iteration) / float(config.total_steps) : 1,
        1,
        2,
        !grow};
    if (config.multi_mcmc())
        return refine_mcmc(config, in, logits, step, grow, budget);
    auto ints = opt.dtype(zt::kInt);
    auto ids = zt::empty({n}, ints), order = zt::empty_like(ids),
         dead = zt::empty_like(ids), victims = zt::empty_like(ids),
         donor = zt::empty_like(ids);
    auto keys = zt::empty({n}, opt.dtype(zt::kDouble)),
         sorted = zt::empty_like(keys);
    auto counts = zt::zeros({3}, ints);
    int blocks = blocks_for(n);
    auto sort = [&](zt::Tensor& dest) {
        stable_radix_sort(opt,
                          keys.data_ptr<double>(),
                          sorted.data_ptr<double>(),
                          ids.data_ptr<int>(),
                          dest.data_ptr<int>(),
                          n,
                          64,
                          stream);
    };
    if (adaptive) {
        in.warmup = std::max(2,
                             int(std::ceil(double(config.training_views) /
                                           double(std::max<uint64_t>(
                                               1, config.densify_interval)))));
        auto errors = zt::empty({n}, opt);
        prepare_mrnf<<<blocks, kBlockSize, 0, stream>>>(
            n,
            in,
            ids.data_ptr<int>(),
            keys.data_ptr<double>(),
            errors.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("prepare MRNF");
        sort(order);
        in.large = 6 * std::exp(float(sorted[n / 2].item<double>()));
        in.mean_error = std::max(1e-12F, errors.mean().item<float>());
    }
    const bool igs = config.scheduled_igs();
    int requested = 0;
    if (igs) {
        const auto period = config.opacity_reset_interval;
        // A reset is applied after the Refine on the same step.
        const auto elapsed =
            period && step.iteration ? (step.iteration - 1) % period + 1 : 0;
        step.igs_recovery = elapsed && step.iteration > elapsed &&
                            elapsed <= config.densify_interval;
        classify_igs<<<blocks, kBlockSize, 0, stream>>>(n,
                                                        in,
                                                        step.igs_recovery,
                                                        ids.data_ptr<int>(),
                                                        dead.data_ptr<int>(),
                                                        counts.data_ptr<int>());
        ZT_CUDA_GET_LAST_ERROR("classify IGS+");
        int live = n - counts[0].item<int>();
        step.igs_target = grow ? igs_target(config,
                                            initial_rows < 0 ? n : initial_rows,
                                            step.iteration)
                               : live;
        requested = int(std::clamp<int64_t>(step.igs_target - live, 0, live));
        requested = budget.limit(step, requested, n - live);
        auto stats = zt::empty({3}, opt);
        auto ptr = stats.data_ptr<float>();
        igs_statistics_for(window,
                           0,
                           dead.data_ptr<int>(),
                           ptr,
                           int(std::min<int64_t>(n, 4LL * requested)),
                           ptr + 2);
        igs_statistics_for(window, 1, dead.data_ptr<int>(), ptr + 1);
        rank_igs<<<blocks, kBlockSize, 0, stream>>>(n,
                                                    in,
                                                    dead.data_ptr<int>(),
                                                    ptr,
                                                    keys.data_ptr<double>(),
                                                    counts.data_ptr<int>());
    } else
        rank_sources<<<blocks, kBlockSize, 0, stream>>>(n,
                                                        in,
                                                        ids.data_ptr<int>(),
                                                        keys.data_ptr<double>(),
                                                        counts.data_ptr<int>(),
                                                        dead.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("rank sources");
    sort(order);
    auto host = counts.cpu();
    int removed = host.data_ptr<int>()[0], candidates = host.data_ptr<int>()[1];
    step.candidates = candidates;
    if (igs) {
        int missing = std::max(0, requested - candidates);
        step.edge_fallback = std::min(missing, host.data_ptr<int>()[2]);
        step.uniform_fallback = missing - step.edge_fallback;
        candidates = n - removed;
    }
    const int cap = grow ? static_cast<int>(config.max_gaussians) : 0;
    const bool near_cap = adaptive && grow && n <= cap && n >= .98 * cap;
    if (near_cap && !first_cap) first_cap = step.iteration;
    const double progress = double(step.iteration) /
                            double(std::max<uint64_t>(1, config.grow_until));
    // Protect the prefix reserved for donors before either victim pass.
    auto victims_by_cost = [&](int protect, bool retirement) {
        auto eligible = zt::zeros({1}, ints);
        rank_victims<<<blocks, kBlockSize, 0, stream>>>(
            n,
            in,
            order.data_ptr<int>(),
            protect,
            dead.data_ptr<int>(),
            keys.data_ptr<double>(),
            eligible.data_ptr<int>(),
            retirement);
        ZT_CUDA_GET_LAST_ERROR("rank victims");
        sort(victims);
        return eligible.item<int>();
    };
    const int increment =
        adaptive ? int(std::round(double(candidates) * config.grow_fraction))
                 : n / 20;
    auto growth_count = [&](int freed) {
        int limit = adaptive
                        ? std::max(freed, increment)
                        : freed + std::min(n - freed, std::max(1, increment));
        return std::min({candidates, std::max(0, cap - (n - freed)), limit});
    };
    auto exchange_budget = [&](int freed) {
        if (!near_cap || n - freed < .98 * cap) return 0;
        return std::max(
            0,
            int(.025 * (1 + std::cos(CUDART_PI * progress)) * (n - freed)) -
                freed / 2);
    };
    if (near_cap && first_cap < config.grow_until) {
        double taper = double(config.grow_until - step.iteration) /
                       double(config.grow_until - first_cap);
        int budget = std::min(candidates - growth_count(removed),
                              int(.015 * taper * (n - removed)));
        if (budget > 0) {
            int eligible = victims_by_cost(
                growth_count(removed) + budget +
                    std::min(candidates - growth_count(removed) - budget,
                             exchange_budget(removed)),
                true);
            int retired = std::min(budget, eligible);
            if (retired) {
                mark_retired<<<blocks_for(retired), kBlockSize, 0, stream>>>(
                    retired,
                    victims.data_ptr<int>() + removed,
                    dead.data_ptr<int>());
                ZT_CUDA_GET_LAST_ERROR("retire");
                removed += retired;
                step.retired = retired;
            }
        }
    }
    step.pruned = removed;
    const int growth =
        igs ? requested : budget.limit(step, growth_count(removed), removed);
    int quota = exchange_budget(removed);
    if (!adaptive && config.density_policy == DensityPolicy::Mrnf && n == cap) {
        quota = std::max(0, std::max(1, n / 100) - removed);
    }
    quota = std::min(candidates - growth, quota);
    int exchange = std::min(quota, victims_by_cost(growth + quota, false));
    int holes = removed + exchange, births = growth + exchange,
        size = n - holes + births;
    step.exchanged = exchange;
    step.refilled = std::min(holes, births);
    step.appended = births - step.refilled;
    if (config.density_policy == DensityPolicy::Mcmc)
        step.relocated = births;
    else
        step.split = births;
    auto slots = zt::empty({n}, opt.dtype(zt::kLong));
    mark_slots<<<blocks, kBlockSize, 0, stream>>>(n,
                                                  victims.data_ptr<int>(),
                                                  holes,
                                                  births,
                                                  slots.data_ptr<int64_t>(),
                                                  donor.data_ptr<int>(),
                                                  order.data_ptr<int>(),
                                                  dead.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("mark slots");
    slots = slots.cumsum(0);
    DensityPlan plan{zt::empty({size}, opt.dtype(zt::kLong)),
                     zt::empty({size, 1}, opt.dtype(zt::kBool)),
                     zt::empty({size, 3}, opt),
                     zt::empty({size, 3}, opt)};
    plan.logits = zt::empty({size, 1}, opt);
    plan.first_cap = first_cap;
    plan.window = zt::zeros({size, config.window_width()}, opt);
    if (size) {
        Outputs out{plan.index.data_ptr<int64_t>(),
                    plan.keep.data_ptr<bool>(),
                    plan.offsets.data_ptr<float>(),
                    plan.shrink.data_ptr<float>(),
                    plan.logits.data_ptr<float>(),
                    plan.window.data_ptr<float>()};
        emit_rows<<<blocks, kBlockSize, 0, stream>>>(n,
                                                     in,
                                                     victims.data_ptr<int>(),
                                                     holes,
                                                     slots.data_ptr<int64_t>(),
                                                     donor.data_ptr<int>(),
                                                     dead.data_ptr<int>(),
                                                     near_cap || size >= cap,
                                                     config.position_noise,
                                                     out);
        ZT_CUDA_GET_LAST_ERROR("emit density rows");
    }
    return plan;
}

}  // namespace raster_cuda
}  // namespace zsplat
