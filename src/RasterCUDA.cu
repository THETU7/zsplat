// CUDA backend of the rasterizer, stage 4.1: per-Gaussian preprocessing.
// Independent implementation of the 3DGS projection pipeline following EWA
// splatting (Zwicker et al., 2002); the reference rasterizer is used only to
// cross-check behavior, see docs/PHASE4_RASTER.md.

#include <cmath>
#include <cstdint>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"

#include "RasterCUDA.h"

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
constexpr int kTileSize = 16;

// Camera-side kernel inputs, passed BY VALUE: kernel parameters are copied
// at launch time, so pointing the kernel at host stack arrays in the
// launcher would dangle once the (asynchronous) launch returns.
struct CameraArgs {
    float fx;
    float fy;
    float cx;
    float cy;
    float tan_fovx;
    float tan_fovy;
    float view[9];    // row-major world-to-camera rotation
    float tvec[3];    // world-to-camera translation
    float campos[3];  // camera center in world space
    int grid_x;
    int grid_y;
};

// Real SH basis for a unit direction, one value per coefficient slot in the
// PLY exchange order (degree-major, 16 slots for degree 3). The degree-2/3
// constant arrays are function-local constexpr: nvcc cannot address
// namespace-scope constexpr arrays from device code.
__device__ void sh_basis(float x, float y, float z, float* basis) {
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
}

__global__ void preprocess_kernel(int num,
                                  int degree,
                                  int rest_width,
                                  float scale_modifier,
                                  CameraArgs cam,
                                  const float* __restrict__ means,
                                  const float* __restrict__ log_scales,
                                  const float* __restrict__ rotations,
                                  const float* __restrict__ sh_dc,
                                  const float* __restrict__ sh_rest,
                                  float2* out_means2d,
                                  float* out_depths,
                                  float* out_cov3d,
                                  float* out_conic,
                                  float* out_rgb,
                                  bool* out_clamped,
                                  int* out_radii) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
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

    const float px = means[3 * idx];
    const float py = means[3 * idx + 1];
    const float pz = means[3 * idx + 2];

    // World to camera, Xc = R * Xw + t (R row-major), then near-plane cull.
    const float tx =
        cam.view[0] * px + cam.view[1] * py + cam.view[2] * pz + cam.tvec[0];
    const float ty =
        cam.view[3] * px + cam.view[4] * py + cam.view[5] * pz + cam.tvec[1];
    const float tz =
        cam.view[6] * px + cam.view[7] * py + cam.view[8] * pz + cam.tvec[2];
    if (tz <= kNearPlane) {
        return;
    }

    // Full-intrinsics projection to continuous pixel coordinates.
    const float u = cam.fx * tx / tz + cam.cx;
    const float v = cam.fy * ty / tz + cam.cy;

    // World covariance Sigma = R * diag(s^2) * R^T from the raw activations;
    // the quaternion is normalized before use.
    float s2[3];
    for (int k = 0; k < 3; ++k) {
        const float s = scale_modifier * expf(log_scales[3 * idx + k]);
        s2[k] = s * s;
    }
    float q[4] = {rotations[4 * idx],
                  rotations[4 * idx + 1],
                  rotations[4 * idx + 2],
                  rotations[4 * idx + 3]};
    const float qnorm =
        sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (qnorm == 0.0F) {
        return;
    }
    const float w = q[0] / qnorm;
    const float qx = q[1] / qnorm;
    const float qy = q[2] / qnorm;
    const float qz = q[3] / qnorm;
    const float rot[3][3] = {{1.0F - 2.0F * (qy * qy + qz * qz),
                              2.0F * (qx * qy - w * qz),
                              2.0F * (qx * qz + w * qy)},
                             {2.0F * (qx * qy + w * qz),
                              1.0F - 2.0F * (qx * qx + qz * qz),
                              2.0F * (qy * qz - w * qx)},
                             {2.0F * (qx * qz - w * qy),
                              2.0F * (qy * qz + w * qx),
                              1.0F - 2.0F * (qx * qx + qy * qy)}};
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
    const float limx = kFovClamp * cam.tan_fovx;
    const float limy = kFovClamp * cam.tan_fovy;
    const float cjx = fminf(limx, fmaxf(-limx, tx / tz)) * tz;
    const float cjy = fminf(limy, fmaxf(-limy, ty / tz)) * tz;
    const float jx = cam.fx / tz;
    const float jxz = -cam.fx * cjx / (tz * tz);
    const float jy = cam.fy / tz;
    const float jyz = -cam.fy * cjy / (tz * tz);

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

    // Screen covariance J * Sigma_c * J^T plus the 0.3 low-pass dilation.
    const float cxx = jx * jx * sc[0][0] + 2.0F * jx * jxz * sc[0][2] +
                      jxz * jxz * sc[2][2] + kLowPassVariance;
    const float cxy = jx * jy * sc[0][1] + jx * jyz * sc[0][2] +
                      jxz * jy * sc[1][2] + jxz * jyz * sc[2][2];
    const float cyy = jy * jy * sc[1][1] + 2.0F * jy * jyz * sc[1][2] +
                      jyz * jyz * sc[2][2] + kLowPassVariance;

    // Conic (inverse covariance) and the 3-sigma screen radius from the
    // larger eigenvalue, with the reference's discriminant floor.
    const float det = cxx * cyy - cxy * cxy;
    if (det == 0.0F) {
        return;
    }
    const float det_inv = 1.0F / det;
    const float mid = 0.5F * (cxx + cyy);
    const float root = sqrtf(fmaxf(kDiscriminantFloor, mid * mid - det));
    const float lambda_max = fmaxf(mid + root, mid - root);
    const int radius = static_cast<int>(ceilf(3.0F * sqrtf(lambda_max)));

    // Rectangle of 16x16-pixel tiles covered by the 3-sigma disc; an empty
    // rectangle culls the Gaussian.
    const int rect_min_x =
        min(cam.grid_x, max(0, static_cast<int>((u - radius) / kTileSize)));
    const int rect_max_x =
        min(cam.grid_x,
            max(0, static_cast<int>((u + radius + kTileSize - 1) / kTileSize)));
    const int rect_min_y =
        min(cam.grid_y, max(0, static_cast<int>((v - radius) / kTileSize)));
    const int rect_max_y =
        min(cam.grid_y,
            max(0, static_cast<int>((v + radius + kTileSize - 1) / kTileSize)));
    if ((rect_max_x - rect_min_x) * (rect_max_y - rect_min_y) == 0) {
        return;
    }

    // View-dependent SH color: direction from the camera center to the
    // Gaussian, basis in PLY order, +0.5 offset, clamped at 0 with the clamp
    // flags recorded for the backward.
    float dx = px - cam.campos[0];
    float dy = py - cam.campos[1];
    float dz = pz - cam.campos[2];
    const float dlen = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dlen > 0.0F) {
        dx /= dlen;
        dy /= dlen;
        dz /= dlen;
    } else {
        dx = 0.0F;
        dy = 0.0F;
        dz = 0.0F;
    }
    float basis[16];
    sh_basis(dx, dy, dz, basis);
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

    out_means2d[idx] = make_float2(u, v);
    out_depths[idx] = tz;
    out_cov3d[6 * idx + 0] = sigma[0][0];
    out_cov3d[6 * idx + 1] = sigma[0][1];
    out_cov3d[6 * idx + 2] = sigma[0][2];
    out_cov3d[6 * idx + 3] = sigma[1][1];
    out_cov3d[6 * idx + 4] = sigma[1][2];
    out_cov3d[6 * idx + 5] = sigma[2][2];
    out_conic[3 * idx + 0] = cyy * det_inv;
    out_conic[3 * idx + 1] = -cxy * det_inv;
    out_conic[3 * idx + 2] = cxx * det_inv;
    out_radii[idx] = radius;
}

}  // namespace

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
                       RenderContext& context) {
    zt::CUDAScopedDevice scoped(means.device());
    const int num = static_cast<int>(means.size(0));
    if (num == 0) {
        return;
    }

    CameraArgs cam;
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
    cam.grid_x = static_cast<int>(tile_grid_x);
    cam.grid_y = static_cast<int>(tile_grid_y);

    cudaStream_t stream = zt::cuda::GetStream();
    preprocess_kernel<<<(num + 255) / 256, 256, 0, stream>>>(
        num,
        sh_degree,
        static_cast<int>(sh_rest.size(1)),
        scale_modifier,
        cam,
        static_cast<const float*>(means.data_ptr()),
        static_cast<const float*>(log_scales.data_ptr()),
        static_cast<const float*>(rotations.data_ptr()),
        static_cast<const float*>(sh_dc.data_ptr()),
        sh_rest.size(0) > 0 && sh_rest.size(1) > 0
            ? static_cast<const float*>(sh_rest.data_ptr())
            : nullptr,
        static_cast<float2*>(context.means2D.data_ptr()),
        static_cast<float*>(context.depths.data_ptr()),
        static_cast<float*>(context.cov3D.data_ptr()),
        static_cast<float*>(context.conic.data_ptr()),
        static_cast<float*>(context.rgb.data_ptr()),
        static_cast<bool*>(context.clamped.data_ptr()),
        static_cast<int*>(context.radii.data_ptr()));
    ZT_CUDA_GET_LAST_ERROR("zsplat raster_preprocess kernel launch");
}

}  // namespace raster_cuda
}  // namespace zsplat
