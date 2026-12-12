// CUDA backend of the rasterizer.
// Independent implementation of the 3DGS projection pipeline following EWA
// splatting (Zwicker et al., 2002); the reference rasterizer is used only to
// cross-check behavior, see docs/PHASE4_RASTER.md.

#include <cmath>
#include <cstdint>
#include <limits>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "RasterCUDA.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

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

__device__ int clamp_tile(float tile, int extent) {
    return static_cast<int>(fminf(static_cast<float>(extent), fmaxf(0, tile)));
}

__device__ TileRect tile_rect(float2 center,
                              int radius,
                              int grid_x,
                              int grid_y) {
    return {
        clamp_tile(floorf((center.x - radius) / kTileSize), grid_x),
        clamp_tile(floorf((center.y - radius) / kTileSize), grid_y),
        clamp_tile(ceilf((center.x + radius) / kTileSize), grid_x),
        clamp_tile(ceilf((center.y + radius) / kTileSize), grid_y),
    };
}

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
                                  const float* __restrict__ opacity_logits,
                                  const float* __restrict__ sh_dc,
                                  const float* __restrict__ sh_rest,
                                  float2* out_means2d,
                                  float* out_depths,
                                  float* out_cov3d,
                                  float* out_conic,
                                  float4* out_conic_opacity,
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

    // World to camera, Xc = R * Xw + t (R row-major), then near-plane cull.
    const float tx =
        cam.view[0] * px + cam.view[1] * py + cam.view[2] * pz + cam.tvec[0];
    const float ty =
        cam.view[3] * px + cam.view[4] * py + cam.view[5] * pz + cam.tvec[1];
    const float tz =
        cam.view[6] * px + cam.view[7] * py + cam.view[8] * pz + cam.tvec[2];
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
    const int tile_count =
        (rect.x_end - rect.x_begin) * (rect.y_end - rect.y_begin);
    if (tile_count == 0) {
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

    out_means2d[idx] = center;
    out_depths[idx] = tz;
    out_cov3d[6 * idx + 0] = sigma[0][0];
    out_cov3d[6 * idx + 1] = sigma[0][1];
    out_cov3d[6 * idx + 2] = sigma[0][2];
    out_cov3d[6 * idx + 3] = sigma[1][1];
    out_cov3d[6 * idx + 4] = sigma[1][2];
    out_cov3d[6 * idx + 5] = sigma[2][2];
    const float opacity = 1.0F / (1.0F + expf(-opacity_logits[idx]));
    const float4 conic =
        make_float4(cyy * det_inv, -cxy * det_inv, cxx * det_inv, opacity);
    out_conic[3 * idx + 0] = conic.x;
    out_conic[3 * idx + 1] = conic.y;
    out_conic[3 * idx + 2] = conic.z;
    out_conic_opacity[idx] = conic;
    out_radii[idx] = radius;
    out_tiles_touched[idx] = tile_count;
}

__global__ void emit_instances(int count,
                               int grid_x,
                               int grid_y,
                               const float2* centers,
                               const float* depths,
                               const int* radii,
                               const int64_t* offsets,
                               uint64_t* keys,
                               int* points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count || radii[idx] == 0) {
        return;
    }

    const TileRect rect = tile_rect(centers[idx], radii[idx], grid_x, grid_y);
    int64_t offset = idx == 0 ? 0 : offsets[idx - 1];
    const uint32_t depth_bits = __float_as_uint(depths[idx]);
    for (int y = rect.y_begin; y < rect.y_end; ++y) {
        for (int x = rect.x_begin; x < rect.x_end; ++x) {
            const uint64_t tile = y * grid_x + x;
            keys[offset] = (tile << 32) | depth_bits;
            points[offset] = idx;
            ++offset;
        }
    }
}

__global__ void identify_tile_ranges(int count,
                                     const uint64_t* sorted_keys,
                                     int2* ranges) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const uint64_t tile = sorted_keys[idx] >> 32;
    if (idx == 0 || (sorted_keys[idx - 1] >> 32) != tile) {
        ranges[tile].x = idx;
    }
    if (idx == count - 1 || (sorted_keys[idx + 1] >> 32) != tile) {
        ranges[tile].y = idx + 1;
    }
}

struct Splat {
    float2 center;
    float4 conic_opacity;
    float3 color;
};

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
            const int64_t id = points[start + lane];
            batch[lane] = {
                centers[id],
                conic_opacity[id],
                make_float3(rgb[3 * id], rgb[3 * id + 1], rgb[3 * id + 2])};
        }
        __syncthreads();

        for (int i = 0; !done && i < length; ++i) {
            const Splat splat = batch[i];
            const float dx = (static_cast<float>(x) + 0.5F) - splat.center.x;
            const float dy = (static_cast<float>(y) + 0.5F) - splat.center.y;
            const float4 conic = splat.conic_opacity;
            const float power =
                -0.5F * (conic.x * dx * dx + conic.z * dy * dy) -
                conic.y * dx * dy;
            if (power > 0.0F) {
                continue;
            }
            const float opacity = conic.w * expf(power);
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

}  // namespace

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

    const RenderCamera& camera = context.camera;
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
    cam.grid_x = static_cast<int>(context.tile_grid_x);
    cam.grid_y = static_cast<int>(context.tile_grid_y);

    cudaStream_t stream = zt::cuda::GetStream();
    preprocess_kernel<<<blocks_for(num), kBlockSize, 0, stream>>>(
        num,
        context.sh_degree,
        static_cast<int>(sh_rest.size(1)),
        context.options.scale_modifier,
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
        static_cast<float*>(context.rgb.data_ptr()),
        static_cast<bool*>(context.clamped.data_ptr()),
        static_cast<int*>(context.radii.data_ptr()),
        context.tiles_touched.data_ptr<int64_t>());
    ZT_CUDA_GET_LAST_ERROR("zsplat raster_preprocess kernel launch");
}

void bin_and_sort(RenderContext& context) {
    const int count = static_cast<int>(context.size);
    const int64_t tile_count = context.tile_grid_x * context.tile_grid_y;
    const auto options = zt::TensorOptions().device(context.depths.device());
    const auto index_options = options.dtype(zt::kInt);
    const auto long_options = options.dtype(zt::kLong);
    const auto byte_options = options.dtype(zt::kByte);
    cudaStream_t stream = zt::cuda::GetStream();

    context.point_offsets = zt::empty({count}, long_options);
    int64_t instances = 0;
    size_t scan_bytes = 0;
    if (count > 0) {
        // ztensor's CUDA cumsum stages through CPU in the pinned version.
        const auto* counts = context.tiles_touched.data_ptr<int64_t>();
        auto* offsets = context.point_offsets.data_ptr<int64_t>();
        ZT_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, scan_bytes, counts, offsets, count, stream));
        zt::Tensor scratch =
            zt::empty({static_cast<int64_t>(scan_bytes)}, byte_options);
        ZT_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            scratch.data_ptr(), scan_bytes, counts, offsets, count, stream));
        ZT_CUDA_CHECK(cudaMemcpyAsync(&instances,
                                      offsets + count - 1,
                                      sizeof(instances),
                                      cudaMemcpyDeviceToHost,
                                      stream));
        ZT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    ZT_CHECK(instances <= std::numeric_limits<int>::max(),
             "raster tile instance count exceeds the CUDA index limit: {}",
             instances);
    context.point_list = zt::empty({instances}, index_options);
    context.tile_ranges = zt::zeros({tile_count, 2}, index_options);
    if (instances == 0) {
        return;
    }

    zt::Tensor keys = zt::empty({instances}, long_options);
    zt::Tensor sorted_keys = zt::empty({instances}, long_options);
    zt::Tensor points = zt::empty({instances}, index_options);
    auto* keys_ptr = static_cast<uint64_t*>(keys.data_ptr());
    auto* sorted_keys_ptr = static_cast<uint64_t*>(sorted_keys.data_ptr());
    emit_instances<<<blocks_for(count), kBlockSize, 0, stream>>>(
        count,
        static_cast<int>(context.tile_grid_x),
        static_cast<int>(context.tile_grid_y),
        static_cast<const float2*>(context.means2D.data_ptr()),
        context.depths.data_ptr<float>(),
        context.radii.data_ptr<int>(),
        context.point_offsets.data_ptr<int64_t>(),
        keys_ptr,
        points.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("zsplat emit_instances kernel launch");

    int end_bit = 32;
    for (int64_t max_tile = tile_count - 1; max_tile > 0; max_tile >>= 1) {
        ++end_bit;
    }
    const int num_instances = static_cast<int>(instances);
    size_t sort_bytes = 0;
    ZT_CUDA_CHECK(
        cub::DeviceRadixSort::SortPairs(nullptr,
                                        sort_bytes,
                                        keys_ptr,
                                        sorted_keys_ptr,
                                        points.data_ptr<int>(),
                                        context.point_list.data_ptr<int>(),
                                        num_instances,
                                        0,
                                        end_bit,
                                        stream));
    zt::Tensor scratch =
        zt::empty({static_cast<int64_t>(sort_bytes)}, byte_options);
    ZT_CUDA_CHECK(
        cub::DeviceRadixSort::SortPairs(scratch.data_ptr(),
                                        sort_bytes,
                                        keys_ptr,
                                        sorted_keys_ptr,
                                        points.data_ptr<int>(),
                                        context.point_list.data_ptr<int>(),
                                        num_instances,
                                        0,
                                        end_bit,
                                        stream));
    identify_tile_ranges<<<blocks_for(num_instances), kBlockSize, 0, stream>>>(
        num_instances,
        sorted_keys_ptr,
        static_cast<int2*>(context.tile_ranges.data_ptr()));
    ZT_CUDA_GET_LAST_ERROR("zsplat identify_tile_ranges kernel launch");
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

}  // namespace raster_cuda
}  // namespace zsplat
