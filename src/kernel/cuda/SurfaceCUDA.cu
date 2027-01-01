// CUDA counterparts of the viewer's composite, normal and depth shaders.
#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "kernel/Raster.h"

namespace zsplat::kernel::cuda {
namespace {

constexpr int kThreads = 256;

int blocks(int count) { return 1 + (count - 1) / kThreads; }

__device__ void store(float* out, int64_t count, int i, float3 v) {
    out[i] = v.x;
    out[count + i] = v.y;
    out[2 * count + i] = v.z;
}

__device__ bool visible(float z, float alpha) {
    return z > 0 && z < 1e9F && alpha >= 0.02F && isfinite(alpha);
}

__device__ float3 position(float x, float y, float z, float4 k) {
    return make_float3((x / k.x) * z, (y / k.y) * z, z);
}

__device__ float3 difference(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ float3 surface_normal(const float* depth,
                                 const float* alpha,
                                 int i,
                                 int width,
                                 int count,
                                 float4 k) {
    const float3 empty = make_float3(0, 0, 0);
    const int col = i % width;
    if (i < width || i >= count - width || col == 0 || col == width - 1)
        return empty;

    const float z = depth[i];
    if (!visible(z, alpha[i]) || z <= 1e-6F) return empty;
    const float limit = 0.05F * fmaxf(z, 1e-4F);
    const int neighbors[] = {i - 1, i + 1, i - width, i + width};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = neighbors[j];
        const float d = depth[p];
        if (!visible(d, alpha[p]) || d <= 1e-6F || fabsf(d - z) > limit)
            return empty;
    }

    const float x = col + 0.5F - k.z;
    const float y = i / width + 0.5F - k.w;
    const auto a = difference(position(x + 1, y, depth[i + 1], k),
                              position(x - 1, y, depth[i - 1], k));
    const auto b = difference(position(x, y + 1, depth[i + width], k),
                              position(x, y - 1, depth[i - width], k));
    const auto n = make_float3(
        a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
    const float squared = n.x * n.x + n.y * n.y + n.z * n.z;
    if (!(squared >= 1e-24F) || !isfinite(squared)) return empty;
    const float dot = n.x * (x / k.x) + n.y * (y / k.y) + n.z;
    const float scale = (dot > 0 ? -1.0F : 1.0F) * rsqrtf(squared);
    return make_float3(n.x * scale, n.y * scale, n.z * scale);
}

__global__ void reconstruct(const float* depth,
                            const float* alpha,
                            int width,
                            int count,
                            float4 k,
                            float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        store(out, count, i, surface_normal(depth, alpha, i, width, count, k));
}

__global__ void encode(const float* normal,
                       int64_t count,
                       float3 bg,
                       float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = normal[i], y = normal[count + i], z = normal[2 * count + i];
    if ((x != 0 || y != 0 || z != 0) && isfinite(x) && isfinite(y) &&
        isfinite(z)) {
        bg = make_float3(0.5F + 0.5F * x, 0.5F - 0.5F * y, 0.5F - 0.5F * z);
    }
    store(out, count, i, bg);
}

__device__ float smooth(float lo, float hi, float x) {
    const float t = __saturatef((x - lo) / (hi - lo));
    return t * t * (3 - 2 * t);
}

__device__ float3 mix(float3 a, float3 b, float t) {
    return make_float3((1 - t) * a.x + t * b.x,
                       (1 - t) * a.y + t * b.y,
                       (1 - t) * a.z + t * b.z);
}

__device__ float3 palette(float proximity) {
    constexpr float3 colors[] = {{0.050F, 0.040F, 0.150F},
                                 {0.060F, 0.195F, 0.500F},
                                 {0.000F, 0.500F, 0.650F},
                                 {0.360F, 0.735F, 0.410F},
                                 {0.965F, 0.820F, 0.300F},
                                 {0.985F, 0.430F, 0.125F}};
    constexpr float stops[] = {0, 0.20F, 0.43F, 0.67F, 0.86F, 1};
#pragma unroll
    for (int i = 1; i < 6; ++i) {
        if (proximity <= stops[i])
            return mix(colors[i - 1],
                       colors[i],
                       smooth(stops[i - 1], stops[i], proximity));
    }
    return colors[5];
}

__device__ float3 turbo(float t) {
    constexpr float3 colors[] = {{48, 18, 59},
                                 {70, 107, 227},
                                 {40, 188, 235},
                                 {50, 242, 152},
                                 {164, 252, 60},
                                 {238, 208, 58},
                                 {251, 126, 33},
                                 {210, 49, 5},
                                 {122, 4, 3}};
    const float p = t * 8;
    const int i = min(static_cast<int>(p), 7);
    const auto c = mix(colors[i], colors[i + 1], p - i);
    return make_float3(c.x / 255, c.y / 255, c.z / 255);
}

__device__ float fraction(float z, float lo, float hi) {
    lo = fmaxf(0.0001F, lo);
    hi = fmaxf(hi, lo + 0.0001F);
    z = fminf(hi, fmaxf(lo, z));
    const float ratio = hi / lo;
    const float linear = (z - lo) / (hi - lo);
    const float logarithmic = log2f(z / lo) / fmaxf(0.0001F, log2f(ratio));
    const float blend = smooth(1.75F, 24, ratio);
    return smooth(0, 1, (1 - blend) * linear + blend * logarithmic);
}

// Positive depths sort by their bit patterns. Invert the minimum so both
// reductions start from zero, issuing only two atomics per occupied warp.
__global__ void depth_range(const float* depth,
                            const float* alpha,
                            int count,
                            unsigned* range) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned low = 0, high = 0;
    if (i < count && visible(depth[i], alpha[i])) {
        high = __float_as_uint(depth[i]);
        low = ~high;
    }
    for (int step = 16; step > 0; step /= 2) {
        low = max(low, __shfl_down_sync(0xffffffffu, low, step));
        high = max(high, __shfl_down_sync(0xffffffffu, high, step));
    }
    if (threadIdx.x % 32 == 0 && high) {
        atomicMax(range, low);
        atomicMax(range + 1, high);
    }
}

__global__ void colorize(const float* depth,
                         const float* alpha,
                         int count,
                         float3 bg,
                         DepthPalette map,
                         float lo,
                         float hi,
                         const unsigned* range,
                         float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float z = depth[i];
    if (visible(z, alpha[i])) {
        if (range) {
            lo = __uint_as_float(~range[0]);
            hi = __uint_as_float(range[1]);
            if (hi - lo <= 1e-5F * hi) lo = hi;
        } else if (hi <= lo + 1e-5F) {
            hi = lo + 1;
        }
        const float t = hi > lo ? fraction(z, lo, hi) : 0.5F;
        float3 color;
        if (map == DepthPalette::Turbo)
            color = turbo(t);
        else if (map == DepthPalette::Gray)
            color = make_float3(1 - t, 1 - t, 1 - t);
        else
            color = palette(1 - t);
        bg = mix(bg, color, smooth(0.02F, 0.72F, alpha[i]));
    }
    store(out, count, i, bg);
}

}  // namespace

zt::Tensor normals_from_depth(const zt::Tensor& depth,
                              const zt::Tensor& alpha,
                              const PinholeIntrinsics& k) {
    const zt::CUDAScopedDevice guard(depth.device());
    auto out = zt::empty({3, k.height, k.width}, depth.options());
    const int count = static_cast<int>(depth.numel());
    reconstruct<<<blocks(count), kThreads, 0, zt::cuda::GetStream()>>>(
        depth.data_ptr<float>(),
        alpha.data_ptr<float>(),
        static_cast<int>(k.width),
        count,
        make_float4(k.fx, k.fy, k.cx, k.cy),
        out.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("zsplat reconstruct normals");
    return out;
}

zt::Tensor visualize_normals(const zt::Tensor& normal,
                             std::array<float, 3> background) {
    const zt::CUDAScopedDevice guard(normal.device());
    auto out = zt::empty_like(normal);
    const int count = static_cast<int>(normal.numel() / 3);
    encode<<<blocks(count), kThreads, 0, zt::cuda::GetStream()>>>(
        normal.data_ptr<float>(),
        count,
        make_float3(background[0], background[1], background[2]),
        out.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("zsplat visualize normals");
    return out;
}

zt::Tensor visualize_depth(const zt::Tensor& depth,
                           const zt::Tensor& alpha,
                           const DepthDisplayOptions& options) {
    const zt::CUDAScopedDevice guard(depth.device());
    const auto stream = zt::cuda::GetStream();
    auto out = zt::empty({3, depth.size(1), depth.size(2)}, depth.options());
    const int count = static_cast<int>(depth.numel());
    zt::Tensor bounds;
    unsigned* range = nullptr;
    if (options.auto_range) {
        bounds = zt::zeros({2}, depth.options().dtype(zt::kInt));
        range = static_cast<unsigned*>(bounds.data_ptr());
        depth_range<<<blocks(count), kThreads, 0, stream>>>(
            depth.data_ptr<float>(), alpha.data_ptr<float>(), count, range);
        ZT_CUDA_GET_LAST_ERROR("zsplat automatic depth range");
    }
    const auto& bg = options.background;
    colorize<<<blocks(count), kThreads, 0, stream>>>(
        depth.data_ptr<float>(),
        alpha.data_ptr<float>(),
        count,
        make_float3(bg[0], bg[1], bg[2]),
        options.colormap,
        options.depth_min,
        options.depth_max,
        range,
        out.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("zsplat visualize depth");
    return out;
}

}  // namespace zsplat::kernel::cuda
