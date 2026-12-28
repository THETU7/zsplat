#include <algorithm>
#include <limits>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "TrainingLoss.h"

namespace zsplat::detail {
namespace {
constexpr int kSide = 16;
constexpr int kThreads = kSide * kSide;
constexpr int kSpan = kSide + 2 * kBlurRadius;

struct Window {
    float weights[2 * kBlurRadius + 1];
};

struct Tile {
    int width, height, left, top, channel;

    __device__ int index(int x, int y) const {
        x += left;
        y += top;
        if (x < 0 || x >= width || y < 0 || y >= height) return -1;
        return (channel * height + y) * width + x;
    }
};

__device__ Tile tile_for(int w, int h, int columns) {
    const int tile = blockIdx.x / 3;
    return {w,
            h,
            tile % columns * kSide,
            tile / columns * kSide,
            static_cast<int>(blockIdx.x % 3)};
}

template<int N>
struct Channels {
    float v[N];

    __device__ void accumulate(const Channels& sample, float weight) {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] += sample.v[i] * weight;
    }
};

// Each block handles one RGB plane. The two passes follow the tensor
// implementation's x-then-y order, including the order of the 11 taps.
template<int N, class Load>
__device__ Channels<N> filter(Tile tile, Window window, Load load) {
    __shared__ Channels<N> input[kSpan][kSpan];
    __shared__ Channels<N> horizontal[kSpan][kSide];
    const int t = threadIdx.x;
    for (int i = t; i < kSpan * kSpan; i += kThreads) {
        int x = i % kSpan, y = i / kSpan;
        int p = tile.index(x - kBlurRadius, y - kBlurRadius);
        input[y][x] = p < 0 ? Channels<N>{} : load(p);
    }
    __syncthreads();
    for (int i = t; i < kSide * kSpan; i += kThreads) {
        int x = i % kSide, y = i / kSide;
        Channels<N> sum{};
#pragma unroll
        for (int j = 0; j <= 2 * kBlurRadius; ++j)
            sum.accumulate(input[y][x + j], window.weights[j]);
        horizontal[y][x] = sum;
    }
    __syncthreads();
    Channels<N> result{};
#pragma unroll
    for (int j = 0; j <= 2 * kBlurRadius; ++j)
        result.accumulate(horizontal[t / kSide + j][t % kSide],
                          window.weights[j]);
    return result;
}

// Reduce L1 and SSIM separately so we combine their means only once.
__device__ float2 block_sum(float2 value) {
    // Keep the 128,64,...,1 tree. After folding the eight warps,
    // the final five levels need no more block-wide barriers.
    __shared__ float2 sums[kThreads];
    const int t = threadIdx.x;
    sums[t] = value;
#pragma unroll
    for (int stride = kThreads / 2; stride >= 32; stride >>= 1) {
        __syncthreads();
        if (t < stride) {
            sums[t].x += sums[t + stride].x;
            sums[t].y += sums[t + stride].y;
        }
    }
    if (t >= 32) return {};
    value = sums[t];
#pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
        value.x += __shfl_down_sync(0xffffffffu, value.x, stride);
        value.y += __shfl_down_sync(0xffffffffu, value.y, stride);
    }
    return value;
}

__global__ void forward(int w,
                        int h,
                        int columns,
                        Window window,
                        const float* pred,
                        const float* target,
                        float* adjoints,
                        float* contrast,
                        float2* partial) {
    const auto tile = tile_for(w, h, columns);
    const auto m = filter<5>(tile, window, [=](int i) {
        float x = pred[i], y = target[i];
        return Channels<5>{{x, y, x * x, y * y, x * y}};
    });
    int p = tile.index(threadIdx.x % kSide, threadIdx.x / kSide);
    float2 value{};
    if (p >= 0) {
        const float x = m.v[0], y = m.v[1];
        const float a = 2.F * x * y + .0001F;
        const float b = 2.F * (m.v[4] - x * y) + .0009F;
        const float c = x * x + y * y + .0001F;
        const float d = m.v[2] - x * x + m.v[3] - y * y + .0009F;
        const float cs = b / d;
        const float ssim = (a / c) * cs;
        if (contrast) contrast[p] = fminf(2.F, fmaxf(0.F, 1.F - cs));
        value = make_float2(fabsf(pred[p] - target[p]), ssim);
        if (adjoints) {
            const float da = b / (c * d), db = a / (c * d);
            const float dc = ssim / c, dd = ssim / d;
            // Derivatives w.r.t. E[X], E[X^2] and E[XY].
            adjoints[3LL * p] = 2.F * (y * (da - db) + x * (dd - dc));
            adjoints[3LL * p + 1] = -dd;
            adjoints[3LL * p + 2] = 2.F * db;
        }
    }
    const float2 sum = block_sum(value);
    if (!threadIdx.x) partial[blockIdx.x] = sum;
}

__global__ void backward(int w,
                         int h,
                         int columns,
                         Window window,
                         const float* pred,
                         const float* target,
                         const float* adjoints,
                         float l1,
                         float dssim,
                         float* grad) {
    const auto tile = tile_for(w, h, columns);
    const auto m = filter<3>(tile, window, [=](int i) {
        const float* v = adjoints + 3LL * i;
        return Channels<3>{{v[0], v[1], v[2]}};
    });
    int p = tile.index(threadIdx.x % kSide, threadIdx.x / kSide);
    if (p < 0) return;
    float x = pred[p], y = target[p];
    float sign = (x > y) - (x < y);
    float derivative = m.v[0] + 2.F * x * m.v[1] + y * m.v[2];
    grad[p] = l1 * sign - dssim * derivative;
}

__global__ void finish(
    const float2* partial, int count, float inv, float weight, float* loss) {
    float2 local{};
    for (int i = threadIdx.x; i < count; i += kThreads) {
        local.x += partial[i].x;
        local.y += partial[i].y;
    }
    const auto total = block_sum(local);
    if (!threadIdx.x)
        *loss = (1.F - weight) * (total.x * inv) +
                .5F * weight * (1.F - total.y * inv);
}
// Each pixel belongs to the edge mask at most once. Compare against
// the left and upper neighbours only, as in the tensor reference.
__global__ void errors(const float* image,
                       const float* target,
                       int pixels,
                       int width,
                       float* partial) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    float2 value{};
    bool edge = false;
    if (p < pixels) {
        float dx = 0.F, dy = 0.F;
        for (int c = 0; c < 3; ++c) {
            const int i = p + c * pixels;
            const float y = target[i];
            const float d = image[i] - y;
            value.x += d * d;
            if (p % width) dx += fabsf(y - target[i - 1]);
            if (p >= width) dy += fabsf(y - target[i - width]);
        }
        edge = fmaxf(dx, dy) / 3.F > .1F;
        value.y = edge ? value.x : 0.F;
    }
    const int count = __syncthreads_count(edge);
    const auto sums = block_sum(value);
    if (threadIdx.x == 0) {
        partial[3 * blockIdx.x] = sums.x;
        partial[3 * blockIdx.x + 1] = sums.y;
        partial[3 * blockIdx.x + 2] = float(count);
    }
}
}  // namespace

std::array<float, 2> evaluation_mse(const zt::Tensor& image,
                                    const zt::Tensor& target) {
    ZT_CHECK(image.defined() && target.defined() && image.device().is_cuda() &&
                 image.device() == target.device() &&
                 image.scalar_type() == zt::kFloat &&
                 target.scalar_type() == zt::kFloat && image.dim() == 3 &&
                 image.size(0) == 3 && image.sizes() == target.sizes() &&
                 image.numel() > 0 &&
                 image.numel() <= std::numeric_limits<int>::max(),
             "evaluation requires matching nonempty float32 CUDA RGB images");
    const zt::CUDAScopedDevice guard(image.device());
    const int pixels = int(image.numel() / 3);
    const int blocks = (pixels + kThreads - 1) / kThreads;
    const auto rgb = image.contiguous();
    const auto reference = target.contiguous();
    auto partial = zt::empty({blocks, 3}, image.options());
    errors<<<blocks, kThreads, 0, zt::cuda::GetStream()>>>(
        rgb.data_ptr<float>(),
        reference.data_ptr<float>(),
        pixels,
        int(image.size(2)),
        partial.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("holdout image errors");
    const auto result = partial.sum({0}).cpu();
    const auto* sums = result.data_ptr<float>();
    return {sums[0] / float(image.numel()),
            sums[1] / (3.F * std::max(1.F, sums[2]))};
}

zt::Tensor photometric_cuda(const zt::Tensor& prediction,
                            const zt::Tensor& target,
                            float weight,
                            zt::Tensor* gradient,
                            zt::Tensor* contrast,
                            const float* weights,
                            const zt::Tensor& scratch) {
    const zt::CUDAScopedDevice guard(prediction.device());
    const auto stream = zt::cuda::GetStream();
    const int h = static_cast<int>(prediction.size(1));
    const int w = static_cast<int>(prediction.size(2));
    const int columns = (w + kSide - 1) / kSide;
    const int blocks = 3 * columns * ((h + kSide - 1) / kSide);
    Window window;
    std::copy_n(weights, 2 * kBlurRadius + 1, window.weights);
    const auto options = prediction.options();
    auto partial = zt::empty({blocks, 2}, options);
    zt::Tensor adjoints;
    if (gradient) {
        if (scratch.defined()) {
            ZT_CHECK(scratch.is_contiguous() &&
                         scratch.scalar_type() == zt::kFloat &&
                         scratch.device() == prediction.device() &&
                         scratch.numel() >= 3 * prediction.numel(),
                     "invalid photometric scratch");
            adjoints = scratch;
        } else
            adjoints = zt::empty({prediction.numel(), 3}, options);
    }
    auto loss = zt::empty({}, options);
    auto cs = contrast ? zt::empty_like(prediction) : zt::Tensor{};
    const auto* x = prediction.data_ptr<float>();
    const auto* y = target.data_ptr<float>();
    auto* sums = reinterpret_cast<float2*>(partial.data_ptr<float>());
    const float inv = 1.F / static_cast<float>(prediction.numel());
    forward<<<blocks, kThreads, 0, stream>>>(
        w,
        h,
        columns,
        window,
        x,
        y,
        gradient ? adjoints.data_ptr<float>() : nullptr,
        contrast ? cs.data_ptr<float>() : nullptr,
        sums);
    ZT_CUDA_GET_LAST_ERROR("photometric forward");
    if (gradient) {
        auto grad = zt::empty_like(prediction);
        backward<<<blocks, kThreads, 0, stream>>>(w,
                                                  h,
                                                  columns,
                                                  window,
                                                  x,
                                                  y,
                                                  adjoints.data_ptr<float>(),
                                                  (1.F - weight) * inv,
                                                  .5F * weight * inv,
                                                  grad.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("photometric backward");
        *gradient = std::move(grad);
    }
    finish<<<1, kThreads, 0, stream>>>(
        sums, blocks, inv, weight, loss.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("photometric mean");
    if (contrast) *contrast = std::move(cs);

    return loss;
}
}  // namespace zsplat::detail
