#include <algorithm>
#include <limits>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "kernel/Photometric.h"
#include "raster/RasterInternal.h"
#include "ScalePrior.cuh"

namespace zsplat::kernel::cuda {
namespace {
constexpr int kSide = 16;
constexpr int kThreads = kSide * kSide;
constexpr int kSpan = kSide + 2 * kBlurRadius;

struct Window {
    float weights[2 * kBlurRadius + 1];
};

struct EvalWindow {
    float weights[kBlurRadius + 1];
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

__host__ __device__ constexpr int tiles(int size) {
    return (size + kSide - 1) / kSide;
}

// Keep the original launch geometry for small images and evaluation.
struct Image {
    int width, height, columns;

    int blocks() const { return 3 * columns * tiles(height); }
    __device__ Tile tile() const {
        const int i = blockIdx.x / 3;
        return {width,
                height,
                i % columns * kSide,
                i / columns * kSide,
                static_cast<int>(blockIdx.x % 3)};
    }
    __device__ Tile local(Tile t) const { return t; }
    __device__ int sum_index(Tile) const { return blockIdx.x; }
};

// One colour plane at a time. Forward sees the original image, while
// backward reads the adjoints relative to the start of the padded strip.
struct Strip {
    Tile origin;
    int columns, rows;
    int left, top, width, height;

    int blocks() const { return columns * rows; }
    __device__ Tile tile() const {
        auto t = origin;
        t.left += blockIdx.x % columns * kSide;
        t.top += blockIdx.x / columns * kSide;
        return t;
    }
    __device__ Tile local(Tile t) const {
        return {width, height, t.left - left, t.top - top, 0};
    }
    __device__ int sum_index(Tile t) const {
        return 3 * (t.top / kSide * tiles(t.width) + t.left / kSide) +
               t.channel;
    }
};

// Split the long axis to keep the other dimension bounded even for a single
// row or column. At most INT_MAX/3 pixels means the short side is <= 26754.
// Backward needs five rows/columns of adjoints on either side. Round each
// halo up to a whole tile so overlapping forward blocks overwrite identical
// map values and partial sums in their original slots on the same stream.
template<int Adjoints = 3, class Run>
void for_each_strip(int w, int h, int64_t elements, Run run) {
    static_assert(kBlurRadius <= kSide);
    const bool split_x = w >= h;
    const int size = std::max(w, h);
    const int fit = int(elements / (Adjoints * std::min(w, h)));
    const int step = fit >= size ? size : (fit / kSide - 2) * kSide;
    ZT_CHECK(step > 0, "photometric scratch cannot hold one strip");
    for (int c = 0; c < 3; ++c) {
        for (int start = 0; start < size; start += step) {
            const int end = std::min(size, start + step);
            const int first = std::max(0, start - kSide);
            const int last = std::min(size, end + kSide);
            const int left = split_x ? first : 0;
            const int top = split_x ? 0 : first;
            const int width = split_x ? last - first : w;
            const int height = split_x ? h : last - first;
            const Strip front{{w, h, left, top, c},
                              tiles(width),
                              tiles(height),
                              left,
                              top,
                              width,
                              height};
            auto back = front;
            if (split_x) {
                back.origin.left = start;
                back.columns = tiles(end - start);
            } else {
                back.origin.top = start;
                back.rows = tiles(end - start);
            }
            run(front, back);
        }
    }
}

template<int N>
struct Channels {
    float v[N];

    __device__ void accumulate(const Channels& sample, float weight) {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] += sample.v[i] * weight;
    }
};

template<int N, class Tap>
__device__ Channels<N> convolve(Window window, Tap tap) {
    Channels<N> sum{};
#pragma unroll
    for (int j = 0; j <= 2 * kBlurRadius; ++j)
        sum.accumulate(tap(j), window.weights[j]);
    return sum;
}

// Evaluate symmetric pairs first and the center last, as in LichtFeld.
template<int N, class Tap>
__device__ Channels<N> convolve(EvalWindow window, Tap tap) {
    Channels<N> sum{};
#pragma unroll
    for (int d = 1; d <= kBlurRadius; ++d) {
        auto pair = tap(kBlurRadius - d);
        const auto other = tap(kBlurRadius + d);
#pragma unroll
        for (int c = 0; c < N; ++c) pair.v[c] += other.v[c];
        sum.accumulate(pair, window.weights[d]);
    }
    sum.accumulate(tap(kBlurRadius), window.weights[0]);
    return sum;
}

// Each block handles one RGB plane. The two passes follow the tensor
// implementation's x-then-y order, including the order of the 11 taps.
template<int N, class Weights, class Load>
__device__ Channels<N> filter(Tile tile,
                              Weights window,
                              Load load,
                              Channels<N> padding = {}) {
    __shared__ Channels<N> input[kSpan][kSpan];
    __shared__ Channels<N> horizontal[kSpan][kSide];
    const int t = threadIdx.x;
    for (int i = t; i < kSpan * kSpan; i += kThreads) {
        int x = i % kSpan, y = i / kSpan;
        int p = tile.index(x - kBlurRadius, y - kBlurRadius);
        input[y][x] = p < 0 ? padding : load(p);
    }
    __syncthreads();
    for (int i = t; i < kSide * kSpan; i += kThreads) {
        int x = i % kSide, y = i / kSide;
        // A warp filters two 16-pixel rows. Spacing the first 16 rows
        // eight apart shifts their starts by 8 * 26 = 16 (mod 32) words
        // per channel and reduces shared-memory bank conflicts.
        if (y < 16) y = (y % 2) * 8 + y / 2;
        horizontal[y][x] =
            convolve<N>(window, [=](int j) { return input[y][x + j]; });
    }
    __syncthreads();
    return convolve<N>(
        window, [=](int j) { return horizontal[t / kSide + j][t % kSide]; });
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

__global__ void scale_prior(const float* logs,
                            int64_t count,
                            LogScalePrior prior,
                            float* gradient,
                            const int* radii,
                            float* partial) {
    float sum = 0.F;
    for (int64_t i = blockIdx.x * kThreads + threadIdx.x; i < count;
         i += gridDim.x * kThreads) {
        if (prior.radius) {
            auto* row = gradient ? gradient + 3 * i : nullptr;
            if (row && radii && !radii[i]) row[0] = row[1] = row[2] = 0.F;
            sum += log_radius(logs + 3 * i, prior, row);
            continue;
        }
        const float value = logs[i];
        if (value > prior.floor) sum += value - prior.floor;
        if (gradient) {
            const float g = radii && !radii[i / 3] ? 0.F : gradient[i];
            gradient[i] = value > prior.floor ? g + prior.coefficient : g;
        }
    }
    const float total = block_sum(make_float2(sum, 0.F)).x;
    if (!threadIdx.x) partial[blockIdx.x] = total;
}

__global__ void evaluation_ssim(Image image,
                                EvalWindow window,
                                const float* pred,
                                const float* target,
                                int dx,
                                int dy,
                                float* partial) {
    const auto tile = image.tile();
    const auto m = filter<5>(tile, window, [=](int i) {
        const float x = pred[i], y = target[i];
        return Channels<5>{{x, y, x * x, y * y, x * y}};
    });
    const int col = tile.left + threadIdx.x % kSide;
    const int row = tile.top + threadIdx.x / kSide;
    float ssim = 0.F;
    if (col >= dx && col < image.width - dx && row >= dy &&
        row < image.height - dy) {
        const float x = m.v[0], y = m.v[1];
        const float vx = m.v[2] - x * x, vy = m.v[3] - y * y;
        const float xy = m.v[4] - x * y;
        const float num = (2.F * x * y + .0001F) * (2.F * xy + .0009F);
        const float den = (x * x + y * y + .0001F) * (vx + vy + .0009F);
        ssim = num / den;
    }
    const float sum = block_sum(make_float2(ssim, 0.F)).x;
    if (!threadIdx.x) partial[blockIdx.x] = sum;
}

template<class Layout>
__global__ void forward(Layout layout,
                        Window window,
                        const float* pred,
                        const float* target,
                        float* adjoints,
                        float* contrast,
                        float2* partial) {
    const auto tile = layout.tile();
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
            const auto i = layout.local(tile).index(threadIdx.x % kSide,
                                                    threadIdx.x / kSide);
            adjoints[3LL * i] = 2.F * (y * (da - db) + x * (dd - dc));
            adjoints[3LL * i + 1] = -dd;
            adjoints[3LL * i + 2] = 2.F * db;
        }
    }
    const float2 sum = block_sum(value);
    if (!threadIdx.x) partial[layout.sum_index(tile)] = sum;
}

template<class Layout>
__global__ void backward(Layout layout,
                         Window window,
                         const float* pred,
                         const float* target,
                         const float* adjoints,
                         float l1,
                         float dssim,
                         float* grad) {
    const auto tile = layout.tile();
    const auto m = filter<3>(layout.local(tile), window, [=](int i) {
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

__device__ float smooth(float t) {
    t = fminf(1.F, fmaxf(0.F, t));
    return t * t * (3.F - 2.F * t);
}

// One read of each RGB triplet provides the shared window mask, the
// one-sided clipping penalty and the corrected image's L1 derivative.
__global__ void correction_l1(const float* corrected,
                              const float* target,
                              int pixels,
                              CorrectionScale scale,
                              float* mask,
                              float* grad,
                              float* zero_raw,
                              float* partial) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    float loss = 0.F;
    if (p < pixels) {
        const float r = target[p], g = target[p + pixels],
                    b = target[p + 2 * pixels];
        const float shadow =
            smooth((14.F - 255.F * fmaxf(r, fmaxf(g, b))) / 8.F);
        const float highlight =
            smooth((255.F * fminf(r, fminf(g, b)) - 246.F) / 6.F);
        const float support = 1.F - shadow - highlight;
        if (mask) mask[p] = support;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int i = p + c * pixels;
            const float delta = corrected[i] - target[i];
            const float hinge = delta > 0.F ? .12F * shadow : .15F * highlight;
            const float sign = (delta > 0.F) - (delta < 0.F);
            const float derivative =
                sign * (scale.l1 * support + scale.hinge * hinge);
            grad[i] = derivative;
            if (zero_raw) zero_raw[i] = 0.F;
            loss += derivative * delta;
        }
    }
    const float sum = block_sum(make_float2(loss, 0.F)).x;
    if (!threadIdx.x) partial[blockIdx.x] = sum;
}

template<class Layout>
__global__ void correction_forward(Layout layout,
                                   Window window,
                                   const float* corrected,
                                   const float* raw,
                                   const float* target,
                                   const float* mask,
                                   float scale,
                                   float* adjoints,
                                   float* contrast,
                                   float* partial) {
    const auto tile = layout.tile();
    const int offset = tile.channel * tile.width * tile.height;
    const auto moments = filter<7>(
        tile,
        window,
        [=](int i) {
            const float m = mask[i - offset];
            const float r = raw[i], y = target[i];
            return Channels<7>{{m,
                                m * corrected[i],
                                m * r,
                                m * y,
                                m * (r * r),
                                m * (y * y),
                                m * (r * y)}};
        },
        Channels<7>{{1.F}});
    const int tx = threadIdx.x % kSide, ty = threadIdx.x / kSide;
    const int p = tile.index(tx, ty);
    float loss = 0.F;
    if (p >= 0) {
        const float support = mask[p - offset];
        const float inv = 1.F / fmaxf(1e-30F, moments.v[0]);
        const float x = moments.v[1] * inv, r = moments.v[2] * inv;
        const float y = moments.v[3] * inv;
        const float a = x * x + y * y + .0001F;
        const float b = (moments.v[4] * inv - r * r) +
                        (moments.v[5] * inv - y * y) + .0009F;
        const float lum = (2.F * x * y + .0001F) / a;
        const float cs = (2.F * (moments.v[6] * inv - r * y) + .0009F) / b;
        if (contrast)
            contrast[p] =
                support > 0.F ? fminf(2.F, fmaxf(0.F, 1.F - cs)) : 0.F;
        loss = scale * support * (1.F - lum * cs);
        if (adjoints) {
            const int i = layout.local(tile).index(tx, ty);
            const float f = support * inv;
            const float gain = f * (2.F * lum / b);
            adjoints[4LL * i] = f * (2.F * cs * (y - x * lum) / a);
            adjoints[4LL * i + 1] = gain * (r * cs - y);
            adjoints[4LL * i + 2] = -.5F * gain * cs;
            adjoints[4LL * i + 3] = gain;
        }
    }
    const float sum = block_sum(make_float2(loss, 0.F)).x;
    if (!threadIdx.x) partial[layout.sum_index(tile)] = sum;
}

template<class Layout>
__global__ void correction_backward(Layout layout,
                                    Window window,
                                    const float* raw,
                                    const float* target,
                                    const float* mask,
                                    float scale,
                                    const float* adjoints,
                                    float* grad,
                                    float* raw_grad) {
    const auto tile = layout.tile();
    const auto m = filter<4>(layout.local(tile), window, [=](int i) {
        const float* v = adjoints + 4LL * i;
        return Channels<4>{{v[0], v[1], v[2], v[3]}};
    });
    const int p = tile.index(threadIdx.x % kSide, threadIdx.x / kSide);
    if (p < 0) return;
    const float f = -scale * mask[p - tile.channel * tile.width * tile.height];
    grad[p] += f * m.v[0];
    raw_grad[p] = f * (m.v[1] + 2.F * raw[p] * m.v[2] + target[p] * m.v[3]);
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
zt::Tensor photometric_workspace(const zt::Tensor& image,
                                 const zt::Tensor& scratch) {
    const auto required =
        RasterWorkspace::photometric_scratch(image.numel() / 3);
    if (!scratch.defined()) return zt::empty({required}, image.options());
    ZT_CHECK(scratch.is_contiguous() && scratch.scalar_type() == zt::kFloat &&
                 scratch.device() == image.device() &&
                 scratch.numel() >= required,
             "invalid photometric scratch");
    return scratch;
}
}  // namespace

float log_scale_loss(const zt::Tensor& logs,
                     LogScalePrior prior,
                     zt::Tensor& gradient,
                     const zt::Tensor* radii) {
    const zt::CUDAScopedDevice guard(logs.device());
    const auto count = prior.radius ? logs.size(0) : logs.numel();
    const int blocks = static_cast<int>(
        std::min<int64_t>(512, (count + kThreads - 1) / kThreads));
    auto partial = zt::empty({blocks}, logs.options());
    scale_prior<<<blocks, kThreads, 0, zt::cuda::GetStream()>>>(
        logs.data_ptr<float>(),
        count,
        prior,
        gradient.defined() ? gradient.data_ptr<float>() : nullptr,
        radii ? radii->data_ptr<int>() : nullptr,
        partial.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("log-scale prior");
    return partial.sum().item<float>() * prior.coefficient;
}

zt::Tensor correction_photometric(const zt::Tensor& corrected,
                                  const zt::Tensor& raw,
                                  const zt::Tensor& target,
                                  CorrectionScale scale,
                                  zt::Tensor& corrected_gradient,
                                  zt::Tensor& raw_gradient,
                                  zt::Tensor* contrast,
                                  const float* weights,
                                  const zt::Tensor& scratch) {
    const zt::CUDAScopedDevice guard(raw.device());
    const auto stream = zt::cuda::GetStream();
    const int h = int(raw.size(1)), w = int(raw.size(2));
    const int pixels = h * w;
    const Image image{w, h, tiles(w)};
    const auto* x = corrected.data_ptr<float>();
    const auto* r = raw.data_ptr<float>();
    const auto* y = target.data_ptr<float>();
    auto grad = zt::empty_like(raw);
    const int blocks = (pixels + kThreads - 1) / kThreads;
    const bool backward_ssim = scale.dssim != 0.F;
    const bool forward_ssim = backward_ssim || contrast;
    auto partial = zt::empty({blocks + (forward_ssim ? image.blocks() : 0)},
                             raw.options());
    auto* sums = partial.data_ptr<float>();
    auto workspace =
        backward_ssim ? photometric_workspace(raw, scratch) : zt::Tensor{};
    auto* coeff = backward_ssim ? workspace.data_ptr<float>() : nullptr;
    // A strip covering a whole colour plane needs just 4HW floats. The
    // usual 9HW raster scratch has ample room for the shared mask too.
    const int64_t capacity = backward_ssim ? workspace.numel() : 0;
    const bool full = capacity >= 4 * raw.numel();
    const int64_t used = full ? 4 * raw.numel() : 4LL * pixels;
    zt::Tensor support;
    float* mask = nullptr;
    if (capacity >= used + pixels) {
        mask = coeff + used;
    } else if (forward_ssim) {
        support = zt::empty({pixels}, raw.options());
        mask = support.data_ptr<float>();
    }
    // Both consumers finish before raster backward reuses the scratch.
    // The corrected gradient itself must survive that reuse.
    auto offset = used + pixels;
    auto temporary_rgb = [&] {
        if (capacity - offset < raw.numel()) return zt::empty_like(raw);
        auto rgb = workspace.view({capacity}).narrow(0, offset, raw.numel());
        offset += raw.numel();
        return rgb.view(raw.sizes());
    };
    auto raw_grad = temporary_rgb();
    correction_l1<<<blocks, kThreads, 0, stream>>>(
        x,
        y,
        pixels,
        scale,
        mask,
        grad.data_ptr<float>(),
        backward_ssim ? nullptr : raw_grad.data_ptr<float>(),
        sums);
    ZT_CUDA_GET_LAST_ERROR("correction clipping and L1");
    if (forward_ssim) {
        Window window;
        std::copy_n(weights, 2 * kBlurRadius + 1, window.weights);
        auto cs = contrast ? temporary_rgb() : zt::Tensor{};
        auto* error = contrast ? cs.data_ptr<float>() : nullptr;
        auto run = [&](auto front, auto back) {
            correction_forward<<<front.blocks(), kThreads, 0, stream>>>(
                front,
                window,
                x,
                r,
                y,
                mask,
                scale.dssim,
                coeff,
                error,
                sums + blocks);
            ZT_CUDA_GET_LAST_ERROR("correction SSIM forward");
            if (!backward_ssim) return;
            correction_backward<<<back.blocks(), kThreads, 0, stream>>>(
                back,
                window,
                r,
                y,
                mask,
                scale.dssim,
                coeff,
                grad.data_ptr<float>(),
                raw_grad.data_ptr<float>());
            ZT_CUDA_GET_LAST_ERROR("correction SSIM backward");
        };
        if (!backward_ssim || full)
            run(image, image);
        else
            for_each_strip<4>(w, h, std::min(used, capacity), run);
        if (contrast) *contrast = std::move(cs);
    }
    corrected_gradient = std::move(grad);
    raw_gradient = std::move(raw_grad);
    return partial.sum();
}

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

zt::Tensor valid_dssim(const zt::Tensor& prediction,
                       const zt::Tensor& target,
                       const float* weights,
                       int dx,
                       int dy) {
    const zt::CUDAScopedDevice guard(prediction.device());
    const int w = int(prediction.size(2)), h = int(prediction.size(1));
    const Image image{w, h, tiles(w)};
    EvalWindow window;
    std::copy_n(weights, kBlurRadius + 1, window.weights);
    auto partial = zt::empty({image.blocks()}, prediction.options());
    evaluation_ssim<<<image.blocks(), kThreads, 0, zt::cuda::GetStream()>>>(
        image,
        window,
        prediction.data_ptr<float>(),
        target.data_ptr<float>(),
        dx,
        dy,
        partial.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("holdout SSIM");
    const int count = 3 * (w - 2 * dx) * (h - 2 * dy);
    return .5F * (1.F - partial.sum() / static_cast<float>(count));
}

zt::Tensor photometric(const zt::Tensor& prediction,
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
    const Image image{w, h, tiles(w)};
    const int blocks = image.blocks();
    Window window;
    std::copy_n(weights, 2 * kBlurRadius + 1, window.weights);
    const auto options = prediction.options();
    auto partial = zt::empty({blocks, 2}, options);
    auto adjoints =
        gradient ? photometric_workspace(prediction, scratch) : zt::Tensor{};
    auto loss = zt::empty({}, options);
    auto cs = contrast ? zt::empty_like(prediction) : zt::Tensor{};
    const auto* x = prediction.data_ptr<float>();
    const auto* y = target.data_ptr<float>();
    auto* sums = reinterpret_cast<float2*>(partial.data_ptr<float>());
    const float inv = 1.F / static_cast<float>(prediction.numel());
    auto grad = gradient ? zt::empty_like(prediction) : zt::Tensor{};
    auto* coeff = gradient ? adjoints.data_ptr<float>() : nullptr;
    auto* error = contrast ? cs.data_ptr<float>() : nullptr;
    auto run = [&](auto front, auto back) {
        forward<<<front.blocks(), kThreads, 0, stream>>>(
            front, window, x, y, coeff, error, sums);
        ZT_CUDA_GET_LAST_ERROR("photometric forward");
        if (!gradient) return;
        backward<<<back.blocks(), kThreads, 0, stream>>>(
            back,
            window,
            x,
            y,
            coeff,
            (1.F - weight) * inv,
            .5F * weight * inv,
            grad.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("photometric backward");
    };
    if (!gradient || adjoints.numel() >= 3 * prediction.numel()) {
        run(image, image);
    } else {
        for_each_strip(w, h, adjoints.numel(), run);
    }
    if (gradient) *gradient = std::move(grad);
    finish<<<1, kThreads, 0, stream>>>(
        sums, blocks, inv, weight, loss.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("photometric mean");
    if (contrast) *contrast = std::move(cs);

    return loss;
}
}  // namespace zsplat::kernel::cuda
