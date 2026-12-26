#include <cmath>
#include <utility>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "AdamCUDA.h"
#include "raster/SHBasis.cuh"

namespace zsplat::detail {
namespace {
constexpr float kBeta1 = 0.9F;
constexpr float kBeta2 = 0.999F;

struct Buffers {
    float* parameter;
    float* first;
    float* second;
};

__device__ void preserve_inactive(Buffers src, Buffers dst, int64_t i) {
    if (src.parameter != dst.parameter) {
        dst.parameter[i] = src.parameter[i];
        dst.first[i] = src.first[i];
        dst.second[i] = src.second[i];
    }
}

__device__ void apply(Buffers src,
                      Buffers dst,
                      int64_t i,
                      float grad,
                      float step_size,
                      float correction2) {
    // Preserve the operation order of the unfused float32 tensor expressions.
    const float m = kBeta1 * src.first[i] + (1.F - kBeta1) * grad;
    const float v = kBeta2 * src.second[i] + (1.F - kBeta2) * (grad * grad);
    dst.parameter[i] =
        src.parameter[i] - step_size * m / (sqrtf(v / correction2) + 1e-8F);
    dst.first[i] = m;
    dst.second[i] = v;
}

__global__ void update(Buffers src,
                       Buffers dst,
                       const float* gradient,
                       int64_t count,
                       int width,
                       int active,
                       float step_size,
                       float correction2,
                       const int* radii) {
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t g = i;
    if (active != width) {
        const auto row = i / width;
        const int col = static_cast<int>(i - row * width);
        if (col >= active) {
            preserve_inactive(src, dst, i);
            return;
        }
        g = row * active + col;
    }

    const auto row = width == 3 ? i / 3 : width == 4 ? i / 4 : i;
    const float grad = radii && radii[row] == 0 ? 0.F : gradient[g];
    apply(src, dst, i, grad, step_size, correction2);
}

// One warp reconstructs the basis for a tile of rows. The entire block
// then streams adjacent parameters and both moments in storage order.
constexpr int kRows = 32;
__global__ void update_sh(Buffers src,
                          Buffers dst,
                          const float* factors,
                          int64_t rows,
                          int active,
                          float step_size,
                          float correction2,
                          const int* radii) {
    __shared__ float tile[kRows][18];
    const int thread = static_cast<int>(threadIdx.x);
    const int64_t start = static_cast<int64_t>(blockIdx.x) * kRows;
    if (thread < kRows && start + thread < rows) {
        // Reconstruct from the same positive zero factors as the dense
        // path, including the signs of zero-valued SH products.
        float f[6]{};
        if (!radii || radii[start + thread] != 0) {
            for (int j = 0; j < 6; ++j)
                f[j] = factors[(start + thread) * 6 + j];
        }
        float basis[16];
        cuda_detail::sh_basis(f[3], f[4], f[5], basis);
        for (int c = 0; c < 3; ++c) {
            tile[thread][c] = f[c];
        }
        for (int k = 0; k < 15; ++k) {
            tile[thread][k + 3] = basis[k + 1];
        }
    }
    __syncthreads();
    for (int j = thread; j < kRows * 45; j += blockDim.x) {
        const int row = j / 45;
        if (start + row >= rows) {
            return;
        }
        const int col = j % 45;
        const int64_t i = start * 45 + j;
        if (col >= active) {
            preserve_inactive(src, dst, i);
            continue;
        }
        // Round exactly as a materialized FP32 gradient. Invisible rows
        // still decay their moments and apply the residual update.
        const float grad =
            __fmul_rn(tile[row][3 + col / 3], tile[row][col % 3]);
        apply(src, dst, i, grad, step_size, correction2);
    }
}

void adam_impl(zt::Tensor& parameter,
               zt::Tensor& first,
               zt::Tensor& second,
               const zt::Tensor& gradient,
               int coefficients,
               float rate,
               uint64_t iteration,
               bool stage,
               const zt::Tensor* radii) {
    if (rate == 0.F || !gradient.numel()) return;
    const zt::CUDAScopedDevice guard(parameter.device());
    const auto rows = parameter.size(0);
    ZT_CHECK(rows == gradient.size(0) && parameter.is_contiguous() &&
                 first.is_contiguous() && second.is_contiguous() &&
                 gradient.is_contiguous() &&
                 gradient.numel() <= parameter.numel(),
             "invalid Adam row layout");
    const auto width = static_cast<int>(parameter.numel() / rows);
    const auto active = coefficients
                            ? 3 * coefficients
                            : static_cast<int>(gradient.numel() / rows);
    if (radii) {
        ZT_CHECK(
            radii->dim() == 1 && radii->numel() == rows &&
                radii->is_contiguous() &&
                radii->device() == parameter.device() &&
                radii->scalar_type() == zt::kInt &&
                (coefficients ||
                 (active == width && (width == 1 || width == 3 || width == 4))),
            "invalid masked Adam layout");
    }
    const auto step = static_cast<double>(iteration);
    const auto correction1 = static_cast<float>(1 - std::pow(kBeta1, step));
    const auto correction2 = static_cast<float>(1 - std::pow(kBeta2, step));

    const Buffers src{parameter.data_ptr<float>(),
                      first.data_ptr<float>(),
                      second.data_ptr<float>()};
    auto p = stage ? zt::empty_like(parameter) : parameter;
    auto m = stage ? zt::empty_like(first) : first;
    auto v = stage ? zt::empty_like(second) : second;
    const Buffers dst{
        p.data_ptr<float>(), m.data_ptr<float>(), v.data_ptr<float>()};
    constexpr int threads = 256;
    if (coefficients) {
        const auto tiles = static_cast<unsigned>((rows + kRows - 1) / kRows);
        update_sh<<<tiles, threads, 0, zt::cuda::GetStream()>>>(
            src,
            dst,
            gradient.data_ptr<float>(),
            rows,
            active,
            rate / correction1,
            correction2,
            radii ? radii->data_ptr<int>() : nullptr);
    } else {
        const auto blocks =
            static_cast<unsigned>((parameter.numel() + threads - 1) / threads);
        update<<<blocks, threads, 0, zt::cuda::GetStream()>>>(
            src,
            dst,
            gradient.data_ptr<float>(),
            parameter.numel(),
            width,
            active,
            rate / correction1,
            correction2,
            radii ? radii->data_ptr<int>() : nullptr);
    }
    ZT_CUDA_GET_LAST_ERROR("training Adam");
    if (stage) {
        parameter = std::move(p);
        first = std::move(m);
        second = std::move(v);
    }
}
}  // namespace

void adam_cuda(zt::Tensor& parameter,
               zt::Tensor& first,
               zt::Tensor& second,
               const zt::Tensor& gradient,
               float rate,
               uint64_t iteration,
               bool stage,
               const zt::Tensor* radii) {
    adam_impl(
        parameter, first, second, gradient, 0, rate, iteration, stage, radii);
}

void adam_sh_cuda(zt::Tensor& parameter,
                  zt::Tensor& first,
                  zt::Tensor& second,
                  const zt::Tensor& factors,
                  int active,
                  float rate,
                  uint64_t iteration,
                  bool stage,
                  const zt::Tensor* radii) {
    ZT_CHECK((active == 3 || active == 8 || active == 15) &&
                 parameter.dim() == 3 && parameter.size(1) == 15 &&
                 parameter.size(2) == 3 && parameter.sizes() == first.sizes() &&
                 parameter.sizes() == second.sizes() && factors.dim() == 2 &&
                 factors.device() == parameter.device() &&
                 factors.size(0) == parameter.size(0) && factors.size(1) == 6,
             "invalid factored SH layout");
    adam_impl(parameter,
              first,
              second,
              factors,
              active,
              rate,
              iteration,
              stage,
              radii);
}
}  // namespace zsplat::detail
