#include <cmath>
#include <utility>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "AdamCUDA.h"

namespace zsplat::detail {
namespace {
constexpr float kBeta1 = 0.9F;
constexpr float kBeta2 = 0.999F;

struct Buffers {
    float* parameter;
    float* first;
    float* second;
};

__global__ void update(Buffers src,
                       Buffers dst,
                       const float* gradient,
                       int64_t count,
                       int width,
                       int active,
                       float step_size,
                       float correction2) {
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t g = i;
    if (active != width) {
        const auto row = i / width;
        const int col = static_cast<int>(i - row * width);
        if (col >= active) {
            if (src.parameter != dst.parameter) {
                dst.parameter[i] = src.parameter[i];
                dst.first[i] = src.first[i];
                dst.second[i] = src.second[i];
            }
            return;
        }
        g = row * active + col;
    }

    // Preserve the operation order of the unfused float32 tensor expressions.
    const float grad = gradient[g];
    const float m = kBeta1 * src.first[i] + (1.F - kBeta1) * grad;
    const float v = kBeta2 * src.second[i] + (1.F - kBeta2) * (grad * grad);
    dst.parameter[i] =
        src.parameter[i] - step_size * m / (sqrtf(v / correction2) + 1e-8F);
    dst.first[i] = m;
    dst.second[i] = v;
}
}  // namespace

void adam_cuda(zt::Tensor& parameter,
               zt::Tensor& first,
               zt::Tensor& second,
               const zt::Tensor& gradient,
               float rate,
               uint64_t iteration,
               bool stage) {
    if (rate == 0.F || !gradient.numel()) return;
    const zt::CUDAScopedDevice guard(parameter.device());
    const auto rows = parameter.size(0);
    ZT_CHECK(rows == gradient.size(0) && parameter.is_contiguous() &&
                 first.is_contiguous() && second.is_contiguous() &&
                 gradient.is_contiguous() &&
                 gradient.numel() <= parameter.numel(),
             "invalid Adam row layout");
    const auto width = static_cast<int>(parameter.numel() / rows);
    const auto active = static_cast<int>(gradient.numel() / rows);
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
        correction2);
    ZT_CUDA_GET_LAST_ERROR("training Adam");
    if (stage) {
        parameter = std::move(p);
        first = std::move(m);
        second = std::move(v);
    }
}
}  // namespace zsplat::detail
