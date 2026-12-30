#include "kernel/Photometric.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

namespace zsplat::kernel {
namespace {

constexpr int64_t kRadius = kBlurRadius;

const std::array<float, 2 * kRadius + 1>& gaussian_window() {
    static const auto weights = [] {
        std::array<float, 2 * kRadius + 1> result{};
        float sum = 0.0F;
        for (int64_t i = -kRadius; i <= kRadius; ++i) {
            const float weight = std::exp(-static_cast<float>(i * i) / 4.5F);
            result[static_cast<std::size_t>(i + kRadius)] = weight;
            sum += weight;
        }
        for (float& weight : result) {
            weight /= sum;
        }
        return result;
    }();
    return weights;
}

zt::Tensor blur_axis(const zt::Tensor& image, int64_t dim) {
    const auto sizes = image.sizes();
    std::vector<int64_t> shape(sizes.begin(), sizes.end());
    const int64_t extent = shape[static_cast<std::size_t>(dim)];
    shape[static_cast<std::size_t>(dim)] = kRadius;
    const auto pad = zt::zeros(shape, image.options());
    const auto padded = zt::cat({pad, image, pad}, dim);
    const auto& weights = gaussian_window();
    auto result = padded.slice(dim, 0, extent) * weights[0];
    for (int64_t i = 1; i <= 2 * kRadius; ++i) {
        result += padded.slice(dim, i, i + extent) *
                  weights[static_cast<std::size_t>(i)];
    }
    return result;
}

zt::Tensor blur(const zt::Tensor& image) {
    return blur_axis(blur_axis(image, 2), 1);
}

zt::Tensor photometric_impl(const zt::Tensor& prediction,
                            const zt::Tensor& target,
                            float dssim_weight,
                            zt::Tensor* image_gradient,
                            zt::Tensor* contrast_error,
                            [[maybe_unused]] const zt::Tensor& scratch = {}) {
    ZT_CHECK(prediction.defined() && target.defined() &&
                 prediction.scalar_type() == zt::kFloat &&
                 target.scalar_type() == zt::kFloat && prediction.dim() == 3 &&
                 prediction.size(0) == 3 && prediction.size(1) > 0 &&
                 prediction.size(2) > 0 &&
                 prediction.sizes() == target.sizes() &&
                 prediction.device() == target.device(),
             "photometric loss requires matching float32 [3,H,W] images "
             "with positive dimensions on the same device");
    ZT_CHECK(dssim_weight >= 0.0F && dssim_weight <= 1.0F,
             "D-SSIM weight must be in [0,1]");

#ifdef BUILD_CUDA_MODULE
    if (prediction.device().is_cuda() && prediction.is_contiguous() &&
        target.is_contiguous() &&
        (dssim_weight > 0 || contrast_error != nullptr) &&
        prediction.numel() <= std::numeric_limits<int>::max()) {
        return cuda::photometric(prediction,
                                 target,
                                 dssim_weight,
                                 image_gradient,
                                 contrast_error,
                                 gaussian_window().data(),
                                 scratch);
    }
#endif
    zt::Tensor unused;
    return photometric_tensor(prediction,
                              target,
                              dssim_weight,
                              image_gradient ? *image_gradient : unused,
                              contrast_error);
}

}  // namespace

zt::Tensor training_photometric(const zt::Tensor& prediction,
                                const zt::Tensor& target,
                                float weight,
                                zt::Tensor& gradient,
                                zt::Tensor* contrast,
                                const zt::Tensor& scratch) {
    return photometric_impl(
        prediction, target, weight, &gradient, contrast, scratch);
}

zt::Tensor evaluation_dssim(const zt::Tensor& image, const zt::Tensor& target) {
    return photometric_impl(image, target, 1.F, nullptr, nullptr);
}

zt::Tensor photometric_tensor(const zt::Tensor& prediction,
                              const zt::Tensor& target,
                              float dssim_weight,
                              zt::Tensor& image_gradient,
                              zt::Tensor* contrast_error) {
    const auto diff = prediction - target;
    const float inv_size = 1.0F / static_cast<float>(diff.numel());
    auto l1 = diff.abs().mean();
    auto gradient = diff.sign() * ((1.0F - dssim_weight) * inv_size);
    if (!contrast_error && dssim_weight == 0.0F) {
        image_gradient = std::move(gradient);
        return l1;
    }

    const auto moments = blur(zt::cat({prediction,
                                       target,
                                       prediction * prediction,
                                       target * target,
                                       prediction * target},
                                      0));
    const auto x = moments.slice(0, 0, 3);
    const auto y = moments.slice(0, 3, 6);
    const auto xx = moments.slice(0, 6, 9);
    const auto yy = moments.slice(0, 9, 12);
    const auto xy = moments.slice(0, 12, 15);
    constexpr float c1 = 0.0001F;
    constexpr float c2 = 0.0009F;
    const auto a = 2.0F * x * y + c1;
    const auto b = 2.0F * (xy - x * y) + c2;
    const auto c = x * x + y * y + c1;
    const auto d = xx - x * x + yy - y * y + c2;
    // Detached selection signal, never part of the loss derivative.
    if (contrast_error) {
        *contrast_error = (1.F - b / d).clamp(zt::Scalar(0.F), zt::Scalar(2.F));
        if (dssim_weight == 0) {
            image_gradient = std::move(gradient);
            return l1;
        }
    }
    const auto ssim = (a / c) * (b / d);

    // The symmetric, zero-padded blur is its own transpose. Differentiate
    // with respect to the mean, second moment and cross moment of prediction.
    const auto d_a = b / (c * d);
    const auto d_b = a / (c * d);
    const auto d_c = ssim / c;
    const auto d_d = ssim / d;
    const auto adjoints = blur(zt::cat(
        {2.0F * (y * (d_a - d_b) + x * (d_d - d_c)), -d_d, 2.0F * d_b}, 0));
    const auto d_ssim = adjoints.slice(0, 0, 3) +
                        2.0F * prediction * adjoints.slice(0, 3, 6) +
                        target * adjoints.slice(0, 6, 9);
    gradient -= d_ssim * (0.5F * dssim_weight * inv_size);
    image_gradient = std::move(gradient);
    return (1.0F - dssim_weight) * l1 +
           (0.5F * dssim_weight) * (1.0F - ssim.mean());
}

std::array<float, 2> evaluation_mse(const zt::Tensor& image,
                                    const zt::Tensor& target) {
#ifdef BUILD_CUDA_MODULE
    if (image.device().is_cuda()) return cuda::evaluation_mse(image, target);
#endif
    ZT_LOG_ERROR("evaluation_mse: unsupported device {}",
                 image.device().string());
}
}  // namespace zsplat::kernel
