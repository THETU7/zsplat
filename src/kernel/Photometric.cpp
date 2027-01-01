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

// LichtFeld's normalized Gaussian (sigma 1.5), from center to edge.
// Keep the training filter's rounding and accumulation order unchanged.
constexpr std::array<float, kRadius + 1> kEvalWeights{.266011715F,
                                                      .213005528F,
                                                      .109360687F,
                                                      .0360007733F,
                                                      .00759875821F,
                                                      .00102838012F};

zt::Tensor pad_axis(const zt::Tensor& image, int64_t dim, float border) {
    const auto sizes = image.sizes();
    std::vector<int64_t> shape(sizes.begin(), sizes.end());
    shape[static_cast<std::size_t>(dim)] = kRadius;
    const auto pad = zt::full(shape, border, image.options());
    return zt::cat({pad, image, pad}, dim);
}

zt::Tensor blur_axis(const zt::Tensor& image, int64_t dim, float border) {
    const int64_t extent = image.size(dim);
    const auto padded = pad_axis(image, dim, border);
    const auto& weights = gaussian_window();
    auto result = padded.slice(dim, 0, extent) * weights[0];
    for (int64_t i = 1; i <= 2 * kRadius; ++i) {
        result += padded.slice(dim, i, i + extent) *
                  weights[static_cast<std::size_t>(i)];
    }
    return result;
}

zt::Tensor valid_blur(const zt::Tensor& image, int64_t dim, int border) {
    const auto source = border ? image : pad_axis(image, dim, 0.F);
    const auto extent = source.size(dim) - 2 * kRadius;
    const auto tap = [&](int64_t i) {
        return source.slice(dim, kRadius + i, kRadius + i + extent);
    };
    auto sum = (tap(-1) + tap(1)) * kEvalWeights[1];
    for (int64_t d = 2; d <= kRadius; ++d)
        sum += (tap(-d) + tap(d)) * kEvalWeights[static_cast<size_t>(d)];
    return sum + tap(0) * kEvalWeights[0];
}

zt::Tensor blur(const zt::Tensor& image, float border = 0.F) {
    return blur_axis(blur_axis(image, 2, border), 1, border);
}

void check_images(const zt::Tensor& prediction,
                  const zt::Tensor& target,
                  float dssim_weight) {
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
}

zt::Tensor photometric_impl(const zt::Tensor& prediction,
                            const zt::Tensor& target,
                            float dssim_weight,
                            zt::Tensor* image_gradient,
                            zt::Tensor* contrast_error,
                            [[maybe_unused]] const zt::Tensor& scratch = {}) {
    check_images(prediction, target, dssim_weight);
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

zt::Tensor evaluation_dssim(const zt::Tensor& image,
                            const zt::Tensor& target,
                            bool valid) {
    if (!valid) return photometric_impl(image, target, 1.F, nullptr, nullptr);
    check_images(image, target, 1.F);
    const int dx = image.size(2) > 2 * kRadius ? kBlurRadius : 0;
    const int dy = image.size(1) > 2 * kRadius ? kBlurRadius : 0;
#ifdef BUILD_CUDA_MODULE
    if (image.device().is_cuda() &&
        image.numel() <= std::numeric_limits<int>::max())
        return cuda::valid_dssim(image.contiguous(),
                                 target.contiguous(),
                                 kEvalWeights.data(),
                                 dx,
                                 dy);
#endif
    const auto samples = zt::cat(
        {image, target, image * image, target * target, image * target}, 0);
    const auto m = valid_blur(valid_blur(samples, 2, dx), 1, dy);
    const auto x = m.slice(0, 0, 3), y = m.slice(0, 3, 6);
    const auto vx = m.slice(0, 6, 9) - x * x;
    const auto vy = m.slice(0, 9, 12) - y * y;
    const auto xy = m.slice(0, 12, 15) - x * y;
    const auto num = (2.F * x * y + .0001F) * (2.F * xy + .0009F);
    const auto den = (x * x + y * y + .0001F) * (vx + vy + .0009F);
    return .5F * (1.F - (num / den).mean());
}

zt::Tensor correction_photometric(const zt::Tensor& corrected,
                                  const zt::Tensor& raw,
                                  const zt::Tensor& target,
                                  float weight,
                                  zt::Tensor& corrected_gradient,
                                  zt::Tensor& raw_gradient,
                                  zt::Tensor* contrast,
                                  [[maybe_unused]] const zt::Tensor& scratch) {
    check_images(corrected, target, weight);
    ZT_CHECK(raw.defined() && raw.sizes() == target.sizes() &&
                 raw.scalar_type() == zt::kFloat &&
                 raw.device() == target.device(),
             "raw render must match the corrected image");
    // Keep a fixed denominator even in severely clipped frames. The main
    // terms use the valid SSIM area, the hinge uses the full image.
    const auto h = raw.size(1), w = raw.size(2);
    constexpr int pad = 2 * kBlurRadius;
    const auto count = weight > 0 && h > pad && w > pad
                           ? 3 * (h - pad) * (w - pad)
                           : raw.numel();
    const auto inv = 1.F / static_cast<float>(count);
    const CorrectionScale scale{
        (1.F - weight) * inv,
        weight * inv,
        (1.F - weight) / static_cast<float>(raw.numel())};
#ifdef BUILD_CUDA_MODULE
    if (raw.device().is_cuda() &&
        raw.numel() <= std::numeric_limits<int>::max())
        return cuda::correction_photometric(corrected.contiguous(),
                                            raw.contiguous(),
                                            target.contiguous(),
                                            scale,
                                            corrected_gradient,
                                            raw_gradient,
                                            contrast,
                                            gaussian_window().data(),
                                            scratch);
#endif
    // Only censor pixels when all three channels approach black or white.
    const auto smooth = [](const zt::Tensor& input) {
        const auto t = input.clamp(zt::Scalar(0.F), zt::Scalar(1.F));
        return t * t * (3.F - 2.F * t);
    };
    const auto hi = target[0].maximum(target[1]).maximum(target[2]);
    const auto lo = target[0].minimum(target[1]).minimum(target[2]);
    const auto shadow = smooth((14.F - 255.F * hi) / 8.F);
    const auto highlight = smooth((255.F * lo - 246.F) / 6.F);
    const auto mask = (1.F - shadow - highlight).unsqueeze(0);
    const auto diff = corrected - target;
    const auto hinge = .12F * shadow * (diff > 0.F).to(zt::kFloat) +
                       .15F * highlight * (diff < 0.F).to(zt::kFloat);
    auto gradient = diff.sign() * (scale.l1 * mask + scale.hinge * hinge);
    auto loss = (gradient * diff).sum();
    if (!contrast && weight == 0.F) {
        corrected_gradient = std::move(gradient);
        raw_gradient = zt::zeros_like(raw);
        return loss;
    }

    // Exclude clipped samples from every neighbouring window. Outside
    // the image we retain the ordinary SSIM zero padding with unit weight.
    const auto mass = blur(mask, 1.F).maximum(1e-30F);
    const auto moments = blur(mask * zt::cat({corrected,
                                              raw,
                                              target,
                                              raw * raw,
                                              target * target,
                                              raw * target},
                                             0)) /
                         mass;
    const auto x = moments.slice(0, 0, 3);
    const auto r = moments.slice(0, 3, 6);
    const auto y = moments.slice(0, 6, 9);
    const auto rr = moments.slice(0, 9, 12);
    const auto yy = moments.slice(0, 12, 15);
    const auto ry = moments.slice(0, 15, 18);
    const auto a = x * x + y * y + .0001F;
    const auto b = (rr - r * r) + (yy - y * y) + .0009F;
    const auto lum = (2.F * x * y + .0001F) / a;
    const auto cs = (2.F * (ry - r * y) + .0009F) / b;
    if (contrast)
        *contrast = (1.F - cs).clamp(zt::Scalar(0.F), zt::Scalar(2.F)) *
                    (mask > 0.F).to(zt::kFloat);
    loss += scale.dssim * (mask * (1.F - lum * cs)).sum();

    // Differentiate SSIM w.r.t. E[corrected], E[raw], E[raw²], E[raw·GT].
    const auto gain = 2.F * lum / b;
    const auto adjoints =
        blur((mask / mass) * zt::cat({2.F * cs * (y - x * lum) / a,
                                      gain * (r * cs - y),
                                      -.5F * gain * cs,
                                      gain},
                                     0));
    const auto factor = -scale.dssim * mask;
    corrected_gradient = gradient + factor * adjoints.slice(0, 0, 3);
    raw_gradient = factor * (adjoints.slice(0, 3, 6) +
                             2.F * raw * adjoints.slice(0, 6, 9) +
                             target * adjoints.slice(0, 9, 12));
    return loss;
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

LogScalePrior log_scale_prior(const TrainingOptions& o, int64_t rows) {
    if (!rows || (!o.log_scale && !o.log_radius)) return {};
    // Stop shrinking very thin axes. A relative floor keeps the penalty
    // invariant to a uniform change of the reconstruction's world units.
    const float n = static_cast<float>(rows);
    return {o.log_radius ? o.log_radius / n : o.log_scale / (3.F * n),
            std::log(o.scene_extent) + std::log(1e-5F),
            o.log_radius > 0.F};
}

float log_scale_loss(const zt::Tensor& logs,
                     LogScalePrior prior,
                     zt::Tensor& gradient,
                     const zt::Tensor* radii) {
#ifdef BUILD_CUDA_MODULE
    if (logs.device().is_cuda())
        return cuda::log_scale_loss(logs, prior, gradient, radii);
#endif
    ZT_CHECK(!radii && gradient.defined(), "expected dense scale gradients");
    if (prior.radius) {
        auto q = logs.maximum(prior.floor);
        auto peak = q.slice(1, 0, 1)
                        .maximum(q.slice(1, 1, 2))
                        .maximum(q.slice(1, 2, 3));
        auto variance = ((q - peak) * 2.F).exp();
        auto total = variance.sum({1}, true);
        gradient += (logs > prior.floor).to(zt::kFloat) * prior.coefficient *
                    (variance / total);
        auto loss = (peak - prior.floor) + .5F * (total / 3.F).log();
        return loss.sum().item<float>() * prior.coefficient;
    }
    gradient += (logs > prior.floor).to(zt::kFloat) * prior.coefficient;
    return (logs - prior.floor).maximum(0.F).sum().item<float>() *
           prior.coefficient;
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
