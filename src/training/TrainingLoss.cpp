#include "TrainingLoss.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "raster/RasterInternal.h"

namespace zsplat {
namespace {

constexpr int64_t kRadius = detail::kBlurRadius;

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
        return detail::photometric_cuda(prediction,
                                        target,
                                        dssim_weight,
                                        image_gradient,
                                        contrast_error,
                                        gaussian_window().data(),
                                        scratch);
    }
#endif
    zt::Tensor unused;
    return detail::photometric_tensor(prediction,
                                      target,
                                      dssim_weight,
                                      image_gradient ? *image_gradient : unused,
                                      contrast_error);
}

}  // namespace

zt::Tensor detail::training_photometric(const zt::Tensor& prediction,
                                        const zt::Tensor& target,
                                        float weight,
                                        zt::Tensor& gradient,
                                        zt::Tensor* contrast,
                                        const zt::Tensor& scratch) {
    return photometric_impl(
        prediction, target, weight, &gradient, contrast, scratch);
}

zt::Tensor photometric_loss(const zt::Tensor& prediction,
                            const zt::Tensor& target,
                            float dssim_weight,
                            zt::Tensor& image_gradient,
                            zt::Tensor* contrast_error) {
    return photometric_impl(
        prediction, target, dssim_weight, &image_gradient, contrast_error);
}

#ifdef BUILD_CUDA_MODULE
zt::Tensor detail::evaluation_dssim(const zt::Tensor& image,
                                    const zt::Tensor& target) {
    return photometric_impl(image, target, 1.F, nullptr, nullptr);
}
#endif

zt::Tensor detail::photometric_tensor(const zt::Tensor& prediction,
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

LossWeights loss_preset(TrainingPreset preset) {
    LossWeights o;
    switch (preset) {
        case TrainingPreset::Mrnf:
            o.exposure = .001F;
            o.scale_regularization = .01F;
            o.scale_decay = 1;
            o.gradient = .05F;
            o.fine = .02F;
            o.rank = .001F;
            o.depth = .01F;
            o.sh = .001F;
            o.dc = .0001F;
            o.entropy = .001F;
            break;
        case TrainingPreset::Mcmc:
            o.scale_regularization = .01F;
            o.opacity_regularization = .01F;
            break;
        case TrainingPreset::Igs:
            o.gradient = .05F;
            o.fine = .02F;
            break;
        default:
            break;
    }
    return o;
}

void validate_losses(const LossWeights& w, uint64_t steps) {
    for (auto field : loss_fields) {
        if (!std::isfinite(w.*field.value) || w.*field.value < 0)
            throw std::invalid_argument(std::string("invalid loss weight: ") +
                                        field.name);
    }
    if (w.scale_decay > 1 || (w.scale_decay && !steps))
        throw std::invalid_argument(
            "scale_decay requires a finite plan and a fraction in [0,1]");
}

namespace detail {
float exposure_backward(const zt::Tensor& corrected,
                        float log_gain,
                        float weight,
                        zt::Tensor& gradient,
                        TrainingStep& step) {
    step.losses.exposure = weight * log_gain * log_gain;
    float grad =
        (gradient * corrected).sum().item<float>() + 2.F * weight * log_gain;
    gradient *= step.exposure_gain;
    return grad;
}

void structure_loss(const zt::Tensor& residual,
                    const TrainingOptions& o,
                    zt::Tensor& gradient,
                    TrainingStep& step) {
    // Valid forward differences and their exact transposes, including borders.
    for (int order : {1, 2}) {
        float weight = order == 1 ? o.gradient : o.fine;
        if (!weight) continue;
        auto count =
            3 *
            (std::max<int64_t>(0, residual.size(1) - order) * residual.size(2) +
             std::max<int64_t>(0, residual.size(2) - order) * residual.size(1));
        if (!count) continue;
        float factor = weight / static_cast<float>(count);
        auto& loss = order == 1 ? step.losses.gradient : step.losses.fine;
        for (int dim : {1, 2}) {
            auto n = residual.size(dim) - order;
            if (n <= 0) continue;
            auto delta = residual.slice(dim, order, n + order) -
                         residual.slice(dim, 0, n);
            if (order == 2)
                delta += 2.F * (residual.slice(dim, 0, n) -
                                residual.slice(dim, 1, n + 1));
            loss += factor * delta.abs().sum().item<float>();
            auto g = delta.sign() * factor;
            gradient.slice(dim, order, n + order) += g;
            if (order == 1)
                gradient.slice(dim, 0, n) -= g;
            else {
                gradient.slice(dim, 0, n) += g;
                gradient.slice(dim, 1, n + 1) -= 2.F * g;
            }
        }
    }
}

void depth_loss(const GaussianCloud& cloud,
                const PinholeCamera& camera,
                const RenderContext& ctx,
                float extent,
                float weight,
                RenderGradients& grads,
                TrainingStep& step) {
    if (!weight || !ctx.size) return;
    // Encode moments as degree-zero colors so the same rasterizer and
    // backward account for transmittance, projection, and Mip filtering.
    constexpr float c0 = .28209479177387814F;
    auto z = ctx.depths.reshape({ctx.size, 1}) / extent;
    auto moments = zt::cat({zt::ones_like(z), z, z * z}, 1);
    GaussianCloud geometry(cloud.means(),
                           cloud.log_scales(),
                           cloud.rotations(),
                           cloud.opacity_logits(),
                           (moments - .5F) / c0,
                           cloud.sh_rest().slice(1, 0, 0),
                           0);
    auto options = ctx.options;
    options.background = {0, 0, 0};
    RenderContext pass;
    zt::Tensor image;
    RasterForward::run(
        geometry, camera, options, pass, image, RasterForward::Storage::Borrow);
    auto a = image.slice(0, 0, 1), b = image.slice(0, 1, 2),
         c = image.slice(0, 2, 3);
    // AC-B² = sum_{i<j} w_i w_j (z_i-z_j)².
    auto variance = a * c - b * b;
    step.losses.depth = weight * variance.maximum(0.F).mean().item<float>();
    auto factor = (variance > 0.F).to(zt::kFloat) *
                  (weight / static_cast<float>(a.numel()));
    RenderGradients g;
    raster_backward(pass, zt::cat({c, -2.F * b, a}, 0) * factor, g);
    auto dz = (g.sh_dc.slice(1, 1, 2) + 2.F * z * g.sh_dc.slice(1, 2, 3)) /
              (extent * c0);
    const auto& r = ctx.camera.world_to_camera;
    grads.means += g.means + zt::cat({dz * r[6], dz * r[7], dz * r[8]}, 1);
    grads.means2D += g.means2D;
    grads.log_scales += g.log_scales;
    grads.rotations += g.rotations;
    grads.opacity_logits += g.opacity_logits;
}

void regularize(const GaussianCloud& raw,
                const TrainingOptions& o,
                RenderGradients& g,
                TrainingStep& step) {
    auto& losses = step.losses;
    const auto progress =
        o.total_steps > 1
            ? float(double(step.iteration - 1) / double(o.total_steps - 1))
            : 0.F;
    step.scale_weight = o.scale_regularization * (1 - o.scale_decay * progress);
    if (!raw.size()) return;
    const auto rows = static_cast<float>(raw.size());
    const auto& logs = raw.log_scales();
    if (step.scale_weight) {
        auto s = logs.exp() * (step.scale_weight / o.scene_extent);
        losses.scale_regularization = s.mean().item<float>();
        g.log_scales += s / (3.F * rows);
    }
    if (o.rank) {
        // Softmax over log variances. Max shift avoids overflow.
        auto peak = logs.slice(1, 0, 1)
                        .maximum(logs.slice(1, 1, 2))
                        .maximum(logs.slice(1, 2, 3));
        auto v = ((logs - peak) * 2.F).exp();
        auto p = v / v.sum({1}, true);
        auto lp = p.maximum(1e-30F).log();
        auto h = -(p * lp).sum({1}, true);
        auto rank = h.exp();
        // Encourage at least two significant axes.
        auto gap = (2.F - rank).maximum(0.F);
        losses.rank = o.rank * (gap * gap).mean().item<float>();
        g.log_scales += (4.F * o.rank / rows) * gap * rank * p * (lp + h);
    }
    if (o.opacity_regularization || o.entropy) {
        auto l = raw.opacity_logits();
        auto p = l.sigmoid();
        auto dp = p * (-l).sigmoid();
        if (o.opacity_regularization) {
            losses.opacity_regularization =
                o.opacity_regularization * p.mean().item<float>();
            g.opacity_logits += dp * (o.opacity_regularization / rows);
        }
        if (o.entropy) {
            auto mask = (g.density_stats.slice(1, 2, 3) > 0.F).to(zt::kFloat);
            auto factor = o.entropy * mask / mask.sum().maximum(1.F);
            auto x = l.abs();
            losses.entropy =
                (factor * ((1.F + (-x).exp()).log() + x * (-x).sigmoid()))
                    .sum()
                    .item<float>();
            g.opacity_logits -= factor * l * dp;
        }
    }
    auto l2 =
        [](const zt::Tensor& x, zt::Tensor& grad, float weight, float& loss) {
            if (!weight || !x.numel()) return;
            loss = weight * (x * x).mean().item<float>();
            grad += x * (2.F * weight / static_cast<float>(x.numel()));
        };
    l2(raw.sh_dc(), g.sh_dc, o.dc, losses.dc);
    l2(raw.sh_rest(), g.sh_rest, o.sh, losses.sh);
}
}  // namespace detail
}  // namespace zsplat
