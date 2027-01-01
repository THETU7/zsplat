#include "TrainingLoss.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "kernel/Photometric.h"
#include "raster/RasterInternal.h"

namespace zsplat {
zt::Tensor photometric_loss(const zt::Tensor& prediction,
                            const zt::Tensor& target,
                            float dssim_weight,
                            zt::Tensor& image_gradient,
                            zt::Tensor* contrast_error) {
    return kernel::training_photometric(
        prediction, target, dssim_weight, image_gradient, contrast_error, {});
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
    if (w.log_radius && w.log_scale)
        throw std::invalid_argument(
            "log_radius and log_scale cannot both be positive");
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
                TrainingStep& step,
                const zt::Tensor* masked_radii) {
    auto& losses = step.losses;
    const auto progress =
        o.total_steps > 1
            ? float(double(step.iteration - 1) / double(o.total_steps - 1))
            : 0.F;
    step.scale_weight = o.scale_regularization * (1 - o.scale_decay * progress);
    if (!raw.size()) return;
    const auto rows = static_cast<float>(raw.size());
    const auto& logs = raw.log_scales();
    if (o.log_scale || o.log_radius) {
        auto& loss = o.log_radius ? losses.log_radius : losses.log_scale;
        loss = kernel::log_scale_loss(logs,
                                      kernel::log_scale_prior(o, raw.size()),
                                      g.log_scales,
                                      masked_radii);
    }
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
