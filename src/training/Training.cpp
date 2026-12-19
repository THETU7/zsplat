#include "zsplat/Training.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "density/Density.h"
#include "TrainingInternal.h"
#include "TrainingLoss.h"
#ifdef BUILD_CUDA_MODULE
#include "raster/RasterCUDA.h"
#endif

namespace zsplat {
namespace {

// Compute the smallest world-space pixel size across training views.
// The view selection and sampling scale are detached from the loss.
zt::Tensor smoothing_variance(const zt::Tensor& means,
                              const std::vector<PinholeCamera>& views) {
#ifdef BUILD_CUDA_MODULE
    if (means.device().is_cuda()) {
        return raster_cuda::smoothing_variance(means, views);
    }
#endif
    auto best = zt::full({means.size(0), 1},
                         std::numeric_limits<float>::infinity(),
                         means.options());
    for (const auto& camera : views) {
        const auto& k = camera.intrinsics();
        const auto xyz = camera.world_to_camera(means);
        const auto z = xyz.narrow(1, 2, 1);
        const auto u = xyz.narrow(1, 0, 1) * k.fx + z * k.cx;
        const auto v = xyz.narrow(1, 1, 1) * k.fy + z * k.cy;
        const auto visible =
            (z > 0.2F)
                .logical_and(u >= 0.0F)
                .logical_and(v >= 0.0F)
                .logical_and(u < z * static_cast<float>(k.width))
                .logical_and(v < z * static_cast<float>(k.height));
        best = zt::Tensor::where(
            visible, best.minimum(z / std::max(k.fx, k.fy)), best);
    }
    return zt::Tensor::where(best < std::numeric_limits<float>::infinity(),
                             best * best * 0.2F,
                             zt::zeros_like(best));
}

}  // namespace

Trainer::Trainer(const GaussianCloud& initial, TrainingOptions options)
    : options_(options), max_sh_degree_(initial.sh_degree()) {
    detail::validate_options(options_);
    state_.initial_rows = initial.size();
    state_.parameters = {initial.means().clone(),
                         initial.log_scales().clone(),
                         initial.rotations().clone(),
                         initial.opacity_logits().clone(),
                         initial.sh_dc().clone(),
                         initial.sh_rest().clone()};
    for (std::size_t i = 0; i < state_.parameters.size(); ++i) {
        state_.first[i] = zt::zeros_like(state_.parameters[i]);
        state_.second[i] = zt::zeros_like(state_.parameters[i]);
    }
    const auto tensor_options = initial.means().options();
    if (uses_maps(options_.density_policy))
        state_.window = zt::zeros({initial.size(), options_.window_width()},
                                  tensor_options);
    state_.gradient_sum = zt::zeros({initial.size()}, tensor_options);
    state_.observations = zt::zeros_like(state_.gradient_sum);
    state_.max_radius = zt::zeros_like(state_.gradient_sum);
    storage_ = state_;
    state_.active_sh_degree = options_.sh_interval == 0 ? max_sh_degree_ : 0;
}

Trainer::Trainer(TrainingOptions options, int max_sh_degree, State state)
    : options_(options),
      max_sh_degree_(max_sh_degree),
      state_(std::move(state)) {
    detail::validate_options(options_);
    ZT_CHECK(!options_.total_steps || state_.iteration <= options_.total_steps,
             "checkpoint exceeds training plan");
}

GaussianCloud Trainer::cloud_for(const State& state, int degree) const {
    const auto& p = state.parameters;
    const auto rest = degree == max_sh_degree_
                          ? p[kShRest]
                          : p[kShRest].slice(1, 0, sh_rest_count(degree));
    auto scales = p[kLogScales];
    auto logits = p[kOpacity];
    if (!options_.smoothing_views.empty() && p[kMeans].size(0) > 0) {
        const auto variance =
            smoothing_variance(p[kMeans], options_.smoothing_views);
        const auto filtered =
            ((scales * 2.0F).exp() + variance).maximum(1e-30F).log() * 0.5F;
        const auto log_ratio = (scales - filtered).sum({1}, true).minimum(0.0F);
        // logit(sigmoid(l) * rho) = l + log(rho) - log(1 + exp(l)*(1-rho)).
        // Subtract max(l, 0) before exponentiation for saturated opacities.
        const auto negative = logits.minimum(0.0F);
        const auto denominator =
            (-logits.maximum(0.0F)).exp() - negative.exp() * log_ratio.expm1();
        const auto corrected =
            negative + log_ratio - denominator.maximum(1e-38F).log();
        logits = zt::Tensor::where(
            (variance > 0.0F).logical_and(log_ratio < 0.0F), corrected, logits);
        scales = zt::Tensor::where(variance > 0.0F, filtered, scales);
    }
    return GaussianCloud(
        p[kMeans], scales, p[kRotations], logits, p[kShDc], rest, degree);
}

GaussianCloud Trainer::cloud() const {
    return cloud_for(state_, max_sh_degree_);
}

GaussianCloud Trainer::active_cloud() const {
    return cloud_for(state_, state_.active_sh_degree);
}

std::size_t Trainer::sample_view(std::size_t view_count) const {
    ZT_CHECK(view_count != 0, "training requires at least one view");
    std::mt19937_64 random(options_.seed + state_.iteration);
    return std::uniform_int_distribution<std::size_t>(0,
                                                      view_count - 1)(random);
}

float Trainer::exposure_gain(int64_t id) const {
    auto it = exposures_.find(id);
    return it == exposures_.end() ? 1.F : std::exp(it->second.log_gain);
}
TrainingStep Trainer::step(const PinholeCamera& camera,
                           const zt::Tensor& target,
                           int64_t image_id) {
    ZT_CHECK(!options_.exposure || image_id >= 0,
             "exposure requires a training image ID");
    const auto& intrinsics = camera.intrinsics();
    const auto device = state_.parameters[kMeans].device();
    ZT_CHECK(device.is_cuda(), "training steps require a CUDA cloud");
    ZT_CHECK(target.defined() && target.device() == device &&
                 target.scalar_type() == zt::kFloat && target.dim() == 3 &&
                 target.size(0) == 3 && target.size(1) == intrinsics.height &&
                 target.size(2) == intrinsics.width,
             "target must be float32 [3,{},{}] on {}",
             intrinsics.height,
             intrinsics.width,
             device.string());
    ZT_CHECK(state_.iteration != std::numeric_limits<uint64_t>::max(),
             "training iteration overflow");

    // state_, storage_ and the temporary returned by GetBlob own three
    // references. Preserve outstanding snapshots and independent Trainer
    // copies.
    const bool detach = std::any_of(
        state_.parameters.begin(), state_.parameters.end(), [](const auto& t) {
            return t.numel() && t.GetBlob().use_count() > 3;
        });
    State next = state_;
    ++next.iteration;
    const auto schedule =
        training_schedule(options_, next.iteration, max_sh_degree_);
    next.active_sh_degree = schedule.sh_degree;

    RenderContext context;
    zt::Tensor image;
    const auto active = cloud_for(next, next.active_sh_degree);
    render(active, camera, options_.render, context, image);
    TrainingStep result{next.iteration, 0, context.size, 0, 0, 0};
    Exposure exposure;
    if (options_.exposure) {
        auto it = exposures_.find(image_id);
        if (it != exposures_.end()) exposure = it->second;
        result.exposure_gain = std::exp(exposure.log_gain);
        image = image * result.exposure_gain;
    }
    zt::Tensor image_gradient, contrast;
    const bool collecting = options_.densify_interval &&
                            next.iteration < options_.densify_until &&
                            context.size > 0;
    const bool adaptive = collecting && options_.adaptive_mrnf();
    const bool peak_error =
        collecting && (options_.mcmc_sampling == McmcSampling::Error ||
                       options_.scheduled_igs());
    const auto loss =
        photometric_loss(image,
                         target,
                         options_.dssim_weight,
                         image_gradient,
                         (adaptive || peak_error) ? &contrast : nullptr);
    result.photometric = loss.item<float>();
    if (options_.gradient || options_.fine)
        detail::structure_loss(
            image - target, options_, image_gradient, result);
    if (options_.exposure) {
        float grad = detail::exposure_backward(image,
                                               exposure.log_gain,
                                               options_.exposure,
                                               image_gradient,
                                               result);
        ++exposure.updates;
        exposure.first = .9F * exposure.first + .1F * grad;
        exposure.second = .999F * exposure.second + .001F * grad * grad;
        ZT_CHECK(std::isfinite(exposure.second), "invalid exposure gradient");
        double n = static_cast<double>(exposure.updates);
        auto delta =
            .01 * exposure.first / (1 - std::pow(.9, n)) /
            (std::sqrt(exposure.second / (1 - std::pow(.999, n))) + 1e-8);
        exposure.log_gain = std::clamp(
            static_cast<float>(exposure.log_gain - delta), -4.F, 4.F);
    }
    RenderGradients grads;
    zt::Tensor maps;
#ifdef BUILD_CUDA_MODULE
    if (collecting && uses_maps(options_.density_policy) &&
        options_.mcmc_sampling != McmcSampling::Opacity) {
        maps = density_cuda::density_maps(image, target.contiguous(), contrast);
    }
#endif
    raster_backward(
        context,
        image_gradient,
        grads,
        options_.entropy > 0 ||
            (collecting && (options_.abs_gradient || maps.defined())),
        maps);
#ifdef BUILD_CUDA_MODULE
    if (maps.defined())
        next.window = density_cuda::accumulate(
            next.window,
            grads.density_stats,
            grads.density_scores,
            context.radii,
            2.F / static_cast<float>(
                      std::min(intrinsics.width, intrinsics.height)));
#endif

    detail::depth_loss(active,
                       camera,
                       context,
                       options_.scene_extent,
                       options_.depth,
                       grads,
                       result);
    if (!options_.smoothing_views.empty() && active.size() > 0) {
        const auto ratio =
            ((next.parameters[kLogScales] - active.log_scales()) * 2.0F).exp();
        const auto d_log_opacity =
            grads.opacity_logits /
            (-active.opacity_logits()).sigmoid().maximum(1e-30F);
        grads.log_scales =
            grads.log_scales * ratio + d_log_opacity * (1.0F - ratio);
        grads.opacity_logits =
            d_log_opacity * (-next.parameters[kOpacity]).sigmoid();
    }

    const auto& p = next.parameters;
    if (options_.smoothing_views.empty())
        detail::regularize(active, options_, grads, result);
    else
        detail::regularize({p[kMeans],
                            p[kLogScales],
                            p[kRotations],
                            p[kOpacity],
                            p[kShDc],
                            active.sh_rest(),
                            next.active_sh_degree},
                           options_,
                           grads,
                           result);
    result.loss = result.photometric;
    for (auto field : loss_fields) result.loss += result.losses.*field.value;
    ZT_CHECK(std::isfinite(result.loss), "training loss is not finite");
    const Parameters gradients = {grads.means,
                                  grads.log_scales,
                                  grads.rotations,
                                  grads.opacity_logits,
                                  grads.sh_dc,
                                  grads.sh_rest};
    constexpr float beta1 = 0.9F;
    constexpr float beta2 = 0.999F;
    constexpr float epsilon = 1e-8F;
    const auto adam_step = static_cast<double>(next.iteration);
    const auto correction1 = static_cast<float>(1 - std::pow(beta1, adam_step));
    const auto correction2 = static_cast<float>(1 - std::pow(beta2, adam_step));
    const auto& rates = schedule.rates;
    for (std::size_t i = 0; i < gradients.size(); ++i) {
        const auto& grad = gradients[i];
        if (grad.numel() == 0 || rates[i] == 0.0F) {
            continue;
        }
        const bool partial =
            i == kShRest && next.active_sh_degree < max_sh_degree_;
        const int64_t active = sh_rest_count(next.active_sh_degree);
        const int64_t total = sh_rest_count(max_sh_degree_);
        const auto first =
            partial ? next.first[i].slice(1, 0, active) : next.first[i];
        const auto second =
            partial ? next.second[i].slice(1, 0, active) : next.second[i];
        const auto param = partial ? next.parameters[i].slice(1, 0, active)
                                   : next.parameters[i];

        auto m = beta1 * first + (1.0F - beta1) * grad;
        auto v = beta2 * second + (1.0F - beta2) * (grad * grad);
        auto updated = param - (rates[i] / correction1) * m /
                                   ((v / correction2).sqrt() + epsilon);
        if (partial) {
            m = zt::cat({m, next.first[i].slice(1, active, total)}, 1);
            v = zt::cat({v, next.second[i].slice(1, active, total)}, 1);
            updated = zt::cat(
                {updated, next.parameters[i].slice(1, active, total)}, 1);
        }
        next.first[i] = std::move(m);
        next.second[i] = std::move(v);
        next.parameters[i] = std::move(updated);
    }

#ifdef BUILD_CUDA_MODULE
    if (adaptive && next.iteration < options_.grow_until)
        next.parameters[kMeans] =
            density_cuda::perturb(next.parameters[kMeans],
                                  next.parameters[kOpacity],
                                  next.parameters[kLogScales],
                                  next.window,
                                  schedule.rates[kMeans],
                                  options_.seed + next.iteration);
#endif

    if (collecting) {
        const auto radius = context.radii.to(zt::kFloat);
        if (!uses_maps(options_.density_policy)) {
            const auto& screen =
                options_.abs_gradient ? grads.density_stats : grads.means2D;
            const auto dx = screen.slice(1, 0, 1).reshape({context.size}) *
                            (0.5F * static_cast<float>(intrinsics.width));
            const auto dy = screen.slice(1, 1, 2).reshape({context.size}) *
                            (0.5F * static_cast<float>(intrinsics.height));

            const auto visible = radius.gt(0).to(zt::kFloat);
            next.gradient_sum = next.gradient_sum + (dx * dx + dy * dy).sqrt();
            next.observations = next.observations + visible;
        }
        next.max_radius = next.max_radius.maximum(radius);
        if (schedule.refine) {
            update_density(next, result, schedule.grow, detach);
        }
    }
#ifdef BUILD_CUDA_MODULE
    if (options_.multi_mcmc() && options_.position_noise)
        next.parameters[kMeans] =
            density_cuda::mcmc_noise(next.parameters[kMeans],
                                     next.parameters[kOpacity],
                                     next.parameters[kLogScales],
                                     next.parameters[kRotations],
                                     schedule.rates[kMeans],
                                     options_.seed + next.iteration);
#endif
    if (schedule.reset) {
        const float ceiling =
            std::log(options_.reset_opacity / (1.0F - options_.reset_opacity));
        next.parameters[kOpacity] =
            next.parameters[kOpacity].clamp_max(ceiling);
        next.first[kOpacity] = zt::zeros_like(next.first[kOpacity]);
        next.second[kOpacity] = zt::zeros_like(next.second[kOpacity]);
    }
    // Noise and opacity resets can replace staged buffers after Refine.
    const bool refined = collecting && schedule.refine;
    if (!refined || schedule.reset ||
        (options_.multi_mcmc() && options_.position_noise))
        commit_rows(next, capacity(), detach && !refined, nullptr);
    result.gaussians = next.parameters[kMeans].size(0);
    if (options_.exposure) exposures_[image_id] = exposure;
    state_ = std::move(next);
    return result;
}

}  // namespace zsplat
