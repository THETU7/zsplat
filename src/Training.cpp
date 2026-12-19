#include "zsplat/Training.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "Density.h"
#include "TrainingLoss.h"
#ifdef BUILD_CUDA_MODULE
#include "RasterCUDA.h"
#endif

namespace zsplat {
namespace {

constexpr std::size_t kMeans = 0;
constexpr std::size_t kLogScales = 1;
constexpr std::size_t kRotations = 2;
constexpr std::size_t kOpacity = 3;
constexpr std::size_t kShDc = 4;
constexpr std::size_t kShRest = 5;

std::array<float, 6> learning_rates(const TrainingOptions& options) {
    return {options.means_lr,
            options.log_scales_lr,
            options.rotations_lr,
            options.opacity_lr,
            options.sh_dc_lr,
            options.sh_rest_lr};
}

void validate_options(const TrainingOptions& options) {
    ZT_CHECK(options.training_views <= 2147483647 &&
                 options.preset <= TrainingPreset::Igs &&
                 options.init_scale > 0 && std::isfinite(options.init_scale) &&
                 options.init_opacity > 0 && options.init_opacity < 1 &&
                 options.grow_fraction > 0 && options.grow_fraction <= 1,
             "invalid preset parameters");
    if (options.preset == TrainingPreset::Legacy) {
        ZT_CHECK(!options.total_steps && !options.grow_until &&
                     options.grow_fraction == .05F && options.init_scale == 1 &&
                     options.init_opacity == .1F && options.late_factor == 1 &&
                     !options.means_lr_end && !options.log_scales_lr_end,
                 "legacy requires constant schedule");
    } else {
        ZT_CHECK(options.total_steps > 0 && options.total_steps <= 2147483647 &&
                     options.grow_until <= options.densify_until &&
                     options.densify_until <= options.total_steps &&
                     options.densify_from <= options.densify_until &&
                     options.late_factor > 0 && options.late_factor <= 1 &&
                     options.means_lr_end > 0 &&
                     std::isfinite(options.means_lr_end) &&
                     options.log_scales_lr_end > 0 &&
                     std::isfinite(options.log_scales_lr_end),
                 "invalid preset schedule");
    }
    ZT_CHECK(std::isfinite(options.render.mip_variance) &&
                 options.render.mip_variance >= 0,
             "invalid Mip variance");
    for (const auto& camera : options.smoothing_views) {
        const auto& k = camera.intrinsics();
        ZT_CHECK(k.width > 0 && k.height > 0 && k.fx > 0 && k.fy > 0 &&
                     std::isfinite(k.fx) && std::isfinite(k.fy) &&
                     std::isfinite(k.cx) && std::isfinite(k.cy),
                 "invalid 3D smoothing intrinsics");
        for (float v : pose_rotation_matrix(camera.pose()))
            ZT_CHECK(std::isfinite(v), "invalid smoothing rotation");
        for (float v : camera.pose().translation)
            ZT_CHECK(std::isfinite(v), "invalid smoothing translation");
    }
    for (const float rate : learning_rates(options)) {
        ZT_CHECK(std::isfinite(rate) && rate >= 0.0F,
                 "learning rates must be finite and nonnegative");
    }
    for (const float channel : options.render.background) {
        ZT_CHECK(std::isfinite(channel), "background must be finite");
    }
    ZT_CHECK(
        options.density_policy <= DensityPolicy::Mrnf &&
            (!options.position_noise || uses_maps(options.density_policy)) &&
            !(options.abs_gradient && uses_maps(options.density_policy)),
        "invalid density policy");
    ZT_CHECK(options.mcmc_sampling <= McmcSampling::Error &&
                 (options.mcmc_sampling == McmcSampling::Legacy ||
                  options.multi_mcmc()),
             "invalid MCMC sampling");
    validate_losses(options, options.total_steps);
    ZT_CHECK(std::isfinite(options.render.scale_modifier) &&
                 options.render.scale_modifier > 0.0F,
             "render scale modifier must be finite and positive");
    ZT_CHECK(options.dssim_weight >= 0.0F && options.dssim_weight <= 1.0F,
             "D-SSIM weight must be in [0,1]");
    ZT_CHECK(
        options.min_opacity >= 0.0F &&
            options.min_opacity < options.reset_opacity &&
            options.reset_opacity < 1.0F,
        "opacity limits must satisfy 0 <= min_opacity < reset_opacity < 1");
    ZT_CHECK(std::isfinite(options.scene_extent) && options.scene_extent > 0 &&
                 std::isfinite(options.clone_scale_fraction) &&
                 options.clone_scale_fraction > 0 &&
                 std::isfinite(options.densify_grad_threshold) &&
                 options.densify_grad_threshold >= 0,
             "invalid density-control thresholds");
    ZT_CHECK(options.max_screen_radius >= 0 && options.max_gaussians > 0 &&
                 options.max_gaussians <= std::numeric_limits<int>::max(),
             "invalid density-control limits");
}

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

bool scheduled(uint64_t iteration, uint64_t interval) {
    return interval != 0 && iteration % interval == 0;
}

}  // namespace

TrainingOptions training_preset(TrainingPreset preset,
                                float extent,
                                uint64_t total,
                                int64_t cap) {
    TrainingOptions o;
    o.preset = preset;
    o.scene_extent = extent;
    ZT_CHECK(total <= 2147483647 && cap >= 0, "invalid training plan");
    if (preset == TrainingPreset::Legacy) {
        ZT_CHECK(!total, "total_steps requires a training preset");
        o.means_lr *= extent;
        if (cap) o.max_gaussians = cap;
        validate_options(o);
        return o;
    }
    o.total_steps = total ? total : 30000;
    o.means_lr_end = .0000016F;
    o.log_scales_lr_end = o.log_scales_lr;
    if (preset != TrainingPreset::Vanilla) {
        o.init_scale = .1F;
        o.init_opacity = .5F;
        o.means_lr = .000016F;
        o.means_lr_end = .00000016F;
        o.opacity_lr = .025F;
        o.opacity_reset_interval = 0;
    }
    switch (preset) {
        case TrainingPreset::Mrnf: {
            o.density_policy = DensityPolicy::Mrnf;
            o.training_views = 1;
            o.max_gaussians = cap ? cap : 5000000;
            double ratio = std::max(1., double(o.max_gaussians) / 1e6);
            o.sh_dc_lr = float(.005 / std::sqrt(ratio));
            o.grow_fraction = float(
                .0758 + .0442 * std::log(std::min(5., ratio)) / std::log(5.));
            o.means_lr = .0000217871F;
            o.means_lr_end = .0000002F;
            o.log_scales_lr = .00828016F;
            o.rotations_lr = .0015F;
            o.late_factor = .3F;
            o.min_opacity = 1.F / 255;
            o.dssim_weight = .22F;
            o.sh_interval = 1;
            o.densify_from = 0;
            o.densify_interval = 163;
            o.grow_until = 27500;
            o.densify_until = 28500;
            break;
        }
        case TrainingPreset::Igs:
            o.density_policy = DensityPolicy::Igs;
            o.igs_budget = true;
            o.reset_opacity = .1F;
            o.max_gaussians = 4000000;
            o.init_opacity = .1F;
            o.sh_dc_lr = .005F;
            o.log_scales_lr = .02F;
            o.means_lr_end = o.means_lr * .1F;
            o.log_scales_lr_end = .002F;
            o.rotations_lr = .0015F;
            o.opacity_reset_interval = 3000;
            o.densify_interval = 500;
            break;
        case TrainingPreset::Mcmc:
            o.density_policy = DensityPolicy::Mcmc;
            o.mcmc_sampling = McmcSampling::Error;
            o.position_noise = true;
            o.densify_until = 25000;
            break;
        case TrainingPreset::Vanilla:
            break;
        default:
            ZT_CHECK(false, "invalid training preset");
    }
    if (cap) o.max_gaussians = cap;
    o.sh_rest_lr = o.sh_dc_lr / 20;
    o.means_lr *= extent;
    o.means_lr_end *= extent;
    if (!o.grow_until) o.grow_until = o.densify_until;
    // Scale the reference timeline once, preserving zero and nonzero events.
    for (auto* value : {&o.sh_interval,
                        &o.densify_from,
                        &o.densify_interval,
                        &o.grow_until,
                        &o.densify_until,
                        &o.opacity_reset_interval}) {
        if (*value)
            *value =
                std::max<uint64_t>(1, (*value * o.total_steps + 15000) / 30000);
    }
    validate_options(o);
    return o;
}

TrainingSchedule training_schedule(const TrainingOptions& o,
                                   uint64_t iteration,
                                   int degree) {
    ZT_CHECK(iteration > 0 && degree >= 0 && degree <= 3 &&
                 (!o.total_steps || iteration <= o.total_steps),
             "iteration or SH degree outside training plan");
    auto rates = learning_rates(o);
    bool legacy = o.preset == TrainingPreset::Legacy;
    if (!legacy) {
        double t = o.total_steps > 1
                       ? double(iteration - 1) / double(o.total_steps - 1)
                       : 0;
        auto decay = [t](float start, float end) {
            if (!start || !t) return start;
            if (t == 1) return end;
            return float(start * std::pow(double(end) / start, t));
        };
        rates[kMeans] = decay(o.means_lr, o.means_lr_end);
        rates[kLogScales] = decay(o.log_scales_lr, o.log_scales_lr_end);
        if (iteration > o.grow_until) {
            float factor =
                float(std::pow(o.late_factor,
                               double(iteration - o.grow_until) /
                                   double(o.total_steps - o.grow_until)));
            for (auto i : {kOpacity, kShDc, kShRest}) rates[i] *= factor;
        }
    }
    int active =
        o.sh_interval
            ? static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(degree),
                                                  iteration / o.sh_interval))
            : degree;
    bool refine = iteration >= o.densify_from && iteration < o.densify_until &&
                  scheduled(iteration, o.densify_interval);
    return {rates,
            active,
            refine,
            refine && (legacy || iteration < o.grow_until),
            scheduled(iteration, o.opacity_reset_interval) &&
                (legacy ||
                 (iteration < o.densify_until && iteration < o.total_steps))};
}

int64_t igs_target(const TrainingOptions& o,
                   int64_t initial,
                   uint64_t iteration) {
    initial = std::min(initial, o.max_gaussians);
    const auto interval = o.densify_interval;
    if (!interval || !o.grow_until || !iteration) return initial;
    const auto before = o.densify_from ? (o.densify_from - 1) / interval : 0;
    const auto last = (o.grow_until - 1) / interval;
    const auto current = std::min(iteration / interval, last);
    if (current <= before) return initial;
    // LichtFeld skips the first entry of the concave quadratic. Count
    // actual events here because zsplat's growth deadline is exclusive.
    const auto d = static_cast<int64_t>(last - before + 1);
    const auto k = static_cast<int64_t>(current - before + 1);
    // floor(delta * k * (2d-k) / d²). Split the first product into
    // quotient and remainder to keep all intermediates within int64.
    const auto x = (o.max_gaussians - initial) * k;
    const auto y = 2 * d - k;
    return initial + ((x / d) * y + (x % d) * y / d) / d;
}

Trainer::Trainer(const GaussianCloud& initial, TrainingOptions options)
    : options_(options), max_sh_degree_(initial.sh_degree()) {
    validate_options(options_);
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
    validate_options(options_);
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
        maps = raster_cuda::density_maps(image, target.contiguous(), contrast);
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
        next.window = raster_cuda::accumulate(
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
            raster_cuda::perturb(next.parameters[kMeans],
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
            raster_cuda::mcmc_noise(next.parameters[kMeans],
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

void apply_density_plan(const DensityPlan& plan,
                        DensityParameters& parameters,
                        DensityParameters& first,
                        DensityParameters& second) {
    if (plan.index.defined()) {
        const auto size = plan.index.numel();
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            if (!size || !parameters[i].numel()) {
                auto dims = parameters[i].sizes();
                std::vector<int64_t> shape(dims.begin(), dims.end());
                shape[0] = size;
                parameters[i] = zt::empty(shape, parameters[i].options());
                first[i] = zt::zeros_like(parameters[i]);
                second[i] = zt::zeros_like(parameters[i]);
                continue;
            }
            parameters[i] = parameters[i][plan.index];
            const auto mask = i == kShRest ? plan.keep.unsqueeze(2) : plan.keep;
            for (auto* moment : {&first[i], &second[i]}) {
                auto gathered = (*moment)[plan.index];
                *moment =
                    zt::Tensor::where(mask, gathered, zt::zeros_like(gathered));
            }
        }
        if (plan.logits.defined()) parameters[kOpacity] = plan.logits;
        if (size && plan.offsets.defined()) parameters[kMeans] += plan.offsets;
        if (size && plan.shrink.defined())
            parameters[kLogScales] += plan.shrink;
    }
    if (plan.seeds[0].defined()) {
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            const auto& seed = plan.seeds[i];
            parameters[i] = zt::cat({parameters[i], seed}, 0);
            const auto zero = zt::zeros_like(seed);
            first[i] = zt::cat({first[i], zero}, 0);
            second[i] = zt::cat({second[i], zero}, 0);
        }
    }
}

void Trainer::commit_rows(State& next,
                          int64_t reserved,
                          bool detach,
                          const DensityPlan* plan) {
    const auto rows = plan && plan->index.defined()
                          ? plan->index.numel()
                          : next.parameters[kMeans].size(0);
    const bool replace = detach || reserved != capacity();
    ZT_CHECK(rows <= reserved, "density plan exceeds reserved capacity");
    RowBuffers replacement;
    if (replace) replacement = storage_;
    auto& buffers = replace ? replacement : storage_;
    constexpr int stats = -1, history = -2;
    auto store =
        [&](zt::Tensor& full, zt::Tensor& value, int group, bool moment) {
            if (!full.defined()) return;
            if (replace) {
                auto dims = full.sizes();
                std::vector<int64_t> shape(dims.begin(), dims.end());
                shape[0] = reserved;
                full = zt::empty(shape, full.options());
            }
            bool gather = plan && plan->index.defined() && group >= 0;
            bool reset = plan && group == stats;
            const bool alias = full.GetBlob() == value.GetBlob();
            if (!gather && !reset && alias) return;
            auto prefix = full.slice(0, 0, rows);
            if (prefix.numel()) {
                if (reset)
                    prefix.zero_();
                else if (gather) {
#ifdef BUILD_CUDA_MODULE
                    // Frozen groups have no staged Adam output. Snapshot one
                    // buffer at a time before arbitrary permutations or
                    // fan-out.
                    raster_cuda::write_density_rows(
                        *plan,
                        static_cast<size_t>(group),
                        alias ? value.clone() : value,
                        prefix,
                        moment);
#else
                    (void)moment;
#endif
                } else
                    prefix.copy_(value);
            }
            value = std::move(prefix);
        };
    for (size_t i = 0; i < next.parameters.size(); ++i) {
        store(buffers.parameters[i],
              next.parameters[i],
              static_cast<int>(i),
              false);
        store(buffers.first[i], next.first[i], static_cast<int>(i), true);
        store(buffers.second[i], next.second[i], static_cast<int>(i), true);
    }
    store(buffers.window, next.window, history, false);
    store(buffers.gradient_sum, next.gradient_sum, stats, false);
    store(buffers.observations, next.observations, stats, false);
    store(buffers.max_radius, next.max_radius, stats, false);
    if (replace) {
        storage_ = std::move(replacement);
        ++allocations_;
    }
}

void Trainer::update_density(State& next,
                             TrainingStep& result,
                             [[maybe_unused]] bool grow,
                             bool detach) {
    DensityPlan plan;
    auto reserved = capacity();
#ifdef BUILD_CUDA_MODULE
    const auto device = next.parameters[kMeans].device();
    raster_cuda::synchronize_refine(device);
    const auto start = std::chrono::steady_clock::now();
    auto& memory = result.memory;
    const int64_t n = next.parameters[kMeans].size(0);
    const auto window =
        uses_maps(options_.density_policy) ? options_.window_width() : 0;
    memory.row_bytes =
        4 * (3 * (14 + 3 * sh_rest_count(max_sh_degree_)) + 3 + window);
    // Leave driver headroom. The staged Adam outputs, raster context and
    // current storage are already charged against cudaMemGetInfo.
    memory.available_bytes =
        std::max<int64_t>(0, raster_cuda::free_bytes(device) - (64LL << 20));
    AppendBudget budget;
    budget.reason = "cuda";
    if (refine_budget_ &&
        refine_budget_ < static_cast<uint64_t>(memory.available_bytes)) {
        memory.available_bytes = static_cast<int64_t>(refine_budget_);
        budget.reason = "budget";
    }
    // Sort/scan workspace, scores, row plan, window and at most one
    // frozen SH buffer. New rows need only the output side of the plan.
    memory.temporary_bytes =
        (8LL << 20) + n * (256 + 12 * sh_rest_count(max_sh_degree_));
    constexpr int64_t output_bytes = 128;
    auto remaining =
        std::max<int64_t>(0, memory.available_bytes - memory.temporary_bytes);
    auto reuse = detach ? 0 : std::min(reserved - n, remaining / output_bytes);
    // On growth both generations coexist until the gather completes.
    auto expand =
        (remaining - n * memory.row_bytes) / (memory.row_bytes + output_bytes);
    budget.rows = std::max(reuse, expand);
    if (uses_maps(options_.density_policy)) {
        plan = raster_cuda::refine(options_,
                                   next.window,
                                   next.parameters[kOpacity],
                                   next.parameters[kLogScales],
                                   next.parameters[kRotations],
                                   next.max_radius,
                                   result,
                                   grow,
                                   next.first_cap,
                                   next.initial_rows,
                                   budget);
        next.first_cap = plan.first_cap;
        next.window = plan.window;
    } else
        plan = raster_cuda::plan_density(options_,
                                         next.parameters[kOpacity].sigmoid(),
                                         next.parameters[kLogScales],
                                         next.parameters[kRotations],
                                         next.gradient_sum,
                                         next.observations,
                                         next.max_radius,
                                         result,
                                         grow,
                                         budget);

    memory.temporary_bytes += result.appended * output_bytes;
    if (detach) reserved = n;
    if (n + result.appended > reserved) {
        const auto chunk = std::max<int64_t>(256, reserved / 4);
        reserved = std::min({options_.max_gaussians,
                             n + expand,
                             std::max(n + result.appended, reserved + chunk)});
    }
#endif
    commit_rows(next, reserved, detach, &plan);
#ifdef BUILD_CUDA_MODULE
    raster_cuda::synchronize_refine(device);
    memory.capacity = capacity();
    memory.allocations = allocations_;
    memory.milliseconds = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
#endif
}

}  // namespace zsplat
