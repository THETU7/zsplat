#include <algorithm>
#include <cmath>
#include <limits>

#include "TrainingInternal.h"

namespace zsplat {
namespace {
std::array<float, 6> learning_rates(const TrainingOptions& options) {
    return {options.means_lr,
            options.log_scales_lr,
            options.rotations_lr,
            options.opacity_lr,
            options.sh_dc_lr,
            options.sh_rest_lr};
}

bool scheduled(uint64_t iteration, uint64_t interval) {
    return interval != 0 && iteration % interval == 0;
}

}  // namespace

void detail::validate_options(const TrainingOptions& options) {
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
        detail::validate_options(o);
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
    detail::validate_options(o);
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

}  // namespace zsplat
