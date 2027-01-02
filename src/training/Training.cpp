#include "zsplat/Training.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "Appearance.h"
#include "density/Density.h"
#include "kernel/Adam.h"
#include "kernel/common/Sampling.h"
#include "kernel/Density.h"
#include "kernel/Photometric.h"
#include "kernel/Raster.h"
#include "raster/RasterInternal.h"
#include "TrainingEvaluation.h"
#include "TrainingInternal.h"
#include "TrainingLoss.h"
#include "TrainingTrace.h"

namespace zsplat {
Trainer::Trainer(const GaussianCloud& initial, TrainingOptions options)
    : options_(options), max_sh_degree_(initial.sh_degree()) {
    detail::validate_options(options_);
    cache_grids_ = correction() && use_grid_cache();
    state_.initial_rows = initial.size();
    state_.parameters = {initial.means().clone(),
                         initial.log_scales().clone(),
                         initial.rotations().clone(),
                         initial.opacity_logits().clone(),
                         initial.sh_dc().clone(),
                         options_.compact_sh
                             ? initial.sh_rest().to(zt::kHalf).contiguous()
                             : initial.sh_rest().clone()};
    for (std::size_t i = 0; i < state_.parameters.size(); ++i) {
        const auto& parameter = state_.parameters[i];
        state_.first[i] = zt::zeros(
            parameter.sizes(),
            parameter.options().dtype(detail::moment_type(options_, i)));
        state_.second[i] = zt::zeros_like(state_.first[i]);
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
    auto rest = degree == max_sh_degree_
                    ? p[kShRest]
                    : p[kShRest].slice(1, 0, sh_rest_count(degree));
    if (options_.compact_sh) rest = rest.to(zt::kFloat);
    auto scales = p[kLogScales];
    auto logits = p[kOpacity];
    if (!options_.smoothing_views.empty() && p[kMeans].size(0) > 0) {
        const auto variance =
            kernel::smoothing_variance(p[kMeans], options_.smoothing_views);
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

void Trainer::flush_sh() const {
    if (pending_sh_.defined()) {
        CompactSH compact{state_.parameters[kShRest],
                          state_.first[kShRest],
                          state_.second[kShRest],
                          pending_sh_,
                          &options_,
                          state_.iteration};
        kernel::flush_sh(compact);
    }
}

GaussianCloud Trainer::cloud() const {
    flush_sh();
    return cloud_for(state_, max_sh_degree_);
}

GaussianCloud Trainer::active_cloud() const {
    flush_sh();
    return cloud_for(state_, state_.active_sh_degree);
}

TrainingEvaluation TrainingEvaluation::prepare(const Trainer& t) {
    const auto& state = t.state_;
    const bool direct = t.options_.compact_sh && t.active_sh_degree() == 3 &&
                        t.options_.smoothing_views.empty();
    t.flush_sh();
    CompactSH compact{};
    if (direct) {
        compact.parameter = state.parameters[kShRest];
        compact.first = state.first[kShRest];
        compact.second = state.second[kShRest];
    }
    return {t.cloud_for(state, direct ? 0 : t.active_sh_degree()),
            t.options_.render,
            std::move(compact)};
}

zt::Tensor TrainingEvaluation::render(const Camera& camera) {
    RenderContext context;
    zt::Tensor image;
    RasterForward::run(cloud,
                       camera,
                       options,
                       context,
                       image,
                       RasterForward::Storage::ImageOnly,
                       compact.parameter.defined() ? &compact : nullptr);
    return image;
}

GaussianCloud TrainingEvaluation::host_cloud(const Trainer& t) {
    t.flush_sh();
    const auto geometry = t.cloud_for(t.state_, 0);
    const auto rest = t.state_.parameters[kShRest].cpu();
    return GaussianCloud(geometry.means().cpu(),
                         geometry.log_scales().cpu(),
                         geometry.rotations().cpu(),
                         geometry.opacity_logits().cpu(),
                         geometry.sh_dc().cpu(),
                         rest.to(zt::kFloat),
                         t.max_sh_degree_);
}

std::size_t Trainer::sample_view(std::size_t view_count,
                                 uint64_t lookahead) const {
    ZT_CHECK(view_count != 0, "training requires at least one view");
    ZT_CHECK(lookahead <= std::numeric_limits<uint64_t>::max() - iteration(),
             "view sampling would overflow");
    const auto step = iteration() + lookahead;
    if (!options_.use_mrnf_updates()) {
        std::mt19937_64 random(options_.seed + step);
        return std::uniform_int_distribution<std::size_t>(
            0, view_count - 1)(random);
    }
    const auto epoch = step / view_count;
    if (view_order_.size() != view_count || view_epoch_ != epoch) {
        view_order_.resize(view_count);
        std::iota(view_order_.begin(), view_order_.end(), std::size_t{0});
        // Match LichtFeld's seeded Fisher-Yates draws. Reject the incomplete
        // last bucket so that modulo reduction cannot favour early views.
        std::mt19937_64 random(
            kernel::common::sample_seed(options_.seed, epoch));
        for (auto n = view_count; n > 1; --n) {
            const auto limit = random.max() / n * n;
            auto value = random();
            while (value >= limit) value = random();
            std::swap(view_order_[n - 1], view_order_[value % n]);
        }
        view_epoch_ = epoch;
    }
    return view_order_[step % view_count];
}

float Trainer::exposure_gain(int64_t id) const {
    if (correction()) {
        auto row = frame_table_.lookup(id);
        return row.defined()
                   ? std::exp2(row.slice(0, 0, 1).slice(1, 0, 1).item<float>())
                   : 1.F;
    }
    if (options_.uses_isp()) {
        auto it = frames_.find(id);
        return it == frames_.end() ? 1.F
                                   : std::exp2(it->second.packed.slice(0, 0, 1)
                                                   .slice(1, 0, 1)
                                                   .item<float>());
    }
    auto it = exposures_.find(id);
    return it == exposures_.end() ? 1.F : std::exp(it->second.log_gain);
}
TrainingStep Trainer::step(const Camera& camera,
                           const zt::Tensor& target,
                           int64_t image_id,
                           int64_t camera_id) {
    ZT_CHECK(!options_.uses_isp() || camera_id >= 0,
             "PPISP requires a camera ID");
    ZT_CHECK((!options_.exposure && !options_.uses_isp()) || image_id >= 0,
             "exposure requires a training image ID");
    ZT_CHECK(camera.model() == CameraModel::Pinhole,
             "Training requires a pinhole camera");
    const auto& intrinsics = camera.intrinsics_as<PinholeIntrinsics>();
    const auto device = state_.parameters[kMeans].device();
    ZT_CHECK(kernel::supports_raster(device),
             "training requires raster support on {}",
             device.string());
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
    const bool factor_sh =
        max_sh_degree_ == 3 && next.active_sh_degree > 0 && options_.sh == 0.F;
    const bool maskable = factor_sh && options_.depth == 0.F &&
                          options_.smoothing_views.empty() &&
                          options_.scale_regularization == 0.F &&
                          options_.rank == 0.F && options_.entropy == 0.F &&
                          options_.opacity_regularization == 0.F &&
                          options_.dc == 0.F;
    const bool direct = options_.compact_sh && maskable && !detach &&
                        next.active_sh_degree == 3 &&
                        schedule.rates[kShRest] != 0.F;
    const bool sparse = direct && options_.sparse_sh && !schedule.refine &&
                        next.iteration % kReplayInterval != 0;
    if (!direct && pending_sh_.defined()) {
        flush_sh();
        pending_sh_ = {};
    }
    if (sparse && !pending_sh_.defined())
        pending_sh_ =
            zt::zeros({next.parameters[kMeans].size(0)},
                      zt::TensorOptions().device(device).dtype(zt::kByte));
    CompactSH compact{next.parameters[kShRest],
                      next.first[kShRest],
                      next.second[kShRest],
                      pending_sh_,
                      &options_,
                      state_.iteration,
                      !sparse && pending_sh_.defined()};
    // Full compact training supplies SH separately after geometric culling.
    const auto active = cloud_for(next, direct ? 0 : next.active_sh_degree);
    // Keep the same scratch allocation classes after the last refinement.
    // Switching back to dense screen buffers here can strand cached blocks.
    RasterWorkspace workspace;
    auto* work = options_.adaptive_mrnf() &&
                         options_.render.two_stage_tile_sort &&
                         options_.depth == 0 && options_.entropy == 0 &&
                         !options_.abs_gradient && options_.densify_interval
                     ? &workspace
                     : nullptr;
    detail::training_phase("preprocess");
    RasterForward::run(active,
                       camera,
                       options_.render,
                       context,
                       image,
                       RasterForward::Storage::Borrow,
                       direct ? &compact : nullptr,
                       work);
    // Full replay clears every age in place. Only refinement can resize it.
    if (schedule.refine) pending_sh_ = {};
    TrainingStep result{next.iteration, 0, context.size, 0, 0, 0};
    std::optional<AppearancePass> appearance;
    if (options_.uses_isp())
        appearance.emplace(*this, image_id, camera_id, image, target, result);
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
    const auto control = density_step(options_, next.iteration, collecting);
    detail::training_phase("loss");
    zt::Tensor raw_gradient;
    auto* error = control.contrast ? &contrast : nullptr;
    const auto loss =
        correction() ? kernel::correction_photometric(image,
                                                      appearance->input,
                                                      target,
                                                      options_.dssim_weight,
                                                      image_gradient,
                                                      raw_gradient,
                                                      error,
                                                      workspace.scratch)
                     : kernel::training_photometric(image,
                                                    target,
                                                    options_.dssim_weight,
                                                    image_gradient,
                                                    error,
                                                    workspace.scratch);
    if (!appearance) result.photometric = loss.item<float>();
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
    if (appearance)
        appearance->backward(options_, image_gradient, loss, result);
    if (raw_gradient.defined()) {
        image_gradient += raw_gradient;
        raw_gradient = {};
    }
    RenderGradients grads;
    zt::Tensor maps;
    if (control.maps) {
        detail::training_phase("maps");
        maps = kernel::density_maps(
            std::move(image), target.contiguous(), contrast);
    }
    // No more RGB readers. The maps may now own the prediction storage.
    image = {};
    contrast = {};
    // L2 regularization consumes and modifies the full gradient.
    zt::Tensor sh_factors;
    const bool masked_adam = maskable && context.point_list.numel() != 0;
    const bool refined = collecting && schedule.refine;
    // Snapshots require staged Adam. Otherwise even refinement can use
    // the fused full-SH kernel: commit_rows snapshots each aliased source
    // before gathering from it.
    const bool fused_sh = masked_adam && !detach &&
                          next.active_sh_degree == 3 &&
                          schedule.rates[kShRest] != 0.F;
    const bool fused_geometry = fused_sh && options_.use_mrnf_updates() &&
                                !options_.compact_adam && work &&
                                workspace.index.defined();
    using Mode = RasterBackward::Mode;
    const auto fallback = masked_adam ? Mode::Masked : Mode::Dense;
    using Density = RasterBackward::Density;
    auto density = Density::None;
    if (options_.entropy > 0 || (collecting && options_.abs_gradient))
        density = Density::Full;
    else if (maps.defined())
        density = options_.adaptive_mrnf() ? Density::Mrnf : Density::Full;
    detail::training_phase("backward");
    RasterBackward::run(context,
                        image_gradient,
                        grads,
                        density,
                        maps,
                        factor_sh && !fused_sh ? &sh_factors : nullptr,
                        fused_geometry ? Mode::DeferredGeometry
                        : fused_sh     ? Mode::DeferredSH
                                       : fallback,
                        work,
                        options_.use_mrnf_updates());
    image_gradient = {};
    maps = {};
    const bool mrnf = control.maps && options_.adaptive_mrnf();
    const float diameter_scale =
        2.F / static_cast<float>(std::min(intrinsics.width, intrinsics.height));
    if (control.maps && !mrnf)
        next.window = kernel::accumulate(next.window,
                                         grads.density_stats,
                                         grads.density_scores,
                                         context.radii,
                                         diameter_scale);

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
    const auto* radii = masked_adam ? &context.radii : nullptr;
    if (options_.smoothing_views.empty())
        detail::regularize(active, options_, grads, result, radii);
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
    if (appearance) appearance->finish_stats(result);
    result.loss = result.photometric;
    for (auto field : loss_fields) result.loss += result.losses.*field.value;
    ZT_CHECK(std::isfinite(result.loss), "training loss is not finite");
    if (collecting && !options_.adaptive_mrnf()) {
        const auto radius = context.radii.to(zt::kFloat);
        if (!uses_maps(options_.density_policy)) {
            density::accumulate_gradient(options_,
                                         grads,
                                         radius,
                                         intrinsics,
                                         next.gradient_sum,
                                         next.observations);
        }
        next.max_radius = next.max_radius.maximum(radius);
    }
    detail::training_phase("adam");
    // The direction derivative needs both the old means and old SH.
    // Finish it after validating the loss, before any dense update.
    if (fused_sh) {
        const kernel::GeometryAdam geometry{
            next.parameters,
            next.first,
            next.second,
            schedule.rates,
            workspace,
            kernel::log_scale_prior(options_, active.size())};
        kernel::backward_sh_adam(context,
                                 active.means(),
                                 grads,
                                 next.parameters[kShRest],
                                 next.first[kShRest],
                                 next.second[kShRest],
                                 schedule.rates[kShRest],
                                 next.iteration,
                                 sparse ? &pending_sh_ : nullptr,
                                 fused_geometry ? &geometry : nullptr);
    }
    const std::array gradients = {&grads.means,
                                  &grads.log_scales,
                                  &grads.rotations,
                                  &grads.opacity_logits,
                                  &grads.sh_dc,
                                  &grads.sh_rest};
    const auto groups = fused_geometry ? 0
                        : fused_sh     ? kShRest
                                       : gradients.size();
    for (std::size_t i = 0; i < groups; ++i) {
        if (i == kShRest && options_.compact_sh) {
            // Empty bins bypass DeferredSH. Finish old debt before applying
            // the current dense zero gradient.
            if (sparse) flush_sh();
            kernel::compact_adam(next.parameters[i],
                                 next.first[i],
                                 next.second[i],
                                 factor_sh ? sh_factors : grads.sh_rest,
                                 int(sh_rest_count(next.active_sh_degree) * 3),
                                 factor_sh,
                                 schedule.rates[i],
                                 next.iteration,
                                 detach,
                                 radii);
            continue;
        }
        if (i == kShRest && factor_sh) {
            kernel::adam_sh(next.parameters[i],
                            next.first[i],
                            next.second[i],
                            sh_factors,
                            static_cast<int>(active.sh_rest().size(1)),
                            schedule.rates[i],
                            next.iteration,
                            detach,
                            radii);
            continue;
        }
        // Avoid damping small MRNF geometry and base color gradients.
        // Higher SH bands keep the same epsilon as packed SH replay.
        const float epsilon =
            options_.use_mrnf_updates() && i != kShRest ? 1e-15F : 1e-8F;
        // The scale prior also supplies gradients for culled Gaussians.
        const bool all_scales =
            i == kLogScales && (options_.log_scale || options_.log_radius);
        kernel::adam(next.parameters[i],
                     next.first[i],
                     next.second[i],
                     *gradients[i],
                     schedule.rates[i],
                     next.iteration,
                     detach,
                     all_scales ? nullptr : radii,
                     epsilon);
    }
    const auto seed = options_.seed + next.iteration;
    if (mrnf) {
        // Loss validation and Adam are complete. Detached means already
        // have staged storage for nonzero rates. History still aliases the
        // old trainer and must also be separated before the fused write.
        if (detach) {
            next.window = next.window.clone();
            next.max_radius = next.max_radius.clone();
        }
        kernel::update_mrnf(
            next.window,
            next.max_radius,
            next.parameters,
            grads,
            context.radii,
            diameter_scale,
            control.perturb_before ? schedule.rates[kMeans] : 0.F,
            seed,
            workspace.index);
    }
    // All consumers are enqueued on the same stream. Recycle raster and
    // gradient storage before allocating the topology plan and row buffers.
    if (refined) {
        workspace = {};
        context = {};
        grads = {};
        sh_factors = {};
    }

    if (refined) {
        detail::training_phase("refine");
        update_density(next, result, schedule.grow, detach);
    }
    control.after_refine(next.parameters, schedule.rates[kMeans], seed);
    if (schedule.reset) {
        const float ceiling =
            std::log(options_.reset_opacity / (1.0F - options_.reset_opacity));
        next.parameters[kOpacity] =
            next.parameters[kOpacity].clamp_max(ceiling);
        next.first[kOpacity] = zt::zeros_like(next.first[kOpacity]);
        next.second[kOpacity] = zt::zeros_like(next.second[kOpacity]);
    }
    // Noise and opacity resets can replace staged buffers after Refine.
    if (!refined || schedule.reset || control.noise_after)
        commit_rows(next, capacity(), detach && !refined, nullptr);
    result.gaussians = next.parameters[kMeans].size(0);
    if (appearance) appearance->commit(*this);
    if (options_.exposure) exposures_[image_id] = exposure;
    state_ = std::move(next);
    return result;
}

}  // namespace zsplat
