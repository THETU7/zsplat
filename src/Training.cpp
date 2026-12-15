#include "zsplat/Training.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"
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

Trainer::Trainer(const GaussianCloud& initial, TrainingOptions options)
    : options_(options), max_sh_degree_(initial.sh_degree()) {
    validate_options(options_);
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
    state_.gradient_sum = zt::zeros({initial.size()}, tensor_options);
    state_.observations = zt::zeros_like(state_.gradient_sum);
    state_.max_radius = zt::zeros_like(state_.gradient_sum);
    state_.active_sh_degree = options_.sh_interval == 0 ? max_sh_degree_ : 0;
}

Trainer::Trainer(TrainingOptions options, int max_sh_degree, State state)
    : options_(options),
      max_sh_degree_(max_sh_degree),
      state_(std::move(state)) {
    validate_options(options_);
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

TrainingStep Trainer::step(const PinholeCamera& camera,
                           const zt::Tensor& target) {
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

    State next = state_;
    ++next.iteration;
    if (next.active_sh_degree < max_sh_degree_ &&
        scheduled(next.iteration, options_.sh_interval)) {
        ++next.active_sh_degree;
    }

    RenderContext context;
    zt::Tensor image;
    const auto active = cloud_for(next, next.active_sh_degree);
    render(active, camera, options_.render, context, image);
    zt::Tensor image_gradient;
    const auto loss =
        photometric_loss(image, target, options_.dssim_weight, image_gradient);
    const float loss_value = loss.item<float>();
    ZT_CHECK(std::isfinite(loss_value), "training loss is not finite");
    RenderGradients grads;
    raster_backward(context, image_gradient, grads);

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
    const auto rates = learning_rates(options_);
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

    TrainingStep result{next.iteration, loss_value, context.size, 0, 0, 0};
    if (context.size > 0 && options_.densify_interval != 0 &&
        next.iteration < options_.densify_until) {
        const auto dx = grads.means2D.slice(1, 0, 1).reshape({context.size}) *
                        (0.5F * static_cast<float>(intrinsics.width));
        const auto dy = grads.means2D.slice(1, 1, 2).reshape({context.size}) *
                        (0.5F * static_cast<float>(intrinsics.height));
        const auto radius = context.radii.to(zt::kFloat);
        const auto visible = radius.gt(0).to(zt::kFloat);
        next.gradient_sum = next.gradient_sum + (dx * dx + dy * dy).sqrt();
        next.observations = next.observations + visible;
        next.max_radius = next.max_radius.maximum(radius);
        if (next.iteration >= options_.densify_from &&
            scheduled(next.iteration, options_.densify_interval)) {
            update_density(next, result);
        }
    }
    if (scheduled(next.iteration, options_.opacity_reset_interval)) {
        const float ceiling =
            std::log(options_.reset_opacity / (1.0F - options_.reset_opacity));
        next.parameters[kOpacity] =
            next.parameters[kOpacity].clamp_max(ceiling);
        next.first[kOpacity] = zt::zeros_like(next.first[kOpacity]);
        next.second[kOpacity] = zt::zeros_like(next.second[kOpacity]);
    }
    result.gaussians = next.parameters[kMeans].size(0);
    state_ = std::move(next);
    return result;
}

void Trainer::update_density(State& next, TrainingStep& result) const {
    const auto opacity = next.parameters[kOpacity].sigmoid().cpu();
    const auto scales = next.parameters[kLogScales].cpu();
    const auto rotations = next.parameters[kRotations].cpu();
    const auto gradient_sum = next.gradient_sum.cpu();
    const auto observations = next.observations.cpu();
    const auto max_radius = next.max_radius.cpu();
    const auto* alpha = opacity.data_ptr<float>();
    const auto* log_scale = scales.data_ptr<float>();
    const auto* rotation = rotations.data_ptr<float>();
    const auto* gradient = gradient_sum.data_ptr<float>();
    const auto* count = observations.data_ptr<float>();
    const auto* radius = max_radius.data_ptr<float>();
    const auto n = next.parameters[kMeans].size(0);

    struct Row {
        int64_t source;
        bool keep_moments = true;
        float scale_delta = 0.0F;
        std::array<float, 3> offset{};
    };
    std::vector<Row> rows;
    rows.reserve(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const bool too_large =
            options_.max_screen_radius != 0 &&
            radius[i] > static_cast<float>(options_.max_screen_radius);
        if (alpha[i] < options_.min_opacity || too_large) {
            ++result.pruned;
        } else {
            rows.push_back({i});
        }
    }

    const auto survivors = rows.size();
    const float clone_scale =
        options_.scene_extent * options_.clone_scale_fraction;
    for (std::size_t i = 0;
         i < survivors &&
         rows.size() < static_cast<std::size_t>(options_.max_gaussians);
         ++i) {
        const auto src = rows[i].source;
        if (count[src] == 0.0F ||
            gradient[src] / count[src] < options_.densify_grad_threshold) {
            continue;
        }
        const auto* local = log_scale + 3 * src;
        const auto axis = std::max_element(local, local + 3) - local;
        const float scale = std::exp(local[axis]);
        if (scale <= clone_scale) {
            rows.push_back({src, false});
            ++result.cloned;
            continue;
        }

        // Replace a large Gaussian with two smaller children displaced along
        // its longest world-space principal axis.
        CameraPose pose;
        std::copy_n(rotation + 4 * src, 4, pose.rotation_wxyz.begin());
        const auto matrix = pose_rotation_matrix(pose);
        Row first{src, false, -std::log(1.6F), {}};
        Row second = first;
        for (std::size_t dim = 0; dim < 3; ++dim) {
            first.offset[dim] =
                0.5F * scale * matrix[dim * 3 + static_cast<std::size_t>(axis)];
            second.offset[dim] = -first.offset[dim];
        }
        rows[i] = first;
        rows.push_back(second);
        ++result.split;
    }

    const auto size = static_cast<int64_t>(rows.size());
    const auto options = next.parameters[kMeans].options();
    if (result.pruned != 0 || result.cloned != 0 || result.split != 0) {
        auto ids = zt::empty({size}, zt::TensorOptions().dtype(zt::kLong));
        auto retained =
            zt::empty({size, 1}, zt::TensorOptions().dtype(zt::kBool));
        auto offsets = zt::empty({size, 3});
        auto shrink = zt::empty({size, 1});
        for (int64_t i = 0; i < size; ++i) {
            const auto& row = rows[static_cast<std::size_t>(i)];
            ids.data_ptr<int64_t>()[i] = row.source;
            retained.data_ptr<bool>()[i] = row.keep_moments;
            shrink.data_ptr<float>()[i] = row.scale_delta;
            std::copy(row.offset.begin(),
                      row.offset.end(),
                      offsets.data_ptr<float>() + 3 * i);
        }
        const auto index = ids.to(options.device());
        const auto keep = retained.to(options.device());
        for (std::size_t i = 0; i < next.parameters.size(); ++i) {
            if (size == 0 || next.parameters[i].numel() == 0) {
                const auto sizes = next.parameters[i].sizes();
                std::vector<int64_t> shape(sizes.begin(), sizes.end());
                shape[0] = size;
                next.parameters[i] = zt::empty(shape, options);
                next.first[i] = zt::zeros_like(next.parameters[i]);
                next.second[i] = zt::zeros_like(next.parameters[i]);
                continue;
            }
            next.parameters[i] = next.parameters[i][index];
            const auto mask = i == kShRest ? keep.unsqueeze(2) : keep;
            auto first = next.first[i][index];
            auto second = next.second[i][index];
            next.first[i] =
                zt::Tensor::where(mask, first, zt::zeros_like(first));
            next.second[i] =
                zt::Tensor::where(mask, second, zt::zeros_like(second));
        }
        if (result.split != 0) {
            next.parameters[kMeans] += offsets.to(options.device());
            next.parameters[kLogScales] += shrink.to(options.device());
        }
    }
    // Each density decision consumes the observation window.
    next.gradient_sum = zt::zeros({size}, options);
    next.observations = zt::zeros_like(next.gradient_sum);
    next.max_radius = zt::zeros_like(next.gradient_sum);
}

}  // namespace zsplat
