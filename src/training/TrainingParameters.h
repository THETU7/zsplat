#pragma once

#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

#include "TrainingInternal.h"

namespace zsplat {

using TrainingOverrides = std::map<std::string, double>;
enum class ParameterGroup { Density, Rates, Initialization, Loss, Schedule };

struct TrainingParameter {
    using Member = std::variant<float TrainingOptions::*,
                                uint64_t TrainingOptions::*,
                                int64_t TrainingOptions::*>;
    const char* name;
    const char* label;
    ParameterGroup group;
    Member member;
    const char* help;
    bool scheduled_only = false;

    bool integer() const {
        return !std::holds_alternative<float TrainingOptions::*>(member);
    }
    bool relative() const {
        auto* field = std::get_if<float TrainingOptions::*>(&member);
        return field && (*field == &TrainingOptions::means_lr ||
                         *field == &TrainingOptions::means_lr_end);
    }
    double read(const TrainingOptions& options) const {
        const auto value = std::visit(
            [&](auto ptr) { return static_cast<double>(options.*ptr); },
            member);
        return relative() ? value / options.scene_extent : value;
    }
    void apply(TrainingOptions& options, double value) const {
        if (!std::isfinite(value) || value < 0 || value > 2147483647 ||
            (integer() && std::floor(value) != value) ||
            (scheduled_only && options.preset == TrainingPreset::Legacy))
            throw std::invalid_argument(
                std::string("Invalid value or preset for ") + name);
        if (relative()) value *= options.scene_extent;
        std::visit(
            [&](auto ptr) {
                using Value = std::decay_t<decltype(options.*ptr)>;
                options.*ptr = static_cast<Value>(value);
            },
            member);
    }
};

inline constexpr TrainingParameter training_parameters[] = {
    {"sh_interval",
     "SH interval",
     ParameterGroup::Schedule,
     &TrainingOptions::sh_interval,
     "Steps between SH degree increases. Zero activates all degrees "
     "immediately."},
    {"densify_from",
     "Refine from",
     ParameterGroup::Schedule,
     &TrainingOptions::densify_from,
     "First eligible refinement step, inclusive."},
    {"grow_until",
     "Grow until",
     ParameterGroup::Schedule,
     &TrainingOptions::grow_until,
     "Growth stops before this step.",
     true},
    {"densify_until",
     "Refine until",
     ParameterGroup::Schedule,
     &TrainingOptions::densify_until,
     "Refinement stops before this step."},
    {"densify_interval",
     "Refine interval",
     ParameterGroup::Schedule,
     &TrainingOptions::densify_interval,
     "Steps between refinements. Zero disables refinement."},
    {"opacity_reset_interval",
     "Opacity reset",
     ParameterGroup::Schedule,
     &TrainingOptions::opacity_reset_interval,
     "Steps between opacity resets. Zero disables resets."},
    {"grow_fraction",
     "Growth fraction",
     ParameterGroup::Density,
     &TrainingOptions::grow_fraction,
     "Fraction for MRNF or MCMC growth (0, 1].",
     true},
    {"densify_grad_threshold",
     "Gradient threshold",
     ParameterGroup::Density,
     &TrainingOptions::densify_grad_threshold,
     "Minimum mean NDC gradient for gradient-based growth."},
    {"clone_scale_fraction",
     "Clone scale",
     ParameterGroup::Density,
     &TrainingOptions::clone_scale_fraction,
     "Clone/split threshold as a positive fraction of scene extent."},
    {"min_opacity",
     "Prune opacity",
     ParameterGroup::Density,
     &TrainingOptions::min_opacity,
     "Prune below this opacity. Must be less than reset opacity."},
    {"reset_opacity",
     "Reset opacity",
     ParameterGroup::Density,
     &TrainingOptions::reset_opacity,
     "Opacity after reset. Must be below 1."},
    {"max_screen_radius",
     "Max radius (px)",
     ParameterGroup::Density,
     &TrainingOptions::max_screen_radius,
     "Screen radius pruning limit in pixels. Zero disables it."},
    {"means_lr",
     "Position",
     ParameterGroup::Rates,
     &TrainingOptions::means_lr,
     "Initial position rate multiplied by scene extent."},
    {"means_lr_end",
     "Position end",
     ParameterGroup::Rates,
     &TrainingOptions::means_lr_end,
     "Final position rate multiplied by scene extent. Must be positive.",
     true},
    {"log_scales_lr",
     "Log scale",
     ParameterGroup::Rates,
     &TrainingOptions::log_scales_lr,
     "Initial learning rate for log scales."},
    {"log_scales_lr_end",
     "Log scale end",
     ParameterGroup::Rates,
     &TrainingOptions::log_scales_lr_end,
     "Final log scale rate. Must be positive.",
     true},
    {"rotations_lr",
     "Rotation",
     ParameterGroup::Rates,
     &TrainingOptions::rotations_lr,
     "Quaternion learning rate."},
    {"opacity_lr",
     "Opacity",
     ParameterGroup::Rates,
     &TrainingOptions::opacity_lr,
     "Opacity logit learning rate."},
    {"sh_dc_lr",
     "SH base",
     ParameterGroup::Rates,
     &TrainingOptions::sh_dc_lr,
     "Learning rate for the constant color coefficient."},
    {"sh_rest_lr",
     "Higher SH",
     ParameterGroup::Rates,
     &TrainingOptions::sh_rest_lr,
     "Learning rate for higher spherical harmonics."},
    {"late_factor",
     "Late multiplier",
     ParameterGroup::Rates,
     &TrainingOptions::late_factor,
     "Final opacity and SH rate multiplier after growth (0, 1].",
     true},
    {"init_scale",
     "Initial scale",
     ParameterGroup::Initialization,
     &TrainingOptions::init_scale,
     "Initial scale multiplier. MRNF uses 0.1 for the default two-neighbor "
     "scales.",
     true},
    {"init_opacity",
     "Initial opacity",
     ParameterGroup::Initialization,
     &TrainingOptions::init_opacity,
     "Initial opacity strictly between 0 and 1.",
     true},
    {"dssim_weight",
     "D-SSIM weight",
     ParameterGroup::Loss,
     &TrainingOptions::dssim_weight,
     "Photometric D-SSIM blend weight in [0, 1]."},
};

inline void apply_training_parameters(TrainingOptions& options,
                                      const TrainingOverrides& values) {
    if (values.empty()) return;
    size_t applied = 0;
    for (const auto& param : training_parameters) {
        auto it = values.find(param.name);
        if (it == values.end()) continue;
        param.apply(options, it->second);
        ++applied;
    }
    if (applied != values.size())
        throw std::invalid_argument("Unknown training parameter");
    if (options.min_opacity >= options.reset_opacity ||
        options.reset_opacity >= 1)
        throw std::invalid_argument(
            "Require prune opacity < reset opacity < 1");
    if (options.densify_from > options.densify_until ||
        options.grow_until > options.densify_until ||
        (options.total_steps && options.densify_until > options.total_steps))
        throw std::invalid_argument(
            "Refine from and grow until must not exceed refine until or the "
            "plan length");
    try {
        detail::validate_options(options);
    } catch (const std::exception& error) {
        throw std::invalid_argument(error.what());
    }
}

}  // namespace zsplat
