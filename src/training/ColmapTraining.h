#pragma once

#include <algorithm>
#include <filesystem>
#include <functional>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "TrainingParameters.h"
#include "zsplat/Training.h"

namespace zsplat {

inline constexpr std::array<const char*, 8> policy_names{
    "legacy", "topk", "weighted", "error", "edge", "igs+", "mcmc", "mrnf"};
inline DensityPolicy parse_density_policy(const std::string& name) {
    for (size_t i = 0; i < policy_names.size(); i++)
        if (name == policy_names[i]) return static_cast<DensityPolicy>(i);
    throw std::invalid_argument("unknown density_policy: " + name);
}
inline constexpr std::array<const char*, 5> preset_names{
    "legacy", "vanilla", "mrnf", "mcmc", "igs+"};
inline TrainingPreset parse_preset(const std::string& name) {
    for (size_t i = 0; i < preset_names.size(); ++i)
        if (name == preset_names[i]) return static_cast<TrainingPreset>(i);
    throw std::invalid_argument("unknown preset: " + name);
}
inline constexpr std::array<const char*, 3> sampling_names{
    "legacy", "opacity", "error"};
struct ColmapTrainingConfig {
    std::filesystem::path scene;
    std::filesystem::path images;
    std::filesystem::path output;
    std::filesystem::path checkpoint;
    uint64_t steps = 0;
    zt::Device device{zt::kCUDA};
    bool benchmark = false;
    int64_t seed = 0;
    float mip_variance = 0;
    std::optional<bool> compact_sh{}, sparse_sh{};
    bool compact_adam = false;
    bool smooth_3d = false;
    std::string density_policy{};
    std::string preset = "legacy";
    uint64_t total_steps = 0;
    bool abs_gradient = false;
    std::optional<bool> position_noise{};
    std::string mcmc_sampling{}, losses{};
    std::optional<int64_t> max_gaussians{};
    int64_t refine_mib = 0;
    TrainingOverrides parameters{};
    std::string exposure_mode{};
    std::optional<int64_t> grid_start{};
    // Unset uses RenderOptions for new runs and the saved mode on resume.
    std::optional<bool> stop_the_pop_binning = std::nullopt;
};

inline void configure_losses(TrainingOptions& o,
                             const std::string& spec,
                             float camera_extent = 0.F) {
    std::istringstream input(spec);
    std::string token;
    std::set<std::string> seen;
    if (!spec.empty() && spec.back() == ',')
        throw std::invalid_argument("empty loss name");
    while (std::getline(input, token, ',')) {
        if (token == "preset" && seen.empty()) {
            static_cast<LossWeights&>(o) = loss_preset(o.preset);
            seen.insert(token);
            continue;
        }
        auto sep = token.find('=');
        auto key = token.substr(0, sep);
        bool found = false;
        for (auto field : loss_fields) {
            if (key != field.name) continue;
            if (sep == std::string::npos || !seen.insert(key).second)
                throw std::invalid_argument("expected unique loss name=weight");
            auto value = token.substr(sep + 1);
            size_t end = 0;
            try {
                o.*field.value = std::stof(value, &end);
            } catch (const std::exception&) {
                throw std::invalid_argument("invalid loss weight: " + value);
            }
            if (end != value.size())
                throw std::invalid_argument("invalid loss weight: " + value);
            found = true;
        }
        if (!found) throw std::invalid_argument("unknown loss: " + key);
    }
    // Broad point clouds relative to the camera path tend to lose fine
    // detail. Ramp up from one camera radius to a full diameter. Explicit
    // scale settings and the experimental loss preset take precedence.
    if (camera_extent > 0 && o.use_mrnf_updates() && !seen.count("preset") &&
        !seen.count("scale") && !seen.count("log_scale") &&
        !seen.count("log_radius"))
        o.log_radius =
            .0001F * std::clamp(o.scene_extent / camera_extent - 1.F, 0.F, 1.F);
    validate_losses(o, o.total_steps);
}

inline const char* exposure_name(const TrainingOptions& o) {
    if (o.exposure_mode == ExposureMode::Correction)
        return "exposure_correction";
    if (o.exposure_mode == ExposureMode::PPISP) return "ppisp";
    return o.exposure > 0 ? "simple" : "off";
}
inline void configure_exposure(TrainingOptions& o,
                               const std::string& mode,
                               std::optional<int64_t> start) {
    if (mode == "ppisp" || mode == "exposure_correction") {
        o.exposure_mode =
            mode == "ppisp" ? ExposureMode::PPISP : ExposureMode::Correction;
        o.exposure = 0;
    } else if (mode == "simple") {
        if (o.exposure == 0) o.exposure = .001F;
    } else if (mode == "off")
        o.exposure = 0;
    else if (!mode.empty())
        throw std::invalid_argument("invalid exposure_mode");
    if (start) {
        if (o.exposure_mode != ExposureMode::Correction || *start < 1 ||
            *start > 2147483647)
            throw std::invalid_argument(
                "grid_start requires exposure_correction and a positive step");
        o.grid_start = static_cast<uint64_t>(*start);
    }
}

inline TrainingOptions resolve_training(const ColmapTrainingConfig& c,
                                        float extent,
                                        float camera_extent = 0.F) {
    if (c.seed < 0 || c.seed > 2147483647)
        throw std::invalid_argument("invalid training seed");
    if (c.benchmark && (c.preset == "legacy" || !c.checkpoint.empty()))
        throw std::invalid_argument(
            "benchmark requires a fresh scheduled preset");
    if (c.refine_mib < 0 || c.refine_mib > 2147483647)
        throw std::invalid_argument("invalid refine_mib");
    if (!c.checkpoint.empty() &&
        (c.compact_sh || c.sparse_sh || c.compact_adam || c.seed ||
         !c.exposure_mode.empty() || c.grid_start || !c.losses.empty() ||
         c.position_noise || !c.mcmc_sampling.empty() ||
         !c.parameters.empty() || c.max_gaussians ||
         !c.density_policy.empty() || c.abs_gradient || c.total_steps ||
         c.preset != "legacy"))
        throw std::invalid_argument("resume restores training plan");
    if (c.max_gaussians &&
        (*c.max_gaussians < 1 || *c.max_gaussians > 2147483647))
        throw std::invalid_argument("invalid max_gaussians");
    auto o = training_preset(parse_preset(c.preset),
                             extent,
                             c.total_steps,
                             c.max_gaussians.value_or(0));
    const bool mrnf = o.preset == TrainingPreset::Mrnf;
    o.compact_sh = c.compact_sh.value_or(mrnf);
    o.sparse_sh = c.sparse_sh.value_or(mrnf && o.compact_sh);
    if (o.sparse_sh && !o.compact_sh)
        throw std::invalid_argument("sparse SH requires compact SH");
    if (c.compact_adam && !o.compact_sh)
        throw std::invalid_argument("compact Adam requires compact SH");
    o.compact_adam = c.compact_adam;
    o.seed = static_cast<uint64_t>(c.seed);
    if (o.total_steps && c.steps > o.total_steps)
        throw std::invalid_argument("steps exceed training plan");
    if (!c.density_policy.empty())
        o.density_policy = parse_density_policy(c.density_policy);
    bool maps = uses_maps(o.density_policy);
    if ((maps && c.abs_gradient) || (!maps && c.position_noise.value_or(false)))
        throw std::invalid_argument(
            "abs_gradient requires gradient scoring and position_noise "
            "requires a map policy");
    if (!o.multi_mcmc()) {
        o.mcmc_sampling = McmcSampling::Legacy;
        if (!c.mcmc_sampling.empty())
            throw std::invalid_argument(
                "mcmc_sampling requires MCMC preset and policy");
    } else if (c.mcmc_sampling == "opacity")
        o.mcmc_sampling = McmcSampling::Opacity;
    else if (!c.mcmc_sampling.empty() && c.mcmc_sampling != "error")
        throw std::invalid_argument("mcmc_sampling must be error or opacity");
    o.position_noise = c.position_noise.value_or(o.multi_mcmc());
    configure_losses(o, c.losses, camera_extent);
    configure_exposure(o, c.exposure_mode, c.grid_start);
    o.abs_gradient = c.abs_gradient;
    apply_training_parameters(o, c.parameters);
    return o;
}

struct ColmapTrainingView {
    int64_t id;
    std::string name;
    PinholeCamera camera;
    int64_t camera_id = 0;
};

// Per-image scores averaged over the evaluated views. Only Exposure
// Correction changes the primary pair. Raw scores use the original render.
struct EvaluationSummary {
    uint64_t iteration;
    size_t views;
    double psnr, ssim, raw_psnr, raw_ssim;
    bool corrected;
};

struct ColmapTrainingHooks {
    std::function<bool()> stop_requested;
    std::function<void(const std::vector<ColmapTrainingView>&,
                       const zt::Tensor&,
                       const Trainer&)>
        ready;
    std::function<void(const TrainingStep&, int64_t, const Trainer&)> step;
    std::function<void(const Trainer&)> finished;
    // All views at each benchmark step. For ordinary runs, the final
    // holdout when requested by the caller or using Exposure Correction.
    std::function<void(const EvaluationSummary&)> evaluated;
};

struct HoldoutResult {
    int64_t image_id;
    EvaluationSummary scores;
    // Keep the preview and edge diagnostic tied to the raw model.
    float edge_mse;
    zt::Tensor rgb;
};

struct ColmapTrainingResult {
    bool saved = false;
    std::optional<HoldoutResult> holdout;
    double steps_per_second = 0;
};

// Training and hooks use the caller's current CUDA stream. JPEG prefetch
// may decode one future target on a private stream. Calls finished before
// saving the final files so the preview can enqueue its last model.
ColmapTrainingResult train_colmap(const ColmapTrainingConfig& config,
                                  const ColmapTrainingHooks& hooks,
                                  bool evaluate_holdout = false);

}  // namespace zsplat
