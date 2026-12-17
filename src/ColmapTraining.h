#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "zsplat/Training.h"

namespace zsplat {

inline constexpr std::array<const char*, 8> policy_names{
    "legacy", "topk", "weighted", "error", "edge", "igs+", "mcmc", "mrnf"};
inline DensityPolicy parse_density_policy(const std::string& name) {
    for (size_t i = 0; i < policy_names.size(); i++)
        if (name == policy_names[i]) return static_cast<DensityPolicy>(i);
    throw std::invalid_argument("unknown density_policy: " + name);
}
struct ColmapTrainingConfig {
    std::filesystem::path scene;
    std::filesystem::path images;
    std::filesystem::path output;
    std::filesystem::path checkpoint;
    uint64_t steps = 0;
    zt::Device device{zt::kCUDA};
    float mip_variance = 0;
    bool smooth_3d = false;
    std::string density_policy = "legacy";
    bool abs_gradient = false;
    bool position_noise = false;
    int64_t max_gaussians = 1000000;
    // Unset uses RenderOptions for new runs and the saved mode on resume.
    std::optional<bool> stop_the_pop_binning = std::nullopt;
};

inline void validate_density(const ColmapTrainingConfig& c) {
    bool maps = uses_maps(parse_density_policy(c.density_policy));
    if ((maps && c.abs_gradient) || (!maps && c.position_noise))
        throw std::invalid_argument(
            "abs_gradient requires gradient scoring and position_noise "
            "requires a map policy");
    if (c.max_gaussians < 1 || c.max_gaussians > 2147483647)
        throw std::invalid_argument("invalid max_gaussians");
    if (!c.checkpoint.empty() &&
        (c.position_noise || c.max_gaussians != 1000000 ||
         c.density_policy != "legacy" || c.abs_gradient))
        throw std::invalid_argument("resume restores density settings");
}

struct ColmapTrainingView {
    int64_t id;
    std::string name;
    PinholeCamera camera;
};

struct ColmapTrainingHooks {
    std::function<bool()> stop_requested;
    std::function<void(const std::vector<ColmapTrainingView>&,
                       const zt::Tensor&,
                       const Trainer&)>
        ready;
    std::function<void(const TrainingStep&, int64_t, const Trainer&)> step;
    std::function<void(const Trainer&)> finished;
};

struct HoldoutResult {
    int64_t image_id;
    float psnr;
    zt::Tensor rgb;
};

struct ColmapTrainingResult {
    bool saved = false;
    std::optional<HoldoutResult> holdout;
    double steps_per_second = 0;
};

// Runs on the caller's current CUDA stream. Calls finished before saving the
// final files, so the preview can enqueue its last model using the same stream.
ColmapTrainingResult train_colmap(const ColmapTrainingConfig& config,
                                  const ColmapTrainingHooks& hooks,
                                  bool evaluate_holdout = false);

}  // namespace zsplat
