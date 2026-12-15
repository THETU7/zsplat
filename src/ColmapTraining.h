#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

#include "zsplat/Training.h"

namespace zsplat {

struct ColmapTrainingConfig {
    std::filesystem::path scene;
    std::filesystem::path images;
    std::filesystem::path output;
    std::filesystem::path checkpoint;
    uint64_t steps = 0;
    zt::Device device{zt::kCUDA};
    float mip_variance = 0;
    bool smooth_3d = false;
    // Unset uses RenderOptions for new runs and the saved mode on resume.
    std::optional<bool> stop_the_pop_binning = std::nullopt;
};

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
