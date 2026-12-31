#pragma once

#include <atomic>
#include <mutex>
#include <thread>

#include "ColmapTraining.h"

namespace zsplat::viewer {

class ModelExchange;

enum class TrainingPhase {
    Loading,
    Running,
    PublishingFinal,
    Saving,
    Complete,
    Stopped,
    Failed
};

struct TrainingProgress {
    std::string exposure_mode = "off";
    uint64_t grid_start = 1000;
    std::string preset = "legacy";
    uint64_t total_steps = 0, grow_until = 0, refine_until = 0;
    uint64_t seed = 0, held_out = 0;
    bool benchmark = false;
    int degree = 0;
    std::array<float, 6> rates{};
    std::array<double, std::size(training_parameters)> parameters{};
    float mip_variance = 0;
    bool compact_sh = false, sparse_sh = false, compact_adam = false;
    bool smooth_3d = false;
    std::string density_policy = "legacy";
    bool abs_gradient = false;
    std::string mcmc_sampling{};
    bool position_noise = false;
    int64_t max_gaussians = 0;
    int64_t candidates = 0;
    int64_t igs_target = 0, edge_fallback = 0, uniform_fallback = 0;
    bool igs_budget = false, igs_recovery = false;
    int64_t retired = 0, training_views = 0;
    int64_t exchanged = 0;
    int64_t refilled = 0;
    int64_t appended = 0;
    int64_t refine_mib = 0, last_appended = 0;
    RefineMemory memory{};
    int64_t relocated = 0;
    bool stop_the_pop_binning = false;
    TrainingPhase phase = TrainingPhase::Loading;
    uint64_t iteration = 0;
    uint64_t target = 0;
    int64_t gaussians = 0;
    std::optional<float> loss;
    std::optional<EvaluationSummary> evaluation;
    LossWeights weights{}, terms{};
    float gain = 1, photometric = 0, scale_weight = 0;
    int64_t image_id = -1;
    int64_t cloned = 0;
    int64_t split = 0;
    int64_t pruned = 0;
    double steps_per_second = 0;
    std::string error;
};

struct TrainingScene {
    std::vector<ColmapTrainingView> views;
    zt::Tensor points;
    RenderOptions options;
};

class TrainingSession {
public:
    TrainingSession(ColmapTrainingConfig config,
                    uint64_t publish_every,
                    ModelExchange& exchange);
    ~TrainingSession();
    TrainingSession(const TrainingSession&) = delete;
    TrainingSession& operator=(const TrainingSession&) = delete;

    bool stop();
    TrainingProgress progress() const;
    std::optional<TrainingScene> take_scene();

private:
    void train(const ColmapTrainingConfig& config,
               uint64_t publish_every,
               ModelExchange& exchange);
    void set_phase(TrainingPhase phase);

    std::atomic<bool> stop_requested_{false};
    mutable std::mutex mutex_;
    TrainingProgress progress_;
    std::optional<TrainingScene> scene_;
    std::thread worker_;
};

}  // namespace zsplat::viewer
