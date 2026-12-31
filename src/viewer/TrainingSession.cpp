#include "TrainingSession.h"

#include <chrono>
#include <utility>

#include "ztensor/zt/cuda/Stream.h"

#include "ModelExchange.h"

namespace zsplat::viewer {

TrainingSession::TrainingSession(ColmapTrainingConfig config,
                                 uint64_t publish_every,
                                 ModelExchange& exchange)
    : worker_([this, config = std::move(config), publish_every, &exchange] {
          train(config, publish_every, exchange);
      }) {}

TrainingSession::~TrainingSession() {
    stop_requested_.store(true);
    worker_.join();
}

bool TrainingSession::stop() {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (progress_.phase != TrainingPhase::Loading &&
        progress_.phase != TrainingPhase::Running &&
        progress_.phase != TrainingPhase::PublishingFinal)
        return false;
    stop_requested_.store(true);
    return true;
}

TrainingProgress TrainingSession::progress() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return progress_;
}

std::optional<TrainingScene> TrainingSession::take_scene() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return std::exchange(scene_, std::nullopt);
}

void TrainingSession::set_phase(TrainingPhase phase) {
    const std::lock_guard<std::mutex> lock(mutex_);
    progress_.phase = phase;
}

void TrainingSession::train(const ColmapTrainingConfig& config,
                            uint64_t publish_every,
                            ModelExchange& exchange) {
    try {
        const auto status = cudaSetDevice(config.device.index());
        ZT_CHECK(status == cudaSuccess,
                 "Could not select CUDA training device: {}",
                 cudaGetErrorString(status));
        ZT_CHECK(publish_every > 0, "Preview interval must be positive");
        const auto stream = zt::cuda::GetStream();
        std::optional<uint64_t> published;
        uint64_t target = 0, first_step = 0;
        std::chrono::steady_clock::time_point started;
        const auto publish = [&](const Trainer& trainer) {
            const auto iteration = trainer.iteration();
            if (exchange.try_publish(trainer.active_cloud(), iteration, stream))
                published = iteration;
            return published == iteration;
        };

        ColmapTrainingHooks hooks;
        hooks.stop_requested = [this] { return stop_requested_.load(); };
        hooks.ready = [&](const std::vector<ColmapTrainingView>& views,
                          const zt::Tensor& points,
                          const Trainer& trainer) {
            first_step = trainer.iteration();
            started = std::chrono::steady_clock::now();
            target = first_step + config.steps;
            const auto count = trainer.active_cloud().size();
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                scene_ = TrainingScene{views, points, trainer.options().render};
                progress_.mip_variance = trainer.options().render.mip_variance;
                progress_.stop_the_pop_binning =
                    trainer.options().render.stop_the_pop_binning;
                progress_.abs_gradient = trainer.options().abs_gradient;
                progress_.density_policy = policy_names.at(
                    static_cast<size_t>(trainer.options().density_policy));
                progress_.mcmc_sampling = sampling_names.at(
                    static_cast<size_t>(trainer.options().mcmc_sampling));
                progress_.position_noise = trainer.options().position_noise;
                progress_.training_views = trainer.options().training_views;
                progress_.refine_mib = config.refine_mib;
                progress_.max_gaussians = trainer.options().max_gaussians;
                const auto& settings = trainer.options();
                for (size_t i = 0; i < progress_.parameters.size(); ++i)
                    progress_.parameters[i] =
                        training_parameters[i].read(settings);
                progress_.seed = settings.seed;
                progress_.benchmark = config.benchmark;
                progress_.held_out =
                    settings.benchmark_ids.empty() ? 1 : (views.size() + 7) / 8;
                progress_.weights = settings;
                progress_.exposure_mode = exposure_name(settings);
                progress_.grid_start = settings.grid_start;
                progress_.preset =
                    preset_names.at(static_cast<size_t>(settings.preset));
                progress_.igs_budget = settings.scheduled_igs();
                progress_.total_steps = settings.total_steps;
                progress_.grow_until = settings.total_steps
                                           ? settings.grow_until
                                           : settings.densify_until;
                progress_.refine_until = settings.densify_until;
                progress_.degree = trainer.active_sh_degree();
                progress_.compact_adam = settings.compact_adam;
                progress_.compact_sh = settings.compact_sh;
                progress_.sparse_sh = settings.sparse_sh;
                progress_.smooth_3d =
                    !trainer.options().smoothing_views.empty();
                progress_.phase = TrainingPhase::Running;
                progress_.iteration = trainer.iteration();
                progress_.target = target;
                progress_.gaussians = count;
            }
            publish(trainer);
        };
        hooks.step = [&](const TrainingStep& step,
                         int64_t image_id,
                         const Trainer& trainer) {
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                progress_.iteration = step.iteration;
                const std::chrono::duration<double> elapsed =
                    std::chrono::steady_clock::now() - started;
                if (elapsed.count() > 0)
                    progress_.steps_per_second =
                        (step.iteration - first_step) / elapsed.count();
                progress_.degree = trainer.active_sh_degree();
                progress_.rates =
                    training_schedule(trainer.options(), step.iteration, 3)
                        .rates;
                progress_.gaussians = step.gaussians;
                progress_.loss = step.loss;
                progress_.terms = step.losses;
                progress_.gain = step.exposure_gain;
                progress_.image_id = image_id;
                progress_.photometric = step.photometric;
                progress_.scale_weight = step.scale_weight;
                progress_.cloned += step.cloned;
                progress_.split += step.split;
                progress_.pruned += step.pruned;
                progress_.candidates += step.candidates;
                if (step.igs_target) {
                    progress_.igs_target = step.igs_target;
                    progress_.igs_recovery = step.igs_recovery;
                    progress_.edge_fallback += step.edge_fallback;
                    progress_.uniform_fallback += step.uniform_fallback;
                }
                progress_.retired += step.retired;
                progress_.exchanged += step.exchanged;
                progress_.refilled += step.refilled;
                progress_.appended += step.appended;
                if (step.memory.row_bytes) {
                    progress_.memory = step.memory;
                    progress_.last_appended = step.appended;
                }
                progress_.relocated += step.relocated;
            }
            if (step.iteration < target && !hooks.stop_requested() &&
                (!published || step.iteration - *published >= publish_every))
                publish(trainer);
        };
        hooks.evaluated = [&](const EvaluationSummary& summary) {
            const std::lock_guard<std::mutex> lock(mutex_);
            progress_.evaluation = summary;
        };
        hooks.finished = [&](const Trainer& trainer) {
            set_phase(TrainingPhase::PublishingFinal);
            // Intermediate updates can be skipped. Keep trying the final
            // snapshot while the viewport consumes and returns a slot.
            while (!hooks.stop_requested()) {
                if (publish(trainer)) {
                    const std::lock_guard<std::mutex> lock(mutex_);
                    if (!stop_requested_.load())
                        progress_.phase = TrainingPhase::Saving;
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        };

        const auto result = train_colmap(config, hooks);
        const std::lock_guard<std::mutex> lock(mutex_);
        progress_.steps_per_second = result.steps_per_second;
        progress_.phase =
            result.saved ? TrainingPhase::Complete : TrainingPhase::Stopped;
    } catch (const std::exception& error) {
        const std::lock_guard<std::mutex> lock(mutex_);
        progress_.phase = TrainingPhase::Failed;
        progress_.error = error.what();
    }
}

}  // namespace zsplat::viewer
