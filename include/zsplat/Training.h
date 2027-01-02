#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "zsplat/Raster.h"

namespace zsplat {

enum class DensityPolicy : uint8_t {
    Legacy,
    TopK,
    Weighted,
    Error,
    Edge,
    Igs,
    Mcmc,
    Mrnf
};
inline bool uses_maps(DensityPolicy p) { return p >= DensityPolicy::Error; }
enum class TrainingPreset : uint8_t { Legacy, Vanilla, Mrnf, Mcmc, Igs };
enum class McmcSampling : uint8_t { Legacy, Opacity, Error };
// Zero disables each term. Exposure weights the squared log-gain prior.
// scale_decay is the fraction removed linearly over the complete plan.
// log_scale weights the mean of max(log_scales - log(1e-5 * scene_extent), 0).
// log_radius floors each axis length at f = 1e-5 * scene_extent, then
// weights the mean of log(RMS / f) over Gaussians, using the RMS of the
// three floored axes. Only one of log_scale and log_radius may be nonzero.
struct LossWeights {
    float exposure = 0, scale_regularization = 0, scale_decay = 0, gradient = 0,
          fine = 0, rank = 0, depth = 0, sh = 0, dc = 0, entropy = 0,
          opacity_regularization = 0, log_scale = 0, log_radius = 0;
};
struct LossField {
    const char* name;
    using Member = float LossWeights::*;
    Member value;
};
inline constexpr std::array<LossField, 13> loss_fields{
    {{"exposure", &LossWeights::exposure},
     {"scale", &LossWeights::scale_regularization},
     {"scale_decay", &LossWeights::scale_decay},
     {"gradient", &LossWeights::gradient},
     {"fine", &LossWeights::fine},
     {"rank", &LossWeights::rank},
     {"depth", &LossWeights::depth},
     {"sh", &LossWeights::sh},
     {"dc", &LossWeights::dc},
     {"entropy", &LossWeights::entropy},
     {"opacity", &LossWeights::opacity_regularization},
     {"log_scale", &LossWeights::log_scale},
     {"log_radius", &LossWeights::log_radius}}};
// Optional experimental profile. training_preset alone keeps these off.
LossWeights loss_preset(TrainingPreset);
void validate_losses(const LossWeights&, uint64_t total_steps);
// Simple retains the original exposure weight convention (0 means off).
enum class ExposureMode : uint8_t { Simple, PPISP, Correction };
struct TrainingOptions : LossWeights {
    ExposureMode exposure_mode = ExposureMode::Simple;
    uint64_t grid_start = 1000;
    bool uses_isp() const { return exposure_mode != ExposureMode::Simple; }
    // Resolved values. Legacy keeps the original unlimited constant schedule.
    TrainingPreset preset = TrainingPreset::Legacy;
    uint64_t total_steps = 0, grow_until = 0;
    float means_lr_end = 0, log_scales_lr_end = 0, late_factor = 1;
    float init_scale = 1, init_opacity = .1F, grow_fraction = .05F;
    // Zero preserves the original six-column MRNF checkpoint policy.
    uint64_t training_views = 0;
    bool adaptive_mrnf() const {
        return preset == TrainingPreset::Mrnf &&
               density_policy == DensityPolicy::Mrnf && training_views > 0;
    }
    // V10 checkpoints retain their original sampling, SH gradient and Adam
    // rules.
    bool legacy_mrnf_updates = false;
    bool use_mrnf_updates() const {
        return adaptive_mrnf() && !legacy_mrnf_updates;
    }
    // V10 and V19 only contract the longest axis during early growth.
    bool legacy_mrnf_split = false;
    bool use_compact_split() const {
        return use_mrnf_updates() && !legacy_mrnf_split;
    }
    McmcSampling mcmc_sampling = McmcSampling::Legacy;
    bool multi_mcmc() const {
        return preset == TrainingPreset::Mcmc &&
               density_policy == DensityPolicy::Mcmc &&
               mcmc_sampling != McmcSampling::Legacy;
    }
    // Old checkpoints and policy-only runs retain the six-column scorer.
    bool igs_budget = false;
    bool scheduled_igs() const {
        return igs_budget && preset == TrainingPreset::Igs &&
               density_policy == DensityPolicy::Igs;
    }
    int window_width() const {
        if (scheduled_igs()) return 2;
        return adaptive_mrnf() ? 11 : (multi_mcmc() ? 1 : 6);
    }
    bool position_noise = false;
    DensityPolicy density_policy = DensityPolicy::Legacy;
    bool abs_gradient = false;
    RenderOptions render;
    float means_lr = 0.00016F;
    float log_scales_lr = 0.005F;
    float rotations_lr = 0.001F;
    float opacity_lr = 0.05F;
    float sh_dc_lr = 0.0025F;
    // FP16 higher SH with BF16 moments. Sparse replay additionally
    // defers zero-gradient updates for culled full-degree rows.
    bool compact_sh = false;
    bool sparse_sh = false;
    // Optional compact SH variant: byte-pair SH moments, BF16 elsewhere.
    bool compact_adam = false;
    float sh_rest_lr = 0.000125F;
    float dssim_weight = 0.2F;

    // COLMAP benchmark image IDs in filename order, every eighth held out.
    std::vector<int64_t> benchmark_ids{};
    uint64_t seed = 0;
    // Zero activates all available SH coefficients immediately.
    uint64_t sh_interval = 1000;
    uint64_t densify_from = 500;
    uint64_t densify_until = 15000;          // exclusive
    uint64_t densify_interval = 100;         // zero disables density control
    uint64_t opacity_reset_interval = 3000;  // zero disables resets
    float densify_grad_threshold = 0.0002F;  // mean NDC gradient norm
    float scene_extent = 1.0F;               // world units
    float clone_scale_fraction = 0.01F;      // relative to scene_extent
    float min_opacity = 0.005F;
    float reset_opacity = 0.01F;
    int64_t max_screen_radius = 0;    // zero disables screen-size pruning
    int64_t max_gaussians = 1000000;  // upper bound for growth
    // Nonempty pinhole training views enable 3D smoothing. Each step estimates
    // sampling distance at the current means and holds it fixed for backward.
    std::vector<Camera> smoothing_views{};
};

// Resolve once for a new run. Zero steps/cap choose preset defaults.
TrainingOptions training_preset(TrainingPreset preset,
                                float scene_extent = 1,
                                uint64_t total_steps = 0,
                                int64_t cap = 0);
struct TrainingSchedule {
    // means, log scales, rotations, opacity, SH DC, SH rest
    std::array<float, 6> rates;
    int sh_degree;
    bool refine, grow, reset;
};
// One-based absolute update number.
TrainingSchedule training_schedule(const TrainingOptions&,
                                   uint64_t iteration,
                                   int max_sh_degree);
// Per-Refine diagnostics. Counts refer to net appends after hole reuse.
struct RefineMemory {
    int64_t requested = 0, capacity = 0, row_bytes = 0;
    int64_t available_bytes = 0, temporary_bytes = 0;
    // Persistent storage generations, including initialization.
    uint64_t allocations = 0;
    double milliseconds = 0;
    const char* limit = "none";
};

struct TrainingStep {
    uint64_t iteration;
    float loss;
    int64_t gaussians;
    int64_t cloned;
    int64_t split;        // replaced parents (two children each)
    int64_t pruned;       // ordinary removals, excluding exchanges
    int64_t retired = 0;  // subset of pruned
    int64_t candidates = 0, exchanged = 0, refilled = 0, appended = 0,
            relocated = 0;
    // IGS+ target for this Refine (zero otherwise), and fallback draws.
    int64_t igs_target = 0, edge_fallback = 0, uniform_fallback = 0;
    bool igs_recovery = false;
    RefineMemory memory{};
    // Optional read-only destination-to-source mapping and moment retention.
    zt::Tensor source_rows{}, retained{};
    float photometric = 0, exposure_gain = 1, scale_weight = 0;
    LossWeights
        losses{};  // Weighted contributions (scale_decay is metadata only).
};

// Mean (1-weight)*L1 + weight*(1-SSIM)/2, with a zero-padded 11x11
// Gaussian SSIM window (sigma 1.5). Both inputs are float32 [3,H,W] on the
// same device; RGB targets are in [0,1]. Returns a scalar tensor and replaces
// image_gradient with the derivative with respect to prediction.
zt::Tensor photometric_loss(const zt::Tensor& prediction,
                            const zt::Tensor& target,
                            float dssim_weight,
                            zt::Tensor& image_gradient,
                            zt::Tensor* contrast_error = nullptr);

class Trainer {
public:
    // Copies the initial parameters to independently owned contiguous storage.
    // CPU state can be read and saved. Training steps require CUDA.
    explicit Trainer(const GaussianCloud& initial,
                     TrainingOptions options = {});

    // Snapshots share storage with the trainer. Treat their tensors as
    // read-only. Holding a snapshot across step() forces a fresh set of
    // buffers so the snapshot remains valid. cloud() retains all coefficients
    // for PLY export. With smoothing, scale and opacity are freshly allocated,
    // fused values. Compact SH snapshots materialize higher coefficients
    // as fresh float32 tensors after applying any deferred Adam steps.
    GaussianCloud cloud() const;
    GaussianCloud active_cloud() const;
    const TrainingOptions& options() const { return options_; }
    uint64_t iteration() const { return state_.iteration; }
    int active_sh_degree() const { return state_.active_sh_degree; }

    // New MRNF runs shuffle once per epoch. Preserve view ordering across
    // resumes. A lookahead of one lets JPEG prefetch use the same sequence
    // without advancing the trainer.
    std::size_t sample_view(std::size_t view_count,
                            uint64_t lookahead = 0) const;

    // Requires a pinhole camera. Target is float32 RGB [3,H,W] on the cloud's
    // device. Same trainer operations must be serialized on the caller's
    // current zt CUDA stream. Exposure requires a stable nonnegative training
    // image ID. camera_id identifies a shared physical camera for PPISP. Never
    // pass held-out targets to step. cloud() and active_cloud() are
    // uncorrected.
    TrainingStep step(const Camera& camera,
                      const zt::Tensor& target,
                      int64_t image_id = -1,
                      int64_t camera_id = 0);
    float exposure_gain(int64_t image_id) const;

    // For Exposure Correction, register training IDs before the first step
    // so the zero-mean constraint includes even the not-yet-sampled frames.
    // Only the total view count (TV normalization) includes held-out views.
    // Streaming callers can omit this and grow the tables on first use.
    void register_exposure_views(const std::vector<int64_t>& images,
                                 const std::vector<int64_t>& cameras,
                                 int64_t total_views);

    // Opt in to the per-step source_rows and retained tensors. This does
    // not alter the training trajectory and is not saved with checkpoints.
    void trace_refine(bool enable) { trace_refine_ = enable; }

    // Runtime ceiling on additional Refine memory. Zero uses device headroom.
    // Reapply after loading a checkpoint.
    void set_refine_budget(uint64_t bytes) { refine_budget_ = bytes; }
    int64_t capacity() const { return storage_.parameters[0].size(0); }
    uint64_t storage_allocations() const { return allocations_; }

    // Versioned binary snapshot (native byte order), including the options,
    // iteration, SH degree, parameters, Adam moments and density statistics.
    // Save replaces the destination after the complete snapshot is written.
    void save_checkpoint(const std::string& path) const;
    static Trainer load_checkpoint(const std::string& path,
                                   const zt::Device& device);

private:
    friend struct TrainingEvaluation;
    using Parameters = std::array<zt::Tensor, 6>;
    struct RowBuffers {
        Parameters parameters;
        Parameters first;
        Parameters second;
        // Window: error, edge, weight, peak, views, age. Adaptive MRNF
        // adds historical weight/views, error views, renders and max share.
        // Scheduled IGS+ stores peak error and accumulated normalized edge.
        zt::Tensor window;
        zt::Tensor gradient_sum;
        zt::Tensor observations;
        zt::Tensor max_radius;
    };
    struct State : RowBuffers {
        // Fixed origin of the IGS+ budget curve across checkpoints.
        int64_t initial_rows = 0;
        uint64_t first_cap = 0;
        uint64_t iteration = 0;
        int active_sh_degree = 0;
    };

    // Derived entirely from seed, epoch and view count. Never serialized.
    mutable std::vector<std::size_t> view_order_;
    mutable uint64_t view_epoch_ = 0;
    void flush_sh() const;
    zt::Tensor pending_sh_;
    Trainer(TrainingOptions options, int max_sh_degree, State state);
    GaussianCloud cloud_for(const State& state, int degree) const;
    void update_density(State& next,
                        TrainingStep& result,
                        bool grow,
                        bool detach);
    void commit_rows(State& next,
                     int64_t capacity,
                     bool detach,
                     const struct DensityPlan* plan,
                     int64_t sh_reserved = 0);

    struct AppearancePass;
    struct AppearanceAdam {
        uint64_t updates = 0;
        // [3, N] parameters and both moments. Cold grids can live on CPU.
        // Steps write new storage so Trainer copies can share past states.
        zt::Tensor packed;
    };
    std::map<int64_t, AppearanceAdam> frames_, cameras_, grids_;
    struct CorrectionTable {
        std::map<int64_t, int> indices;
        zt::Tensor packed;  // [views, 3, parameters], including both moments
        zt::Tensor lookup(int64_t id) const;
    };
    CorrectionTable frame_table_, camera_table_;
    int grid_views_ = 0;
    bool legacy_correction_ = false;
    bool correction() const {
        return options_.exposure_mode == ExposureMode::Correction &&
               !legacy_correction_;
    }
    static bool use_grid_cache();
    bool cache_grids_ = false;
    std::array<int64_t, 2> resident_grids_{{-1, -1}};
    struct GridStaging;
    std::shared_ptr<GridStaging> grid_staging_;
    struct Exposure {
        uint64_t updates = 0;
        float log_gain = 0, first = 0, second = 0;
    };
    // Updated only on successful step, independent of Gaussian row order.
    std::map<int64_t, Exposure> exposures_;
    TrainingOptions options_;
    int max_sh_degree_;
    State state_;         // Active prefix only, including checkpoint payload.
    RowBuffers storage_;  // Full row buffers, including free tail.
    bool trace_refine_ = false;
    uint64_t allocations_ = 1, refine_budget_ = 0;
};

}  // namespace zsplat
