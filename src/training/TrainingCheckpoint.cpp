#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "kernel/common/Appearance.h"
#include "TrainingInternal.h"

namespace zsplat {
namespace {

constexpr std::array<char, 8> kMagicV1{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '1'};
constexpr std::array<char, 8> kMagicV2{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '2'};
constexpr std::array<char, 8> kMagicV3{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '3'};
constexpr std::array<char, 8> kMagicV4{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '4'};
constexpr std::array<char, 8> kMagicV5{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '5'};
constexpr std::array<char, 8> kMagicV6{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '6'};
constexpr std::array<char, 8> kMagicV7{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '7'};
constexpr std::array<char, 8> kMagicV8{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '8'};
constexpr std::array<char, 8> kMagicV9{'Z', 'S', 'T', 'R', 'A', 'I', 'N', '9'};
constexpr std::array<char, 8> kMagicV10{'Z', 'S', 'T', 'R', 'A', 'I', '1', '0'};
constexpr std::array<char, 8> kMagicV11{'Z', 'S', 'T', 'R', 'A', 'I', '1', '1'};
constexpr std::array<char, 8> kMagicV12{'Z', 'S', 'T', 'R', 'A', 'I', '1', '2'};
constexpr std::array<char, 8> kMagicV13{'Z', 'S', 'T', 'R', 'A', 'I', '1', '3'};
constexpr std::array<char, 8> kMagicV14{'Z', 'S', 'T', 'R', 'A', 'I', '1', '4'};
constexpr std::array<char, 8> kMagicV16{'Z', 'S', 'T', 'R', 'A', 'I', '1', '6'};
constexpr std::array<char, 8> kMagicV15{'Z', 'S', 'T', 'R', 'A', 'I', '1', '5'};
constexpr std::array<char, 8> kMagicV17{'Z', 'S', 'T', 'R', 'A', 'I', '1', '7'};
constexpr std::array<char, 8> kMagicV18{'Z', 'S', 'T', 'R', 'A', 'I', '1', '8'};
// Same payload as V10. The tag selects the sampling, SH gradient and Adam
// rules.
constexpr std::array<char, 8> kMagicV19{'Z', 'S', 'T', 'R', 'A', 'I', '1', '9'};
// V20 and V21 are mutually exclusive outer tags followed by one float.
constexpr std::array<char, 8> kMagicV20{'Z', 'S', 'T', 'R', 'A', 'I', '2', '0'};
constexpr std::array<char, 8> kMagicV21{'Z', 'S', 'T', 'R', 'A', 'I', '2', '1'};
// Same payload as V19, with smaller, less opaque children before the cap.
constexpr std::array<char, 8> kMagicV22{'Z', 'S', 'T', 'R', 'A', 'I', '2', '2'};

// The V13 exposure count immediately follows these eleven floats. Keep
// their wire order independent of new entries in loss_fields.
constexpr std::array<LossField::Member, 11> kV13Weights{
    &LossWeights::exposure,
    &LossWeights::scale_regularization,
    &LossWeights::scale_decay,
    &LossWeights::gradient,
    &LossWeights::fine,
    &LossWeights::rank,
    &LossWeights::depth,
    &LossWeights::sh,
    &LossWeights::dc,
    &LossWeights::entropy,
    &LossWeights::opacity_regularization};

template<typename Options, typename Visit>
void visit_schedule(Options& o, const Visit& visit) {
    visit(o.preset);
    visit(o.total_steps);
    visit(o.grow_until);
    visit(o.means_lr_end);
    visit(o.log_scales_lr_end);
    visit(o.late_factor);
    visit(o.init_scale);
    visit(o.init_opacity);
    visit(o.grow_fraction);
}
constexpr uint8_t kWarpReduce = 4;
constexpr uint8_t kSplitTiles = 8;
constexpr uint8_t kStopThePopBinning = 16;
constexpr uint8_t kTightTiles = 1;
constexpr uint8_t kTwoStageSort = 2;

template<typename T>
void write_value(std::ostream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

template<typename T>
void read_value(std::istream& stream, T& value) {
    stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    ZT_CHECK(stream.good(), "truncated training checkpoint");
}

template<typename Options, typename Visit>
void visit_options(Options& options, const Visit& visit) {
    visit(options.render.scale_modifier);
    for (auto& channel : options.render.background) {
        visit(channel);
    }
    visit(options.means_lr);
    visit(options.log_scales_lr);
    visit(options.rotations_lr);
    visit(options.opacity_lr);
    visit(options.sh_dc_lr);
    visit(options.sh_rest_lr);
    visit(options.dssim_weight);
    visit(options.seed);
    visit(options.sh_interval);
    visit(options.densify_from);
    visit(options.densify_until);
    visit(options.densify_interval);
    visit(options.opacity_reset_interval);
    visit(options.densify_grad_threshold);
    visit(options.scene_extent);
    visit(options.clone_scale_fraction);
    visit(options.min_opacity);
    visit(options.reset_opacity);
    visit(options.max_screen_radius);
    visit(options.max_gaussians);
}

void write_tensor(std::ostream& stream, const zt::Tensor& tensor) {
    if (tensor.numel() != 0) {
        const auto host = tensor.cpu().contiguous();
        stream.write(static_cast<const char*>(host.data_ptr()),
                     static_cast<std::streamsize>(host.nbytes()));
    }
}

zt::Tensor read_tensor(std::istream& stream,
                       zt::IntArrayRef shape,
                       const zt::Device& device,
                       zt::ScalarType dtype = zt::kFloat) {
    auto host = zt::empty(shape, zt::TensorOptions().dtype(dtype));
    if (host.numel() != 0) {
        stream.read(static_cast<char*>(host.data_ptr()),
                    static_cast<std::streamsize>(host.nbytes()));
        ZT_CHECK(stream.good(), "truncated training checkpoint");
    }
    return host.to(device);
}

class CheckpointStaging {
public:
    explicit CheckpointStaging(const std::filesystem::path& destination) {
        const auto stamp =
            std::chrono::steady_clock::now().time_since_epoch().count();
        const auto base =
            destination.string() + ".tmp-" + std::to_string(stamp);
        for (int attempt = 0; attempt < 100; ++attempt) {
            dir_ = base + "-" + std::to_string(attempt);
            if (std::filesystem::create_directory(dir_)) {
                return;
            }
        }
        ZT_CHECK(false, "could not stage checkpoint {}", destination.string());
    }

    ~CheckpointStaging() {
        std::error_code error;
        std::filesystem::remove_all(dir_, error);
    }

    std::filesystem::path path() const { return dir_ / "checkpoint"; }

private:
    std::filesystem::path dir_;
};

}  // namespace

void Trainer::save_checkpoint(const std::string& path) const {
    const CheckpointStaging staging(path);
    std::ofstream stream(staging.path(), std::ios::binary);
    ZT_CHECK(stream.good(), "could not open checkpoint {} for writing", path);
    const uint8_t mode =
        (options_.render.tight_tile_culling ? kTightTiles : 0) |
        (options_.render.two_stage_tile_sort ? kTwoStageSort : 0) |
        (options_.render.warp_reduce_gradients ? kWarpReduce : 0) |
        (options_.render.split_backward_tiles ? kSplitTiles : 0) |
        (options_.render.stop_the_pop_binning ? kStopThePopBinning : 0);
    auto magic = kMagicV1;
    if (options_.preset != TrainingPreset::Legacy)
        magic = kMagicV9;
    else if (uses_maps(options_.density_policy))
        magic = kMagicV8;
    else if (options_.density_policy != DensityPolicy::Legacy ||
             options_.abs_gradient)
        magic = kMagicV7;
    else if (mode & kStopThePopBinning) {
        magic = kMagicV6;
    } else if (options_.render.mip_variance > 0 ||
               !options_.smoothing_views.empty()) {
        magic = kMagicV5;
    } else if (mode & (kWarpReduce | kSplitTiles)) {
        magic = kMagicV4;
    } else if (mode & kTwoStageSort) {
        magic = kMagicV3;
    } else if (mode & kTightTiles) {
        magic = kMagicV2;
    }
    if (options_.log_radius != 0.F) {
        write_value(stream, kMagicV21);
        write_value(stream, options_.log_radius);
    } else if (options_.log_scale != 0.F) {
        write_value(stream, kMagicV20);
        write_value(stream, options_.log_scale);
    }
    // V18 records dense PPISP rows in their original reduction order.
    // Grid timestamps are one-based steps since activation, not visit counts.
    if (options_.uses_isp()) {
        write_value(stream, correction() ? kMagicV18 : kMagicV17);
        write_value(stream, options_.exposure_mode);
        write_value(stream, options_.grid_start);
        if (correction()) {
            write_value(stream, grid_views_);
            for (const auto* table : {&frame_table_, &camera_table_}) {
                std::vector<int64_t> ids(table->indices.size());
                for (const auto& [id, row] : table->indices) ids[row] = id;
                write_value(stream, static_cast<uint64_t>(ids.size()));
                for (int64_t id : ids) write_value(stream, id);
                if (!ids.empty()) write_tensor(stream, table->packed);
            }
        }
        for (const auto* table : {&frames_, &cameras_, &grids_}) {
            if (correction() && table != &grids_) continue;
            write_value(stream, static_cast<uint64_t>(table->size()));
            for (const auto& [id, state] : *table) {
                write_value(stream, id);
                write_value(stream, state.updates);
                write_tensor(stream, state.packed);
            }
        }
    }
    if (options_.compact_sh) {
        flush_sh();
        write_value(stream, options_.compact_adam ? kMagicV16 : kMagicV15);
        write_value(stream, static_cast<uint8_t>(options_.sparse_sh));
    }
    if (!options_.benchmark_ids.empty()) {
        write_value(stream, kMagicV14);
        write_value(stream,
                    static_cast<uint64_t>(options_.benchmark_ids.size()));
        for (auto id : options_.benchmark_ids) write_value(stream, id);
    }
    // V13 prefixes the unchanged V1–V12 payload with image-level state.
    bool extended = false;
    for (auto weight : kV13Weights) extended |= options_.*weight != 0;
    if (extended) {
        write_value(stream, kMagicV13);
        for (auto weight : kV13Weights) write_value(stream, options_.*weight);
        write_value(stream, static_cast<uint64_t>(exposures_.size()));
        for (const auto& [id, e] : exposures_) {
            write_value(stream, id);
            write_value(stream, e.updates);
            write_value(stream, e.log_gain);
            write_value(stream, e.first);
            write_value(stream, e.second);
        }
    }
    write_value(stream,
                options_.scheduled_igs()       ? kMagicV12
                : options_.multi_mcmc()        ? kMagicV11
                : options_.use_compact_split() ? kMagicV22
                : options_.use_mrnf_updates()  ? kMagicV19
                : options_.adaptive_mrnf()     ? kMagicV10
                                               : magic);
    write_value(stream, state_.iteration);
    write_value(stream, static_cast<int32_t>(max_sh_degree_));
    write_value(stream, static_cast<int32_t>(state_.active_sh_degree));
    write_value(stream, state_.parameters[0].size(0));
    visit_options(options_,
                  [&](const auto& value) { write_value(stream, value); });
    if (magic != kMagicV1) {
        write_value(stream, mode);
        if (options_.scheduled_igs()) write_value(stream, state_.initial_rows);
        if (options_.multi_mcmc()) write_value(stream, options_.mcmc_sampling);
        if (options_.adaptive_mrnf()) {
            write_value(stream, options_.training_views);
            write_value(stream, state_.first_cap);
        }
        if (magic == kMagicV9)
            visit_schedule(options_,
                           [&](auto value) { write_value(stream, value); });
        if (magic == kMagicV7 || magic == kMagicV8 || magic == kMagicV9) {
            write_value(stream, options_.density_policy);
            write_value(stream, static_cast<uint8_t>(options_.abs_gradient));
            if (magic == kMagicV8 || magic == kMagicV9)
                write_value(stream,
                            static_cast<uint8_t>(options_.position_noise));
        }
    }
    if (magic == kMagicV5 || magic == kMagicV6 || magic == kMagicV7 ||
        magic == kMagicV8 || magic == kMagicV9) {
        write_value(stream, options_.render.mip_variance);
        write_value(stream,
                    static_cast<uint64_t>(options_.smoothing_views.size()));
        for (const auto& view : options_.smoothing_views) {
            const auto& k = view.intrinsics_as<PinholeIntrinsics>();
            write_value(stream, k.width);
            write_value(stream, k.height);
            write_value(stream, std::array<float, 4>{k.fx, k.fy, k.cx, k.cy});
            write_value(stream, view.pose().rotation_wxyz);
            write_value(stream, view.pose().translation);
        }
    }
    for (const auto* group :
         {&state_.parameters, &state_.first, &state_.second}) {
        for (const auto& tensor : *group) {
            write_tensor(stream, tensor);
        }
    }
    for (const auto* stats :
         {&state_.gradient_sum, &state_.observations, &state_.max_radius}) {
        write_tensor(stream, *stats);
    }
    if (uses_maps(options_.density_policy)) write_tensor(stream, state_.window);
    stream.close();
    ZT_CHECK(stream.good(), "could not write checkpoint {}", path);
    std::filesystem::rename(staging.path(), path);
}

Trainer Trainer::load_checkpoint(const std::string& path,
                                 const zt::Device& device) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    ZT_CHECK(stream.good(), "could not open checkpoint {}", path);
    const auto file_length = stream.tellg();
    stream.seekg(0);

    std::array<char, kMagicV1.size()> magic{};
    read_value(stream, magic);
    TrainingOptions options;
    if (magic == kMagicV21) {
        read_value(stream, options.log_radius);
        ZT_CHECK(std::isfinite(options.log_radius) && options.log_radius > 0.F,
                 "invalid log_radius weight in training checkpoint");
        read_value(stream, magic);
    } else if (magic == kMagicV20) {
        read_value(stream, options.log_scale);
        read_value(stream, magic);
    }
    std::map<int64_t, Exposure> exposures;
    uint64_t updates = 0;
    decltype(frames_) frames, cameras, grids;
    uint64_t frame_steps = 0, camera_steps = 0, grid_steps = 0;
    CorrectionTable frame_table, camera_table;
    int grid_views = 0;
    const bool dense = magic == kMagicV18;
    const bool cache_grids = dense && use_grid_cache();
    if (magic == kMagicV17 || dense) {
        read_value(stream, options.exposure_mode);
        read_value(stream, options.grid_start);
        ZT_CHECK(((!dense && options.exposure_mode == ExposureMode::PPISP) ||
                  options.exposure_mode == ExposureMode::Correction) &&
                     options.grid_start >= 1 &&
                     options.grid_start <= 2147483647,
                 "invalid appearance settings");
        auto validate = [&](const float* data, size_t n) {
            bool lens = n == kernel::isp::camera_size;
            for (size_t j = 0; j < n; ++j) {
                auto limit =
                    dense ? kernel::isp::correction_limit(lens,
                                                          static_cast<int>(j))
                          : kernel::isp::limit(lens, static_cast<int>(j));
                ZT_CHECK(
                    std::abs(data[j]) <= limit && std::isfinite(data[n + j]) &&
                        std::isfinite(data[2 * n + j]) && data[2 * n + j] >= 0,
                    "invalid appearance state");
            }
        };
        const zt::Device cpu(zt::kCPU);
        if (dense) {
            read_value(stream, grid_views);
            ZT_CHECK(grid_views >= 0 &&
                         grid_views <= std::numeric_limits<int>::max() /
                                           (3 * kernel::isp::camera_size),
                     "invalid grid normalization");
            auto read_table = [&](CorrectionTable& table, int n) {
                uint64_t count;
                read_value(stream, count);
                ZT_CHECK(count <= static_cast<uint64_t>(grid_views) &&
                             count <= static_cast<uint64_t>(file_length -
                                                            stream.tellg()) /
                                          (8 + 3 * n * sizeof(float)),
                         "invalid exposure table size");
                if (!count) return;
                for (uint64_t i = 0; i < count; ++i) {
                    int64_t id;
                    read_value(stream, id);
                    ZT_CHECK(id >= 0 && table.indices.emplace(id, i).second,
                             "invalid exposure table ID");
                }
                auto host = read_tensor(
                    stream, {static_cast<int64_t>(count), 3, n}, cpu);
                for (uint64_t i = 0; i < count; ++i)
                    validate(host.data_ptr<float>() + 3 * i * n, n);
                table.packed = host.to(device);
            };
            read_table(frame_table, kernel::isp::frame_size);
            read_table(camera_table, kernel::isp::camera_size);
            ZT_CHECK(
                frame_table.indices.empty() == camera_table.indices.empty() &&
                    frame_table.indices.empty() == (grid_views == 0),
                "incomplete exposure tables");
        }
        auto load = [&](auto& table, size_t n, uint64_t& total) {
            uint64_t count;
            read_value(stream, count);
            ZT_CHECK(
                count <= static_cast<uint64_t>(file_length - stream.tellg()) /
                             (16 + 3 * n * sizeof(float)),
                "invalid appearance count");
            for (uint64_t i = 0; i < count; i++) {
                int64_t id;
                read_value(stream, id);
                AppearanceAdam state;
                read_value(stream, state.updates);
                ZT_CHECK(id >= 0 && state.updates,
                         "invalid appearance updates");
                if (dense)
                    total = std::max(total, state.updates);
                else {
                    ZT_CHECK(state.updates <=
                                 std::numeric_limits<uint64_t>::max() - total,
                             "appearance update overflow");
                    total += state.updates;
                }
                auto host =
                    read_tensor(stream, {3, static_cast<int64_t>(n)}, cpu);
                validate(host.data_ptr<float>(), n);
                state.packed = cache_grids ? host : host.to(device);
                ZT_CHECK(table.emplace(id, std::move(state)).second,
                         "duplicate appearance id");
            }
        };
        if (!dense) {
            load(frames, kernel::isp::frame_size, frame_steps);
            load(cameras, kernel::isp::camera_size, camera_steps);
        }
        load(grids, kernel::isp::grid_size, grid_steps);
        for (const auto& [id, grid] : grids)
            ZT_CHECK(dense ? frame_table.indices.count(id)
                           : (frames.count(id) &&
                              frames.at(id).updates >= grid.updates),
                     "invalid grid image");
        read_value(stream, magic);
    }
    if (magic == kMagicV15 || magic == kMagicV16) {
        options.compact_adam = magic == kMagicV16;
        uint8_t sparse = 0;
        read_value(stream, sparse);
        ZT_CHECK(sparse <= 1, "invalid sparse SH mode");
        options.compact_sh = true;
        options.sparse_sh = sparse != 0;
        read_value(stream, magic);
    }
    if (magic == kMagicV14) {
        uint64_t count = 0;
        read_value(stream, count);
        ZT_CHECK(count >= 2 && count <= static_cast<uint64_t>(file_length) /
                                            sizeof(int64_t),
                 "invalid benchmark split");
        for (uint64_t i = 0; i < count; ++i) {
            int64_t id = 0;
            read_value(stream, id);
            options.benchmark_ids.push_back(id);
        }
        read_value(stream, magic);
    }
    if (magic == kMagicV13) {
        for (auto weight : kV13Weights) read_value(stream, options.*weight);
        uint64_t count = 0;
        read_value(stream, count);
        ZT_CHECK(!count || options.exposure > 0, "unexpected exposure state");
        for (uint64_t i = 0; i < count; ++i) {
            int64_t id = 0;
            Exposure e;
            read_value(stream, id);
            read_value(stream, e.updates);
            read_value(stream, e.log_gain);
            read_value(stream, e.first);
            read_value(stream, e.second);
            ZT_CHECK(id >= 0 && e.updates &&
                         e.updates <=
                             std::numeric_limits<uint64_t>::max() - updates &&
                         std::abs(e.log_gain) <= 4 && std::isfinite(e.first) &&
                         std::isfinite(e.second) && e.second >= 0 &&
                         exposures.emplace(id, e).second,
                     "invalid exposure state");
            updates += e.updates;
        }
        read_value(stream, magic);
    }
    options.legacy_mrnf_updates = magic == kMagicV10;
    options.legacy_mrnf_split =
        options.legacy_mrnf_updates || magic == kMagicV19;
    const bool adaptive = options.legacy_mrnf_split || magic == kMagicV22;
    const bool multi = magic == kMagicV11;
    const bool igs = magic == kMagicV12;
    if (adaptive || multi || igs) magic = kMagicV9;
    ZT_CHECK(magic == kMagicV1 || magic == kMagicV2 || magic == kMagicV3 ||
                 magic == kMagicV4 || magic == kMagicV5 || magic == kMagicV6 ||
                 magic == kMagicV7 || magic == kMagicV8 || magic == kMagicV9,
             "unsupported training checkpoint format");
    State state;
    int32_t max_degree = 0;
    int32_t active_degree = 0;
    int64_t rows = 0;
    read_value(stream, state.iteration);
    read_value(stream, max_degree);
    read_value(stream, active_degree);
    read_value(stream, rows);
    ZT_CHECK(rows >= 0 && rows <= std::numeric_limits<int>::max() &&
                 max_degree >= 0 && max_degree <= 3 && active_degree >= 0 &&
                 active_degree <= max_degree,
             "invalid dimensions in training checkpoint");
    state.active_sh_degree = active_degree;

    if (options.uses_isp()) {
        const uint64_t expected =
            options.exposure_mode == ExposureMode::Correction &&
                    state.iteration >= options.grid_start
                ? state.iteration - options.grid_start + 1
                : 0;
        ZT_CHECK((dense ? !state.iteration || !frame_table.indices.empty()
                        : (frame_steps == state.iteration &&
                           camera_steps == state.iteration)) &&
                     grid_steps == expected,
                 "invalid appearance step counts");
    }
    ZT_CHECK(!options.exposure || updates == state.iteration,
             "invalid exposure update count");
    visit_options(options, [&](auto& value) { read_value(stream, value); });

    uint8_t mode = 0;
    if (magic != kMagicV1) {
        read_value(stream, mode);
        if (igs) {
            options.igs_budget = true;
            read_value(stream, state.initial_rows);
            ZT_CHECK(state.initial_rows >= 0 &&
                         state.initial_rows <= std::numeric_limits<int>::max(),
                     "invalid IGS+ initial count");
        }
        if (multi) read_value(stream, options.mcmc_sampling);
        if (adaptive) {
            read_value(stream, options.training_views);
            read_value(stream, state.first_cap);
            ZT_CHECK(state.first_cap <= state.iteration,
                     "invalid first cap step");
        }
        if (magic == kMagicV9) {
            visit_schedule(options,
                           [&](auto& value) { read_value(stream, value); });
            ZT_CHECK(options.preset != TrainingPreset::Legacy,
                     "invalid V9 preset");
        }
        if (magic == kMagicV7 || magic == kMagicV8 || magic == kMagicV9) {
            read_value(stream, options.density_policy);
            uint8_t abs = 0;
            read_value(stream, abs);
            ZT_CHECK(abs <= 1, "invalid gradient mode");
            options.abs_gradient = abs != 0;
            ZT_CHECK(magic == kMagicV9 || uses_maps(options.density_policy) ==
                                              (magic == kMagicV8),
                     "invalid density checkpoint version");
            if (magic == kMagicV8 || magic == kMagicV9) {
                uint8_t noise = 0;
                read_value(stream, noise);
                ZT_CHECK(noise <= 1, "invalid noise flag");
                options.position_noise = noise != 0;
            }
        }
        uint8_t allowed = kTightTiles;
        if (magic != kMagicV2) {
            allowed |= kTwoStageSort;
        }
        if (magic == kMagicV4 || magic == kMagicV5 || magic == kMagicV6 ||
            magic == kMagicV7 || magic == kMagicV8 || magic == kMagicV9) {
            allowed |= kWarpReduce | kSplitTiles;
        }
        if (magic == kMagicV6 || magic == kMagicV7 || magic == kMagicV8 ||
            magic == kMagicV9)
            allowed |= kStopThePopBinning;
        ZT_CHECK((mode & ~allowed) == 0,
                 "invalid raster mode in training checkpoint");
    }
    options.render.tight_tile_culling = (mode & kTightTiles) != 0;
    options.render.two_stage_tile_sort = (mode & kTwoStageSort) != 0;

    options.render.warp_reduce_gradients = (mode & kWarpReduce) != 0;
    options.render.stop_the_pop_binning = (mode & kStopThePopBinning) != 0;
    options.render.split_backward_tiles = (mode & kSplitTiles) != 0;

    if (magic == kMagicV5 || magic == kMagicV6 || magic == kMagicV7 ||
        magic == kMagicV8 || magic == kMagicV9) {
        read_value(stream, options.render.mip_variance);
        uint64_t count = 0;
        read_value(stream, count);
        constexpr auto view_bytes = 2 * sizeof(int64_t) + 11 * sizeof(float);
        ZT_CHECK(count <= static_cast<uint64_t>(file_length - stream.tellg()) /
                              view_bytes,
                 "invalid smoothing camera count");
        for (uint64_t i = 0; i < count; ++i) {
            PinholeIntrinsics k;
            CameraPose pose;
            read_value(stream, k.width);
            read_value(stream, k.height);
            read_value(stream, k.fx);
            read_value(stream, k.fy);
            read_value(stream, k.cx);
            read_value(stream, k.cy);
            read_value(stream, pose.rotation_wxyz);
            read_value(stream, pose.translation);
            options.smoothing_views.emplace_back(k, pose);
        }
    }

    ZT_CHECK(igs == options.scheduled_igs(), "invalid IGS+ checkpoint");
    ZT_CHECK(multi == options.multi_mcmc(), "invalid MCMC checkpoint");
    ZT_CHECK(adaptive == options.adaptive_mrnf(), "invalid MRNF checkpoint");
    const auto higher = sh_rest_count(max_degree);
    const std::array<std::vector<int64_t>, 6> shapes{{{rows, 3},
                                                      {rows, 3},
                                                      {rows, 4},
                                                      {rows, 1},
                                                      {rows, 3},
                                                      {rows, higher, 3}}};
    const auto scalars =
        rows *
        (3 * (14 + 3 * higher) + 3 +
         (uses_maps(options.density_policy) ? options.window_width() : 0));
    const auto bytes = scalars * static_cast<int64_t>(sizeof(float)) -
                       rows * detail::moment_savings(options, higher);
    ZT_CHECK(file_length - stream.tellg() == bytes,
             "invalid training checkpoint payload length");

    Trainer trainer(options, max_degree, std::move(state));
    trainer.legacy_correction_ =
        !dense && options.exposure_mode == ExposureMode::Correction;
    trainer.frame_table_ = std::move(frame_table);
    trainer.camera_table_ = std::move(camera_table);
    trainer.grid_views_ = grid_views;
    trainer.cache_grids_ = cache_grids;
    trainer.frames_ = std::move(frames);
    trainer.cameras_ = std::move(cameras);
    trainer.grids_ = std::move(grids);
    trainer.exposures_ = std::move(exposures);
    auto& restored = trainer.state_;
    for (auto* group :
         {&restored.parameters, &restored.first, &restored.second}) {
        for (std::size_t i = 0; i < group->size(); ++i) {
            const auto dtype =
                group == &restored.parameters
                    ? (options.compact_sh && i == kShRest ? zt::kHalf
                                                          : zt::kFloat)
                    : detail::moment_type(options, i);
            (*group)[i] = read_tensor(stream, shapes[i], device, dtype);
        }
    }
    restored.gradient_sum = read_tensor(stream, {rows}, device);
    restored.observations = read_tensor(stream, {rows}, device);
    restored.max_radius = read_tensor(stream, {rows}, device);
    if (uses_maps(options.density_policy))
        restored.window =
            read_tensor(stream, {rows, options.window_width()}, device);
    trainer.storage_ = restored;
    return trainer;
}

}  // namespace zsplat
