#include "Appearance.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "kernel/common/Appearance.h"
#include "TrainingEvaluation.h"

namespace zsplat {
namespace {
using namespace kernel::isp;
template<class States>
zt::Tensor lookup(const States& states, int64_t id) {
    auto it = states.find(id);
    return it == states.end() ? zt::Tensor{} : it->second.packed;
}

void forward(const zt::Tensor& input,
             const zt::Tensor& target,
             const kernel::AppearanceBuffers& params,
             bool combined,
             zt::Tensor& data,
             bool correction = false) {
#ifdef BUILD_CUDA_MODULE
    if (input.device().is_cuda()) {
        zt::Tensor none;
        kernel::appearance_cuda(
            input, target, params, combined, data, none, correction);
        return;
    }
#endif
    ZT_CHECK(input.device().is_cpu(), "unsupported appearance device");
    Pixel pixel{static_cast<int>(input.size(2)),
                static_cast<int>(input.size(1)),
                input.data_ptr<float>(),
                target.defined() ? target.data_ptr<float>() : nullptr,
                params[0].data_ptr<float>(),
                params[1].data_ptr<float>(),
                params[2].defined() ? params[2].data_ptr<float>() : nullptr,
                combined};
    for (int i = 0; i < input.numel() / 3; i++)
        if (correction)
            pixel.run<false, false, true>(
                i, data.data_ptr<float>(), nullptr, nullptr);
        else
            pixel.run<false>(i, data.data_ptr<float>(), nullptr, nullptr);
}
#ifdef BUILD_CUDA_MODULE
float schedule(uint64_t step, uint64_t plan, uint64_t warmup) {
    if (step <= warmup) return .002F * (.01F + .99F * step / warmup);
    if (!plan || plan <= warmup) return .002F;
    return .002F *
           std::pow(.01F, static_cast<float>(step - warmup) / (plan - warmup));
}
#endif
}  // namespace
bool Trainer::use_grid_cache() {
    const char* setting = std::getenv("ZSPLAT_GRID_CACHE");
    if (!setting) return true;
    if (std::string_view(setting) == "all") return false;
    ZT_CHECK(std::string_view(setting) == "2",
             "ZSPLAT_GRID_CACHE must be all or 2");
    return true;
}

zt::Tensor Trainer::CorrectionTable::lookup(int64_t id) const {
    auto it = indices.find(id);
    if (it == indices.end()) return {};
    return packed.slice(0, it->second, it->second + 1).squeeze(0);
}

void Trainer::register_exposure_views(const std::vector<int64_t>& images,
                                      const std::vector<int64_t>& cameras,
                                      int64_t total_views) {
    ZT_CHECK(correction() && !iteration() && frame_table_.indices.empty(),
             "register Exposure Correction views once before training");
    ZT_CHECK(
        !images.empty() && images.size() == cameras.size() &&
            total_views >= static_cast<int64_t>(images.size()) &&
            total_views <= std::numeric_limits<int>::max() / (3 * camera_size),
        "invalid exposure view counts");
    CorrectionTable frames, lenses;
    for (size_t i = 0; i < images.size(); ++i) {
        const bool added = frames.indices.emplace(images[i], i).second;
        ZT_CHECK(images[i] >= 0 && cameras[i] >= 0 && added,
                 "invalid or duplicate exposure image");
        lenses.indices.emplace(cameras[i], lenses.indices.size());
    }
    auto options = state_.parameters[0].options();
    frames.packed = zt::zeros(
        {static_cast<int64_t>(frames.indices.size()), 3, frame_size}, options);
    lenses.packed = zt::zeros(
        {static_cast<int64_t>(lenses.indices.size()), 3, camera_size}, options);
    frame_table_ = std::move(frames);
    camera_table_ = std::move(lenses);
    grid_views_ = static_cast<int>(total_views);
}

zt::Tensor TrainingEvaluation::camera_response(const Trainer& trainer,
                                               int64_t id,
                                               const zt::Tensor& image) {
    kernel::AppearanceBuffers params;
    params[1] = trainer.correction() ? trainer.camera_table_.lookup(id)
                                     : lookup(trainer.cameras_, id);
    if (!params[1].defined()) return image;
    params[0] = zt::zeros({frame_size}, image.options());
    params[1] = params[1].to(image.device());
    auto result = zt::empty_like(image);
    forward(image.contiguous(),
            {},
            params,
            trainer.options_.exposure_mode == ExposureMode::Correction,
            result,
            trainer.correction());
    return result;
}

zt::Tensor TrainingEvaluation::nearest_response(const Trainer& trainer,
                                                int64_t camera_id,
                                                int64_t left_id,
                                                int64_t right_id,
                                                float fraction,
                                                const zt::Tensor& image) {
    auto frame_parameters = [&](int64_t id) {
        return trainer.correction() ? trainer.frame_table_.lookup(id)
                                    : lookup(trainer.frames_, id);
    };
    auto left = frame_parameters(left_id);
    auto right = frame_parameters(right_id);
    auto camera = trainer.correction() ? trainer.camera_table_.lookup(camera_id)
                                       : lookup(trainer.cameras_, camera_id);
    if (!left.defined() || !right.defined() || !camera.defined())
        return camera_response(trainer, camera_id, image);
    kernel::AppearanceBuffers params;
    auto frame = left.slice(0, 0, 1);
    if (left_id != right_id)
        frame = frame * (1 - fraction) + right.slice(0, 0, 1) * fraction;
    params[0] = frame.to(image.device());
    params[1] = camera.to(image.device());
    auto result = zt::empty_like(image);
    forward(image.contiguous(), {}, params, true, result, trainer.correction());
    return result;
}

// Only the transfer buffers are pinned. The per-view host copies are
// ordinary CPU tensors and remain immutable across Trainer snapshots.
#ifdef BUILD_CUDA_MODULE
struct Trainer::GridStaging {
    static constexpr size_t bytes = 3 * grid_size * sizeof(float);
    char* data = nullptr;
    float* values = nullptr;
    cudaEvent_t ready = nullptr;
    cudaStream_t stream = nullptr;
    bool pending = false;

    explicit GridStaging(bool cache_grids) {
        const size_t offset = cache_grids ? 2 * bytes : 0;
        const auto status = cudaMallocHost(&data, offset + 3 * sizeof(float));
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();  // Fall back to synchronous copies.
            return;
        }
        ZT_CUDA_CHECK(status);
        values = reinterpret_cast<float*>(data + offset);
    }
    void read_stats(const zt::Tensor& stats) {
        if (!ready)
            ZT_CUDA_CHECK(
                cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        stream = zt::cuda::GetStream();
        pending = true;
        ZT_CUDA_CHECK(cudaMemcpyAsync(values,
                                      stats.data_ptr<float>(),
                                      3 * sizeof(float),
                                      cudaMemcpyDeviceToHost,
                                      stream));
        ZT_CUDA_CHECK(cudaEventRecord(ready, stream));
    }
    ~GridStaging() {
        // Only an exception before the loss readback can leave work queued.
        if (pending) ZT_CUDA_CHECK_SOFT(cudaStreamSynchronize(stream));
        if (ready) ZT_CUDA_CHECK_SOFT(cudaEventDestroy(ready));
        if (data) ZT_CUDA_CHECK_SOFT(cudaFreeHost(data));
    }
};
#endif

void Trainer::AppearancePass::stage_grid(Trainer& trainer) {
    const auto& recent = trainer.resident_grids_;
    const auto it = trainer.grids_.find(image_id);
    auto& grid = params[2];
    if (it == trainer.grids_.end())
        grid = zt::zeros({3, grid_size}, input.options());
    else {
        grid = it->second.packed;
        updates[2] = it->second.updates;
    }
    const bool upload = grid.device() != input.device();
    const bool evict =
        recent[1] >= 0 && recent[0] != image_id && recent[1] != image_id;
    if (!upload && !evict) return;
#ifdef BUILD_CUDA_MODULE
    auto* data = staging->data;
    if (data) {
        const auto stream = zt::cuda::GetStream();
        staging->stream = stream;
        staging->pending = true;
        constexpr auto bytes = GridStaging::bytes;
        if (upload) {
            std::memcpy(data, grid.data_ptr<float>(), bytes);
            grid = zt::empty({3, grid_size}, input.options());
            ZT_CUDA_CHECK(cudaMemcpyAsync(grid.data_ptr<float>(),
                                          data,
                                          bytes,
                                          cudaMemcpyHostToDevice,
                                          stream));
        }
        if (evict) {
            const auto& old = trainer.grids_.at(recent[1]).packed;
            evicted = zt::empty({3, grid_size},
                                zt::TensorOptions().dtype(zt::kFloat));
            ZT_CUDA_CHECK(cudaMemcpyAsync(data + bytes,
                                          old.data_ptr<float>(),
                                          bytes,
                                          cudaMemcpyDeviceToHost,
                                          stream));
        }
        return;
    }
#endif
    if (upload) grid = grid.to(input.device());
    if (evict) evicted = trainer.grids_.at(recent[1]).packed.cpu();
}

Trainer::AppearancePass::AppearancePass(Trainer& trainer,
                                        int64_t id,
                                        int64_t cid,
                                        zt::Tensor& image,
                                        const zt::Tensor& gt,
                                        TrainingStep& result)
    :
#ifdef BUILD_CUDA_MODULE
      device_guard(image.device()),
#endif
      image_id(id),
      camera_id(cid),
      combined(trainer.options_.exposure_mode == ExposureMode::Correction),
      correction(trainer.correction()),
      input(image.contiguous()),
      target(gt.contiguous()) {
    ZT_CHECK(input.numel() / 3 <= std::numeric_limits<int>::max() / 3,
             "image too large for PPISP");
    auto load = [&](const auto& table, int64_t key, size_t slot, int size) {
        const auto it = table.find(key);
        if (it != table.end()) {
            params[slot] = it->second.packed.to(input.device());
            updates[slot] = it->second.updates;
        } else
            params[slot] = zt::zeros({3, size}, input.options());
    };
    if (correction) {
#ifdef BUILD_CUDA_MODULE
        staging = std::move(trainer.grid_staging_);
        if (!staging || staging.use_count() != 1)
            staging = std::make_shared<GridStaging>(trainer.cache_grids_);
#endif
        auto select =
            [&](const CorrectionTable& table, int64_t key, int slot, int size) {
                auto it = table.indices.find(key);
                tables[slot] = table.packed;
                int row;
                if (it == table.indices.end()) {
                    ZT_CHECK(
                        table.indices.size() <
                            std::numeric_limits<int>::max() / (3 * camera_size),
                        "too many exposure views");
                    row = static_cast<int>(table.indices.size());
                    auto zeros = zt::zeros({1, 3, size}, input.options());
                    tables[slot] =
                        row ? zt::cat({table.packed, zeros}, 0) : zeros;
                } else
                    row = it->second;
                params[slot] = tables[slot].slice(0, row, row + 1).squeeze(0);
                return row;
            };
        frame = select(trainer.frame_table_, id, 0, frame_size);
        camera = select(trainer.camera_table_, cid, 1, camera_size);
        views = std::max({trainer.grid_views_,
                          static_cast<int>(tables[0].size(0)),
                          static_cast<int>(tables[1].size(0))});
    } else {
        load(trainer.frames_, id, 0, frame_size);
        load(trainer.cameras_, cid, 1, camera_size);
    }
    if (combined && result.iteration >= trainer.options_.grid_start) {
        if (trainer.cache_grids_)
            stage_grid(trainer);
        else
            load(trainer.grids_, id, 2, grid_size);
    }
    image = zt::empty_like(input);
    forward(input, target, params, combined, image, correction);
}

void Trainer::AppearancePass::backward(const TrainingOptions& options,
                                       zt::Tensor& gradient,
                                       const zt::Tensor& loss,
                                       TrainingStep& result) {
#ifdef BUILD_CUDA_MODULE
    const bool active = params[2].defined();
    auto adjoint =
        zt::zeros({base + (active ? grid_size : 0)}, input.options());
    gradient = gradient.contiguous();
    kernel::appearance_cuda(
        input, target, params, combined, gradient, adjoint, correction);
    if (correction) {
        auto t = result.iteration;
        kernel::CorrectionStep step{
            frame,
            camera,
            views,
            kernel::common::adam_step(schedule(t - 1, options.total_steps, 500),
                                      t),
            {},
            0,
            0};
        if (active) {
            auto elapsed = t - options.grid_start;
            auto plan = options.total_steps
                            ? options.total_steps - options.grid_start
                            : 0;
            step.grid = kernel::common::adam_step(schedule(elapsed, plan, 1000),
                                                  elapsed + 1);
            // Inactive grids skip parameter updates, but their moments still
            // decay once per intervening step on the global grid clock.
            auto gap = elapsed + 1 - updates[2];
            step.decay1 = static_cast<float>(std::pow(.9, gap));
            step.decay2 = static_cast<float>(std::pow(.999, gap));
            updates[2] = elapsed + 1;
            tables[2] = params[2];
        }
        for (size_t i = 0; i < tables.size(); ++i)
            if (tables[i].defined()) next[i] = zt::empty_like(tables[i]);
        stats = kernel::correction_adam_cuda(tables, next, step, adjoint, loss);
        if (staging->values)
            staging->read_stats(stats);
        else
            stats = stats.cpu();
    } else {
        const float lr = schedule(result.iteration, options.total_steps, 500);
        std::array<kernel::common::AdamStep, 3> steps{};
        for (size_t i = 0; i < params.size(); ++i) {
            if (!params[i].defined()) continue;
            next[i] = zt::empty_like(params[i]);
            auto start = options.grid_start - 1;
            auto rate = i == 2 ? schedule(result.iteration - start,
                                          options.total_steps
                                              ? options.total_steps - start
                                              : 0,
                                          1000)
                               : lr;
            steps[i] = kernel::common::adam_step(rate, ++updates[i]);
        }
        stats = kernel::appearance_adam_cuda(
                    params, next, steps, combined, adjoint, loss)
                    .cpu();
    }
    input = {};
    target = {};
    params = {};
    tables = {};
#else
    ZT_CHECK(false, "appearance training requires CUDA");
#endif
}
void Trainer::AppearancePass::finish_stats(TrainingStep& result) {
    const float* values = nullptr;
#ifdef BUILD_CUDA_MODULE
    if (staging && staging->pending) {
        // The event covers both grid copies and the statistics, but not
        // the raster backward work queued after it on the same stream.
        ZT_CUDA_CHECK(cudaEventSynchronize(staging->ready));
        staging->pending = false;
        if (evicted.defined())
            std::memcpy(evicted.data_ptr<float>(),
                        staging->data + GridStaging::bytes,
                        GridStaging::bytes);
        values = staging->values;
    }
#endif
    if (!values) values = stats.data_ptr<float>();
    result.photometric = values[0];
    result.losses.exposure = values[1];
    result.exposure_gain = values[2];
    ZT_CHECK(std::isfinite(result.losses.exposure), "invalid PPISP gradient");
    stats = {};
}
void Trainer::AppearancePass::commit(Trainer& trainer) {
    if (correction) {
        trainer.grid_staging_ = std::move(staging);
        if (trainer.cache_grids_ && next[2].defined()) {
            auto& recent = trainer.resident_grids_;
            if (recent[0] != image_id) {
                if (evicted.defined())
                    trainer.grids_.at(recent[1]).packed = std::move(evicted);
                recent = {image_id, recent[0]};
            }
        }
        trainer.frame_table_.indices.try_emplace(image_id, frame);
        trainer.camera_table_.indices.try_emplace(camera_id, camera);
        trainer.frame_table_.packed = std::move(next[0]);
        trainer.camera_table_.packed = std::move(next[1]);
        trainer.grid_views_ = views;
    } else {
        trainer.frames_[image_id] = {updates[0], std::move(next[0])};
        trainer.cameras_[camera_id] = {updates[1], std::move(next[1])};
    }
    if (next[2].defined())
        trainer.grids_[image_id] = {updates[2], std::move(next[2])};
}
}  // namespace zsplat
