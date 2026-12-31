#include "Appearance.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "ztensor/zt/TensorFactories.h"

#include "kernel/Appearance.h"
#include "kernel/common/AdamStep.h"
#include "kernel/common/Appearance.h"
#include "TrainingEvaluation.h"

namespace zsplat {
namespace {
using namespace kernel::isp;
void transform(const zt::Tensor& input,
               const zt::Tensor& target,
               const zt::Tensor& params,
               bool combined,
               zt::Tensor& data,
               zt::Tensor& adjoint) {
#ifdef BUILD_CUDA_MODULE
    if (input.device().is_cuda()) {
        kernel::appearance_cuda(input, target, params, combined, data, adjoint);
        return;
    }
#endif
    ZT_CHECK(input.device().is_cpu(), "unsupported appearance device");
    Pixel pixel{static_cast<int>(input.size(2)),
                static_cast<int>(input.size(1)),
                input.data_ptr<float>(),
                target.defined() ? target.data_ptr<float>() : nullptr,
                params.data_ptr<float>(),
                combined,
                params.numel() > base};
    for (int i = 0; i < input.numel() / 3; i++) {
        if (!adjoint.defined()) {
            pixel.run<false>(i, data.data_ptr<float>(), nullptr, nullptr);
            continue;
        }
        float partial[base]{};
        auto g = adjoint.data_ptr<float>();
        pixel.run<true>(i, data.data_ptr<float>(), partial, g + base);
        for (int j = 0; j < base; j++) g[j] += partial[j];
    }
}
float schedule(uint64_t step, uint64_t plan, uint64_t warmup) {
    if (step <= warmup) return .002F * (.01F + .99F * step / warmup);
    if (!plan || plan <= warmup) return .002F;
    return .002F *
           std::pow(.01F, static_cast<float>(step - warmup) / (plan - warmup));
}

// Squared total variation across the three axes, counting each edge once.
float smooth_grid(const std::vector<float>& v, float* g) {
    float energy = 0;
    constexpr float weight = 10.F / grid_size;
    for (int i = 0; i < grid_size; i++) {
        auto edge = [&](int stride) {
            float d = v[i] - v[i - stride];
            energy += d * d;
            g[i] += 2 * weight * d;
            g[i - stride] -= 2 * weight * d;
        };
        if (i / 9 % side) edge(9);
        if (i / (9 * side) % side) edge(9 * side);
        if (i >= 9 * side * side) edge(9 * side * side);
    }
    return energy * weight;
}
}  // namespace
zt::Tensor TrainingEvaluation::camera_response(const Trainer& trainer,
                                               int64_t id,
                                               const zt::Tensor& image) {
    auto camera = trainer.cameras_.find(id);
    if (camera == trainer.cameras_.end()) return image;
    auto host = zt::zeros({base}, zt::TensorOptions().dtype(zt::kFloat));
    auto& values = camera->second.values;
    std::copy(
        values.begin(), values.end(), host.data_ptr<float>() + frame_size);
    auto result = zt::empty_like(image);
    zt::Tensor none;
    transform(image.contiguous(),
              {},
              host.to(image.device()),
              trainer.options_.exposure_mode == ExposureMode::Correction,
              result,
              none);
    return result;
}

Trainer::AppearancePass::AppearancePass(const Trainer& trainer,
                                        int64_t id,
                                        int64_t cid,
                                        zt::Tensor& image,
                                        const zt::Tensor& gt,
                                        TrainingStep& result)
    : image_id(id),
      camera_id(cid),
      combined(trainer.options_.exposure_mode == ExposureMode::Correction),
      input(image.contiguous()),
      target(gt.contiguous()) {
    ZT_CHECK(input.numel() / 3 <= std::numeric_limits<int>::max() / 3,
             "image too large for PPISP");
    bool active = combined && result.iteration >= trainer.options_.grid_start;
    auto host = zt::empty({base + (active ? grid_size : 0)},
                          zt::TensorOptions().dtype(zt::kFloat));
    auto load = [&](const auto& table,
                    int64_t key,
                    AppearanceAdam& state,
                    int size,
                    int offset) {
        auto it = table.find(key);
        if (it != table.end())
            state = it->second;
        else {
            state.values.resize(size);
            state.first.resize(size);
            state.second.resize(size);
        }
        std::copy(state.values.begin(),
                  state.values.end(),
                  host.data_ptr<float>() + offset);
    };
    load(trainer.frames_, id, frame, frame_size, 0);
    load(trainer.cameras_, cid, camera, camera_size, frame_size);
    if (active) load(trainer.grids_, id, grid, grid_size, base);
    result.exposure_gain = std::exp2(frame.values[0]);
    params = host.to(input.device());
    image = zt::empty_like(input);
    zt::Tensor none;
    transform(input, target, params, combined, image, none);
}

void Trainer::AppearancePass::backward(const TrainingOptions& options,
                                       zt::Tensor& gradient,
                                       TrainingStep& result) {
    auto adjoint = zt::zeros_like(params);
    gradient = gradient.contiguous();
    transform(input, target, params, combined, gradient, adjoint);
    auto host = adjoint.cpu();
    auto g = host.data_ptr<float>();
    float reg = 0;
    auto prior = [&](float value, int index, float weight) {
        reg += weight * value * value;
        g[index] += 2 * weight * value;
    };
    // Identity anchors keep the uncorrected radiance useful at novel views.
    for (int j = 0; j < frame_size; j++) prior(frame.values[j], j, .001F);
    for (int c = 0; c < 3; c++) {
        for (int j = 0; j < 5; j++) {
            int i = 5 * c + j;
            prior(camera.values[i], frame_size + i, j < 2 ? .02F : .03F);
            if (c > 0) {
                float diff = camera.values[i] - camera.values[j];
                prior(diff, frame_size + i, .01F);
                g[frame_size + j] -= .02F * diff;
            }
        }
        if (!combined)
            for (int j = 0; j < 4; j++) {
                int i = 15 + 4 * c + j;
                prior(camera.values[i], frame_size + i, .05F);
            }
    }
    auto update = [&](AppearanceAdam& state, int offset, float rate) {
        auto step = kernel::common::adam_step(rate, ++state.updates);
        for (size_t i = 0; i < state.values.size(); i++) {
            float maximum = limit(offset, static_cast<int>(i));
            auto value = kernel::common::adam_update(state.values[i],
                                                     state.first[i],
                                                     state.second[i],
                                                     g[offset + i],
                                                     step);
            ZT_CHECK(std::isfinite(value) && std::isfinite(state.second[i]),
                     "invalid PPISP gradient");
            state.values[i] = std::clamp(value, -maximum, maximum);
        }
    };
    auto lr = schedule(result.iteration, options.total_steps, 500);
    update(frame, 0, lr);
    update(camera, frame_size, lr);
    if (!grid.values.empty()) {
        reg += smooth_grid(grid.values, g + base);
        auto start = options.grid_start - 1;
        update(grid,
               base,
               schedule(result.iteration - start,
                        options.total_steps ? options.total_steps - start : 0,
                        1000));
    }
    result.losses.exposure = reg;
    input = {};
    target = {};
    params = {};
}
void Trainer::AppearancePass::commit(Trainer& trainer) {
    trainer.frames_[image_id] = std::move(frame);
    trainer.cameras_[camera_id] = std::move(camera);
    if (!grid.values.empty()) trainer.grids_[image_id] = std::move(grid);
}
}  // namespace zsplat
