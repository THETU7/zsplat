#include "Density.h"

#include <algorithm>
#include <chrono>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "training/TrainingInternal.h"

namespace zsplat {
int64_t igs_target(const TrainingOptions& o,
                   int64_t initial,
                   uint64_t iteration) {
    initial = std::min(initial, o.max_gaussians);
    const auto interval = o.densify_interval;
    if (!interval || !o.grow_until || !iteration) return initial;
    const auto before = o.densify_from ? (o.densify_from - 1) / interval : 0;
    const auto last = (o.grow_until - 1) / interval;
    const auto current = std::min(iteration / interval, last);
    if (current <= before) return initial;
    // LichtFeld skips the first entry of the concave quadratic. Count
    // actual events here because zsplat's growth deadline is exclusive.
    const auto d = static_cast<int64_t>(last - before + 1);
    const auto k = static_cast<int64_t>(current - before + 1);
    // floor(delta * k * (2d-k) / d²). Split the first product into
    // quotient and remainder to keep all intermediates within int64.
    const auto x = (o.max_gaussians - initial) * k;
    const auto y = 2 * d - k;
    return initial + ((x / d) * y + (x % d) * y / d) / d;
}

void apply_density_plan(const DensityPlan& plan,
                        DensityParameters& parameters,
                        DensityParameters& first,
                        DensityParameters& second) {
    if (plan.index.defined()) {
        const auto size = plan.index.numel();
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            if (!size || !parameters[i].numel()) {
                auto dims = parameters[i].sizes();
                std::vector<int64_t> shape(dims.begin(), dims.end());
                shape[0] = size;
                parameters[i] = zt::empty(shape, parameters[i].options());
                first[i] = zt::zeros_like(parameters[i]);
                second[i] = zt::zeros_like(parameters[i]);
                continue;
            }
            parameters[i] = parameters[i][plan.index];
            const auto mask = i == kShRest ? plan.keep.unsqueeze(2) : plan.keep;
            for (auto* moment : {&first[i], &second[i]}) {
                auto gathered = (*moment)[plan.index];
                *moment =
                    zt::Tensor::where(mask, gathered, zt::zeros_like(gathered));
            }
        }
        if (plan.logits.defined()) parameters[kOpacity] = plan.logits;
        if (size && plan.offsets.defined()) parameters[kMeans] += plan.offsets;
        if (size && plan.shrink.defined())
            parameters[kLogScales] += plan.shrink;
    }
    if (plan.seeds[0].defined()) {
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            const auto& seed = plan.seeds[i];
            parameters[i] = zt::cat({parameters[i], seed}, 0);
            const auto zero = zt::zeros_like(seed);
            first[i] = zt::cat({first[i], zero}, 0);
            second[i] = zt::cat({second[i], zero}, 0);
        }
    }
}

void Trainer::commit_rows(State& next,
                          int64_t reserved,
                          bool detach,
                          const DensityPlan* plan) {
    const auto rows = plan && plan->index.defined()
                          ? plan->index.numel()
                          : next.parameters[kMeans].size(0);
    const bool replace = detach || reserved != capacity();
    ZT_CHECK(rows <= reserved, "density plan exceeds reserved capacity");
    RowBuffers replacement;
    if (replace) replacement = storage_;
    auto& buffers = replace ? replacement : storage_;
    constexpr int stats = -1, history = -2;
    auto store =
        [&](zt::Tensor& full, zt::Tensor& value, int group, bool moment) {
            if (!full.defined()) return;
            if (replace) {
                auto dims = full.sizes();
                std::vector<int64_t> shape(dims.begin(), dims.end());
                shape[0] = reserved;
                full = zt::empty(shape, full.options());
            }
            bool gather = plan && plan->index.defined() && group >= 0;
            bool reset = plan && group == stats;
            const bool alias = full.GetBlob() == value.GetBlob();
            if (!gather && !reset && alias) return;
            auto prefix = full.slice(0, 0, rows);
            if (prefix.numel()) {
                if (reset)
                    prefix.zero_();
                else if (gather) {
#ifdef BUILD_CUDA_MODULE
                    // Frozen groups have no staged Adam output. Snapshot one
                    // buffer at a time before arbitrary permutations or
                    // fan-out.
                    density_cuda::write_density_rows(
                        *plan,
                        static_cast<size_t>(group),
                        alias ? value.clone() : value,
                        prefix,
                        moment);
#else
                    (void)moment;
#endif
                } else
                    prefix.copy_(value);
            }
            value = std::move(prefix);
        };
    for (size_t i = 0; i < next.parameters.size(); ++i) {
        store(buffers.parameters[i],
              next.parameters[i],
              static_cast<int>(i),
              false);
        store(buffers.first[i], next.first[i], static_cast<int>(i), true);
        store(buffers.second[i], next.second[i], static_cast<int>(i), true);
    }
    store(buffers.window, next.window, history, false);
    store(buffers.gradient_sum, next.gradient_sum, stats, false);
    store(buffers.observations, next.observations, stats, false);
    store(buffers.max_radius, next.max_radius, stats, false);
    if (replace) {
        storage_ = std::move(replacement);
        ++allocations_;
    }
}

void Trainer::update_density(State& next,
                             TrainingStep& result,
                             [[maybe_unused]] bool grow,
                             bool detach) {
    DensityPlan plan;
    auto reserved = capacity();
#ifdef BUILD_CUDA_MODULE
    const auto device = next.parameters[kMeans].device();
    density_cuda::synchronize_refine(device);
    const auto start = std::chrono::steady_clock::now();
    auto& memory = result.memory;
    const int64_t n = next.parameters[kMeans].size(0);
    const auto window =
        uses_maps(options_.density_policy) ? options_.window_width() : 0;
    memory.row_bytes =
        4 * (3 * (14 + 3 * sh_rest_count(max_sh_degree_)) + 3 + window);
    // Leave driver headroom. The staged Adam outputs, raster context and
    // current storage are already charged against cudaMemGetInfo.
    memory.available_bytes =
        std::max<int64_t>(0, density_cuda::free_bytes(device) - (64LL << 20));
    AppendBudget budget;
    budget.reason = "cuda";
    if (refine_budget_ &&
        refine_budget_ < static_cast<uint64_t>(memory.available_bytes)) {
        memory.available_bytes = static_cast<int64_t>(refine_budget_);
        budget.reason = "budget";
    }
    // Sort/scan workspace, scores, row plan, window and at most one
    // frozen SH buffer. New rows need only the output side of the plan.
    memory.temporary_bytes =
        (8LL << 20) + n * (256 + 12 * sh_rest_count(max_sh_degree_));
    constexpr int64_t output_bytes = 128;
    auto remaining =
        std::max<int64_t>(0, memory.available_bytes - memory.temporary_bytes);
    auto reuse = detach ? 0 : std::min(reserved - n, remaining / output_bytes);
    // On growth both generations coexist until the gather completes.
    auto expand =
        (remaining - n * memory.row_bytes) / (memory.row_bytes + output_bytes);
    budget.rows = std::max(reuse, expand);
    if (uses_maps(options_.density_policy)) {
        plan = density_cuda::refine(options_,
                                    next.window,
                                    next.parameters[kOpacity],
                                    next.parameters[kLogScales],
                                    next.parameters[kRotations],
                                    next.max_radius,
                                    result,
                                    grow,
                                    next.first_cap,
                                    next.initial_rows,
                                    budget);
        next.first_cap = plan.first_cap;
        next.window = plan.window;
    } else
        plan = density_cuda::plan_density(options_,
                                          next.parameters[kOpacity].sigmoid(),
                                          next.parameters[kLogScales],
                                          next.parameters[kRotations],
                                          next.gradient_sum,
                                          next.observations,
                                          next.max_radius,
                                          result,
                                          grow,
                                          budget);

    memory.temporary_bytes += result.appended * output_bytes;
    if (detach) reserved = n;
    if (n + result.appended > reserved) {
        const auto chunk = std::max<int64_t>(256, reserved / 4);
        reserved = std::min({options_.max_gaussians,
                             n + expand,
                             std::max(n + result.appended, reserved + chunk)});
    }
#endif
    commit_rows(next, reserved, detach, &plan);
#ifdef BUILD_CUDA_MODULE
    density_cuda::synchronize_refine(device);
    memory.capacity = capacity();
    memory.allocations = allocations_;
    memory.milliseconds = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
#endif
}

}  // namespace zsplat
