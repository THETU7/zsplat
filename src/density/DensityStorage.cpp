#include <algorithm>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "Density.h"
#include "training/TrainingInternal.h"

namespace zsplat {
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
                          const DensityPlan* plan,
                          int64_t sh_reserved) {
    const auto rows = plan && plan->index.defined()
                          ? plan->index.numel()
                          : next.parameters[kMeans].size(0);
    const bool replace = detach || reserved != capacity();
    ZT_CHECK(rows <= reserved, "density plan exceeds reserved capacity");
    RowBuffers replacement;
    if (replace) replacement = storage_;
    auto& buffers = replace ? replacement : storage_;
    constexpr int stats = -1, history = -2;
#ifdef BUILD_CUDA_MODULE
    // In-place Adam leaves sources in the destination storage. A plan can
    // permute rows or read a parent repeatedly. Save one active tensor at
    // a time, reusing the same scratch on the trainer stream. Growth and
    // detached snapshots already have separate destination buffers.
    zt::Tensor scratch;
    const auto snapshot = [&](const zt::Tensor& source) {
        if (!scratch.defined() ||
            scratch.scalar_type() != source.scalar_type() ||
            scratch.numel() < source.numel()) {
            scratch = {};
            const auto count =
                source.scalar_type() == zt::kFloat
                    ? std::max(next.parameters[kRotations].numel(),
                               options_.compact_sh
                                   ? source.numel()
                                   : next.parameters[kShRest].numel())
                    : source.numel();
            scratch = zt::empty({count}, source.options());
        }
        auto copy = scratch.narrow(0, 0, source.numel()).view(source.sizes());
        copy.copy_(source);
        return copy;
    };
#endif
    auto store =
        [&](zt::Tensor& full, zt::Tensor& value, int group, bool moment) {
            if (!full.defined()) return;
            // A staged Adam result can itself back a detached trainer
            // when there is no reserved tail or topology change.
            if (replace && !plan && rows == reserved && group >= 0 &&
                full.GetBlob() != value.GetBlob() && value.is_contiguous()) {
                full = value;
                return;
            }
            // Only a uniquely owned refill may reuse a staged SH buffer.
            // Detached snapshots and general permutations stay disjoint.
            const bool staged =
                group == kShRest && sh_reserved >= reserved && sh_reserved > 0;
            const auto target = staged ? sh_reserved : reserved;
            if (replace && !(staged && full.size(0) >= target)) {
                auto dims = full.sizes();
                std::vector<int64_t> shape(dims.begin(), dims.end());
                shape[0] = target;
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
                    const bool inplace_sh =
                        group == kShRest &&
                        plan->mapping != DensityPlan::Mapping::General;
                    density_cuda::write_density_rows(
                        *plan,
                        static_cast<size_t>(group),
                        alias && !inplace_sh ? snapshot(value) : value,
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

}  // namespace zsplat
