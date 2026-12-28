#pragma once
#include "zsplat/Training.h"

namespace zsplat {
// Each output row gathers a source, optionally resets both moments, and
// applies additive position and log-scale changes.
using DensityParameters = std::array<zt::Tensor, 6>;
struct DensityPlan {
    zt::Tensor index, keep, offsets, shrink;
    zt::Tensor logits{}, window{};
    uint64_t first_cap = 0;
    // Parentless rows appended after the gather, in Trainer parameter order.
    // An undefined index preserves existing rows, an empty one removes all.
    DensityParameters seeds{};
    // Refill leaves every donor at its own index. In a pure compaction
    // index[i] >= i and every surviving row retains its moments.
    enum class Mapping { General, Refill, Compact };
    Mapping mapping = Mapping::General;
};
void apply_density_plan(const DensityPlan& plan,
                        DensityParameters& parameters,
                        DensityParameters& first,
                        DensityParameters& second);

// A planner may consume pruned slots even when no new rows fit.
struct AppendBudget {
    int64_t rows = 2147483647;
    const char* reason = "none";
    int limit(TrainingStep& step, int births, int holes) const {
        const int extra = births > holes ? births - holes : 0;
        step.memory.requested = extra;
        if (extra <= rows) return births;
        step.memory.limit = reason;
        return holes + static_cast<int>(rows);
    }
};
struct RefineBudget {
    AppendBudget append;
    int64_t expansion;
    // Stage the widest group one growth before the remaining rows.
    int64_t sh_capacity(int64_t rows,
                        int64_t reserved,
                        int64_t cap,
                        int64_t row_bytes) const;
    int64_t capacity(int64_t current,
                     int64_t rows,
                     RefineMemory& memory,
                     int64_t added,
                     int64_t cap,
                     bool reserve_near_cap) const;
};
RefineBudget refine_budget(const TrainingOptions&,
                           int degree,
                           int64_t rows,
                           int64_t capacity,
                           bool detach,
                           int64_t free_bytes,
                           uint64_t ceiling,
                           RefineMemory&);
}  // namespace zsplat
