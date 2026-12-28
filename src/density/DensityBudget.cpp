#include <algorithm>

#include "DensityPlan.h"
#include "training/TrainingInternal.h"

namespace zsplat {
namespace {
constexpr int64_t output_bytes = 128;
}
RefineBudget refine_budget(const TrainingOptions& options,
                           int degree,
                           int64_t n,
                           int64_t reserved,
                           bool detach,
                           int64_t free_bytes,
                           uint64_t ceiling,
                           RefineMemory& memory) {
    const auto window =
        uses_maps(options.density_policy) ? options.window_width() : 0;
    memory.row_bytes = 4 * (3 * (14 + 3 * sh_rest_count(degree)) + 3 + window);
    memory.row_bytes -= detail::moment_savings(options, sh_rest_count(degree));
    // Leave driver headroom. Current storage and any detached Adam
    // outputs are already charged against cudaMemGetInfo.
    memory.available_bytes = std::max<int64_t>(0, free_bytes - (64LL << 20));
    AppendBudget budget;
    budget.reason = "cuda";
    if (ceiling && ceiling < static_cast<uint64_t>(memory.available_bytes)) {
        memory.available_bytes = static_cast<int64_t>(ceiling);
        budget.reason = "budget";
    }
    // Sort/scan workspace, scores, row plan, window and one reusable
    // gather buffer. The fixed allowance covers widths up to four for
    // degree zero. New rows need only the output side of the plan.
    memory.temporary_bytes =
        (8LL << 20) +
        n * (256 + (options.compact_sh ? 6 : 12) * sh_rest_count(degree));
    auto remaining =
        std::max<int64_t>(0, memory.available_bytes - memory.temporary_bytes);
    auto reuse = detach ? 0 : std::min(reserved - n, remaining / output_bytes);
    // On growth both generations coexist until the gather completes.
    auto expand =
        (remaining - n * memory.row_bytes) / (memory.row_bytes + output_bytes);
    budget.rows = std::max(reuse, expand);
    return {budget, expand};
}
int64_t RefineBudget::sh_capacity(int64_t rows,
                                  int64_t reserved,
                                  int64_t cap,
                                  int64_t row_bytes) const {
    // Only anticipate a near-cap reservation we could afford in full
    // today. Do not change the logical row limit or the append budget.
    if (reserved < cap && cap <= 2 * reserved && cap - rows <= expansion &&
        cap <= (256LL << 20) / row_bytes)
        return cap;
    return reserved;
}

int64_t RefineBudget::capacity(int64_t current,
                               int64_t rows,
                               RefineMemory& memory,
                               int64_t added,
                               int64_t cap,
                               bool reserve_near_cap) const {
    memory.temporary_bytes += added * output_bytes;
    if (rows + added <= current) return current;
    // Avoid interleaving another generation of persistent Adam storage
    // with raster scratch. Limit speculative growth to one doubling and
    // a 256 MiB generation, always within the existing refinement budget.
    if (reserve_near_cap && cap <= 2 * rows && cap - rows <= expansion &&
        cap <= (256LL << 20) / memory.row_bytes)
        return cap;
    const auto chunk = std::max<int64_t>(256, current / 4);
    return std::min(
        {cap, rows + expansion, std::max(rows + added, current + chunk)});
}
}  // namespace zsplat
