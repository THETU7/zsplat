#include "Density.h"

#include <algorithm>
#include <chrono>

#include "training/TrainingInternal.h"
#include "training/TrainingTrace.h"

namespace zsplat {
DensityStep density_step(const TrainingOptions& o,
                         uint64_t iteration,
                         bool collecting) {
    return {collecting && uses_maps(o.density_policy) &&
                o.mcmc_sampling != McmcSampling::Opacity,
            collecting &&
                (o.adaptive_mrnf() || o.mcmc_sampling == McmcSampling::Error ||
                 o.scheduled_igs()),
            collecting && o.adaptive_mrnf() && iteration < o.grow_until,
            o.multi_mcmc() && o.position_noise};
}

#ifdef BUILD_CUDA_MODULE
void DensityStep::after_refine(DensityParameters& p,
                               float lr,
                               uint64_t seed) const {
    if (noise_after)
        p[kMeans] = density_cuda::mcmc_noise(
            p[kMeans], p[kOpacity], p[kLogScales], p[kRotations], lr, seed);
}
#endif

void Trainer::update_density(State& next,
                             TrainingStep& result,
                             [[maybe_unused]] bool grow,
                             bool detach) {
    DensityPlan plan;
    auto reserved = capacity();
    int64_t sh_reserved = 0;
#ifdef BUILD_CUDA_MODULE
    const auto device = next.parameters[kMeans].device();
    density_cuda::synchronize_refine(device);
    const auto start = std::chrono::steady_clock::now();
    auto& memory = result.memory;
    const int64_t n = next.parameters[kMeans].size(0);
    auto limits = refine_budget(options_,
                                max_sh_degree_,
                                n,
                                reserved,
                                detach,
                                density_cuda::free_bytes(device),
                                refine_budget_,
                                memory);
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
                                    limits.append);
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
                                          limits.append);

    reserved = limits.capacity(
        detach ? n : reserved,
        n,
        memory,
        result.appended,
        options_.max_gaussians,
        !detach && options_.compact_sh && options_.adaptive_mrnf());
    if (reserved > capacity() && !detach && options_.compact_sh &&
        options_.adaptive_mrnf() &&
        plan.mapping == DensityPlan::Mapping::Refill)
        sh_reserved = limits.sh_capacity(
            n, reserved, options_.max_gaussians, memory.row_bytes);
#endif
    detail::training_phase(reserved > capacity() ? "growth" : "remap");
    commit_rows(next, reserved, detach, &plan, sh_reserved);
#ifdef BUILD_CUDA_MODULE
    density_cuda::synchronize_refine(device);
    if (trace_refine_) {
        result.source_rows = plan.index;
        result.retained = plan.keep;
    }
    memory.capacity = capacity();
    memory.allocations = allocations_;
    memory.milliseconds = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
#endif
}

}  // namespace zsplat
