#include "kernel/common/Sampling.h"
#include "MapRanking.cuh"

namespace zsplat::kernel::cuda {
namespace {
// Six-column map policies, including checkpoint-compatible IGS+ and
// single-copy MCMC. Legacy MRNF uses the MRNF victim selection pass.
struct LegacySplit : StandardSplit {
    __device__ static bool covered(Inputs, int) { return false; }
    __device__ static float score(Inputs in, int i, const float* w) {
        float views = fmaxf(w[4], 1), error = w[0] / views, edge = w[1] / views;
        if (in.policy == DensityPolicy::Edge) return edge;
        if (in.policy == DensityPolicy::Igs) return error * (1 + 4 * edge);
        if (in.policy == DensityPolicy::Mcmc)
            return common::opacity(in.logits[i]);
        return error;
    }
};
struct Relocate : LegacySplit {
    static constexpr bool relocate = true;
    __device__ static Adjustment adjust(
        Inputs in, int i, float alpha, bool split, bool) {
        return StandardSplit::adjust(in, i, alpha, split, true);
    }
    __device__ static float scale(
        Inputs, const float*, int, int, bool, float alpha, float p) {
        // Match the 1D integral of two coincident alpha-composited copies.
        return logf(alpha / (2 * p - p * p * .70710678F));
    }
};
}  // namespace

DensityPlan refine_legacy(const MapRequest& request) {
    Workspace work(request.logits);
    rank_donors<LegacySplit>(work, request.in);
    auto host = work.counts.cpu();
    auto& step = request.step;
    int removed = host.data_ptr<int>()[0], candidates = host.data_ptr<int>()[1];
    step.candidates = candidates;
    int cap = request.grow ? int(request.config.max_gaussians) : 0;
    int growth = request.budget.limit(
        step, legacy_growth(work.n, removed, candidates, cap), removed);
    work.ordinary_holes();
    bool full = work.n - removed + growth >= cap;
    if (request.in.policy == DensityPolicy::Mcmc)
        return finish_plan<Relocate>(
            request, work, removed, growth, 0, full, request.first_cap);
    return finish_plan<LegacySplit>(
        request, work, removed, growth, 0, full, request.first_cap);
}

}  // namespace zsplat::kernel::cuda
