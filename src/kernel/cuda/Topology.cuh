#pragma once
#include "CudaUtils.cuh"
#include "DensityLaunch.cuh"
#include "kernel/common/Quaternion.h"
#include "kernel/common/Sampling.h"
#include "Map.h"

namespace zsplat::kernel::cuda {

// Shared scratch for stable donor ranking and compacted row placement.
// The second sort must preserve source order among ordinary holes.
struct Workspace {
    int n;
    zt::TensorOptions opt;
    zt::Tensor ids, order, dead, victims, donor, keys, sorted, counts;
    explicit Workspace(const zt::Tensor& logits);
    void sort(zt::Tensor& dest);
    void ordinary_holes();
    zt::Tensor slots(int holes, int births);
};

struct Adjustment {
    float alpha, shrink;
    bool changed;
};

// Single-donor splits share the row mapping and noise sequence. Policies
// customize the peak, log-scale delta and history of retained rows.
struct StandardSplit {
    __device__ static Adjustment adjust(
        Inputs, int, float alpha, bool split, bool full) {
        if (split && full) return {alpha / (1 + sqrtf(1 - alpha)), 0, true};
        return {alpha, 0, false};
    }
    __device__ static void retain(Inputs, const float* w, float* next) {
        next[5] = w[5] + 1;
    }
    __device__ static float scale(
        Inputs, const float*, int a, int j, bool, float, float) {
        return j == a ? -logf(1.6F) : 0;
    }
    static constexpr bool relocate = false;
};

struct Outputs {
    int64_t* index;
    bool* keep;
    float *offsets, *shrink, *logits, *window;
};
template<class Rules>
__global__ void emit_rows(int n,
                          Inputs in,
                          const int* victims,
                          int holes,
                          const int64_t* slots,
                          const int* donor,
                          const int* dead,
                          bool full,
                          bool noise,
                          Outputs out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || dead[i]) return;
    auto w = in.window + in.stride * i;
    int rank = donor[i];
    bool split = rank >= 0;
    auto s = in.scales + 3 * i;
    int a = common::longest(s);
    float alpha = common::opacity(in.logits[i]);
    const auto change = Rules::adjust(in, i, alpha, split, full);
    float q[4] = {}, r[3][3];
    common::normalize_quaternion(in.rotations + 4 * i, q);
    common::quaternion_matrix(q, r);
    for (int k = 0; k <= (split ? 1 : 0); k++) {
        int64_t dst = k ? (rank < holes ? slots[victims[rank]] - 1
                                        : slots[n - 1] + rank - holes)
                        : slots[i] - 1;
        out.index[dst] = i;
        out.keep[dst] = !split;
        auto next = out.window + dst * in.stride;
        if (!split) Rules::retain(in, w, next);
        float p = fminf(.99999994F, fmaxf(1e-12F, change.alpha));
        out.logits[dst] = change.changed ? logf(p / (1 - p)) : in.logits[i];
        for (int j = 0; j < 3; j++) {
            float delta = 0, scale = change.shrink;
            if (split) {
                scale += Rules::scale(in, s, a, j, full, alpha, p);
                if constexpr (!Rules::relocate)
                    delta = (k ? -.5F : .5F) * expf(s[a]) * r[j][a];
                if (noise) {
                    float draw = float(exp(-common::race(
                        i, in.seed + 1237ULL * (1 + j + 3 * k), 1)));
                    delta += (draw - .5F) * .2F * expf(s[a]) * (1 - alpha);
                }
            }
            out.offsets[3 * dst + j] = delta;
            out.shrink[3 * dst + j] = scale;
        }
    }
}

template<class Rules>
DensityPlan finish_plan(const MapRequest& request,
                        Workspace& work,
                        int removed,
                        int growth,
                        int exchange,
                        bool full,
                        uint64_t first_cap) {
    const auto& config = request.config;
    auto& step = request.step;
    const auto& in = request.in;
    auto opt = work.opt;
    int n = work.n;
    auto stream = zt::cuda::GetStream();
    step.pruned = removed;
    int holes = removed + exchange, births = growth + exchange,
        size = n - holes + births;
    step.exchanged = exchange;
    step.refilled = std::min(holes, births);
    step.appended = births - step.refilled;
    if constexpr (Rules::relocate)
        step.relocated = births;
    else
        step.split = births;
    auto slots = work.slots(holes, births);
    DensityPlan plan{zt::empty({size}, opt.dtype(zt::kLong)),
                     zt::empty({size, 1}, opt.dtype(zt::kBool)),
                     zt::empty({size, 3}, opt),
                     zt::empty({size, 3}, opt)};
    plan.logits = zt::empty({size, 1}, opt);
    plan.first_cap = first_cap;
    // mark_slots keeps every slot when all holes are filled. Without
    // births the prefix sum instead packs survivors in increasing order.
    if (config.adaptive_mrnf() && config.compact_sh) {
        if (births >= holes)
            plan.mapping = DensityPlan::Mapping::Refill;
        else if (!births)
            plan.mapping = DensityPlan::Mapping::Compact;
    }
    plan.window = zt::zeros({size, config.window_width()}, opt);
    if (size) {
        Outputs out{plan.index.data_ptr<int64_t>(),
                    plan.keep.data_ptr<bool>(),
                    plan.offsets.data_ptr<float>(),
                    plan.shrink.data_ptr<float>(),
                    plan.logits.data_ptr<float>(),
                    plan.window.data_ptr<float>()};
        emit_rows<Rules><<<blocks_for(n), kBlockSize, 0, stream>>>(
            n,
            in,
            work.victims.data_ptr<int>(),
            holes,
            slots.data_ptr<int64_t>(),
            work.donor.data_ptr<int>(),
            work.dead.data_ptr<int>(),
            full,
            config.position_noise,
            out);
        ZT_CUDA_GET_LAST_ERROR("emit density rows");
    }
    return plan;
}

}  // namespace zsplat::kernel::cuda
