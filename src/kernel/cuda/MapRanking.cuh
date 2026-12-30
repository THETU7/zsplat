#pragma once
#include "kernel/common/Sampling.h"
#include "Topology.cuh"

namespace zsplat::kernel::cuda {
// A row can donate one child. Zero scores never enter the race.
template<class Rules>
__global__ void rank_sources(
    int n, Inputs in, int* ids, double* keys, int* counts, int* dead) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto w = in.window + in.stride * i;
    float score = Rules::score(in, i, w);
    bool remove = (common::opacity(in.logits[i]) < in.threshold &&
                   !Rules::covered(in, i)) ||
                  (in.radius_limit > 0 && in.radius[i] > in.radius_limit);
    ids[i] = i;
    dead[i] = remove;
    if (remove) atomicAdd(counts, 1);
    bool valid = !remove && score > 0 && isfinite(score) && w[4] > 0;
    if (valid) atomicAdd(counts + 1, 1);
    keys[i] = valid ? common::race(i, in.seed, score) : CUDART_INF;
}

template<class Rules>
void rank_donors(Workspace& work, Inputs in) {
    rank_sources<Rules>
        <<<blocks_for(work.n), kBlockSize, 0, zt::cuda::GetStream()>>>(
            work.n,
            in,
            work.ids.data_ptr<int>(),
            work.keys.data_ptr<double>(),
            work.counts.data_ptr<int>(),
            work.dead.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("rank sources");
    work.sort(work.order);
}

inline int legacy_growth(int n, int freed, int candidates, int cap) {
    int limit = freed + std::min(n - freed, std::max(1, n / 20));
    return std::min({candidates, std::max(0, cap - (n - freed)), limit});
}

}  // namespace zsplat::kernel::cuda
