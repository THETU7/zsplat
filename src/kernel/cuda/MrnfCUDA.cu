#include "kernel/common/Sampling.h"
#include "MapRanking.cuh"
#include "training/TrainingInternal.h"

namespace zsplat::kernel::cuda {
namespace {

struct MrnfSplit : StandardSplit {
    __device__ static bool covered(Inputs in, int i) {
        auto w = in.window + in.stride * i;
        auto s = in.scales + 3 * i;
        if (in.stride == 11)
            return w[9] >= 30 && w[3] < .5F * common::opacity(in.logits[i]) &&
                   expf(s[common::longest(s)]) >= in.large;
        return w[3] < .1F * common::opacity(in.logits[i]) &&
               expf(s[common::longest(s)]) >= in.large;
    }

    __device__ static float score(Inputs in, int, const float* w) {
        float views = fmaxf(w[4], 1), edge = w[1] / views;
        if (in.stride == 6) return (w[0] / views) * (1 + 4 * edge);
        float need = fminf(20.F, (w[0] / fmaxf(w[8], 1)) / in.mean_error);
        return need * need * need * (1 + 4 * edge);
    }
    __device__ static Adjustment adjust(
        Inputs in, int i, float alpha, bool split, bool full) {
        auto w = in.window + in.stride * i;
        bool decay = !covered(in, i) && w[4] > 0;
        float adjusted = alpha * (decay ? .996F : 1.F);
        float shrink = decay ? logf(.998F) : 0;
        if (in.stride == 11) {
            float reach =
                covered(in, i) ? fminf(1, w[3] / fmaxf(alpha, 1e-12F)) : 1;
            float strength = w[4] > 0 ? in.remaining * reach : 0;
            decay = w[4] > 0 && strength > 0;
            adjusted = decay ? fmaxf(1e-8F, alpha - .004F * strength) : alpha;
            shrink = log1pf(-.002F * strength);
            if (in.shrink_screen && w[10] > .586511F)
                shrink -= .847085F * logf(w[10] / .586511F) * reach;
        }
        // Give the children room to separate when adding new rows. Close
        // to the cap, replacement still conserves the composite opacity.
        if (in.compact_split && split && !full)
            return {adjusted * .6F, shrink, true};
        bool conserve = split && full;
        if (conserve) adjusted = adjusted / (1 + sqrtf(1 - adjusted));
        return {adjusted, shrink, decay || conserve};
    }
    __device__ static void retain(Inputs in, const float* w, float* next) {
        next[5] = w[5] + 1;
        if (in.stride == 11) {
            next[3] = w[3];
            next[6] = in.history * w[6] + w[2];
            next[7] = in.history * w[7] + w[4];
            next[9] = w[9];
        }
    }
    __device__ static float scale(
        Inputs in, const float* s, int a, int j, bool full, float, float) {
        if (full && in.stride == 11) {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            return j == a || j == (s[b] < s[c] ? b : c) ? logf(.7F) : 0;
        }
        if (in.compact_split) return j == a ? logf(.5F) : logf(.85F);
        return j == a ? -logf(1.6F) : 0;
    }
};
// Place ordinary holes first. Protect potential donors, large occluded
// surfaces and the first two complete windows after a split.
__global__ void rank_victims(int n,
                             Inputs in,
                             const int* order,
                             int protected_count,
                             const int* dead,
                             double* keys,
                             int* eligible,
                             bool retire) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= n) return;
    int i = order[rank];
    auto w = in.window + in.stride * i;
    double cost = CUDART_INF;
    if (dead[i])
        cost = -1;
    else if (rank >= protected_count && w[5] >= in.warmup &&
             !MrnfSplit::covered(in, i) && (in.stride != 11 || w[9] >= 30)) {
        if (retire)
            cost =
                (w[3] < .01F ? 0. : 1.) +
                fminf(1, w[3] / fmaxf(1e-12F, common::opacity(in.logits[i])));
        else if (in.stride == 11)
            cost = (w[2] + in.history * w[6]) /
                   fmaxf(in.view_floor, w[4] + in.history * w[7]);
        else
            cost = w[2] / fmaxf(w[4], 1);
        atomicAdd(eligible, 1);
    }
    keys[i] = cost;
}
__global__ void prepare_mrnf(
    int n, Inputs in, int* ids, double* keys, float* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto s = in.scales + 3 * i;
    auto w = in.window + in.stride * i;
    ids[i] = i;
    keys[i] = s[common::longest(s)];
    errors[i] = w[0] / fmaxf(1, w[8]);
}
__global__ void mark_retired(int n, const int* victims, int* dead) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dead[victims[i]] = 1;
}
struct Noise {
    float* points;
    const float* logits;
    const float* scales;
    float lr;
    uint64_t seed;
};

__device__ void fold_view(int i,
                          int row,
                          float* w,
                          const float* scores,
                          const float* stats,
                          const int* radius,
                          float diameter_scale) {
    w[3] *= exp2f(-1.F / 800);
    if (row < 0) return;
    float weight = stats[5 * row + 3];
    if (weight > 0) {
        if (scores[2 * row] > 0) {
            w[0] += powf(scores[2 * row], .2F);
            w[8] += 1;
        }
        w[9] += 1;
        w[10] = fmaxf(w[10], radius[i] * diameter_scale);
        w[1] += scores[2 * row + 1] / weight;
        w[2] += weight;
        w[3] = fmaxf(w[3], stats[5 * row + 4]);
        w[4] += 1;
    }
}

struct Candidate {
    int row;
    float sigma, bound;
};

template<bool Diffuse>
__global__ void fold_mrnf(int n,
                          float* window,
                          const float* scores,
                          const float* stats,
                          const int* radius,
                          float diameter_scale,
                          float* max_radius,
                          Noise noise,
                          const int* index) {
    __shared__ Candidate candidates[kBlockSize];
    __shared__ int count;
    if constexpr (Diffuse) {
        if (threadIdx.x == 0) count = 0;
        __syncthreads();
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        auto w = window + 11 * i;
        fold_view(
            i, index ? index[i] : i, w, scores, stats, radius, diameter_scale);
        if (max_radius) max_radius[i] = fmaxf(max_radius[i], float(radius[i]));
        if constexpr (Diffuse) {
            // At logit >= -1.5 and lr <= 0.1, sigma is at most
            // 5 * sigmoid(1.5)^150 < 4e-13. Keep the exact cutoff below.
            if (w[4] > 0 && (noise.lr > .1F || noise.logits[i] < -1.5F)) {
                float sigma =
                    50 * noise.lr * powf(1 / (1 + expf(noise.logits[i])), 150);
                if (sigma >= 1e-12F) {
                    const auto s = noise.scales + 3 * i;
                    candidates[atomicAdd(&count, 1)] = {
                        i, sigma, expf(s[common::longest(s)])};
                }
            }
        }
    }
    if constexpr (Diffuse) {
        // Pack eligible axes into full warps for the double-precision
        // sampler. Row/axis keys are independent of queue insertion order.
        __syncthreads();
        for (int k = threadIdx.x; k < 3 * count; k += kBlockSize) {
            const auto c = candidates[k / 3];
            const int axis = k % 3;
            const float normal =
                float(common::normal_draw(c.row, axis, noise.seed));
            noise.points[3 * c.row + axis] +=
                fminf(c.bound, fmaxf(-c.bound, normal * c.sigma));
        }
    }
}

void launch_fold(zt::Tensor& window,
                 const zt::Tensor& stats,
                 const zt::Tensor& scores,
                 const zt::Tensor& radius,
                 float diameter_scale,
                 float* max_radius,
                 Noise noise,
                 const zt::Tensor& index = {}) {
    const int n = static_cast<int>(window.size(0));
    ZT_CHECK(radius.defined() && radius.device() == window.device() &&
                 radius.numel() == n && radius.is_contiguous() &&
                 radius.scalar_type() == zt::kInt,
             "MRNF requires projected radii");
    if (!n) return;
    auto kernel = noise.lr > 0 ? fold_mrnf<true> : fold_mrnf<false>;
    kernel<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        window.data_ptr<float>(),
        scores.data_ptr<float>(),
        stats.data_ptr<float>(),
        radius.data_ptr<int>(),
        diameter_scale,
        max_radius,
        noise,
        index.defined() ? index.data_ptr<int>() : nullptr);
    ZT_CUDA_GET_LAST_ERROR("fold mrnf views");
}
}  // namespace

void update_mrnf(zt::Tensor& window,
                 zt::Tensor& max_radius,
                 DensityParameters& p,
                 const RenderGradients& grads,
                 const zt::Tensor& radius,
                 float diameter_scale,
                 float lr,
                 uint64_t seed,
                 const zt::Tensor& index) {
    const zt::CUDAScopedDevice guard(window.device());
    launch_fold(window,
                grads.density_stats,
                grads.density_scores,
                radius,
                diameter_scale,
                max_radius.data_ptr<float>(),
                {p[kMeans].data_ptr<float>(),
                 p[kOpacity].data_ptr<float>(),
                 p[kLogScales].data_ptr<float>(),
                 lr,
                 seed},
                index);
}

zt::Tensor accumulate_mrnf(const zt::Tensor& previous,
                           const zt::Tensor& stats,
                           const zt::Tensor& scores,
                           const zt::Tensor& radius,
                           float diameter_scale) {
    auto out = previous.clone();
    launch_fold(out, stats, scores, radius, diameter_scale, nullptr, {});
    return out;
}

DensityPlan refine_mrnf(MapRequest request) {
    Workspace work(request.logits);
    auto& in = request.in;
    auto& step = request.step;
    const auto& config = request.config;
    auto first_cap = request.first_cap;
    const bool grow = request.grow;
    const bool adaptive = config.adaptive_mrnf();
    int n = work.n, blocks = blocks_for(n);
    auto stream = zt::cuda::GetStream();
    auto opt = work.opt;
    auto ints = opt.dtype(zt::kInt);
    if (adaptive) {
        const float views =
            static_cast<float>(std::max<uint64_t>(1, config.training_views));
        in.history = std::max(
            0.F, 1 - static_cast<float>(config.densify_interval) / views);
        in.view_floor = std::max(1.F, .05F * views);
        in.remaining = 1 - float(step.iteration) / float(config.total_steps);
        in.shrink_screen = !grow;
        in.compact_split = config.use_compact_split();
        in.warmup = std::max(2,
                             int(std::ceil(double(config.training_views) /
                                           double(std::max<uint64_t>(
                                               1, config.densify_interval)))));
        auto errors = zt::empty({n}, opt);
        prepare_mrnf<<<blocks, kBlockSize, 0, stream>>>(
            n,
            in,
            work.ids.data_ptr<int>(),
            work.keys.data_ptr<double>(),
            errors.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("prepare MRNF");
        work.sort(work.order);
        in.large = 6 * std::exp(float(work.sorted[n / 2].item<double>()));
        in.mean_error = std::max(1e-12F, errors.mean().item<float>());
    }
    rank_donors<MrnfSplit>(work, in);
    auto host = work.counts.cpu();
    int removed = host.data_ptr<int>()[0], candidates = host.data_ptr<int>()[1];
    step.candidates = candidates;
    const int cap = grow ? static_cast<int>(config.max_gaussians) : 0;
    const bool near_cap = adaptive && grow && n <= cap && n >= .98 * cap;
    if (near_cap && !first_cap) first_cap = step.iteration;
    const double progress = double(step.iteration) /
                            double(std::max<uint64_t>(1, config.grow_until));
    // Protect the prefix reserved for donors before either victim pass.
    auto victims_by_cost = [&](int protect, bool retirement) {
        auto eligible = zt::zeros({1}, ints);
        rank_victims<<<blocks, kBlockSize, 0, stream>>>(
            n,
            in,
            work.order.data_ptr<int>(),
            protect,
            work.dead.data_ptr<int>(),
            work.keys.data_ptr<double>(),
            eligible.data_ptr<int>(),
            retirement);
        ZT_CUDA_GET_LAST_ERROR("rank victims");
        work.sort(work.victims);
        return eligible.item<int>();
    };

    const int increment =
        int(std::round(double(candidates) * config.grow_fraction));
    auto growth_count = [&](int freed) {
        if (!adaptive) return legacy_growth(n, freed, candidates, cap);
        int limit = std::max(freed, increment);
        return std::min({candidates, std::max(0, cap - (n - freed)), limit});
    };
    auto exchange_budget = [&](int freed) {
        if (!near_cap || n - freed < .98 * cap) return 0;
        return std::max(
            0,
            int(.025 * (1 + std::cos(CUDART_PI * progress)) * (n - freed)) -
                freed / 2);
    };
    if (near_cap && first_cap < config.grow_until) {
        double taper = double(config.grow_until - step.iteration) /
                       double(config.grow_until - first_cap);
        int budget = std::min(candidates - growth_count(removed),
                              int(.015 * taper * (n - removed)));
        if (budget > 0) {
            int eligible = victims_by_cost(
                growth_count(removed) + budget +
                    std::min(candidates - growth_count(removed) - budget,
                             exchange_budget(removed)),
                true);
            int retired = std::min(budget, eligible);
            if (retired) {
                mark_retired<<<blocks_for(retired), kBlockSize, 0, stream>>>(
                    retired,
                    work.victims.data_ptr<int>() + removed,
                    work.dead.data_ptr<int>());
                ZT_CUDA_GET_LAST_ERROR("retire");
                removed += retired;
                step.retired = retired;
            }
        }
    }
    const int growth =
        request.budget.limit(step, growth_count(removed), removed);
    int quota = exchange_budget(removed);
    if (!adaptive && n == cap) {
        quota = std::max(0, std::max(1, n / 100) - removed);
    }
    quota = std::min(candidates - growth, quota);
    int exchange = std::min(quota, victims_by_cost(growth + quota, false));

    return finish_plan<MrnfSplit>(request,
                                  work,
                                  removed,
                                  growth,
                                  exchange,
                                  near_cap || n - removed + growth >= cap,
                                  first_cap);
}

}  // namespace zsplat::kernel::cuda
