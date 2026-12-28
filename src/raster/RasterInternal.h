#pragma once

#include "zsplat/Raster.h"

namespace zsplat {

struct TrainingOptions;
// Degree-three training only. The accompanying cloud supplies geometry and DC.
struct CompactSH {
    zt::Tensor parameter, first, second, pending;
    const TrainingOptions* options;
    uint64_t iteration;
    bool flush_hidden = false;
};
constexpr uint64_t kReplayInterval = 8;

// One MRNF step, one stream. The sort input, DSSIM adjoints and screen
// derivatives have disjoint lifetimes. The inverse map survives all three.
struct RasterWorkspace {
    zt::Tensor scratch, index;
    int64_t visible = 0;
    static constexpr int width = 16;  // conic4, center2, rgb3, scores2, stats5
};

// Borrowed inputs must remain unchanged until backward has been enqueued
// on the same stream. Never expose a borrowed context to a caller.
struct RasterForward {
    // ImageOnly is for evaluation. It returns an empty context.
    enum class Storage { Snapshot, Borrow, ImageOnly };

    static void run(const GaussianCloud& cloud,
                    const PinholeCamera& camera,
                    const RenderOptions& options,
                    RenderContext& context,
                    zt::Tensor& image,
                    Storage storage,
                    CompactSH* compact = nullptr,
                    RasterWorkspace* work = nullptr);
};

struct RasterBackward {
    // When requested, replace sh_rest with [N,6] factors for Adam.
    // Each row holds dRGB followed by the view direction.
    // DeferredSH stores dRGB in sh_dc and only geometry in means.
    // Finish both with backward_sh_adam before updating any other group.
    enum class Mode { Dense, Masked, DeferredSH };
    // With a workspace, means2D, density_scores and density_stats use
    // compact rows. The index maps original rows to slots or -1. Other
    // outputs keep their full shape and may share unused scratch storage.
    // Mrnf requires maps. Only density_scores and density_stats columns
    // 3 (sum of weights) and 4 (peak weight) are valid for this caller.
    enum class Density { None, Full, Mrnf };
    // For both Adam modes, parameter gradients and factors are undefined
    // for radii == 0. Only a radius-aware Adam consumer may read them.
    static void run(const RenderContext& context,
                    const zt::Tensor& dL_dimage,
                    RenderGradients& out_grads,
                    Density density,
                    const zt::Tensor& maps,
                    zt::Tensor* sh_factors,
                    Mode mode = Mode::Dense,
                    RasterWorkspace* work = nullptr);
};

}  // namespace zsplat
