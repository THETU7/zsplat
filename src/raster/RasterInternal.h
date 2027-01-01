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
    // Full-image DSSIM needs three adjoints per colour. Larger images
    // run in strips, sharing the same 48 MiB allocation with both sorts.
    static constexpr int64_t photometric_scratch(int64_t pixels) {
        constexpr int64_t limit = (48LL << 20) / sizeof(float);
        return pixels > limit / 9 ? limit : pixels * 9;
    }

    // In ztensor's 1 MiB bucket range, key capacity to the full cloud
    // rather than caching one block for each camera's visible count.
    // The tail can still be used by dense gradients. Beyond 16 MiB the
    // allocator already groups requests in steps of at least 16 MiB.
    static constexpr int64_t capacity(int64_t pixels,
                                      int64_t rows,
                                      int64_t visible_rows) {
        constexpr int64_t mib = (1 << 20) / sizeof(float);
        const auto image = photometric_scratch(pixels);
        const auto screen = width * visible_rows;
        const auto required = image > screen ? image : screen;
        if (image >= width * rows || required > 16 * mib || width * rows <= mib)
            return required;
        // Use an intermediate 12 MiB tier to avoid holding 16 MiB for
        // the common case where the screen rows occupy less than 12 MiB.
        if (width * rows <= 2 * mib) return 2 * mib;
        if (width * rows <= 4 * mib) return 4 * mib;
        if (width * rows <= 8 * mib) return 8 * mib;
        return required <= 12 * mib ? 12 * mib : 16 * mib;
    }

    zt::Tensor scratch, index;
    // Optional storage borrowed by the tile sort, moved to the caller's
    // RGB output before compositing. No extra allocation survives forward.
    zt::Tensor sort_image;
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
    // DeferredSH stores dRGB after the clamp derivative in sh_dc and only
    // geometry in means. Training can allow recovery of negative channels.
    // Finish both with backward_sh_adam before updating any other group.
    // DeferredGeometry keeps only screen derivatives in the MRNF workspace.
    // Finish SH and geometry in that order after loss validation.
    enum class Mode { Dense, Masked, DeferredSH, DeferredGeometry };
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
                    RasterWorkspace* work = nullptr,
                    bool recover_color = false);
};

}  // namespace zsplat
