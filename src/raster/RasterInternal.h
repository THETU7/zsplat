#pragma once

#include "zsplat/Raster.h"

namespace zsplat {

// Borrowed inputs must remain unchanged until backward has been enqueued
// on the same stream. Never expose a borrowed context to a caller.
struct RasterForward {
    enum class Storage { Snapshot, Borrow };

    static void run(const GaussianCloud& cloud,
                    const PinholeCamera& camera,
                    const RenderOptions& options,
                    RenderContext& context,
                    zt::Tensor& image,
                    Storage storage);
};

struct RasterBackward {
    // When requested, replace sh_rest with [N,6] factors for Adam.
    // Each row holds dRGB followed by the view direction.
    static void run(const RenderContext& context,
                    const zt::Tensor& dL_dimage,
                    RenderGradients& out_grads,
                    bool collect_density,
                    const zt::Tensor& maps,
                    zt::Tensor* sh_factors);
};

}  // namespace zsplat
