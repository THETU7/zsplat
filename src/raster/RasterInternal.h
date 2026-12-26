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
    // With masked_adam, parameter gradients and factors are undefined
    // for radii == 0. Only a radius-aware Adam consumer may read them.
    static void run(const RenderContext& context,
                    const zt::Tensor& dL_dimage,
                    RenderGradients& out_grads,
                    bool collect_density,
                    const zt::Tensor& maps,
                    zt::Tensor* sh_factors,
                    bool masked_adam = false);
};

}  // namespace zsplat
