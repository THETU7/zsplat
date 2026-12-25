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

}  // namespace zsplat
