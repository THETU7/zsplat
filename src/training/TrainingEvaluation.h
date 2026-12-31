#pragma once

#include "raster/RasterInternal.h"
#include "zsplat/Training.h"

namespace zsplat {
// Prepare once per set of views, outside the timed render loop. Pending
// updates have already been flushed and the render path never writes SH.
struct TrainingEvaluation {
    static TrainingEvaluation prepare(const Trainer&);
    // Only the lens and response shared by training views of this camera.
    // A novel view has no learned gain, color transform or grid.
    static zt::Tensor camera_response(const Trainer&,
                                      int64_t camera_id,
                                      const zt::Tensor& image);
    static GaussianCloud host_cloud(const Trainer&);
    static int64_t size(const Trainer& t) {
        return t.state_.parameters[0].size(0);
    }
    static int64_t sh_capacity(const Trainer& t) {
        return t.storage_.parameters.back().size(0);
    }
    zt::Tensor render(const PinholeCamera& camera);

    GaussianCloud cloud;
    RenderOptions options;
    CompactSH compact;
};
}  // namespace zsplat
