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
    // Interpolate the two frames' PPISP parameters before applying the
    // shared camera response. A held-out image has no local residual grid.
    static zt::Tensor nearest_response(const Trainer&,
                                       int64_t camera_id,
                                       int64_t left_id,
                                       int64_t right_id,
                                       float fraction,
                                       const zt::Tensor& image);
    // The mode also covers V17 checkpoints, which use the older ISP
    // transform and store parameters by ID instead of in dense tables.
    static bool uses_correction(const Trainer& t) {
        return t.options().exposure_mode == ExposureMode::Correction;
    }
    static bool has_frame(const Trainer& t, int64_t id) {
        return t.correction() ? t.frame_table_.indices.count(id) != 0
                              : t.frames_.count(id) != 0;
    }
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
