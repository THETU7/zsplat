#pragma once

namespace zsplat::viewer {

// Preview only. Zero far distance means no far clipping.
struct DisplaySettings {
    bool model = true;
    bool axes = true;
    bool frustums = true;
    bool grid = false;
    float near_plane = 0.2F;
    float far_plane = 0;
    float render_scale = 1;
    int sh_degree = -1;
};

}  // namespace zsplat::viewer
