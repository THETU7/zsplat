#pragma once

namespace zsplat::viewer {

enum class RenderMode { Rgb, Depth, Alpha, Normal };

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
    RenderMode mode = RenderMode::Rgb;
    bool depth_auto = true;
    float depth_min = 0, depth_max = 100;
    bool depth_turbo = true;
    bool depth_median = false;
};

}  // namespace zsplat::viewer
