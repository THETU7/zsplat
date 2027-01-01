#pragma once

namespace zsplat::viewer {

enum class RenderMode { Rgb, Depth, Alpha, Normal };
enum class DepthColormap { Palette, Gray, Turbo };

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
    bool depth_auto = false;
    float depth_min = 0.1F, depth_max = 100;
    DepthColormap depth_colormap = DepthColormap::Palette;
    bool depth_median = true;
};

}  // namespace zsplat::viewer
