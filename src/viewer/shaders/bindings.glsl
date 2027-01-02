layout(set = 0, binding = 0, std140) uniform Camera {
    vec4 row0;
    vec4 row1;
    vec4 row2;
    vec4 eye;
    vec4 intrinsics;
    uvec4 dimensions; // width, height, tiles x, tiles y
    vec4 background; // RGB and Gaussian scale modifier
    vec2 clipping; // near, far (0 = infinite)
    uint sh_limit;
    uint model;
    vec2 depth_range;
    uint mode;
    uint depth_flags;
    vec4 radial; // k1, k2, k3, k4
    vec4 extra; // p1, p2, sx1, sy1
    float distortion_limit_squared;
} camera;

// Match RenderMode and CameraData in GaussianRaster.cpp.
const uint rgb_mode = 0, depth_mode = 1, alpha_mode = 2, normal_mode = 3;
const uint auto_range = 1, median_depth = 2, turbo_map = 4, gray_map = 8;

const uint tile_size = 16;
bool surface_view() {
    return camera.mode == depth_mode || camera.mode == normal_mode;
}

float alpha_cutoff() {
    return surface_view() ? 0.5 / 255.0 : 1.0 / 255.0;
}

struct Splat {
    vec2 center;
    vec2 support;
    vec4 conic_opacity;
    vec4 color;
};

layout(set = 0, binding = 1, std430) readonly buffer Model { float raw[]; };
layout(set = 0, binding = 2, std430) buffer Projected { Splat splats[]; };
// Entries are ordered lexicographically by (tile, positive depth bits, ID).
layout(set = 0, binding = 3, std430) buffer Bins { uvec4 entries[]; };
layout(set = 0, binding = 4, std430) buffer Counter {
    uint count;
    // Positive IEEE floats sort as uints. Complement the minimum to
    // accumulate both extrema with atomicMax after the same zero fill.
    uint inverted_min_z;
    uint max_z;
    float surface_z[]; // Normal mode only. Zero signals invalid coverage.
};
#ifdef ZSPLAT_READ_IMAGE
layout(set = 0, binding = 5, std430) readonly buffer Image { vec4 pixels[]; };
#elif defined(ZSPLAT_MAP_IMAGE)
layout(set = 0, binding = 5, std430) buffer Image { vec4 pixels[]; };
#else
layout(set = 0, binding = 5, std430) writeonly buffer Image { vec4 pixels[]; };
#endif

layout(set = 0, binding = 6, std430) buffer MergeBins { uvec4 merge_entries[]; };

bool entry_less(uvec4 a, uvec4 b) {
    return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z;
}

layout(push_constant) uniform Work {
    uint size;
    uint width;
    uint step;
    uint capacity;
} work;

#ifdef ZSPLAT_LINEAR_DISPATCH
uint linear_group() {
    return gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
}
#endif
