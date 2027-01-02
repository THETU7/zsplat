#include "bindings.glsl"

bool orthographic() {
    return camera.model == 1u;
}

vec3 camera_point(vec3 world) {
    vec4 point = vec4(world, 1);
    return vec3(dot(camera.row0, point), dot(camera.row1, point),
                dot(camera.row2, point));
}

// Camera-space depth is also used for clipping and map reconstruction.
float camera_depth(vec3 p) {
    return p.z;
}

bool clipped(float depth) {
    return !(depth > camera.clipping.x) || isinf(depth) ||
           (camera.clipping.y > 0 && depth > camera.clipping.y);
}

vec2 project_point(vec3 p) {
    if (orthographic()) return camera.intrinsics.xy * p.xy + camera.intrinsics.zw;
    return camera.intrinsics.xy * p.xy / p.z + camera.intrinsics.zw;
}

// Rows of the screen-space Jacobian. Only the covariance uses the
// frustum-clamped slopes, never the center.
void projection_jacobian(vec3 p, out vec3 dx, out vec3 dy) {
    vec2 focal = camera.intrinsics.xy;
    if (orthographic()) {
        dx = vec3(focal.x, 0, 0);
        dy = vec3(0, focal.y, 0);
        return;
    }
    vec2 size = vec2(camera.dimensions.xy);
    vec2 limits = 1.3 * size / (2 * focal);
    vec2 offset = surface_view() ?
                  (size * 0.5 - camera.intrinsics.zw) / focal : vec2(0);
    vec2 ratio = clamp(p.xy / p.z, offset - limits, offset + limits);
    vec2 slope = focal / p.z;
    dx = vec3(slope.x, 0, -slope.x*ratio.x);
    dy = vec3(0, slope.y, -slope.y*ratio.y);
}

// World-space observation direction for spherical harmonics.
vec3 observation_direction(vec3 world) {
    if (orthographic()) return camera.row2.xyz;
    vec3 direction = world - camera.eye.xyz;
    float distance = length(direction);
    return distance > 0 ? direction / distance : vec3(0);
}

float sorting_depth(vec3 world, float depth) {
    if (orthographic()) return depth;
    // Perspective surface modes sort by distance but report optical-axis depth.
    vec3 direction = world - camera.eye.xyz;
    return surface_view() ? dot(direction, direction) : depth;
}

// The pixel argument is relative to the principal point. The camera-space
// ray advances one depth unit per step.
vec3 camera_ray(vec2 pixel) {
    if (orthographic()) return vec3(0, 0, 1);
    return vec3(pixel / camera.intrinsics.xy, 1);
}

vec3 unproject_pixel(vec2 pixel, float depth) {
    if (orthographic()) return vec3(pixel / camera.intrinsics.xy, depth);
    return camera_ray(pixel) * depth;
}

float marker_radius(vec3 center, float max_pixels) {
    if (orthographic())
        return max_pixels / max(camera.intrinsics.x, camera.intrinsics.y);
    // Bound the perspective displacement of the marker's sphere.
    vec2 slope = abs(center.xy) / center.z;
    vec2 focal = camera.intrinsics.xy * (1 + slope);
    return center.z * max_pixels / (max_pixels + max(focal.x, focal.y));
}

vec4 guide_position(vec3 p, float near_plane) {
    if (orthographic()) {
        vec2 ndc = 2 * project_point(p) / vec2(camera.dimensions.xy) - 1;
        // Guides have no depth attachment. Keep clip Z linear for segments
        // crossing the near plane and place the far clip beyond scene scales.
        return vec4(ndc, (p.z - near_plane) * 1e-20, 1);
    }
    vec2 scaled = (camera.intrinsics.xy * p.xy + camera.intrinsics.zw * p.z)
                  * 2 / vec2(camera.dimensions.xy) - p.z;
    return vec4(scaled, p.z - near_plane, p.z);
}
