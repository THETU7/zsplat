#version 450
#extension GL_GOOGLE_include_directive : require
#include "camera.glsl"

layout(location = 0) in vec3 world;
layout(location = 1) in vec3 rgb;
layout(location = 2) in vec4 marker;
layout(location = 0) out vec3 line_color;

void main() {
    if (camera.model >= 2u) {
        gl_Position = vec4(2 * world.xy - 1, 0, 1);
        line_color = rgb;
        return;
    }
    const float near_plane = 0.05;
    vec3 p = camera_point(world);
    if (marker.w > 0) {
        vec3 center = camera_point(marker.xyz);
        if (center.z <= near_plane) {
            // A camera at or behind the near plane has no visible marker.
            p = center;
        } else {
            float max_pixels = 0.012 * float(min(camera.dimensions.x, camera.dimensions.y));
            float radius = marker_radius(center, max_pixels);
            p = mix(center, p, min(1, radius / marker.w));
        }
    }
    gl_Position = guide_position(p, near_plane);
    line_color = rgb;
}
