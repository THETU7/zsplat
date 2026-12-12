#version 450
#extension GL_GOOGLE_include_directive : require
#include "bindings.glsl"

layout(location = 0) in vec3 world;
layout(location = 1) in vec3 rgb;
layout(location = 2) in vec4 marker;
layout(location = 0) out vec3 line_color;

void main() {
    const float near_plane = 0.05;
    vec3 p = camera_point(world);
    if (marker.w > 0) {
        vec3 center = camera_point(marker.xyz);
        if (center.z <= near_plane) {
            // A camera at or behind the near plane has no visible marker.
            p = center;
        } else {
            float max_pixels = 0.012 * float(min(camera.dimensions.x, camera.dimensions.y));
            vec2 slope = abs(center.xy) / center.z;
            vec2 focal = camera.intrinsics.xy * (1 + slope);
            // Bound the perspective displacement of the marker's sphere.
            float radius = center.z * max_pixels / (max_pixels + max(focal.x, focal.y));
            p = mix(center, p, min(1, radius / marker.w));
        }
    }
    vec2 scaled = (camera.intrinsics.xy * p.xy + camera.intrinsics.zw * p.z)
                  * 2 / vec2(camera.dimensions.xy) - p.z;
    gl_Position = vec4(scaled, p.z - near_plane, p.z);
    line_color = rgb;
}
