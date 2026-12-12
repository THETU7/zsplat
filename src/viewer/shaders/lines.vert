#version 450
#extension GL_GOOGLE_include_directive : require
#include "bindings.glsl"

layout(location = 0) in vec3 world;
layout(location = 1) in vec3 rgb;
layout(location = 0) out vec3 line_color;

void main() {
    vec3 p = camera_point(world);
    vec2 scaled = (camera.intrinsics.xy * p.xy + camera.intrinsics.zw * p.z)
                  * 2 / vec2(camera.dimensions.xy) - p.z;
    gl_Position = vec4(scaled, p.z - 0.05, p.z);
    line_color = rgb;
}
