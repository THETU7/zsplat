#version 450
#extension GL_GOOGLE_include_directive : require
#define ZSPLAT_READ_IMAGE
#include "bindings.glsl"

layout(constant_id = 0) const bool srgb_attachment = false;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

void main() {
    // Helper fragments in a SIMD quad can lie outside the viewport.
    uvec2 pixel = uvec2(clamp(uv * vec2(camera.dimensions.xy), vec2(0),
                              vec2(camera.dimensions.xy) - 1));
    vec3 rgb = clamp(pixels[pixel.y * camera.dimensions.x + pixel.x].rgb, 0, 1);
    // The training image and PLY colors are already display-encoded.
    if (srgb_attachment)
        rgb = mix(rgb / 12.92, pow((rgb + 0.055) / 1.055, vec3(2.4)),
                  greaterThan(rgb, vec3(0.04045)));
    color = vec4(rgb, 1);
}
