#version 450

layout(constant_id = 0) const bool srgb_attachment = false;
layout(set = 0, binding = 8, std430) readonly buffer Overlay {
    uvec4 rects[3]; // x, y, width, height in swapchain pixels
    uint rgba[];
};
layout(location = 0) out vec4 color;

void main() {
    uint offset = 0;
    for (int i = 0; i < 3; ++i) {
        uvec2 p = uvec2(gl_FragCoord.xy) - rects[i].xy;
        uvec2 size = rects[i].zw;
        if (all(lessThan(p, size))) {
            color = unpackUnorm4x8(rgba[offset + p.y * size.x + p.x]);
            if (srgb_attachment)
                color.rgb = mix(color.rgb / 12.92, pow((color.rgb + 0.055) / 1.055, vec3(2.4)),
                                greaterThan(color.rgb, vec3(0.04045)));
            return;
        }
        offset += size.x * size.y;
    }
    discard;
}
