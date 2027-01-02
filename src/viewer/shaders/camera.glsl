#include "bindings.glsl"
#include "lens.glsl"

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
    return fisheye() || panorama() ? length(p) : p.z;
}

bool clipped(float depth) {
    return !(depth > camera.clipping.x) || isinf(depth) ||
           (camera.clipping.y > 0 && depth > camera.clipping.y);
}

vec2 project_point(vec3 p) {
    if (lens()) {
        mat2 j;
        vec2 q = lens_plane(p);
        vec2 d = distort(q, j);
        if (!(dot(q, q) < camera.distortion_limit_squared) || !regular_lens(j))
            return vec2(uintBitsToFloat(0x7fc00000u));
        // Retain only the branch selected by inverse distortion.
        if (any(notEqual(camera.extra, vec4(0))) &&
            !(distance(inverse_distortion(d), q) <= 1e-5 * (1 + length(q))))
            return vec2(uintBitsToFloat(0x7fc00000u));
        return camera.intrinsics.xy * d + camera.intrinsics.zw;
    }
    if (panorama()) {
        float r = length(p.xz);
        vec2 angles = vec2(r == 0 ? 0 : azimuth(p.x, p.z), azimuth(p.y, r));
        return camera.intrinsics.xy * angles + camera.intrinsics.zw;
    }
    if (orthographic()) return camera.intrinsics.xy * p.xy + camera.intrinsics.zw;
    return camera.intrinsics.xy * p.xy / p.z + camera.intrinsics.zw;
}

// The clamped pixel may have no inverse, even when the original center
// is valid. In that case only, search along the original ray in the lens
// plane. Keep a regular sample inside the guard instead of using the
// unbounded center or inventing an inverse for picking and normals.
vec2 opencv_covariance_ray(vec2 q, vec2 center) {
    vec2 size = vec2(camera.dimensions.xy);
    vec2 principal = camera.intrinsics.zw;
    vec2 origin = surface_view() ? 0.5 * size : principal;
    vec2 margin = 0.65 * size;
    vec2 edge = clamp(center, origin - margin, origin + margin);
    if (all(equal(edge, center))) return q;

    vec2 ray = inverse_distortion((edge - principal) / camera.intrinsics.xy);
    if (!any(isnan(ray)) && !any(isinf(ray))) return ray;

    // For an off-image principal point the whole segment can miss the
    // surface guard. In that case keep the finite optical-axis derivative.
    vec2 low = vec2(0), high = q;
    for (int i = 0; i < 16; ++i) {
        vec2 mid = 0.5 * (low + high);
        mat2 j;
        vec2 pixel = principal + camera.intrinsics.xy * distort(mid, j);
        if (regular_lens(j) && all(lessThanEqual(abs(pixel - origin), margin)))
            low = mid;
        else
            high = mid;
    }
    return low;
}

// Rows of the screen-space Jacobian. Only the covariance uses the
// frustum-clamped slopes, never the center.
void projection_jacobian(vec3 p, vec2 center, out vec3 dx, out vec3 dy) {
    vec2 focal = camera.intrinsics.xy;
    if (lens()) {
        vec2 q = lens_plane(p);
        if (!fisheye()) q = opencv_covariance_ray(q, center);
        lens_jacobian(p, q, dx, dy);
        return;
    }
    if (panorama()) {
        float r = length(p.xz);
        vec2 n = r == 0 ? vec2(0, 1) : p.xz / r;
        // Limit longitude magnification within half a pixel of a pole.
        float radius = max(r, 0.5 * length(p) / focal.y);
        dx = vec3(n.y, 0, -n.x) * (focal.x / radius);
        dy = vec3(-p.y * n.x, r, -p.y * n.y) * (focal.y / dot(p, p));
        return;
    }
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
    if (orthographic() || fisheye() || panorama()) return depth;
    // Perspective surface modes sort by distance but report optical-axis depth.
    vec3 direction = world - camera.eye.xyz;
    return surface_view() ? dot(direction, direction) : depth;
}

// The pixel argument is relative to the principal point. The camera-space
// ray advances one depth unit per step.
vec3 camera_ray(vec2 pixel) {
    vec2 q = pixel / camera.intrinsics.xy;
    if (lens()) return lens_ray(q);
    if (panorama())
        return vec3(sin(q.x)*cos(q.y), sin(q.y), cos(q.x)*cos(q.y));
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
