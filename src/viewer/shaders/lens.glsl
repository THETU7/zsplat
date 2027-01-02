// Nonlinear projection is specialized out of the pinhole/ortho pipeline.
#ifdef ZSPLAT_LINEAR_DISPATCH
layout(constant_id = 0) const bool nonlinear = false;
#else
const bool nonlinear = true;
#endif

bool panorama() { return nonlinear && camera.model == 3u; }
bool fisheye() { return nonlinear && (camera.model == 2u || camera.model == 5u); }
bool lens() {
    // Undistorted OpenCV must follow the same projection and covariance
    // clamp as pinhole, including for off-center principal points.
    return fisheye() || (nonlinear && camera.model == 4u &&
        (any(notEqual(camera.radial, vec4(0))) || any(notEqual(camera.extra, vec4(0)))));
}

// q lies in the normalized pinhole or equidistant fisheye plane. Compute
// both distortion and its derivative for projection and Newton inversion.
vec2 distort(vec2 q, out mat2 derivative) {
    float r = dot(q, q);
    vec4 k = camera.radial;
    float scale = 1 + r * (k.x + r * (k.y + r * (k.z + r * k.w)));
    float slope = k.x + r * (2*k.y + r * (3*k.z + r * 4*k.w));
    vec2 t = camera.extra.yx;
    vec2 b = t + camera.extra.zw;
    scale += 2 * dot(t, q);
    derivative = mat2(scale) + 2 * (outerProduct(q, q*slope + t) + outerProduct(b, q));
    return q * scale + b * r;
}

// Reject folds and orientation reversal, including a second inversion
// of both axes where the determinant is again positive.
bool regular_lens(mat2 j) {
    float skew = j[0].y - j[1].x;
    return j[0].x > 0 && determinant(j) > 0.25 * skew * skew;
}

// GLSL atan(y, x) leaves x == 0 undefined.
float azimuth(float y, float x) {
    return x == 0 ? sign(y) * 1.57079632679 : atan(y, x);
}

vec2 lens_plane(vec3 p) {
    if (!fisheye()) return p.xy / p.z;
    float r = length(p.xy);
    if (r == 0) return vec2(0);
    return p.xy * (azimuth(r, p.z) / r);
}

void lens_jacobian(vec3 p, vec2 q, out vec3 dx, out vec3 dy) {
    vec3 x, y;
    float r = length(p.xy);
    if (fisheye() && r > 0) {
        vec2 n = p.xy / r;
        float a = length(q) / r;
        float inv = 1 / dot(p, p);
        vec3 delta = vec3(n * (p.z * inv - a), -r * inv);
        x = vec3(a, 0, 0) + n.x * delta;
        y = vec3(0, a, 0) + n.y * delta;
    } else {
        x = vec3(1, 0, -q.x) / p.z;
        y = vec3(0, 1, -q.y) / p.z;
    }
    mat2 j;
    distort(q, j);
    dx = camera.intrinsics.x * (j[0].x * x + j[1].x * y);
    dy = camera.intrinsics.y * (j[0].y * x + j[1].y * y);
}

vec2 inverse_distortion(vec2 target) {
    vec2 q = vec2(0);
    mat2 j;
    vec2 error = distort(q, j) - target;
    for (int i = 0; i < 32; ++i) {
        float residual = dot(error, error);
        if (residual < 1e-14) break;
        // Match the damped Newton steps in Camera.cpp near lens folds.
        vec2 delta = inverse(j) * error;
        bool accepted = false;
        for (int n = 0; n < 16; ++n, delta *= 0.5) {
            vec2 candidate = q - delta;
            if (!(dot(candidate, candidate) < camera.distortion_limit_squared)) continue;
            mat2 jacobian;
            vec2 next = distort(candidate, jacobian) - target;
            if (regular_lens(jacobian) && dot(next, next) < residual) {
                q = candidate;
                j = jacobian;
                error = next;
                accepted = true;
                break;
            }
        }
        if (!accepted) break;
    }
    float theta = length(q);
    if (!(length(error) < 1e-5) ||
        (fisheye() && theta >= 3.14159265)) return vec2(uintBitsToFloat(0x7fc00000u));
    return q;
}

vec3 lens_ray(vec2 target) {
    vec2 q = inverse_distortion(target);
    float theta = length(q);
    if (!fisheye() || theta == 0) return vec3(q, 1);
    return vec3(q * (sin(theta) / theta), cos(theta));
}
