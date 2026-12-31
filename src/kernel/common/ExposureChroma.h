#pragma once

#include "AppearanceTypes.h"

namespace zsplat::kernel::isp {
// In the rg chromaticity plane a projective correction is fixed by the
// destinations of the three primaries and neutral gray. We work directly
// with the barycentric coordinates of gray in this triangle. This avoids
// constructing a homography and differentiating all its matrix entries
// separately at every pixel.
struct Chroma {
    struct Point {
        float r, g;
        ZSPLAT_HOST_DEVICE Point operator-(Point p) const {
            return {r - p.r, g - p.g};
        }
        ZSPLAT_HOST_DEVICE float cross(Point p) const {
            return r * p.g - g * p.r;
        }
    };

    // PPISP inverse whitening blocks are symmetric. Use the same map for
    // the latent offsets and for pulling gradients back to latent space.
    struct Basis {
        float rr, rg, gg;
        ZSPLAT_HOST_DEVICE Point map(float x, float y) const {
            return {rr * x + rg * y, rg * x + gg * y};
        }
        ZSPLAT_HOST_DEVICE void pull(float* dp, Point d) const {
            const Point grad = map(d.r, d.g);
            dp[0] = grad.r;
            dp[1] = grad.g;
        }
    };

    static ZSPLAT_HOST_DEVICE constexpr Basis blue() {
        return {.0480542F, -.0043631F, .0481283F};
    }
    static ZSPLAT_HOST_DEVICE constexpr Basis red() {
        return {.0580570F, -.0179872F, .0431061F};
    }
    static ZSPLAT_HOST_DEVICE constexpr Basis green() {
        return {.0433336F, -.0180537F, .0580500F};
    }
    static ZSPLAT_HOST_DEVICE constexpr Basis neutral() {
        return {.0128369F, -.0034654F, .0128158F};
    }

    Point r, g, b, n;
    RGB exposed;
    float gain, area_inv, wr, wg, norm_inv;

    ZSPLAT_HOST_DEVICE RGB apply(RGB x, const float* p) {
        b = blue().map(p[1], p[2]);
        r = red().map(p[3], p[4]);
        g = green().map(p[5], p[6]);
        n = neutral().map(p[7], p[8]);
        r.r += 1;
        g.g += 1;
        n.r += 1.F / 3;
        n.g += 1.F / 3;

        // Solve (r-n)*wr + (g-n)*wg = n-b. The blue weight is one,
        // fixing the scale of the denominator even near black.
        const Point dr = r - n, dg = g - n, db = b - n;
        area_inv = 1.F / dr.cross(dg);
        wr = dg.cross(db) * area_inv;
        wg = db.cross(dr) * area_inv;
        gain = exp2f(bound(p[0], -16, 16));
        for (int c = 0; c < 3; ++c) exposed[c] = gain * x[c];
        const float xr = fmaxf(0, exposed[0]), xg = fmaxf(0, exposed[1]),
                    xb = fmaxf(0, exposed[2]);
        const float qr = wr * xr, qg = wg * xg;
        const float total = qr + qg + xb;
        norm_inv = 1.F / (fmaxf(0, total) + 1e-5F);
        const float scale = (xr + xg + xb) * norm_inv;
        const float out_r = qr * r.r + qg * g.r + xb * b.r;
        const float out_g = qr * r.g + qg * g.g + xb * b.g;
        return {
            {out_r * scale, out_g * scale, (total - out_r - out_g) * scale}};
    }

    ZSPLAT_HOST_DEVICE RGB backward(RGB dy, const float* p, float* dp) {
        const float xr = fmaxf(0, exposed[0]), xg = fmaxf(0, exposed[1]),
                    xb = fmaxf(0, exposed[2]);
        const float qr = wr * xr, qg = wg * xg;
        const float scale = (xr + xg + xb) * norm_inv;
        const float a = dy[0] - dy[2], h = dy[1] - dy[2];
        const float hr = dy[2] + a * r.r + h * r.g;
        const float hg = dy[2] + a * g.r + h * g.g;
        const float hb = dy[2] + a * b.r + h * b.g;
        const float d_sum = (qr * hr + qg * hg + xb * hb) * norm_inv;
        const float d_norm = qr + qg + xb > 0 ? d_sum : 0;
        const float dqr = scale * (hr - d_norm);
        const float dqg = scale * (hg - d_norm);
        const float dqb = scale * (hb - d_norm);

        // Solve the transposed 2x2 system to include the dependence of
        // both weights on the primary locations and the neutral point.
        const Point dr = r - n, dg = g - n;
        const float dwr = xr * dqr, dwg = xg * dqg;
        const float u = (dwg * dr.g - dwr * dg.g) * area_inv;
        const float v = (dwr * dg.r - dwg * dr.r) * area_inv;
        const float du = a * scale, dv = h * scale;
        blue().pull(dp + 1, {xb * du + u, xb * dv + v});
        red().pull(dp + 3, {qr * du + wr * u, qr * dv + wr * v});
        green().pull(dp + 5, {qg * du + wg * u, qg * dv + wg * v});
        const float dn = -(1 + wr + wg);
        neutral().pull(dp + 7, {dn * u, dn * v});

        const float dxr = d_sum + wr * dqr, dxg = d_sum + wg * dqg,
                    dxb = d_sum + dqb;
        dp[0] = p[0] > -16 && p[0] < 16 ? ln2 * (xr * dxr + xg * dxg + xb * dxb)
                                        : 0;
        return {{exposed[0] < 0 ? 0 : gain * dxr,
                 exposed[1] < 0 ? 0 : gain * dxg,
                 exposed[2] < 0 ? 0 : gain * dxb}};
    }
};

struct SliceGradient {
    float grad[9], fx, fy, fz;
    int cell;
};

struct ChromaGrid {
    Chroma color;
    int i, j, k, sx, sy;
    float fx, fy, fz;
    float sample[9], slope[9];

    ZSPLAT_HOST_DEVICE float plane(const float* p) const {
        const float top = (1 - fx) * p[0] + fx * p[9 * sx];
        p += 9 * side * sy;
        const float bottom = (1 - fx) * p[0] + fx * p[9 * sx];
        return (1 - fy) * top + fy * bottom;
    }

    // u and v are normalized endpoint coordinates, including 0 and 1.
    ZSPLAT_HOST_DEVICE RGB apply(RGB x, float u, float v, const float* grid) {
        const float luma = .299F * x[0] + .587F * x[1] + .114F * x[2];
        const float z = bound(luma, 0, 1) * (levels - 1);
        u *= side - 1;
        v *= side - 1;
        i = static_cast<int>(u);
        j = static_cast<int>(v);
        k = z >= levels - 1 ? levels - 2 : static_cast<int>(z);
        sx = i + 1 < side;
        sy = j + 1 < side;
        fx = u - i;
        fy = v - j;
        fz = z - k;
        const float* low = grid + 9 * ((k * side + j) * side + i);
        for (int c = 0; c < 9; ++c) {
            const float lo = plane(low + c);
            const float hi = plane(low + 9 * side * side + c);
            // Keep the derivative in registers for backward. No second
            // read of all 72 grid coefficients is required.
            slope[c] = hi - lo;
            sample[c] = (1 - fz) * lo + fz * hi;
        }
        return color.apply(x, sample);
    }

    ZSPLAT_HOST_DEVICE RGB differentiate(RGB g, float* ds) {
        RGB dx = color.backward(g, sample, ds);
        float dl = 0;
        for (int c = 0; c < 9; ++c) dl += ds[c] * slope[c];
        // The guidance derivative vanishes at a knot or clamped endpoint.
        dl *= fz > 0 && fz < 1 ? levels - 1 : 0;
        dx[0] += .299F * dl;
        dx[1] += .587F * dl;
        dx[2] += .114F * dl;

        return dx;
    }

    ZSPLAT_HOST_DEVICE RGB defer(RGB g, SliceGradient& result) {
        result.cell = (k * side + j + sy - 1) * side + i + sx - 1;
        result.fx = sx ? fx : 1;
        result.fy = sy ? fy : 1;
        result.fz = fz;
        return differentiate(g, result.grad);
    }

    template<bool tiled>
    ZSPLAT_HOST_DEVICE RGB
    backward(RGB g, const float*, float* dg, int origin) {
        float ds[9];
        RGB dx = differentiate(g, ds);
        constexpr int pitch = tiled ? 3 : side;
        int col = i, row = j;
        if constexpr (tiled) {
            col -= origin % side;
            row -= origin / side;
        }
        for (int corner = 0; corner < 8; ++corner) {
            const int x = col + (corner & 1 ? sx : 0);
            const int y = row + (corner & 2 ? sy : 0);
            const int z = k + (corner >> 2);
            const float w = (corner & 1 ? fx : 1 - fx) *
                            (corner & 2 ? fy : 1 - fy) *
                            (corner & 4 ? fz : 1 - fz);
            float* dest = dg + 9 * ((z * pitch + y) * pitch + x);
            for (int c = 0; c < 9; ++c) {
#ifdef __CUDA_ARCH__
                atomicAdd(dest + c, w * ds[c]);
#else
                dest[c] += w * ds[c];
#endif
            }
        }
        return dx;
    }
};
}  // namespace zsplat::kernel::isp
