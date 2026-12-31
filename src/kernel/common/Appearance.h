#pragma once
#include <type_traits>

#include "ExposureChroma.h"

namespace zsplat::kernel::isp {
// Each primary has two off-axis components. The three columns have
// relative intensities (R,G,1). Normalizing preserves total intensity and
// leaves eight degrees of freedom, including a movable neutral point.
struct Color {
    RGB input{}, output{}, scale{};
    float ratio = 1;
    ZSPLAT_HOST_DEVICE RGB apply(RGB x, const float* p) {
        input = x;
        float divisor = 0;
        for (int c = 0; c < 3; c++) {
            scale[c] = c == 2 ? 1 : 1 + p[7 + c];
            float y = x[c] * scale[c];
            divisor += y;
            float a = p[1 + 2 * c] * y, b = p[2 + 2 * c] * y;
            output[c] += y - a - b;
            output[(c + 1) % 3] += a;
            output[(c + 2) % 3] += b;
        }
        ratio = exp2f(p[0]) * (divisor > 1e-10F ? x.sum() / divisor : 1);
        for (int c = 0; c < 3; c++) output[c] *= ratio;
        return output;
    }
    ZSPLAT_HOST_DEVICE RGB backward(RGB g, const float* p, float* dp) {
        float dot = 0;
        for (int c = 0; c < 3; c++) dot += g[c] * output[c];
        dp[0] = dot * ln2;
        float mean = dot / fmaxf(input.sum(), 1e-10F);
        float denom_grad = mean * ratio / exp2f(p[0]);
        RGB dx{};
        for (int c = 0; c < 3; c++) {
            float a = (g[(c + 1) % 3] - g[c]) * ratio,
                  b = (g[(c + 2) % 3] - g[c]) * ratio;
            dp[1 + 2 * c] = a * input[c] * scale[c];
            dp[2 + 2 * c] = b * input[c] * scale[c];
            float dy =
                ratio * g[c] + a * p[1 + 2 * c] + b * p[2 + 2 * c] - denom_grad;
            if (c < 2) dp[7 + c] = dy * input[c];
            dx[c] = mean + scale[c] * dy;
        }
        return dx;
    }
};

// Two power segments joined at a learned pivot. Matching slopes fixes
// the output pivot. Log exponents give an identity curve at zero.
ZSPLAT_HOST_DEVICE inline float response(float x,
                                         const float* p,
                                         float* dp,
                                         float g) {
    if (x <= 0 || x >= 1) {
        if (dp)
            for (int j = 0; j < 4; j++) dp[j] = 0;
        return dp ? 0 : bound(x, 0, 1);
    }
    float t = expf(p[0]), s = expf(p[1]), gamma = expf(p[2]), m = .5F + p[3];
    float a = s * m / (s * m + t * (1 - m));
    bool dark = x <= m;
    float u = dark ? x / m : (1 - x) / (1 - m);
    float power = powf(u, dark ? t : s);
    float f = dark ? a * power : 1 - (1 - a) * power;
    float y = powf(f, gamma);
    if (!dp) return y;
    float df = g * gamma * y / fmaxf(f, 1e-20F);
    float pivot = df * power * a * (1 - a);
    float slope = df * (dark ? t * a : s * (1 - a)) * power;
    dp[0] = -pivot + (dark ? slope * logf(u) : 0);
    dp[1] = pivot - (dark ? 0 : slope * logf(u));
    dp[2] = g * y * gamma * logf(fmaxf(f, 1e-20F));
    dp[3] = pivot / (m * (1 - m)) - slope / (dark ? m : 1 - m);
    return slope / (dark ? x : 1 - x);
}

struct Grid {
    int index[8];
    float w[8], dw[8], sample[9]{};
    Color color;
    ZSPLAT_HOST_DEVICE RGB apply(RGB x, float u, float v, const float* grid) {
        float l = .299F * x[0] + .587F * x[1] + .114F * x[2];
        float z = bound(l, 0, 1) * (levels - 1);
        u *= side - 1;
        v *= side - 1;
        int i = static_cast<int>(u), j = static_cast<int>(v);
        int k = z >= levels - 1 ? levels - 2 : static_cast<int>(z);
        float fx = u - i, fy = v - j, fz = z - k;
        for (int a = 0; a < 8; a++) {
            int ix = i + (a & 1), iy = j + ((a >> 1) & 1), iz = k + (a >> 2);
            index[a] = 9 * ((iz * side + iy) * side + ix);
            float xy = (a & 1 ? fx : 1 - fx) * (a & 2 ? fy : 1 - fy);
            w[a] = xy * (a & 4 ? fz : 1 - fz);
            dw[a] =
                (l > 0 && l < 1) ? xy * (a & 4 ? levels - 1 : 1 - levels) : 0;
            for (int b = 0; b < 9; b++) sample[b] += w[a] * grid[index[a] + b];
        }
        return color.apply(x, sample);
    }
    template<bool tiled>
    ZSPLAT_HOST_DEVICE RGB
    backward(RGB g, const float* grid, float* dg, int origin) {
        float ds[9];
        auto dx = color.backward(g, sample, ds);
        float dl = 0;
        for (int a = 0; a < 8; a++) {
            int offset = index[a];
            if constexpr (tiled) {
                // A tile touches at most three nodes along either spatial axis.
                int node = index[a] / 9 - origin;
                offset = 9 * ((node / (side * side)) * 9 +
                              (node / side % side) * 3 + node % side);
            }
            float dot = 0;
            for (int b = 0; b < 9; b++) {
                int pos = index[a] + b;
                dot += ds[b] * grid[pos];
#ifdef __CUDA_ARCH__
                atomicAdd(dg + offset + b, w[a] * ds[b]);
#else
                dg[offset + b] += w[a] * ds[b];
#endif
            }
            dl += dw[a] * dot;
        }
        dx[0] += .299F * dl;
        dx[1] += .587F * dl;
        dx[2] += .114F * dl;
        return dx;
    }
};

struct Pixel {
    int width, height;
    const float *image, *target, *p, *camera, *grid;
    bool combined;
    // Recompute the local chain on backward instead of retaining per-pixel
    // intermediates. The backward pass replaces the incoming RGB gradient.
    template<bool backward, bool tiled = false, bool correction = false>
    ZSPLAT_HOST_DEVICE void run(int idx,
                                float* data,
                                float* dp,
                                float* dg,
                                int origin = 0,
                                SliceGradient* slice = nullptr) const {
        int n = width * height;
        float x = idx % width + .5F, y = idx / width + .5F;
        float size = width > height ? width : height;
        float u = (x - width * .5F) / size, v = (y - height * .5F) / size;
        RGB rgb{}, falloff{}, r2{};
        for (int c = 0; c < 3; c++) {
            auto q = camera + 5 * c;
            float a = u - q[0], b = v - q[1], r = a * a + b * b;
            r2[c] = r;
            falloff[c] = 1 + r * (q[2] + r * (q[3] + r * q[4]));
            rgb[c] = fmaxf(0, image[idx + c * n]) * bound(falloff[c], 0, 1);
        }
        std::conditional_t<correction, Chroma, Color> color;
        const RGB global = color.apply(rgb, p);
        RGB out = global;
        std::conditional_t<correction, ChromaGrid, Grid> residual;
        if constexpr (correction) {
            // Fixed identity CRF bounds PPISP output before grid slicing.
            for (int c = 0; c < 3; c++) out[c] = bound(out[c], 0, 1);
            if (grid)
                out = residual.apply(
                    out,
                    width > 1 ? float(idx % width) / (width - 1) : 0,
                    height > 1 ? float(idx / width) / (height - 1) : 0,
                    grid);
        } else if (grid)
            out = residual.apply(out, x / width, y / height, grid);
        RGB grad{};
        for (int c = 0; c < 3; c++) {
            int pos = idx + c * n, off = frame_size + 15 + c * 4;
            float t = target ? target[pos] : .5F, value = out[c];
            if constexpr (correction) {
                if (backward)
                    grad[c] = data[pos];
                else
                    data[pos] = bound(value, 0, 1);
            } else if (combined) {
                // Censored measurements constrain only one side of the
                // response. Feed the remaining hinge residual to L1/SSIM.
                constexpr float e = 1.F / 255;
                bool low = t <= e, high = t >= 1 - e;
                bool satisfied =
                    (low && value <= e) || (high && value >= 1 - e);
                float shifted = value + (low ? t - e : high ? t - (1 - e) : 0);
                if (backward)
                    grad[c] =
                        satisfied || shifted < 0 || shifted > 1 ? 0 : data[pos];
                else
                    data[pos] = satisfied ? t : bound(shifted, 0, 1);
            } else if (backward)
                grad[c] = response(
                    value, camera + (off - frame_size), dp + off, data[pos]);
            else
                data[pos] =
                    response(value, camera + (off - frame_size), nullptr, 0);
        }
        if (!backward) return;
        if constexpr (correction && tiled)
            grad = residual.defer(grad, *slice);
        else if (grid)
            grad = residual.template backward<tiled>(grad, grid, dg, origin);
        if constexpr (correction) {
            // Pass restoring gradients for out-of-range highlights/shadows.
            for (int c = 0; c < 3; ++c) {
                float val = global.v[c];
                if (!((val > 0 && val < 1) || (val > 1 && grad[c] > 0) ||
                      (val < 0 && grad[c] < 0)))
                    grad[c] = 0;
            }
        }
        grad = color.backward(grad, p, dp);
        for (int c = 0; c < 3; c++) {
            int pos = idx + c * n, off = frame_size + c * 5;
            float raw = image[pos], r = r2[c], f = falloff[c];
            auto q = camera + 5 * c;
            float df = (f >= 0 && f <= 1) ? grad[c] * fmaxf(raw, 0) : 0;
            float dr = df * (q[2] + r * (2 * q[3] + 3 * r * q[4]));
            dp[off] = -2 * (u - q[0]) * dr;
            dp[off + 1] = -2 * (v - q[1]) * dr;
            dp[off + 2] = df * r;
            dp[off + 3] = df * r * r;
            dp[off + 4] = df * r * r * r;
            data[pos] = (correction ? raw >= 0 : raw > 0)
                            ? grad[c] * bound(f, 0, 1)
                            : 0;
        }
    }
};
}  // namespace zsplat::kernel::isp
