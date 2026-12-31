#include <array>
#include <vector>

#include "kernel/common/ExposureChroma.h"

#include <gtest/gtest.h>

namespace {
using namespace zsplat::kernel::isp;

constexpr std::array<float, 9> parameters{
    .25F, -.625F, .375F, -.25F, .8125F, .4375F, -.5F, .0625F, .875F};
constexpr RGB input{{.25F, .375F, .625F}};
constexpr RGB weights{{.375F, -.75F, .5F}};

double objective(RGB rgb) {
    double value = 0;
    for (int c = 0; c < 3; ++c)
        value += static_cast<double>(weights.v[c]) * rgb[c];
    return value;
}

template<typename F>
double difference(float& parameter, const F& f) {
    constexpr float delta = 1.F / 256;
    const float saved = parameter;
    parameter = saved + delta;
    const double plus = f();
    parameter = saved - delta;
    const double minus = f();
    parameter = saved;
    return (plus - minus) / (2 * delta);
}

TEST(Appearance, ChromaMatchesProjectiveMapAndFiniteDifferences) {
    RGB x = input;
    auto p = parameters;
    Chroma transform;
    auto y = transform.apply(x, p.data());
    // Independent double-precision reference from the eight linear equations
    // that map blue, red, green and gray in rg space, fixing H(2,2) = 1.
    EXPECT_NEAR(y[0], .2886515466, 5e-7);
    EXPECT_NEAR(y[1], .4650543933, 5e-7);
    EXPECT_NEAR(y[2], .7327932124, 5e-7);
    float dp[9];
    auto dx = transform.backward(weights, p.data(), dp);
    auto f = [&] { return objective(Chroma{}.apply(x, p.data())); };
    for (int c = 0; c < 3; ++c)
        EXPECT_NEAR(dx[c], difference(x[c], f), 6e-5) << c;
    for (int c = 0; c < 9; ++c)
        EXPECT_NEAR(dp[c], difference(p[c], f), 6e-5) << c;
}

TEST(Appearance, ChromaRegularizesDarkPixelsAndClampsExposure) {
    float p[9]{}, dp[9]{};
    Chroma transform;
    // For pure blue of intensity b, the output is b^2 / (b + 1e-5).
    constexpr RGB x{{-.25F, -.125F, 1e-5F}}, blue{{0, 0, 1}};
    auto y = transform.apply(x, p);
    auto dx = transform.backward(blue, p, dp);
    EXPECT_NEAR(y[2], 5e-6, 1e-11);
    EXPECT_FLOAT_EQ(dx[0], 0);
    EXPECT_FLOAT_EQ(dx[1], 0);
    EXPECT_NEAR(dx[2], .75, 1e-6);
    EXPECT_NEAR(dp[0], .75e-5 * ln2, 1e-11);
    for (float ev : {-16.F, 16.F}) {
        p[0] = ev;
        auto at_limit = transform.apply(x, p);
        transform.backward(blue, p, dp);
        EXPECT_FLOAT_EQ(dp[0], 0);
        p[0] = 2 * ev;
        auto beyond = transform.apply(x, p);
        transform.backward(blue, p, dp);
        EXPECT_FLOAT_EQ(dp[0], 0);
        EXPECT_FLOAT_EQ(at_limit[2], beyond[2]);
    }
}

TEST(Appearance, ChromaGridInterpolatesEightNodesAndBackpropagatesLuma) {
    std::vector<float> grid(grid_size), dg(grid_size);
    // Position (3.75, 9.375, 2.562875) samples an affine ramp. The
    // interpolated latent vector is 0.4492890625 times the reference above.
    constexpr float u = .25F, v = .625F;
    std::array<int, 8> offsets;
    for (int corner = 0; corner < 8; ++corner) {
        const int a = corner & 1, b = (corner >> 1) & 1, d = corner >> 2;
        offsets[corner] = 9 * (((2 + d) * side + 9 + b) * side + 3 + a);
        const float factor = .25F + (a + 2 * b + 3 * d) / 16.F;
        for (int c = 0; c < 9; ++c)
            grid[offsets[corner] + c] = factor * parameters[c];
    }
    ChromaGrid transform;
    RGB x = input;
    auto y = transform.apply(x, u, v, grid.data());
    EXPECT_NEAR(y[0], .2666175778, 5e-7);
    EXPECT_NEAR(y[1], .4132206729, 5e-7);
    EXPECT_NEAR(y[2], .6713604142, 5e-7);
    auto dx = transform.backward<false>(weights, grid.data(), dg.data(), 0);
    auto f = [&] {
        return objective(ChromaGrid{}.apply(x, u, v, grid.data()));
    };
    for (int c = 0; c < 3; ++c)
        EXPECT_NEAR(dx[c], difference(x[c], f), 6e-5) << c;
    for (int offset : offsets)
        for (int j = offset; j < offset + 9; ++j)
            EXPECT_NEAR(dg[j], difference(grid[j], f), 6e-5) << j;
}

TEST(Appearance, ChromaGridStopsGuidanceAtKnotsAndClampedEdges) {
    // Isolate the bottom-right node. Neighboring layers have distinct
    // exposure so a spurious guidance gradient also changes the RGB result.
    constexpr int origin = side * side - 1;
    std::vector<float> grid(grid_size);
    for (int z = 0; z < levels; ++z)
        grid[9 * (z * side * side + origin)] = z * .125F;
    auto check = [&](RGB x, int layer) {
        ChromaGrid transform;
        auto y = transform.apply(x, 1, 1, grid.data());
        std::array<float, 9 * 3 * 3 * levels> tile{};
        auto dx =
            transform.backward<true>(weights, grid.data(), tile.data(), origin);
        const float* p = grid.data() + 9 * (layer * side * side + origin);
        Chroma direct;
        auto expected = direct.apply(x, p);
        float dp[9];
        auto grad = direct.backward(weights, p, dp);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(y[c], expected[c], 1e-6);
            EXPECT_NEAR(dx[c], grad[c], 1e-6);
        }
        for (int i = 0; i < 9 * 3 * 3 * levels; ++i)
            EXPECT_NEAR(tile[i], i / 9 == layer * 9 ? dp[i % 9] : 0, 1e-6) << i;
    };
    check({{.25F, -.5F, .125F}}, 0);
    check({{0, (2.F / 7) / .587F, 0}}, 2);
    check({{1, 1.5F, 1}}, levels - 1);
}
}  // namespace
