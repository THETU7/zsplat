#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "kernel/Photometric.h"
#include "raster/RasterInternal.h"
#include "zsplat/GaussianCloud.h"
#include "zsplat/PinholeCamera.h"
#include "zsplat/Raster.h"

#include <gtest/gtest.h>

namespace {

constexpr double kPi = 3.14159265358979323846;

// Real SH normalization constants, degrees 0..3 (standard real spherical
// harmonics; used to check the kernel's basis against the closed form).
constexpr double kShC0 = 0.28209479177387814;
constexpr double kShC1 = 0.4886025119029199;
constexpr double kShC2[5] = {1.0925484305920792,
                             -1.0925484305920792,
                             0.31539156525252005,
                             -1.0925484305920792,
                             0.5462742152960396};
constexpr double kShC3[7] = {-0.5900435899266435,
                             2.89061144264055,
                             -0.4570457994644658,
                             0.3731763325901154,
                             -0.4570457994644658,
                             1.445305721320277,
                             -0.5900435899266435};

// Host double copy of the SH basis polynomial in PLY coefficient order.
std::array<double, 16> sh_basis_host(double x, double y, double z) {
    std::array<double, 16> basis{};
    basis[0] = kShC0;
    basis[1] = -kShC1 * y;
    basis[2] = kShC1 * z;
    basis[3] = -kShC1 * x;
    const double xx = x * x;
    const double yy = y * y;
    const double zz = z * z;
    const double xy = x * y;
    const double yz = y * z;
    const double xz = x * z;
    basis[4] = kShC2[0] * xy;
    basis[5] = kShC2[1] * yz;
    basis[6] = kShC2[2] * (2.0 * zz - xx - yy);
    basis[7] = kShC2[3] * xz;
    basis[8] = kShC2[4] * (xx - yy);
    basis[9] = kShC3[0] * y * (3.0 * xx - yy);
    basis[10] = kShC3[1] * xy * z;
    basis[11] = kShC3[2] * y * (4.0 * zz - xx - yy);
    basis[12] = kShC3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
    basis[13] = kShC3[4] * x * (4.0 * zz - xx - yy);
    basis[14] = kShC3[5] * z * (xx - yy);
    basis[15] = kShC3[6] * x * (xx - 3.0 * yy);
    return basis;
}

// Uploads contiguous float32 data to the default CUDA device. The result is
// a fresh device tensor; the host buffer is only read during the copy. Empty
// data yields an empty device tensor (no host buffer is touched).
zt::Tensor to_cuda(std::vector<float> data, zt::IntArrayRef shape) {
    const zt::TensorOptions options =
        zt::TensorOptions().dtype(zt::kFloat).device(zt::Device(zt::kCUDA));
    if (data.empty()) {
        return zt::empty(shape, options);
    }
    return zt::from_blob(data.data(), shape).to(zt::Device(zt::kCUDA));
}

float elem_f(const zt::Tensor& tensor, int64_t flat) {
    const zt::Tensor host = tensor.cpu();
    return host.data_ptr<float>()[flat];
}

int32_t elem_i(const zt::Tensor& tensor, int64_t flat) {
    const zt::Tensor host = tensor.cpu();
    return host.data_ptr<int32_t>()[flat];
}

bool elem_b(const zt::Tensor& tensor, int64_t flat) {
    const zt::Tensor host = tensor.cpu();
    return host.data_ptr<bool>()[flat];
}

void expect_near(float got, double expected) {
    EXPECT_NEAR(got, expected, std::abs(expected) * 1e-4 + 1e-5);
}

struct CloudSpec {
    std::vector<float> means;       // [N, 3]
    std::vector<float> log_scales;  // [N, 3]
    std::vector<float> rotations;   // [N, 4] wxyz
    std::vector<float> sh_dc;       // [N, 3]
    std::vector<float> sh_rest;     // [N, K, 3]
    int sh_degree = 0;
};

zsplat::GaussianCloud make_cloud(const CloudSpec& spec,
                                 const std::vector<float>& logits = {}) {
    const int64_t n = static_cast<int64_t>(spec.means.size() / 3);
    const int64_t rest = spec.sh_degree * (spec.sh_degree + 2);
    return zsplat::GaussianCloud(
        to_cuda(spec.means, {n, 3}),
        to_cuda(spec.log_scales, {n, 3}),
        to_cuda(spec.rotations, {n, 4}),
        to_cuda(logits.empty()
                    ? std::vector<float>(static_cast<size_t>(n), 0.0F)
                    : logits,
                {n, 1}),
        to_cuda(spec.sh_dc, {n, 3}),
        to_cuda(spec.sh_rest, {n, rest, 3}),
        spec.sh_degree);
}

CloudSpec single_gaussian(const std::vector<float>& mean,
                          const std::vector<float>& log_scales,
                          const std::vector<float>& rotation_wxyz,
                          int sh_degree) {
    const int64_t rest = sh_degree * (sh_degree + 2);
    return CloudSpec{mean,
                     log_scales,
                     rotation_wxyz,
                     std::vector<float>(3, 0.0F),
                     std::vector<float>(3 * static_cast<size_t>(rest), 0.0F),
                     sh_degree};
}

// The stage-1 acceptance camera: off-center principal point, R = I,
// t = (-1, 0, 0).
zsplat::PinholeCamera acceptance_camera() {
    return zsplat::PinholeCamera(
        zsplat::PinholeIntrinsics{640, 480, 400.0F, 320.0F, 300.0F, 200.0F},
        zsplat::CameraPose{{1.0F, 0.0F, 0.0F, 0.0F}, {-1.0F, 0.0F, 0.0F}});
}

zsplat::RenderContext run_preprocess(const zsplat::GaussianCloud& cloud,
                                     const zsplat::PinholeCamera& camera) {
    zsplat::RenderContext context;
    zsplat::raster_preprocess(cloud, camera, zsplat::RenderOptions{}, context);
    return context;
}

}  // namespace

// This camera projects (2, 1, 4) to (400, 280), agreeing with
// PinholeCamera::project. Zero SH coefficients yield the 0.5 color offset.
TEST(RasterPreprocess, ProjectsCenterWithOffCenterPrincipalPoint) {
    const zsplat::GaussianCloud cloud = make_cloud(
        single_gaussian({2.0F, 1.0F, 4.0F},
                        {std::log(0.05F), std::log(0.05F), std::log(0.05F)},
                        {1.0F, 0.0F, 0.0F, 0.0F},
                        0));
    const zsplat::RenderContext context =
        run_preprocess(cloud, acceptance_camera());

    ASSERT_EQ(context.size, 1);
    expect_near(elem_f(context.means2D, 0), 400.0);
    expect_near(elem_f(context.means2D, 1), 280.0);
    expect_near(elem_f(context.depths, 0), 4.0);
    EXPECT_GT(elem_i(context.radii, 0), 0);

    // Agreement with the pinhole projection on the host.
    const zt::Tensor projected = acceptance_camera().project(
        zt::from_blob(std::array<float, 3>{2.0F, 1.0F, 4.0F}.data(), {1, 3}));
    EXPECT_FLOAT_EQ(elem_f(context.means2D, 0), projected.data_ptr<float>()[0]);
    EXPECT_FLOAT_EQ(elem_f(context.means2D, 1), projected.data_ptr<float>()[1]);

    for (int c = 0; c < 3; ++c) {
        expect_near(elem_f(context.rgb, c), 0.5);
        EXPECT_FALSE(elem_b(context.clamped, c));
    }
}

// A rotated anisotropic Gaussian must produce the hand-computed EWA screen
// covariance, its inverse (conic), the world covariance and the radius.
TEST(RasterPreprocess, BuildsConicAndRadiusFromRotatedCovariance) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{640, 480, 400.0F, 320.0F, 300.0F, 200.0F},
        zsplat::CameraPose{});
    const double theta = kPi / 4.0;
    const double cos_t = std::cos(theta);
    const double sin_t = std::sin(theta);
    const std::vector<float> rotation_wxyz{
        static_cast<float>(std::cos(theta / 2.0)),
        0.0F,
        0.0F,
        static_cast<float>(std::sin(theta / 2.0))};
    const std::vector<double> scales{0.1, 0.02, 0.05};
    std::vector<float> log_scales;
    for (const double scale : scales) {
        log_scales.push_back(static_cast<float>(std::log(scale)));
    }

    const zsplat::GaussianCloud cloud = make_cloud(
        single_gaussian({0.0F, 0.0F, 4.0F}, log_scales, rotation_wxyz, 0));
    const zsplat::RenderContext context = run_preprocess(cloud, camera);

    // World covariance: Rz(45 deg) * diag(s^2) * Rz(45 deg)^T.
    const double s2[3] = {
        scales[0] * scales[0], scales[1] * scales[1], scales[2] * scales[2]};
    const double sigma00 = cos_t * cos_t * s2[0] + sin_t * sin_t * s2[1];
    const double sigma01 = cos_t * sin_t * (s2[0] - s2[1]);
    const double sigma11 = sin_t * sin_t * s2[0] + cos_t * cos_t * s2[1];

    // Screen covariance: diag(fx/4, fy/4) * Sigma * diag(fx/4, fy/4) plus
    // the 0.3 low-pass dilation (the perspective Jacobian is diagonal because
    // the center is on the viewing axis).
    const double cxx = 100.0 * 100.0 * sigma00 + 0.3;
    const double cxy = 100.0 * 80.0 * sigma01;
    const double cyy = 80.0 * 80.0 * sigma11 + 0.3;
    const double det = cxx * cyy - cxy * cxy;

    ASSERT_EQ(context.size, 1);
    expect_near(elem_f(context.means2D, 0), 300.0);
    expect_near(elem_f(context.means2D, 1), 200.0);
    expect_near(elem_f(context.depths, 0), 4.0);

    expect_near(elem_f(context.cov3D, 0), sigma00);
    expect_near(elem_f(context.cov3D, 1), sigma01);
    expect_near(elem_f(context.cov3D, 2), 0.0);
    expect_near(elem_f(context.cov3D, 3), sigma11);
    expect_near(elem_f(context.cov3D, 4), 0.0);
    expect_near(elem_f(context.cov3D, 5), s2[2]);

    expect_near(elem_f(context.conic, 0), cyy / det);
    expect_near(elem_f(context.conic, 1), -cxy / det);
    expect_near(elem_f(context.conic, 2), cxx / det);

    const double mid = 0.5 * (cxx + cyy);
    const double root = std::sqrt(std::max(0.1, mid * mid - det));
    const double lambda_max = std::max(mid + root, mid - root);
    EXPECT_EQ(elem_i(context.radii, 0),
              static_cast<int32_t>(std::ceil(3.0 * std::sqrt(lambda_max))));
}

// The radius is the ceiling of the 3-sigma extent along the major axis, so
// the 3-sigma ellipse always fits inside it.
TEST(RasterPreprocess, RadiusCoversThreeSigmaEllipse) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{640, 480, 400.0F, 320.0F, 300.0F, 200.0F},
        zsplat::CameraPose{});
    const std::vector<float> log_scales{
        std::log(0.08F), std::log(0.03F), std::log(0.06F)};
    const zsplat::GaussianCloud cloud = make_cloud(single_gaussian(
        {1.0F, 2.0F, 5.0F}, log_scales, {1.0F, 0.0F, 0.0F, 0.0F}, 0));
    const zsplat::RenderContext context = run_preprocess(cloud, camera);

    // Screen covariance of an axis-aligned Gaussian seen head-on: the two
    // leading Sigma entries scaled by the focal ratios, plus 0.3.
    const double cxx = (400.0 / 5.0) * (400.0 / 5.0) * 0.08 * 0.08 + 0.3;
    const double cyy = (320.0 / 5.0) * (320.0 / 5.0) * 0.03 * 0.03 + 0.3;
    const double lambda_max = std::max(cxx, cyy);
    const double three_sigma = 3.0 * std::sqrt(lambda_max);

    const int32_t radius = elem_i(context.radii, 0);
    EXPECT_GE(radius, three_sigma);
    EXPECT_LT(radius, three_sigma + 1.0);
}

// Gaussians at or behind the near plane are culled: zero radius and zeroed
// outputs. The camera looks along +z (t only shifts x), so world z equals
// camera z; the second point sits exactly on the 0.2 boundary.
TEST(RasterPreprocess, CullsBehindNearPlane) {
    const zsplat::GaussianCloud cloud =
        make_cloud(CloudSpec{{1.0F, 0.0F, -0.5F, 1.0F, 0.0F, 0.2F},
                             {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
                             {1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F},
                             {0.2F, 0.2F, 0.2F, 0.2F, 0.2F, 0.2F},
                             {},
                             0});
    const zsplat::RenderContext context =
        run_preprocess(cloud, acceptance_camera());

    ASSERT_EQ(context.size, 2);
    for (int64_t i = 0; i < 2; ++i) {
        EXPECT_EQ(elem_i(context.radii, i), 0);
        EXPECT_EQ(elem_f(context.means2D, 2 * i), 0.0F);
        EXPECT_EQ(elem_f(context.means2D, 2 * i + 1), 0.0F);
        EXPECT_EQ(elem_f(context.depths, i), 0.0F);
        EXPECT_EQ(elem_f(context.rgb, 3 * i), 0.0F);
        EXPECT_EQ(elem_f(context.conic, 3 * i), 0.0F);
        EXPECT_EQ(elem_f(context.cov3D, 6 * i), 0.0F);
    }
}

// A Gaussian projecting far outside the image covers no tile and is culled.
TEST(RasterPreprocess, CullsOutsideTileGrid) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{640, 480, 400.0F, 320.0F, 300.0F, 200.0F},
        zsplat::CameraPose{});
    // u = 400 * -100 / 4 + 300 = -9700.
    const zsplat::GaussianCloud cloud = make_cloud(
        single_gaussian({-100.0F, 1.0F, 4.0F},
                        {std::log(0.05F), std::log(0.05F), std::log(0.05F)},
                        {1.0F, 0.0F, 0.0F, 0.0F},
                        0));
    const zsplat::RenderContext context = run_preprocess(cloud, camera);

    ASSERT_EQ(context.size, 1);
    EXPECT_EQ(elem_i(context.radii, 0), 0);
    EXPECT_EQ(elem_f(context.conic, 0), 0.0F);
}

// SH basis sanity: the 16 polynomials are orthonormal on the unit sphere
// (Fibonacci-sphere quadrature), which anchors the kernel's constants to the
// real spherical harmonics.
TEST(RasterPreprocess, ShBasisIsOrthonormal) {
    const int samples = 20000;
    const double golden = kPi * (std::sqrt(5.0) - 1.0);
    std::array<std::array<double, 16>, 16> gram{};
    for (int i = 0; i < samples; ++i) {
        const double z = 1.0 - 2.0 * (i + 0.5) / samples;
        const double r = std::sqrt(1.0 - z * z);
        const double phi = golden * i;
        const std::array<double, 16> basis =
            sh_basis_host(r * std::cos(phi), r * std::sin(phi), z);
        for (int a = 0; a < 16; ++a) {
            for (int b = a; b < 16; ++b) {
                gram[a][b] += basis[a] * basis[b];
            }
        }
    }
    const double weight = 4.0 * kPi / samples;
    for (int a = 0; a < 16; ++a) {
        for (int b = a; b < 16; ++b) {
            const double expected = (a == b) ? 1.0 : 0.0;
            EXPECT_NEAR(gram[a][b] * weight, expected, 5e-3)
                << "basis (" << a << ", " << b << ")";
        }
    }
}

// Degree-3 colors match the closed-form basis-weighted sum for a generic
// view direction, including the +0.5 offset.
TEST(RasterPreprocess, EvaluatesDegreeThreeColorsAgainstClosedForm) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{640, 480, 400.0F, 320.0F, 300.0F, 200.0F},
        zsplat::CameraPose{});
    const int rest = 15;
    std::vector<float> sh_dc(3);
    std::vector<float> sh_rest(3 * rest * 3);
    std::array<std::array<double, 3>, 16> coefficients{};
    for (int k = 0; k < 16; ++k) {
        for (int c = 0; c < 3; ++c) {
            const double value =
                std::fmod(0.371 * (k + 1) + 0.577 * c, 1.0) - 0.5;
            coefficients[k][c] = value;
            if (k == 0) {
                sh_dc[c] = static_cast<float>(value);
            } else {
                sh_rest[3 * (k - 1) + c] = static_cast<float>(value);
            }
        }
    }

    const zsplat::GaussianCloud cloud = make_cloud(
        CloudSpec{{1.0F, 2.0F, 5.0F},
                  {std::log(0.05F), std::log(0.05F), std::log(0.05F)},
                  {1.0F, 0.0F, 0.0F, 0.0F},
                  sh_dc,
                  sh_rest,
                  3});
    const zsplat::RenderContext context = run_preprocess(cloud, camera);

    const double norm = std::sqrt(30.0);
    const std::array<double, 16> basis =
        sh_basis_host(1.0 / norm, 2.0 / norm, 5.0 / norm);
    for (int c = 0; c < 3; ++c) {
        double color = 0.5;
        for (int k = 0; k < 16; ++k) {
            color += basis[k] * coefficients[k][c];
        }
        ASSERT_GT(color, 0.0) << "channel " << c;
        expect_near(elem_f(context.rgb, c), color);
        EXPECT_FALSE(elem_b(context.clamped, c));
    }
}

// Negative SH colors clamp to zero and set the clamp flag recorded for the
// backward pass.
TEST(RasterPreprocess, ClampsNegativeColors) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{640, 480, 400.0F, 320.0F, 300.0F, 200.0F},
        zsplat::CameraPose{});
    const zsplat::GaussianCloud cloud = make_cloud(
        CloudSpec{{0.0F, 0.0F, 4.0F},
                  {std::log(0.05F), std::log(0.05F), std::log(0.05F)},
                  {1.0F, 0.0F, 0.0F, 0.0F},
                  {-2.5F, 0.1F, 0.3F},
                  {},
                  0});
    const zsplat::RenderContext context = run_preprocess(cloud, camera);

    ASSERT_EQ(context.size, 1);
    EXPECT_EQ(elem_f(context.rgb, 0), 0.0F);
    EXPECT_TRUE(elem_b(context.clamped, 0));
    expect_near(elem_f(context.rgb, 1), kShC0 * 0.1 + 0.5);
    EXPECT_FALSE(elem_b(context.clamped, 1));
    expect_near(elem_f(context.rgb, 2), kShC0 * 0.3 + 0.5);
    EXPECT_FALSE(elem_b(context.clamped, 2));
}

TEST(RasterPreprocess, HandlesEmptyCloud) {
    const zsplat::GaussianCloud cloud =
        make_cloud(CloudSpec{{}, {}, {}, {}, {}, 3});
    const zsplat::RenderContext context =
        run_preprocess(cloud, acceptance_camera());

    EXPECT_EQ(context.size, 0);
    EXPECT_EQ(context.radii.size(0), 0);
}

// The first backend is CUDA; CPU clouds are rejected with a clear error.
TEST(RasterPreprocess, RejectsCpuCloud) {
    const zsplat::GaussianCloud cloud(zt::zeros({1, 3}),
                                      zt::zeros({1, 3}),
                                      zt::ones({1, 4}),
                                      zt::zeros({1, 1}),
                                      zt::zeros({1, 3}),
                                      zt::zeros({1, 0, 3}),
                                      0);
    zsplat::RenderContext context;
    EXPECT_THROW(
        zsplat::raster_preprocess(
            cloud, acceptance_camera(), zsplat::RenderOptions{}, context),
        std::runtime_error);
}

namespace {

void append_splat(CloudSpec& spec,
                  const std::array<float, 3>& mean,
                  float scale,
                  const std::array<float, 3>& color) {
    spec.means.insert(spec.means.end(), mean.begin(), mean.end());
    spec.log_scales.insert(spec.log_scales.end(), 3, std::log(scale));
    spec.rotations.insert(spec.rotations.end(), {1.0F, 0.0F, 0.0F, 0.0F});
    for (float value : color) {
        spec.sh_dc.push_back(static_cast<float>((value - 0.5) / kShC0));
    }
}

TEST(DensityStats, BlendWeightsAndGradientCancellation) {
    CloudSpec spec;
    for (int i = 0; i < 3; ++i) {
        spec.means.insert(spec.means.end(), {0, 0, static_cast<float>(i + 1)});
        spec.rotations.insert(spec.rotations.end(), {1, 0, 0, 0});
        spec.log_scales.insert(spec.log_scales.end(), 3, 0);
        spec.sh_dc.insert(spec.sh_dc.end(), 3, 0);
    }
    auto check = [&](int width, float logit) {
        auto cloud = make_cloud(spec, {logit, logit, logit});
        zsplat::RenderContext ctx;
        zt::Tensor image;
        zsplat::render(
            cloud,
            zsplat::PinholeCamera({width, 1, 1, 1, width * .5F, .5F}, {}),
            {},
            ctx,
            image);
        zsplat::RenderGradients plain, stats;
        auto gradient = zt::ones_like(image);
        zsplat::raster_backward(ctx, gradient, plain);
        zsplat::raster_backward(ctx, gradient, stats, true);
        EXPECT_FALSE(plain.density_stats.defined());
        EXPECT_LT((plain.means2D - stats.means2D).abs().max().item<float>(),
                  1e-6F);
        return stats;
    };
    auto one = check(1, 0).density_stats;
    EXPECT_NEAR(elem_f(one, 3), .5F, 1e-6);
    EXPECT_NEAR(elem_f(one, 8), .25F, 1e-6);
    EXPECT_NEAR(elem_f(one, 9), .25F, 1e-6);
    EXPECT_EQ(elem_f(one, 7), 1);
    EXPECT_EQ(elem_f(check(1, 20).density_stats, 12), 0);
    auto two = check(2, 0);
    EXPECT_GT(elem_f(two.density_stats, 0), 0);
    EXPECT_NEAR(elem_f(two.means2D, 0), 0, 1e-6);
}
}  // namespace

TEST(RasterRender, BinsVisibleGaussiansAndSortsByTileThenDepth) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{33, 17, 16.0F, 16.0F, 8.5F, 8.5F},
        zsplat::CameraPose{});
    CloudSpec spec{};
    // ID 0 spans x tiles 0 and 1, ID 1 is in x tile 1 and closer.
    append_splat(spec, {2.0F, 0.0F, 4.0F}, 0.05F, {1, 0, 0});
    append_splat(spec, {2.0F, 0.0F, 2.0F}, 0.05F, {0, 1, 0});
    append_splat(spec, {0.0F, 0.0F, 0.2F}, 0.05F, {0, 0, 1});
    // ID 3 projects to x=13.6 with radius 3, so its rectangle reaches tile 1.
    append_splat(spec, {1.275F, 0.0F, 4.0F}, 0.14F, {0, 0, 1});
    zsplat::RenderOptions options;
    options.tight_tile_culling = false;
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(make_cloud(spec), camera, options, context, image);
    EXPECT_EQ(context.tile_grid_x, 3);
    EXPECT_EQ(context.tile_grid_y, 2);
    const zt::Tensor counts = context.tiles_touched.cpu();
    const zt::Tensor offsets = context.point_offsets.cpu();
    const zt::Tensor points = context.point_list.cpu();
    const zt::Tensor ranges = context.tile_ranges.cpu();
    ASSERT_EQ(points.numel(), 5);
    const int64_t expected_counts[] = {2, 1, 0, 2};
    const int64_t expected_offsets[] = {2, 3, 3, 5};
    const int expected_points[] = {0, 3, 1, 0, 3};
    const int expected_ranges[] = {0, 2, 2, 5, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(counts.data_ptr<int64_t>()[i], expected_counts[i]);
        EXPECT_EQ(offsets.data_ptr<int64_t>()[i], expected_offsets[i]);
    }
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(points.data_ptr<int>()[i], expected_points[i]);
    }
    for (int i = 0; i < 12; ++i) {
        EXPECT_EQ(ranges.data_ptr<int>()[i], expected_ranges[i]);
    }
}

TEST(RasterWorkspace, BoundsCameraDependentStorage) {
    using Work = zsplat::RasterWorkspace;
    constexpr int64_t mib = (1 << 20) / sizeof(float);
    constexpr int64_t pixels = 389 * 259;
    for (int64_t visible : {1, 56000, 170000, 196608}) {
        EXPECT_EQ(Work::capacity(pixels, 500000, visible), 12 * mib);
    }
    EXPECT_EQ(Work::capacity(pixels, 500000, 196609), 16 * mib);
    EXPECT_EQ(Work::capacity(pixels, 500000, 262144), 16 * mib);
    EXPECT_EQ(Work::capacity(pixels, 500000, 262145), 16 * 262145);
    EXPECT_EQ(Work::capacity(1, 16384, 7), 16 * 7);
    EXPECT_EQ(Work::capacity(1, 16385, 7), 2 * mib);
    EXPECT_EQ(Work::capacity(1, 112627, 70000), 8 * mib);
    EXPECT_EQ(Work::capacity(1297 * 840, 500000, 7), 9 * 1297 * 840);
    for (int64_t rows : {3, 10000, 33000, 100000, 500000, 2000000}) {
        for (int64_t n = 1; n <= rows; n *= 2) {
            for (int64_t p : {1, 100000, 500000, 4000000}) {
                const auto size = Work::capacity(p, rows, n);
                const auto minimum =
                    std::max(Work::photometric_scratch(p), Work::width * n);
                ASSERT_GE(size, minimum);
                ASSERT_LE(size, std::max(minimum, 16 * mib));
            }
        }
    }
}

TEST(RasterRender, TwoStageSortMatchesPackedTileOrder) {
    CloudSpec spec{};
    // The two near Gaussians tie. Culled IDs between or ahead of visible
    // IDs must leave their relative order intact.
    append_splat(spec, {0.0F, 0.0F, 8.0F}, 1.2F, {1, 0, 0});
    append_splat(spec, {0.0F, 0.0F, 4.0F}, 0.7F, {0, 1, 0});
    append_splat(spec, {0.0F, 0.0F, -1.0F}, 1.0F, {0, 0, 1});
    append_splat(spec, {0.3F, 0.0F, 4.0F}, 0.8F, {0, 0, 1});
    append_splat(spec, {0.0F, 0.0F, 6.0F}, 0.6F, {1, 0, 1});
    const auto cloud = make_cloud(spec, {1, 1, 1, 1, -10});
    const zsplat::RenderOptions two_stage_options;
    auto packed_options = two_stage_options;
    packed_options.two_stage_tile_sort = false;
    const auto compare_indices = [](const zt::Tensor& packed,
                                    const zt::Tensor& two_stage) {
        const auto expected = packed.cpu();
        const auto actual = two_stage.cpu();
        ASSERT_EQ(expected.numel(), actual.numel());
        ASSERT_GT(expected.numel(), 0);
        EXPECT_TRUE(std::equal(expected.data_ptr<int>(),
                               expected.data_ptr<int>() + expected.numel(),
                               actual.data_ptr<int>()));
    };

    // The wide frames need 32-bit tile IDs. The square frame exercises
    // 16-bit keys with room for CUB in the tail of the RGB allocation.
    for (const int width : {1, 48, 1048608, 1398117, 2049}) {
        SCOPED_TRACE(width);
        const int height = width == 2049 ? width : 1;
        const float cx = width == 1 ? 0.5F : static_cast<float>(width) - 28.5F;
        const zsplat::PinholeCamera camera({width, height, 128, 64, cx, 0.5F},
                                           {});
        zsplat::RenderContext packed;
        zsplat::RenderContext two_stage;
        zt::Tensor packed_image;
        zt::Tensor two_stage_image;
        zsplat::render(cloud, camera, packed_options, packed, packed_image);
        zsplat::render(
            cloud, camera, two_stage_options, two_stage, two_stage_image);
        compare_indices(packed.point_list, two_stage.point_list);
        compare_indices(packed.tile_ranges, two_stage.tile_ranges);
        compare_indices(packed.n_contrib, two_stage.n_contrib);
        EXPECT_EQ((packed_image - two_stage_image).abs().max().item<float>(),
                  0);

        // Tiny images force allocation fallbacks. The wide image has
        // enough room for both independent sorts and their CUB storage.
        zsplat::RasterWorkspace work;
        zsplat::RasterForward::run(cloud,
                                   camera,
                                   two_stage_options,
                                   two_stage,
                                   two_stage_image,
                                   zsplat::RasterForward::Storage::Borrow,
                                   nullptr,
                                   &work);
        ASSERT_GT(work.visible, 0);
        EXPECT_EQ(work.scratch.numel(),
                  zsplat::RasterWorkspace::capacity(
                      width * height, cloud.size(), work.visible));
        EXPECT_FALSE(two_stage.point_offsets.defined());
        EXPECT_FALSE(two_stage.conic.defined());
        EXPECT_FALSE(work.sort_image.defined());
        EXPECT_EQ(
            (packed.final_T - two_stage.final_T).abs().max().item<float>(),
            0.F);
        compare_indices(packed.point_list, two_stage.point_list);
        compare_indices(packed.tile_ranges, two_stage.tile_ranges);
        compare_indices(packed.n_contrib, two_stage.n_contrib);
        EXPECT_EQ((packed_image - two_stage_image).abs().max().item<float>(),
                  0);
    }

    zsplat::RenderContext empty;
    zt::Tensor image;
    zsplat::render(make_cloud(spec, std::vector<float>(5, -10.0F)),
                   {{1, 1, 128, 64, 0.5F, 0.5F}, {}},
                   two_stage_options,
                   empty,
                   image);
    EXPECT_EQ(empty.point_list.numel(), 0);
    EXPECT_EQ(image.abs().max().item<float>(), 0);
}

TEST(RenderOutputs, MatchesTrainingOnNonDefaultStream) {
    cudaStream_t stream{};
    ZT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
        zt::cuda::CUDAStreamGuard guard(stream);
        const zsplat::PinholeCamera camera({17, 19, 16, 16, 8.5F, 7.5F}, {});
        auto spec = single_gaussian({0, 0, 2}, {-2, -2, -2}, {1, 0, 0, 0}, 3);
        spec.sh_rest[6] = 0.25F;
        const auto cloud = make_cloud(spec);
        EXPECT_THROW(zsplat::render_outputs(cloud, camera, {}, {}),
                     std::runtime_error);
        for (bool tight : {true, false}) {
            zsplat::RenderOptions options;
            options.background = {0.2F, 0.4F, 0.8F};
            options.tight_tile_culling = tight;
            options.two_stage_tile_sort = tight;
            options.mip_variance = tight ? 0.1F : 0;
            zsplat::RenderContext context;
            zt::Tensor image;
            zsplat::render(cloud, camera, options, context, image);
            zsplat::RenderRequest request;
            request.rgb = request.alpha = true;
            const auto both =
                zsplat::render_outputs(cloud, camera, options, request);
            request.rgb = false;
            const auto opacity =
                zsplat::render_outputs(cloud, camera, options, request);
            request.rgb = true;
            request.alpha = false;
            const auto color =
                zsplat::render_outputs(cloud, camera, options, request);
            EXPECT_FALSE(opacity.rgb.defined());
            EXPECT_FALSE(color.alpha.defined());
            EXPECT_FALSE(both.accumulated_depth.defined());
            EXPECT_FALSE(both.expected_depth.defined());
            EXPECT_FALSE(both.median_depth.defined());
            EXPECT_FALSE(both.depth_normal.defined());
            for (const auto& map :
                 {both.rgb, both.alpha, color.rgb, opacity.alpha}) {
                EXPECT_EQ(map.scalar_type(), zt::kFloat);
                EXPECT_EQ(map.device(), cloud.means().device());
                EXPECT_TRUE(map.is_contiguous());
            }
            EXPECT_EQ(both.rgb.sizes(), image.sizes());
            EXPECT_EQ(color.rgb.sizes(), image.sizes());
            EXPECT_EQ(both.alpha.dim(), 3);
            EXPECT_EQ(both.alpha.size(0), 1);
            EXPECT_EQ(both.alpha.size(1), 19);
            EXPECT_EQ(both.alpha.size(2), 17);
            EXPECT_EQ(opacity.alpha.sizes(), both.alpha.sizes());
            EXPECT_NE(both.alpha.data_ptr(), opacity.alpha.data_ptr());
            EXPECT_NE(both.rgb.data_ptr(), color.rgb.data_ptr());
            EXPECT_EQ((both.rgb - image).abs().max().item<float>(), 0);
            EXPECT_EQ((color.rgb - image).abs().max().item<float>(), 0);
            const auto expected =
                zt::ones_like(context.final_T) - context.final_T;
            EXPECT_EQ((both.alpha[0] - expected).abs().max().item<float>(), 0);
            EXPECT_EQ((opacity.alpha[0] - expected).abs().max().item<float>(),
                      0);
            EXPECT_GT(elem_f(both.alpha, 7 * 17 + 8), 0);

            request.depth_normal = request.alpha = request.expected_depth =
                true;
            const auto maps =
                zsplat::render_outputs(cloud, camera, options, request);
            EXPECT_EQ((maps.rgb - image).abs().max().item<float>(), 0);
            const auto encoded = zsplat::visualize_normals(maps.depth_normal);
            EXPECT_NEAR(elem_f(encoded, 2 * 17 * 19 + 7 * 17 + 8), 1, 1e-5);
            zsplat::DepthDisplayOptions display;
            display.auto_range = true;
            display.colormap = zsplat::DepthPalette::Gray;
            const auto gray = zsplat::visualize_depth(
                maps.expected_depth, maps.alpha, display);
            EXPECT_GT(elem_f(gray, 7 * 17 + 8), 0);
        }
        EXPECT_EQ(zt::cuda::GetStream(), stream);
    }
    ZT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST(RenderOutputs, EmptyOrCulledCloudHasZeroAlphaAndDepth) {
    const zsplat::PinholeCamera camera({17, 5, 16, 16, 0.5F, 0.5F}, {});
    zsplat::RenderOptions options;
    options.background = {0.125F, 0.25F, 0.75F};
    zsplat::RenderRequest request;
    request.alpha = request.rgb = request.depth_normal = true;
    request.accumulated_depth = request.expected_depth = request.median_depth =
        true;
    CloudSpec spec{};
    for (int n : {0, 1}) {
        if (n) append_splat(spec, {0, 0, -1}, 0.125F, {1, 0, 0});
        const auto maps =
            zsplat::render_outputs(make_cloud(spec), camera, options, request);
        EXPECT_EQ(maps.alpha.abs().max().item<float>(), 0);
        EXPECT_EQ(maps.depth_normal.abs().max().item<float>(), 0);
        EXPECT_EQ(maps.accumulated_depth.abs().max().item<float>(), 0);
        EXPECT_EQ(maps.expected_depth.abs().max().item<float>(), 0);
        EXPECT_EQ(maps.median_depth.abs().max().item<float>(), 0);
        for (int channel = 0; channel < 3; ++channel) {
            EXPECT_EQ((maps.rgb[channel] - options.background[channel])
                          .abs()
                          .max()
                          .item<float>(),
                      0);
        }
    }
}

TEST(RenderOutputs, TrainingDepthMatchesScalarCompositing) {
    zsplat::CameraPose pose;
    pose.translation[2] = 1;
    const zsplat::PinholeCamera camera({17, 19, 16, 16, 16.5F, 18.5F}, pose);
    struct Layer {
        float z;
        float logit;
    };
    auto check = [&](std::vector<Layer> layers) {
        CloudSpec spec;
        std::vector<float> logits;
        for (auto layer : layers) {
            append_splat(spec, {0, 0, layer.z - 1}, 0.125F, {1, 0, 0});
            logits.push_back(layer.logit);
        }
        const auto cloud = make_cloud(spec, logits);
        std::stable_sort(layers.begin(), layers.end(), [](Layer a, Layer b) {
            return a.z < b.z;
        });
        zsplat::RenderRequest request;
        request.rgb = request.alpha = true;
        request.accumulated_depth = request.expected_depth =
            request.median_depth = true;
        for (bool two_stage : {false, true}) {
            SCOPED_TRACE(two_stage);
            zsplat::RenderOptions options;
            options.two_stage_tile_sort = two_stage;
            const auto maps =
                zsplat::render_outputs(cloud, camera, options, request);
            for (const auto& map : {maps.accumulated_depth,
                                    maps.expected_depth,
                                    maps.median_depth}) {
                EXPECT_EQ(map.scalar_type(), zt::kFloat);
                EXPECT_EQ(map.device(), cloud.means().device());
                EXPECT_TRUE(map.is_contiguous());
                ASSERT_EQ(map.sizes(), maps.alpha.sizes());
                EXPECT_EQ(elem_f(map, 0), 0);
            }
            // Sample across the tile boundary at the bottom right corner.
            for (int dx : {0, 1}) {
                SCOPED_TRACE(dx);
                double t = 1, depth = 0, median = 0;
                for (auto layer : layers) {
                    const double sigma = 16 * 0.125 / layer.z;
                    const double variance = sigma * sigma + 0.3;
                    const double weight = std::exp(-0.5 * dx * dx / variance);
                    const double alpha = std::min(
                        0.99,
                        weight /
                            (1 + std::exp(-static_cast<double>(layer.logit))));
                    if (alpha < 1.0 / 255) continue;
                    const double next = t * (1 - alpha);
                    // Training excludes the splat that triggers termination.
                    if (next < 1e-4) break;
                    depth += t * alpha * layer.z;
                    if (t > 0.5 && next <= 0.5) median = layer.z;
                    t = next;
                }
                const int pixel = 17 * 19 - 1 - dx;
                expect_near(elem_f(maps.alpha, pixel), 1 - t);
                expect_near(elem_f(maps.rgb, pixel), 1 - t);
                expect_near(elem_f(maps.accumulated_depth, pixel), depth);
                expect_near(elem_f(maps.expected_depth, pixel),
                            t < 1 ? depth / (1 - t) : 0);
                EXPECT_EQ(elem_f(maps.median_depth, pixel), median);
            }
        }
    };
    check({{4, 0}, {2, -1}, {2, -1}, {1, -10}});  // Tied depths and cutoff.
    check({{2, 0}, {4, 0}});                      // Exactly half at first hit.
    check({{2, -2}, {3, -2}});                    // No median.
    check({{1, 0}, {2, 12}, {100, 12}});          // Capped then terminated.
}

TEST(RenderOutputs, ViewerSortsByCameraDistanceAndReportsAxialDepth) {
    zsplat::CameraPose pose;
    pose.translation[0] = 4;
    const zsplat::PinholeCamera camera({33, 17, 8, 8, 16.5F, 8.5F}, pose);
    // Camera distances 5, 5, 4. The two tied splats retain input order.
    CloudSpec spec;
    append_splat(spec, {-4, 0, 5}, 5, {0, 0, 1});
    append_splat(spec, {0, 0, 3}, 5, {1, 0, 0});
    append_splat(spec, {-4, 0, 4}, 5, {0, 1, 0});
    const auto cloud = make_cloud(spec, {0, 2, 0});
    zsplat::RenderRequest request;
    request.rgb = request.alpha = request.accumulated_depth =
        request.expected_depth = request.median_depth = true;
    constexpr int pixels = 33 * 17;
    constexpr int center = pixels / 2;
    const auto training = zsplat::render_outputs(cloud, camera, {}, request);
    EXPECT_EQ(elem_f(training.median_depth, center), 3);

    request.profile = zsplat::RasterProfile::ViewerGeometry;
    const auto maps = zsplat::render_outputs(cloud, camera, {}, request);
    const double variance = std::pow(8.0 * 5 / 3, 2) * (1 + 16.0 / 9) + 0.3;
    const double red = 0.25 *
                       std::exp(-0.5 * std::pow(8.0 * 4 / 3, 2) / variance) /
                       (1 + std::exp(-2.0));
    const double depth = 0.5 * 4 + 0.25 * 5 + red * 3;
    expect_near(elem_f(maps.rgb, center), red);
    expect_near(elem_f(maps.rgb, pixels + center), 0.5);
    expect_near(elem_f(maps.rgb, 2 * pixels + center), 0.25);
    expect_near(elem_f(maps.alpha, center), 0.75 + red);
    expect_near(elem_f(maps.accumulated_depth, center), depth);
    expect_near(elem_f(maps.expected_depth, center), depth / (0.75 + red));
    EXPECT_EQ(elem_f(maps.median_depth, center), 4);

    zsplat::RenderRequest rgb_only;
    rgb_only.profile = zsplat::RasterProfile::ViewerGeometry;
    rgb_only.rgb = true;
    const auto color = zsplat::render_outputs(cloud, camera, {}, rgb_only);
    EXPECT_FALSE(color.alpha.defined());
    EXPECT_EQ((maps.rgb - color.rgb).abs().max().item<float>(), 0);

    zsplat::RenderOptions options;
    options.two_stage_tile_sort = false;
    const auto packed = zsplat::render_outputs(cloud, camera, options, request);
    for (auto field : {&zsplat::RenderOutputs::rgb,
                       &zsplat::RenderOutputs::alpha,
                       &zsplat::RenderOutputs::accumulated_depth,
                       &zsplat::RenderOutputs::expected_depth,
                       &zsplat::RenderOutputs::median_depth}) {
        EXPECT_EQ((maps.*field - packed.*field).abs().max().item<float>(), 0);
    }
}

TEST(RenderOutputs, ViewerIncludesSaturatingTermOnlyInDepthSums) {
    const zsplat::PinholeCamera camera({1, 1, 8, 8, 0.5F, 0.5F}, {});
    CloudSpec spec;
    append_splat(spec, {0, 0, 1}, 1, {1, 0, 0});
    append_splat(spec, {0, 0, 8}, 1, {0, 1, 0});
    append_splat(spec, {0, 0, 1000}, 1, {0, 0, 1});
    const auto cloud = make_cloud(spec, {3, 12, 12});
    zsplat::RenderRequest request;
    request.profile = zsplat::RasterProfile::ViewerGeometry;
    request.rgb = request.alpha = request.accumulated_depth =
        request.expected_depth = true;
    zsplat::RenderOptions options;
    options.background = {0, 0, 1};
    const auto maps = zsplat::render_outputs(cloud, camera, options, request);
    const double first = 1 / (1 + std::exp(-3.0));
    const double last = (1 - first) * 0.999;
    const double depth = first + 8 * last;
    expect_near(elem_f(maps.rgb, 0), first);
    expect_near(elem_f(maps.rgb, 1), 0);
    expect_near(elem_f(maps.rgb, 2), 1 - first);
    expect_near(elem_f(maps.alpha, 0), first);
    expect_near(elem_f(maps.accumulated_depth, 0), depth);
    EXPECT_NEAR(elem_f(maps.expected_depth, 0), depth / (first + last), 1e-6);
}

TEST(RenderOutputs, ViewerCapsLargeSplatsAndKeepsFaintTailsAcrossTiles) {
    const zsplat::PinholeCamera camera({515, 5, 16, 16, 0.5F, 2.5F}, {});
    const auto cloud = make_cloud(
        single_gaussian({0, 0, 2}, {30, -2, -2}, {1, 0, 0, 0}, 0), {12});
    zsplat::RenderRequest request;
    request.profile = zsplat::RasterProfile::ViewerGeometry;
    request.alpha = true;
    const double opacity = 1 / (1 + std::exp(-12.0));
    const double cap = 512.5 * 512.5 / (2 * std::log(opacity * 510));
    for (int mode : {0, 1, 2}) {
        SCOPED_TRACE(mode);
        zsplat::RenderOptions options;
        options.tight_tile_culling = mode != 0;
        options.stop_the_pop_binning = mode == 2;
        const auto maps =
            zsplat::render_outputs(cloud, camera, options, request);
        const int center = 2 * 515;
        expect_near(elem_f(maps.alpha, center), 0.999);
        for (int x : {256, 512}) {
            expect_near(elem_f(maps.alpha, center + x),
                        opacity * std::exp(-0.5 * x * x / cap));
        }
        EXPECT_EQ(elem_f(maps.alpha, center + 513), 0);
        const double minor = 64 * std::exp(-4.0) + 0.3;
        expect_near(elem_f(maps.alpha, center + 515),
                    opacity * std::exp(-0.5 / minor));
    }
}

TEST(RenderOutputs, ViewerOffsetsJacobianLimitsAndCompensatesMip) {
    const zsplat::PinholeCamera camera({32, 7, 16, 16, 0.5F, 3.5F}, {});
    // Center at x=37.5, within the 20% margin but outside the Jacobian clamp.
    const auto cloud = make_cloud(
        single_gaussian({4.625F, 0, 2},
                        {std::log(0.125F), std::log(0.0625F), std::log(0.5F)},
                        {1, 0, 0, 0},
                        0));
    zsplat::RenderRequest request;
    request.profile = zsplat::RasterProfile::ViewerGeometry;
    request.alpha = true;
    const double ratio = (16 - 0.5 + 1.3 * 16) / 16;
    const double xx = 1 + 16 * ratio * ratio;
    const double yy = 0.25;
    for (float mip : {0.0F, 0.5F}) {
        SCOPED_TRACE(mip);
        zsplat::RenderOptions options;
        options.mip_variance = mip;
        const auto maps =
            zsplat::render_outputs(cloud, camera, options, request);
        const double blur = mip > 0 ? mip : 0.3;
        const double gain =
            mip > 0 ? std::sqrt(xx * yy / ((xx + blur) * (yy + blur))) : 1;
        expect_near(elem_f(maps.alpha, 3 * 32 + 31),
                    0.5 * gain * std::exp(-18 / (xx + blur)));
    }
}

TEST(RenderOutputs, ViewerClipsAgainstPlanesAndPaddedFrustum) {
    const zsplat::PinholeCamera camera({20, 5, 8, 8, 10, 2.5F}, {});
    zsplat::RenderRequest request;
    request.profile = zsplat::RasterProfile::ViewerGeometry;
    request.expected_depth = true;
    request.near_plane = 0.0625F;
    request.far_plane = 2;
    auto check = [&](float x, float z, float expected) {
        CloudSpec spec;
        append_splat(spec, {x, 0, z}, 10, {1, 0, 0});
        const auto maps =
            zsplat::render_outputs(make_cloud(spec), camera, {}, request);
        expect_near(elem_f(maps.expected_depth, 50), expected);
    };
    check(0, 0.0625F, 0);
    check(0, 0.125F, 0.125F);
    check(0, 2, 2);
    check(0, 3, 0);
    check(-3.5F, 2, 2);  // x = -4 is included.
    check(-3.75F, 2, 0);
    check(3.5F, 2, 0);  // x = 24 is excluded.
    request.far_plane = 0;
    check(0, 3, 3);
}

TEST(RenderOutputs, RejectsInvalidProfileAndClippingPlanes) {
    const zsplat::PinholeCamera camera({1, 1, 8, 8, 0.5F, 0.5F}, {});
    const auto cloud = make_cloud({});
    zsplat::RenderRequest request;
    request.alpha = true;
    auto reject = [&](float near_plane, float far_plane) {
        request.near_plane = near_plane;
        request.far_plane = far_plane;
        EXPECT_THROW(zsplat::render_outputs(cloud, camera, {}, request),
                     std::runtime_error);
    };
    request.profile = static_cast<zsplat::RasterProfile>(42);
    reject(0.2F, 0);
    request.profile = zsplat::RasterProfile::ViewerGeometry;
    reject(-1, 0);
    reject(0, -1);
    reject(1, 1);
    reject(2, 1);
    reject(std::numeric_limits<float>::quiet_NaN(), 0);
    reject(0, std::numeric_limits<float>::infinity());
}

TEST(RenderOutputs, CanRequestEachDepthIndependently) {
    const zsplat::PinholeCamera camera({1, 1, 16, 16, 0.5F, 0.5F}, {});
    CloudSpec spec;
    append_splat(spec, {0, 0, 2}, 0.125F, {1, 0, 0});
    append_splat(spec, {0, 0, 5}, 0.125F, {0, 1, 0});
    const auto cloud = make_cloud(spec);
    for (int mask = 1; mask < 8; ++mask) {
        SCOPED_TRACE(mask);
        zsplat::RenderRequest request;
        request.accumulated_depth = (mask & 1) != 0;
        request.expected_depth = (mask & 2) != 0;
        request.median_depth = (mask & 4) != 0;
        const auto maps = zsplat::render_outputs(cloud, camera, {}, request);
        EXPECT_FALSE(maps.rgb.defined());
        EXPECT_FALSE(maps.alpha.defined());
        auto check = [](const zt::Tensor& map, bool enabled, double value) {
            ASSERT_EQ(map.defined(), enabled);
            if (enabled) expect_near(elem_f(map, 0), value);
        };
        check(maps.accumulated_depth, request.accumulated_depth, 2.25);
        check(maps.expected_depth, request.expected_depth, 3);
        check(maps.median_depth, request.median_depth, 2);
    }
}

TEST(RenderOutputs, NormalsUseExpectedDepthAndHideUnrequestedMaps) {
    const zsplat::PinholeCamera camera({17, 5, 16, 16, 8.5F, 2.5F}, {});
    CloudSpec spec;
    append_splat(spec, {0, 0, 2}, 0.5F, {1, 0, 0});
    // Opacity is below the median threshold throughout the image.
    const auto cloud = make_cloud(spec, {-1});
    for (auto profile : {zsplat::RasterProfile::Training,
                         zsplat::RasterProfile::ViewerGeometry}) {
        zsplat::RenderRequest request;
        request.profile = profile;
        request.depth_normal = true;
        const auto only = zsplat::render_outputs(cloud, camera, {}, request);
        EXPECT_FALSE(only.rgb.defined());
        EXPECT_FALSE(only.accumulated_depth.defined());
        EXPECT_FALSE(only.expected_depth.defined());
        EXPECT_FALSE(only.median_depth.defined());
        EXPECT_FALSE(only.alpha.defined());
        EXPECT_NEAR(
            elem_f(only.depth_normal, 2 * 17 * 5 + 2 * 17 + 8), -1, 1e-5);
        request.median_depth = true;
        for (int mask = 1; mask <= 3; ++mask) {
            request.alpha = (mask & 1) != 0;
            request.expected_depth = (mask & 2) != 0;
            const auto maps =
                zsplat::render_outputs(cloud, camera, {}, request);
            EXPECT_EQ(maps.alpha.defined(), request.alpha);
            EXPECT_EQ(maps.expected_depth.defined(), request.expected_depth);
            EXPECT_EQ(maps.median_depth.max().item<float>(), 0);
            EXPECT_NE(only.depth_normal.data_ptr(),
                      maps.depth_normal.data_ptr());
            EXPECT_EQ((only.depth_normal - maps.depth_normal)
                          .abs()
                          .max()
                          .item<float>(),
                      0);
            if (request.alpha && request.expected_depth) {
                const auto reconstructed = zsplat::normals_from_depth(
                    maps.expected_depth, maps.alpha, camera.intrinsics());
                EXPECT_EQ((reconstructed - maps.depth_normal)
                              .abs()
                              .max()
                              .item<float>(),
                          0);
            }
        }
    }
}

TEST(DepthNormals, ReconstructsOffCenterTiltedPlaneAndEncodesViewerAxes) {
    const zsplat::PinholeIntrinsics k{7, 5, 19, 26, 1.25F, 3.75F};
    // Intersect each pixel ray with Z = 2 + 0.3 X - 0.4 Y.
    std::vector<float> z;
    for (int x = 0; x < 7; ++x) {
        for (int y = 0; y < 5; ++y) {
            z.push_back(
                2 / (1 - 0.3F * (static_cast<float>(x) + 0.5F - k.cx) / k.fx +
                     0.4F * (static_cast<float>(y) + 0.5F - k.cy) / k.fy));
        }
    }
    const auto depth = to_cuda(z, {1, 7, 5}).transpose(1, 2);
    const auto normals =
        zsplat::normals_from_depth(depth, zt::ones_like(depth), k);
    const std::array<float, 3> background{0.1F, 0.2F, 0.3F};
    const auto rgb = zsplat::visualize_normals(normals, background);
    EXPECT_NE(normals.data_ptr(), rgb.data_ptr());
    const std::array<double, 3> axis{0.3, -0.4, -1};
    for (const auto& map : {normals, rgb}) {
        EXPECT_EQ(map.device(), depth.device());
        EXPECT_EQ(map.scalar_type(), zt::kFloat);
        EXPECT_TRUE(map.is_contiguous());
        ASSERT_EQ(map.sizes(), (zt::IntArrayRef{3, 5, 7}));
    }
    const auto n = normals.cpu();
    const auto color = rgb.cpu();
    for (int c = 0; c < 3; ++c) {
        const double value = axis[c] / std::sqrt(1.25);
        for (int i = 0; i < 35; ++i) {
            const bool border = i < 7 || i >= 28 || i % 7 == 0 || i % 7 == 6;
            EXPECT_NEAR(elem_f(n, c * 35 + i), border ? 0 : value, 1e-5);
            EXPECT_NEAR(
                elem_f(color, c * 35 + i),
                border ? background[c] : 0.5 + (c == 0 ? 0.5 : -0.5) * value,
                1e-5);
        }
    }
}

TEST(DepthNormals, RequiresContinuousCoveredCenterAndFourNeighbors) {
    const zsplat::PinholeIntrinsics k{3, 3, 10, 10, 1.5F, 1.5F};
    auto sample = [&](int i, float depth, float coverage) {
        std::vector<float> z(9, 20), alpha(9, 1);
        z[i] = depth;
        alpha[i] = coverage;
        return zsplat::normals_from_depth(
            to_cuda(z, {1, 3, 3}), to_cuda(alpha, {1, 3, 3}), k);
    };
    // Missing diagonals are immaterial. Exactly 5% and 2% are inclusive.
    EXPECT_FLOAT_EQ(elem_f(sample(0, 0, 0), 22), -1);
    EXPECT_LT(elem_f(sample(5, 21, 0.02F), 22), -0.9F);
    for (int i : {1, 3, 4, 5, 7}) {
        SCOPED_TRACE(i);
        EXPECT_EQ(sample(i, 0, 1).abs().max().item<float>(), 0);
        EXPECT_EQ(sample(i, 20, 0.019F).abs().max().item<float>(), 0);
        EXPECT_EQ(sample(i, 18.99F, 1).abs().max().item<float>(), 0);
    }
    EXPECT_EQ(sample(4, std::numeric_limits<float>::quiet_NaN(), 1)
                  .abs()
                  .max()
                  .item<float>(),
              0);
}

TEST(DepthDisplay, MatchesViewerTransferFunctionsAndCoverage) {
    zsplat::DepthDisplayOptions options;
    options.depth_min = 1;
    options.depth_max = 1.5F;
    options.colormap = zsplat::DepthPalette::Gray;
    options.background = {0.2F, 0.4F, 0.6F};
    const auto depth = to_cuda({0.5F, 1.125F, 2, 1, 1}, {1, 1, 5});
    const auto alpha = to_cuda({1, 1, 1, 0.02F, 0.195F}, {1, 1, 5});
    const auto gray = zsplat::visualize_depth(depth, alpha, options);
    ASSERT_EQ(gray.sizes(), (zt::IntArrayRef{3, 1, 5}));
    EXPECT_EQ(gray.device(), depth.device());
    EXPECT_TRUE(gray.is_contiguous());
    EXPECT_EQ(gray.scalar_type(), zt::kFloat);
    for (int c = 0; c < 3; ++c) {
        const float bg = options.background[c];
        EXPECT_NEAR(elem_f(gray, c * 5), 1, 1e-6);
        EXPECT_NEAR(elem_f(gray, c * 5 + 1), 0.84375, 1e-6);
        EXPECT_NEAR(elem_f(gray, c * 5 + 2), 0, 1e-6);
        EXPECT_NEAR(elem_f(gray, c * 5 + 3), bg, 1e-6);
        EXPECT_NEAR(elem_f(gray, c * 5 + 4), bg + (1 - bg) * 0.15625, 1e-6);
    }
    const auto z = to_cuda({1, 5, 25}, {1, 1, 3});
    const auto opaque = zt::ones_like(z);
    // Ratio halfway between 1.75 and 24 gives equal linear and log weights.
    options.depth_max = 12.875F;
    options.colormap = zsplat::DepthPalette::Palette;
    const auto palette = zsplat::visualize_depth(z, opaque, options);
    auto smooth = [](double t) { return t * t * (3 - 2 * t); };
    const double proximity =
        1 - smooth(0.5 * (4 / 11.875 + std::log(5) / std::log(12.875)));
    const double weight = smooth((proximity - 0.43) / 0.24);
    EXPECT_NEAR(elem_f(palette, 1), 0.36 * weight, 1e-5);
    EXPECT_NEAR(elem_f(palette, 4), 0.5 + 0.235 * weight, 1e-5);
    EXPECT_NEAR(elem_f(palette, 7), 0.65 - 0.24 * weight, 1e-5);
    options.depth_max = 25;
    options.colormap = zsplat::DepthPalette::Turbo;
    const auto turbo = zsplat::visualize_depth(z, opaque, options);
    // Geometric midpoint maps to the middle Turbo stop in log mode.
    EXPECT_NEAR(elem_f(turbo, 0), 48 / 255.0, 1e-5);
    EXPECT_NEAR(elem_f(turbo, 4), 252 / 255.0, 1e-5);
    EXPECT_NEAR(elem_f(turbo, 8), 3 / 255.0, 1e-5);
}

TEST(DepthDisplay, AutoRangeIgnoresInvalidPixelsAndCentersFlatPlanes) {
    zsplat::DepthDisplayOptions options;
    options.auto_range = true;
    options.colormap = zsplat::DepthPalette::Gray;
    options.background = {0.25F, 0.5F, 0.75F};
    const auto z = to_cuda(
        {0, 1, 2, 4, 1e9F, std::numeric_limits<float>::quiet_NaN()}, {1, 1, 6});
    const auto alpha = to_cuda({1, 0.01F, 1, 1, 1, 1}, {1, 1, 6});
    const auto rgb = zsplat::visualize_depth(z, alpha, options);
    for (int i : {0, 1, 4, 5}) EXPECT_FLOAT_EQ(elem_f(rgb, i), 0.25F);
    EXPECT_FLOAT_EQ(elem_f(rgb, 2), 1);
    EXPECT_FLOAT_EQ(elem_f(rgb, 3), 0);
    const auto flat = to_cuda({2, 2.00001F}, {1, 1, 2});
    const auto mid =
        zsplat::visualize_depth(flat, zt::ones_like(flat), options);
    EXPECT_FLOAT_EQ(elem_f(mid, 0), 0.5F);
    EXPECT_FLOAT_EQ(elem_f(mid, 1), 0.5F);
}

TEST(DepthDisplay, RejectsInvalidMapsCameraAndDisplayOptions) {
    const auto z = to_cuda(std::vector<float>(9, 1), {1, 3, 3});
    const auto wrong_type = zt::zeros(z.sizes(), z.options().dtype(zt::kInt));
    zsplat::PinholeIntrinsics k{3, 3, 10, 10, 1.5F, 1.5F};
    for (const auto& bad :
         {zt::Tensor{}, z.cpu(), z[0], wrong_type, to_cuda({1}, {1, 1, 1})}) {
        EXPECT_THROW(zsplat::normals_from_depth(z, bad, k), std::runtime_error);
        EXPECT_THROW(zsplat::visualize_depth(bad, z), std::runtime_error);
    }
    EXPECT_THROW(zsplat::visualize_normals(z), std::runtime_error);
    k.width = 4;
    EXPECT_THROW(zsplat::normals_from_depth(z, z, k), std::runtime_error);
    k.width = 3;
    k.fx = 0;
    EXPECT_THROW(zsplat::normals_from_depth(z, z, k), std::runtime_error);
    zsplat::DepthDisplayOptions options;
    options.depth_max = 0;
    EXPECT_THROW(zsplat::visualize_depth(z, z, options), std::runtime_error);
    options.depth_max = 5;
    options.colormap = static_cast<zsplat::DepthPalette>(99);
    EXPECT_THROW(zsplat::visualize_depth(z, z, options), std::runtime_error);
    options.colormap = zsplat::DepthPalette::Gray;
    options.background[0] = std::numeric_limits<float>::infinity();
    EXPECT_THROW(zsplat::visualize_depth(z, z, options), std::runtime_error);
}

TEST(RasterRender, BlendsInDepthOrderAtPixelCenters) {
    constexpr int64_t width = 17;
    constexpr int64_t height = 19;
    constexpr int64_t plane = width * height;
    constexpr int64_t center = 7 * width + 8;
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{width, height, 16.0F, 16.0F, 8.5F, 7.5F},
        zsplat::CameraPose{});
    zsplat::RenderOptions options;
    options.background = {0.2F, 0.4F, 0.8F};
    zsplat::RenderContext context;
    zt::Tensor image;
    for (bool swap_depths : {false, true}) {
        CloudSpec spec{};
        append_splat(
            spec, {0, 0, swap_depths ? 4.0F : 2.0F}, 0.125F, {1, 0, 0});
        append_splat(
            spec, {0, 0, swap_depths ? 2.0F : 4.0F}, 0.125F, {0, 1, 0});
        zsplat::render(make_cloud(spec), camera, options, context, image);
        ASSERT_EQ(image.dim(), 3);
        EXPECT_EQ(image.size(0), 3);
        EXPECT_EQ(image.size(1), height);
        EXPECT_EQ(image.size(2), width);
        EXPECT_EQ(image.scalar_type(), zt::kFloat);
        EXPECT_TRUE(image.is_cuda());
        const zt::Tensor host_image = image.cpu();
        const float* rgb = host_image.data_ptr<float>();
        expect_near(rgb[center], (swap_depths ? 0.25 : 0.5) + 0.05);
        expect_near(rgb[plane + center], (swap_depths ? 0.5 : 0.25) + 0.1);
        expect_near(rgb[2 * plane + center], 0.2);
        EXPECT_FLOAT_EQ(elem_f(context.final_T, center), 0.25F);
        EXPECT_EQ(elem_i(context.n_contrib, center), 2);
        for (int ch = 0; ch < 3; ++ch) {
            EXPECT_FLOAT_EQ(rgb[(ch + 1) * plane - 1], options.background[ch]);
        }
        EXPECT_EQ(elem_i(context.n_contrib, plane - 1), 0);
    }
}

TEST(RasterRender, AppliesAlphaThresholdsAndRecordsLastBlendedPosition) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{1, 1, 16.0F, 16.0F, 0.5F, 0.5F},
        zsplat::CameraPose{});
    CloudSpec spec{};
    append_splat(spec, {0, 0, 1}, 0.125F, {0, 0, 1});
    append_splat(spec, {0, 0, 2}, 0.125F, {1, 0, 0});
    append_splat(spec, {0, 0, 3}, 0.125F, {0, 1, 0});
    append_splat(spec, {0, 0, 4}, 0.125F, {0, 0, 1});
    zsplat::RenderOptions options;
    options.tight_tile_culling = false;
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(make_cloud(spec, {-10.0F, 10.0F, std::log(49.0F), 10.0F}),
                   camera,
                   options,
                   context,
                   image);
    const zt::Tensor host_image = image.cpu();
    expect_near(host_image.data_ptr<float>()[0], 0.99);
    expect_near(host_image.data_ptr<float>()[1], 0.0098);
    EXPECT_NEAR(host_image.data_ptr<float>()[2], 0.0, 1e-6);
    EXPECT_NEAR(elem_f(context.final_T, 0), 0.0002, 1e-7);
    EXPECT_EQ(elem_i(context.n_contrib, 0), 3);
}

TEST(RasterRender, PreservesEqualDepthOrderAcrossSharedMemoryBatches) {
    constexpr int count = 257;
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{1, 1, 16.0F, 16.0F, 0.5F, 0.5F},
        zsplat::CameraPose{});
    CloudSpec spec{};
    for (int i = 0; i < count - 1; ++i) {
        append_splat(spec, {0, 0, 2}, 0.125F, {1, 0, 0});
    }
    append_splat(spec, {0, 0, 2}, 0.125F, {0, 1, 0});
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(
        make_cloud(spec, std::vector<float>(count, -std::log(199.0F))),
        camera,
        {},
        context,
        image);
    const double remaining = std::pow(0.995, count - 1);
    const zt::Tensor host_image = image.cpu();
    expect_near(host_image.data_ptr<float>()[0], 1.0 - remaining);
    expect_near(host_image.data_ptr<float>()[1], 0.005 * remaining);
    expect_near(elem_f(context.final_T, 0), 0.995 * remaining);
    EXPECT_EQ(elem_i(context.n_contrib, 0), count);
    EXPECT_EQ(elem_i(context.point_list, count - 1), count - 1);

    zsplat::RenderGradients grads;
    zsplat::raster_backward(context, to_cuda({1, 1, 0}, {3, 1, 1}), grads);
    const auto dc = grads.sh_dc.cpu();
    expect_near(dc.data_ptr<float>()[0], 0.005 * kShC0);
    expect_near(dc.data_ptr<float>()[3 * (count - 1) + 1],
                0.005 * remaining * kShC0);
}

TEST(RasterRender, FillsBackgroundForEmptyAndFullyCulledClouds) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{17, 5, 16.0F, 16.0F, 0.5F, 0.5F},
        zsplat::CameraPose{});
    zsplat::RenderOptions options;
    options.background = {0.125F, 0.25F, 0.75F};
    zsplat::RenderContext context;
    zt::Tensor image;
    CloudSpec spec{};
    for (int count : {0, 1}) {
        if (count != 0) {
            append_splat(spec, {0, 0, -1}, 0.125F, {1, 0, 0});
        }
        zsplat::render(make_cloud(spec), camera, options, context, image);
        EXPECT_EQ(context.point_offsets.numel(), count);
        EXPECT_EQ(context.point_list.numel(), 0);
        const zt::Tensor host_image = image.cpu();
        const zt::Tensor host_T = context.final_T.cpu();
        const zt::Tensor host_contrib = context.n_contrib.cpu();
        constexpr int plane = 17 * 5;
        for (int i = 0; i < plane; ++i) {
            EXPECT_FLOAT_EQ(host_T.data_ptr<float>()[i], 1.0F);
            EXPECT_EQ(host_contrib.data_ptr<int>()[i], 0);
            for (int ch = 0; ch < 3; ++ch) {
                EXPECT_FLOAT_EQ(host_image.data_ptr<float>()[ch * plane + i],
                                options.background[ch]);
            }
        }
    }
}

void check_tile_gradients(bool balanced) {
    constexpr int width = 141;
    constexpr int height = 119;
    const zsplat::PinholeCamera camera(
        {width, height, 105.0F, 95.0F, 70.5F, 57.5F}, {});
    // Two elongated equal-depth ellipses exercise both scan directions.
    // A third clips the image edge, and the fourth is below the alpha cutoff.
    const CloudSpec spec{
        {0, 0, 2, 0, 0, 2, -1.1F, 0.6F, 2.3F, 0, 0, 1},
        {0, -2.5F, -3, -2.6F, 0, -3, -0.3F, -2.7F, -3, -1, -1, -1},
        {1, 0, 0, 0.2F, 1, 0, 0, -0.2F, 1, 0, 0, 0.45F, 1, 0, 0, 0},
        {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1},
        std::vector<float>(36, 0.08F),
        1};
    const auto cloud = make_cloud(spec, {3.5F, 2.5F, 0.0F, -10.0F});
    zsplat::RenderOptions options;
    options.stop_the_pop_binning = balanced;
    options.background = {0.1F, 0.25F, 0.4F};
    zsplat::RenderContext reference;
    zsplat::RenderContext tight;
    zt::Tensor reference_image;
    zt::Tensor tight_image;
    auto reference_options = options;
    reference_options.tight_tile_culling = false;
    reference_options.stop_the_pop_binning = false;
    zsplat::render(
        cloud, camera, reference_options, reference, reference_image);
    zsplat::render(cloud, camera, options, tight, tight_image);
    EXPECT_LT(tight.point_list.numel(), reference.point_list.numel());
    EXPECT_GT(tight.point_list.numel(), 0);
    EXPECT_EQ(tight.tiles_touched.cpu().data_ptr<int64_t>()[3], 0);
    EXPECT_EQ(elem_i(tight.radii, 3), elem_i(reference.radii, 3));

    const auto compare = [](const zt::Tensor& reference_tensor,
                            const zt::Tensor& tight_tensor,
                            float tolerance) {
        const auto expected = reference_tensor.cpu();
        const auto actual = tight_tensor.cpu();
        ASSERT_EQ(expected.numel(), actual.numel());
        for (int64_t i = 0; i < expected.numel(); ++i) {
            const float value = expected.data_ptr<float>()[i];
            ASSERT_NEAR(value,
                        actual.data_ptr<float>()[i],
                        tolerance * (1.0F + std::abs(value)))
                << i;
        }
    };
    compare(reference_image, tight_image, 0);
    compare(reference.final_T, tight.final_T, 0);

    // Seed pixels in distinct tiles to exercise replay without summing
    // thousands of near-cancelling atomic contributions.
    std::vector<float> pixel_grad(3 * width * height);
    for (int y = 7; y < height; y += 19) {
        for (int x = 3; x < width; x += 17) {
            pixel_grad[y * width + x] = 0.25F;
            pixel_grad[width * height + y * width + x] = 0.5F;
        }
    }
    const auto upstream = to_cuda(pixel_grad, {3, height, width});
    zsplat::RenderGradients expected;
    zsplat::RenderGradients actual;
    zsplat::raster_backward(reference, upstream, expected);
    zsplat::raster_backward(tight, upstream, actual);
    constexpr float tolerance = 1e-4F;
    compare(expected.means, actual.means, tolerance);
    compare(expected.log_scales, actual.log_scales, tolerance);
    compare(expected.rotations, actual.rotations, tolerance);
    compare(expected.opacity_logits, actual.opacity_logits, tolerance);
    compare(expected.sh_dc, actual.sh_dc, tolerance);
    compare(expected.sh_rest, actual.sh_rest, tolerance);
    compare(expected.means2D, actual.means2D, tolerance);
}

TEST(RasterRender, TightTilesPreservePixelsAndGradients) {
    check_tile_gradients(false);
}

TEST(RasterRender, StopThePopBinningPreservesPixelsAndGradients) {
    check_tile_gradients(true);
}

TEST(RasterRender, StopThePopCullsBetweenPixelCenters) {
    // The horizontal support ends just beyond x=16, before x=16.5.
    const zsplat::PinholeCamera camera({32, 16, 16, 16, 14.3F, 8.F}, {});
    const auto cloud =
        make_cloud(single_gaussian({0, 0, 2}, {-8, -8, -8}, {1, 0, 0, 0}, 0));
    zsplat::RenderContext reference, balanced;
    zsplat::RenderOptions options;
    zt::Tensor a, b;
    EXPECT_TRUE(options.stop_the_pop_binning);
    options.stop_the_pop_binning = false;
    zsplat::render(cloud, camera, options, reference, a);
    options.stop_the_pop_binning = true;
    zsplat::render(cloud, camera, options, balanced, b);
    EXPECT_EQ(reference.point_list.numel(), 2);
    EXPECT_EQ(balanced.point_list.numel(), 1);
    EXPECT_EQ((a - b).abs().max().item<float>(), 0);
}

TEST(RasterRender, StopThePopSharesLargeAndThinFootprintsAcrossPartialWarps) {
    // More than 32 strips for the full ellipses, one long span for the
    // narrow one. The last warp has a single visible equal-depth owner.
    const zsplat::PinholeCamera camera({1101, 559, 512, 512, 550.5F, 279.5F},
                                       {});
    CloudSpec spec;
    for (int i = 0; i < 33; ++i) {
        spec.means.insert(spec.means.end(), {0, 0, 2});
        spec.log_scales.insert(spec.log_scales.end(),
                               {i == 0 || i == 1 || i == 32 ? 0.F : -5.F,
                                i == 0 || i == 32 ? 0.F : -8.F,
                                -5.F});
        spec.rotations.insert(spec.rotations.end(), {1, 0, 0, 0});
        spec.sh_dc.insert(spec.sh_dc.end(), {0.02F * i, 0.1F, -0.01F * i});
    }
    const auto cloud = make_cloud(spec);
    for (bool staged : {false, true}) {
        zsplat::RenderContext reference, balanced;
        zsplat::RenderOptions options;
        options.stop_the_pop_binning = false;
        options.two_stage_tile_sort = staged;
        options.mip_variance = staged ? 0.1F : 0;
        zt::Tensor a, b;
        zsplat::render(cloud, camera, options, reference, a);
        options.stop_the_pop_binning = true;
        zsplat::render(cloud, camera, options, balanced, b);
        EXPECT_EQ((a - b).abs().max().item<float>(), 0);
        EXPECT_EQ(
            (reference.final_T - balanced.final_T).abs().max().item<float>(),
            0);
        const auto counts = balanced.tiles_touched.cpu();
        EXPECT_GT(counts.data_ptr<int64_t>()[0], 2000);
        EXPECT_GE(counts.data_ptr<int64_t>()[1], 64);
        const auto ids = balanced.point_list.cpu();
        const auto ranges = balanced.tile_ranges.cpu();
        const auto* indices = ids.data_ptr<int>();
        const auto* bounds = ranges.data_ptr<int>();
        for (int64_t j = 0; j < ranges.numel(); j += 2) {
            ASSERT_GE(bounds[j], 0);
            ASSERT_LE(bounds[j + 1], ids.numel());
            ASSERT_LT(bounds[j], bounds[j + 1]);
            EXPECT_EQ(indices[bounds[j]], 0);
            EXPECT_EQ(indices[bounds[j + 1] - 1], 32);
            for (int k = bounds[j] + 1; k < bounds[j + 1]; ++k)
                ASSERT_LT(indices[k - 1], indices[k]);
        }
    }
}

void check_backward_replay(zsplat::RenderContext& context) {
    const auto width = context.camera.width;
    const auto height = context.camera.height;
    std::vector<float> seed(3 * width * height);
    for (size_t i = 0; i < seed.size(); ++i) {
        seed[i] = 0.01F * (static_cast<int>(i % 13) - 6);
    }
    const auto upstream = to_cuda(seed, {3, height, width});
    for (const bool collect : {false, true}) {
        SCOPED_TRACE(collect);
        zt::Tensor maps;
        if (collect) {
            std::vector<float> weights(size_t{2} * height * width);
            for (size_t i = 0; i < weights.size(); ++i) {
                weights[i] = static_cast<float>(i % 17) / 16.F;
            }
            maps = to_cuda(weights, {2, height, width});
        }
        zsplat::RenderGradients baseline;
        context.options.warp_reduce_gradients = false;
        context.options.split_backward_tiles = false;
        zsplat::raster_backward(context, upstream, baseline, collect, maps);
        for (unsigned mode : {1U, 2U, 3U}) {
            SCOPED_TRACE(mode);
            context.options.warp_reduce_gradients = (mode & 1U) != 0;
            context.options.split_backward_tiles = (mode & 2U) != 0;
            zsplat::RenderGradients result;
            zsplat::raster_backward(context, upstream, result, collect, maps);
            for (auto field : {
                     &zsplat::RenderGradients::means,
                     &zsplat::RenderGradients::means2D,
                     &zsplat::RenderGradients::log_scales,
                     &zsplat::RenderGradients::rotations,
                     &zsplat::RenderGradients::opacity_logits,
                     &zsplat::RenderGradients::sh_dc,
                     &zsplat::RenderGradients::sh_rest,
                     &zsplat::RenderGradients::density_scores,
                     &zsplat::RenderGradients::density_stats,
                 }) {
                if (!collect &&
                    (field == &zsplat::RenderGradients::density_scores ||
                     field == &zsplat::RenderGradients::density_stats)) {
                    EXPECT_FALSE((result.*field).defined());
                    continue;
                }
                const auto expected = (baseline.*field).cpu();
                const auto actual = (result.*field).cpu();
                for (int64_t i = 0; i < expected.numel(); ++i) {
                    const float value = expected.data_ptr<float>()[i];
                    ASSERT_NEAR(value,
                                actual.data_ptr<float>()[i],
                                1e-5F + (1e-4F * std::abs(value)))
                        << i;
                }
            }
        }
    }
}

void check_training_replay(const zsplat::GaussianCloud& cloud,
                           const zsplat::PinholeCamera& camera,
                           const zsplat::RenderOptions& options,
                           const zsplat::RenderContext& reference,
                           const zt::Tensor& image) {
    zsplat::RenderContext training;
    zt::Tensor result;
    zsplat::RasterForward::run(cloud,
                               camera,
                               options,
                               training,
                               result,
                               zsplat::RasterForward::Storage::Borrow);
    EXPECT_EQ((image - result).abs().max().item<float>(), 0.F);
    EXPECT_EQ((reference.final_T - training.final_T).abs().max().item<float>(),
              0.F);
    EXPECT_EQ(
        (reference.n_contrib - training.n_contrib).abs().max().item<int>(), 0);
    for (auto field : {
             &zsplat::RenderContext::point_list,
             &zsplat::RenderContext::tile_ranges,
         }) {
        const auto expected = (reference.*field).cpu();
        const auto actual = (training.*field).cpu();
        ASSERT_EQ(expected.sizes(), actual.sizes());
        EXPECT_TRUE(std::equal(expected.data_ptr<int>(),
                               expected.data_ptr<int>() + expected.numel(),
                               actual.data_ptr<int>()));
    }
    check_backward_replay(training);
}

TEST(RasterRender, TrainingMatchesPackedOrderAcrossSubtileEdges) {
    // The center lies at the first pixel of a tile and an 8x4 replay group.
    // The last tile column is empty and the last row is only five pixels high.
    constexpr int width = 35;
    const zsplat::PinholeCamera camera({width, 21, 16, 16, 16.5F, 8.5F}, {});
    CloudSpec spec{};
    append_splat(spec, {0, 0, 4}, .25F, {1, 0, 1});
    append_splat(spec, {0, 0, 2}, .25F, {0, 0, 1});
    append_splat(spec, {0, 0, 2}, .25F, {1, 0, 0});
    append_splat(spec, {0, 0, -1}, .25F, {1, 1, 1});
    append_splat(spec, {0, 0, 2}, .25F, {0, 1, 0});
    append_splat(spec, {0, 0, 2}, .25F, {0, 0, 1});
    append_splat(spec, {1, 1, 2}, .125F, {1, 1, 0});
    const auto cloud = make_cloud(spec, {1, -10, 10, 1, std::log(49.F), 10, 0});
    zsplat::RenderOptions options;
    options.background = {.25F, .5F, .75F};
    options.tight_tile_culling = false;
    options.two_stage_tile_sort = false;
    zsplat::RenderContext reference;
    zt::Tensor image;
    zsplat::render(cloud, camera, options, reference, image);
    // The first equal-depth splat is below threshold. Red and green blend
    // in input order before blue would drop transmittance below the cutoff.
    constexpr int center = (8 * width) + 16;
    ASSERT_EQ(elem_i(reference.n_contrib, center), 3);
    EXPECT_NEAR(elem_f(image, center), .99F + (.0002F * .25F), 1e-6F);
    ASSERT_GT(elem_i(reference.n_contrib, (16 * width) + 24), 0);
    ASSERT_EQ(elem_i(reference.n_contrib, (20 * width) + 34), 0);
    EXPECT_EQ(elem_f(image, (20 * width) + 34), options.background[0]);
    options.two_stage_tile_sort = true;
    check_training_replay(cloud, camera, options, reference, image);
}

TEST(RasterBackward, ReplaysLongListsAtTheEndOfALargeTileGrid) {
    // 33 x 33 tiles, most empty. The longest list is in the partial
    // bottom-right tile, far from its position in the work queue.
    const zsplat::PinholeCamera camera({519, 517, 256, 256, 259.5F, 258.5F},
                                       {});
    CloudSpec spec{};
    append_splat(spec, {0, 0, 2}, .01F, {1, 0, 0});
    for (int i = 0; i < 39; ++i)
        append_splat(spec, {2, 2, 2}, .006F, {0, 1, 0});
    const auto cloud = make_cloud(spec, std::vector<float>(40, -2.F));
    zsplat::RenderOptions options;
    zsplat::RenderContext reference;
    zt::Tensor image;
    zsplat::render(cloud, camera, options, reference, image);
    const auto ranges = reference.tile_ranges.cpu();
    const auto* end = ranges.data_ptr<int>() + ranges.numel();
    ASSERT_EQ(end[-1] - end[-2], 39);
    check_training_replay(cloud, camera, options, reference, image);
}

TEST(RasterBackward, MrnfWarpStatisticsMatchFullReplay) {
    // Partial tiles, multiple coverage words, early termination, one
    // below-threshold row and one culled row.
    constexpr int width = 19, height = 13, count = 70;
    const zsplat::PinholeCamera camera({width, height, 18, 18, 9.5F, 6.5F}, {});
    CloudSpec spec{};
    std::vector<float> logits(count, -1.F);
    logits[3] = -14.F;
    for (int i = 0; i < count; ++i)
        append_splat(
            spec, {0, 0, i == count - 1 ? -2.F : 2.F}, .4F, {.8F, .3F, .1F});
    const auto cloud = make_cloud(spec, logits);
    std::vector<float> weights(2 * width * height);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<float>(i % 23) / 23.F;
    const auto maps = to_cuda(weights, {2, height, width});
    using Backward = zsplat::RasterBackward;
    using Storage = zsplat::RasterForward::Storage;
    for (auto storage : {Storage::Borrow, Storage::Snapshot}) {
        zsplat::RenderContext context;
        zt::Tensor image;
        zsplat::RasterForward::run(cloud, camera, {}, context, image, storage);
        ASSERT_GT(context.n_contrib.max().item<int>(), 32);
        const auto upstream = zt::ones_like(image);
        zsplat::RenderGradients full, actual;
        zsplat::raster_backward(context, upstream, full, true, maps);
        ASSERT_GT(elem_f(full.density_stats, 2), 0.F);
        EXPECT_ANY_THROW(Backward::run(
            context, upstream, actual, Backward::Density::Mrnf, {}, nullptr));
        Backward::run(
            context, upstream, actual, Backward::Density::Mrnf, maps, nullptr);
        // Borrowed coverage selects the reduced path. Snapshots fall back
        // to full statistics, including the contribution count.
        EXPECT_EQ(
            elem_f(actual.density_stats, 2),
            storage == Storage::Borrow ? 0.F : elem_f(full.density_stats, 2));
        const auto stats = actual.density_stats.cpu();
        const auto ref = full.density_stats.cpu();
        for (int i = 0; i < count; ++i) {
            expect_near(stats.data_ptr<float>()[5 * i + 3],
                        ref.data_ptr<float>()[5 * i + 3]);
            EXPECT_FLOAT_EQ(stats.data_ptr<float>()[5 * i + 4],
                            ref.data_ptr<float>()[5 * i + 4]);
        }
        for (int i : {3, count - 1}) {
            EXPECT_EQ(elem_f(stats, 5 * i + 3), 0.F);
            EXPECT_EQ(elem_f(stats, 5 * i + 4), 0.F);
        }
        for (auto field : {&zsplat::RenderGradients::density_scores,
                           &zsplat::RenderGradients::means2D,
                           &zsplat::RenderGradients::means,
                           &zsplat::RenderGradients::log_scales,
                           &zsplat::RenderGradients::rotations,
                           &zsplat::RenderGradients::opacity_logits,
                           &zsplat::RenderGradients::sh_dc}) {
            const auto a = (actual.*field).cpu();
            const auto b = (full.*field).cpu();
            ASSERT_EQ(a.sizes(), b.sizes());
            for (int64_t i = 0; i < a.numel(); ++i)
                expect_near(a.data_ptr<float>()[i], b.data_ptr<float>()[i]);
        }
    }
}

TEST(RasterBackward, ReuseSortAndLossStorageForVisibleRows) {
    using Forward = zsplat::RasterForward;
    using Backward = zsplat::RasterBackward;
    const zsplat::PinholeCamera camera({13, 9, 13, 13, 6.5F, 4.5F}, {});
    CloudSpec spec{};
    for (int i = 0; i < 7; ++i)
        append_splat(
            spec, {0, 0, (i == 0 || i % 2) ? 2.F : -2.F}, .2F, {.6F, .2F, .1F});
    auto logits = std::vector<float>(7, -1.F);
    logits[0] = -14.F;  // Positive radius but no tile passes the alpha cutoff.
    const auto cloud = make_cloud(spec, logits);
    zsplat::RenderContext context;
    zsplat::RasterWorkspace work;
    zt::Tensor image, reference, gradient;
    Forward::run(cloud,
                 camera,
                 {},
                 context,
                 image,
                 Forward::Storage::Borrow,
                 nullptr,
                 &work);
    ASSERT_EQ(work.visible, 3);
    ASSERT_GT(context.radii[0].item<int>(), 0);
    const auto rows = work.index.cpu();
    for (int i = 0; i < 7; ++i)
        EXPECT_EQ(rows.data_ptr<int>()[i], i % 2 ? i / 2 : -1);
    const auto target = zt::ones_like(image);
    auto expected = zsplat::photometric_loss(image, target, .2F, reference);
    auto loss = zsplat::kernel::training_photometric(
        image, target, .2F, gradient, nullptr, work.scratch);
    EXPECT_EQ(loss.item<float>(), expected.item<float>());
    EXPECT_EQ((reference - gradient).abs().max().item<float>(), 0);
    EXPECT_ANY_THROW(zsplat::kernel::training_photometric(
        image, target, .2F, gradient, nullptr, work.scratch.narrow(0, 0, 10)));
    auto maps = zt::ones({2, 9, 13}, image.options());
    zsplat::RenderGradients full, packed;
    Backward::run(
        context, reference, full, Backward::Density::Mrnf, maps, nullptr);
    work.scratch.fill_(13.F);
    Backward::run(context,
                  reference,
                  packed,
                  Backward::Density::Mrnf,
                  maps,
                  nullptr,
                  Backward::Mode::Dense,
                  &work);
    for (auto field : {&zsplat::RenderGradients::density_stats,
                       &zsplat::RenderGradients::density_scores,
                       &zsplat::RenderGradients::means2D}) {
        const auto& small = packed.*field;
        EXPECT_EQ(small.GetBlob(), work.scratch.GetBlob());
        ASSERT_EQ(small.size(0), 3);
        for (int i = 0; i < 3; ++i)
            EXPECT_LT(
                (small[i] - (full.*field)[2 * i + 1]).abs().max().item<float>(),
                1e-5F);
    }
    for (auto field : {&zsplat::RenderGradients::means,
                       &zsplat::RenderGradients::sh_dc,
                       &zsplat::RenderGradients::log_scales,
                       &zsplat::RenderGradients::rotations,
                       &zsplat::RenderGradients::opacity_logits})
        EXPECT_LT(((packed.*field) - (full.*field)).abs().max().item<float>(),
                  1e-5F);
    Backward::run(context,
                  reference,
                  packed,
                  Backward::Density::Mrnf,
                  maps,
                  nullptr,
                  Backward::Mode::Masked,
                  &work);
    EXPECT_EQ(packed.means.GetBlob(), work.scratch.GetBlob());
    EXPECT_EQ(packed.rotations.GetBlob(), work.scratch.GetBlob());
    for (int i : {1, 3, 5}) {
        EXPECT_LT((packed.means[i] - full.means[i]).abs().max().item<float>(),
                  1e-5F);
        EXPECT_LT(
            (packed.rotations[i] - full.rotations[i]).abs().max().item<float>(),
            1e-5F);
    }
    // Keep the packed screen layout when the MRNF window closes. Dirty
    // the old score region, now available for dense parameter gradients.
    work.scratch.fill_(13.F);
    Backward::run(context,
                  reference,
                  packed,
                  Backward::Density::None,
                  {},
                  nullptr,
                  Backward::Mode::Masked,
                  &work);
    EXPECT_FALSE(packed.density_scores.defined());
    EXPECT_FALSE(packed.density_stats.defined());
    EXPECT_EQ(packed.means.data_ptr<float>(),
              work.scratch.data_ptr<float>() + 9 * work.visible);
    for (int i : {0, 1, 3, 5}) {
        for (auto field : {&zsplat::RenderGradients::means,
                           &zsplat::RenderGradients::sh_dc,
                           &zsplat::RenderGradients::log_scales,
                           &zsplat::RenderGradients::rotations,
                           &zsplat::RenderGradients::opacity_logits})
            EXPECT_LT(((packed.*field)[i] - (full.*field)[i])
                          .abs()
                          .max()
                          .item<float>(),
                      1e-5F);
    }
    const auto hidden =
        make_cloud(single_gaussian({0, 0, -2}, {-2, -2, -2}, {1, 0, 0, 0}, 0));
    Forward::run(hidden,
                 camera,
                 {},
                 context,
                 image,
                 Forward::Storage::Borrow,
                 nullptr,
                 &work);
    EXPECT_FALSE(work.index.defined());
    EXPECT_FALSE(work.scratch.defined());
    EXPECT_EQ(work.visible, 0);
}

TEST(RasterBackward, MrnfEmptyBinsHaveZeroStatistics) {
    const zsplat::PinholeCamera camera({1, 1, 1, 1, .5F, .5F}, {});
    const auto cloud =
        make_cloud(single_gaussian({0, 0, -2}, {-2, -2, -2}, {1, 0, 0, 0}, 0));
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::RasterForward::run(cloud,
                               camera,
                               {},
                               context,
                               image,
                               zsplat::RasterForward::Storage::Borrow);
    ASSERT_EQ(context.point_list.numel(), 0);
    zsplat::RenderGradients grads;
    zsplat::RasterBackward::run(context,
                                image,
                                grads,
                                zsplat::RasterBackward::Density::Mrnf,
                                zt::ones({2, 1, 1}, image.options()),
                                nullptr);
    EXPECT_EQ(grads.density_stats.abs().sum().item<float>(), 0.F);
    EXPECT_EQ(grads.density_scores.abs().sum().item<float>(), 0.F);
}

TEST(RasterBackward, WarpAndSubtileReplayMatchPixelGradients) {
    // Partial tiles, early termination in the center and more than one
    // shared-memory batch in the surrounding pixels.
    constexpr int width = 23;
    constexpr int height = 19;
    constexpr int count = 271;
    const zsplat::PinholeCamera camera({width, height, 30, 27, 11.5F, 9.5F},
                                       {});
    CloudSpec spec{};
    spec.sh_degree = 1;
    spec.sh_rest.resize(count * 9, 0.02F);
    std::vector<float> logits(count, -3.0F);
    for (int i = 0; i < count; ++i) {
        append_splat(spec,
                     {0.03F * (i % 7), 0.01F * (i % 5), 2.0F},
                     0.26F,
                     {0.1F, 0.6F, 0.8F});
        spec.log_scales[3 * i] -= 0.3F;
        spec.rotations[4 * i + 3] = 0.2F;
    }
    logits[0] = 9;
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::RenderOptions options;
    options.background = {0.1F, 0.2F, 0.3F};
    const auto cloud = make_cloud(spec, logits);
    zsplat::render(cloud, camera, options, context, image);
    check_training_replay(cloud, camera, options, context, image);
    ASSERT_GT(context.n_contrib.max().item<int>(), 256);
    ASSERT_LT(elem_i(context.n_contrib, 9 * width + 11), 256);
    check_backward_replay(context);
}

TEST(RasterBackward, SkipsWholeBatchesAfterRecordedCutoff) {
    // The final 8x8 subtile contains only one pixel. Even the longest
    // replay leaves two complete 16x16 batches of the depth list unused.
    constexpr int count = 777;
    constexpr int cutoff = 258;
    const zsplat::PinholeCamera camera({9, 9, 16, 16, 4.5F, 4.5F}, {});
    CloudSpec spec{};
    std::vector<float> logits(count, 10.F);
    std::fill_n(logits.begin(), cutoff - 1, -4.4F);
    // An empty chunk between hits, still present in the tile list.
    std::fill_n(logits.begin() + 128, 32, -10.F);
    for (int i = 0; i < count; ++i) {
        append_splat(spec, {0, 0, 2}, 8.F, {0.8F, 0.2F, 0.6F});
    }
    zsplat::RenderOptions options;
    options.tight_tile_culling = false;
    zsplat::RenderContext context;
    zt::Tensor image;
    const auto cloud = make_cloud(spec, logits);
    zsplat::render(cloud, camera, options, context, image);
    check_training_replay(cloud, camera, options, context, image);
    ASSERT_EQ(context.point_list.numel(), count);
    ASSERT_EQ(context.n_contrib.min().item<int>(), cutoff);
    ASSERT_EQ(context.n_contrib.max().item<int>(), cutoff);
    check_backward_replay(context);
    // Independently verify the skipped entry, last blend and first occluded
    // row in case both replay modes make the same indexing mistake.
    zsplat::RenderGradients result;
    zsplat::raster_backward(context, image, result, true);
    EXPECT_EQ(elem_f(result.density_stats, (5 * 128) + 2), 0.F);
    EXPECT_EQ(elem_f(result.density_stats, (5 * (cutoff - 1)) + 2), 81.F);
    EXPECT_EQ(elem_f(result.density_stats, (5 * cutoff) + 2), 0.F);
}

TEST(RasterBackward, ReplaysOcclusionAndBackgroundAcrossSkippedInstances) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{1, 1, 16.0F, 16.0F, 0.5F, 0.5F}, {});
    zsplat::RenderOptions options;
    options.tight_tile_culling = false;
    options.background = {0.2F, 0.4F, 0.8F};
    CloudSpec spec{};
    append_splat(spec, {0, 0, 1}, 0.125F, {1, -0.5F, 0});
    append_splat(spec, {0, 0, 2}, 0.125F, {0, 0, 1});
    append_splat(spec, {0, 0, 3}, 0.125F, {-0.5F, 1, 0});
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(make_cloud(spec, {0.0F, -10.0F, 0.0F}),
                   camera,
                   options,
                   context,
                   image);
    ASSERT_EQ(elem_i(context.n_contrib, 0), 3);

    zsplat::RenderGradients grads;
    zsplat::raster_backward(context, to_cuda({1, 0, 0}, {3, 1, 1}), grads);
    // The red suffix seen by the front splat is 0.5 * background red.
    // The green splat attenuates that background and has clamped red.
    const auto opacity = grads.opacity_logits.cpu();
    EXPECT_NEAR(opacity.data_ptr<float>()[0], 0.225, 1e-6);
    EXPECT_FLOAT_EQ(opacity.data_ptr<float>()[1], 0.0F);
    EXPECT_NEAR(opacity.data_ptr<float>()[2], -0.025, 1e-6);
    const auto dc = grads.sh_dc.cpu();
    EXPECT_NEAR(dc.data_ptr<float>()[0], 0.5 * kShC0, 1e-6);
    EXPECT_FLOAT_EQ(dc.data_ptr<float>()[3], 0.0F);
    EXPECT_FLOAT_EQ(dc.data_ptr<float>()[6], 0.0F);
}

TEST(RasterBackward, UsesRecordedCutoffAndReferenceGradientAtAlphaCap) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{1, 1, 16.0F, 16.0F, 0.5F, 0.5F}, {});
    CloudSpec spec{};
    append_splat(spec, {0, 0, 1}, 0.125F, {1, 0, 0});
    append_splat(spec, {0, 0, 2}, 0.125F, {0, 1, 0});
    append_splat(spec, {0, 0, 3}, 0.125F, {0, 0, 1});
    zsplat::RenderContext context;
    zt::Tensor image;
    const float front_logit = std::log(199.0F);
    zsplat::render(
        make_cloud(spec, {front_logit, std::log(49.0F), front_logit}),
        camera,
        {},
        context,
        image);
    ASSERT_EQ(elem_i(context.n_contrib, 0), 2);
    zsplat::RenderGradients grads;
    zsplat::raster_backward(context, to_cuda({1, 1, 1}, {3, 1, 1}), grads);
    const auto opacity = grads.opacity_logits.cpu();
    EXPECT_NEAR(opacity.data_ptr<float>()[0], 0.02 * 0.995 * 0.005, 1e-8);
    EXPECT_NEAR(opacity.data_ptr<float>()[1], 0.01 * 0.98 * 0.02, 1e-8);
    EXPECT_FLOAT_EQ(opacity.data_ptr<float>()[2], 0.0F);
    EXPECT_FLOAT_EQ(elem_f(grads.sh_dc, 8), 0.0F);
}

TEST(RasterBackward, ReturnsScreenCenterDerivativeInPixelUnits) {
    constexpr int64_t width = 17;
    constexpr int64_t height = 19;
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{width, height, 16.0F, 16.0F, 7.5F, 7.5F}, {});
    CloudSpec spec{};
    append_splat(spec, {0, 0, 2}, 0.125F, {1, 0, 0});
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(make_cloud(spec), camera, {}, context, image);
    std::vector<float> weights(3 * width * height, 0.0F);
    weights[8 * height + 7] = 1.0F;
    const auto grad = to_cuda(weights, {3, width, height}).transpose(1, 2);
    ASSERT_FALSE(grad.is_contiguous());
    zsplat::RenderGradients grads;
    zsplat::raster_backward(context, grad, grads);
    const double variance = 1.3;
    const double expected = 0.5 * std::exp(-0.5 / variance) / variance;
    EXPECT_NEAR(elem_f(grads.means2D, 0), expected, 1e-6);
    EXPECT_FLOAT_EQ(elem_f(grads.means2D, 1), 0.0F);
    EXPECT_NEAR(elem_f(grads.means, 0), 8.0 * expected, 1e-5);
}

TEST(RasterRender, MipKeepsThinLinesStableAcrossResolutions) {
    // A scanline through 32 white vertical Gaussians on black.
    CloudSpec spec;
    for (int i = 0; i < 32; ++i) {
        spec.means.insert(spec.means.end(),
                          {static_cast<float>(i) - 15.5F, 0, 2});
        spec.log_scales.insert(
            spec.log_scales.end(),
            {std::log(0.1F), std::log(128.F), std::log(0.0001F)});
        spec.rotations.insert(spec.rotations.end(), {1, 0, 0, 0});
        spec.sh_dc.insert(spec.sh_dc.end(), 3, 1.77245385F);
    }
    const auto cloud = make_cloud(spec, std::vector<float>(32, std::log(4.F)));
    const auto brightness = [&](int width, float variance) {
        const float focal = static_cast<float>(width) / 16;
        const zsplat::PinholeCamera camera(
            {width, 1, focal, focal, 8 * focal, 0.5F}, {});
        zsplat::RenderOptions options;
        options.mip_variance = variance;
        zsplat::RenderContext context;
        zt::Tensor image;
        zsplat::render(cloud, camera, options, context, image);
        const auto rgb = image.cpu();
        double sum = 0;
        for (int x = 0; x < width; ++x) sum += rgb.data_ptr<float>()[x];
        return sum / width;
    };
    EXPECT_GT(brightness(64, 0), 2 * brightness(1024, 0));
    for (int width : {1024, 256, 128, 64}) {
        SCOPED_TRACE(width);
        EXPECT_NEAR(brightness(width, 0.3F), 0.20, 0.005);
        EXPECT_NEAR(brightness(width, 0.1F), 0.20, 0.03);
    }
}

TEST(RasterRender, MipCompensatesSubpixelOpacityAcrossZoomLevels) {
    const auto scale = std::log(0.04F);
    const auto cloud = make_cloud(
        single_gaussian({0, 0, 2}, {scale, scale, scale}, {1, 0, 0, 0}, 0),
        {std::log(4.0F)});
    zsplat::RenderContext context;
    zt::Tensor image;
    for (float focal : {10.F, 100.F}) {
        const zsplat::PinholeCamera camera({1, 1, focal, focal, 0.5F, 0.5F},
                                           {});
        const float sigma = focal * 0.04F / 2;
        zsplat::RenderOptions options;
        for (float variance : {0.F, 0.1F, 0.3F}) {
            options.mip_variance = variance;
            zsplat::render(cloud, camera, options, context, image);
            EXPECT_NEAR(1 - elem_f(context.final_T, 0),
                        0.8F * sigma * sigma / (sigma * sigma + variance),
                        1e-6);
        }
        options.mip_variance = -1;
        EXPECT_ANY_THROW(
            zsplat::render(cloud, camera, options, context, image));
    }
}

void check_parameter_gradients(float variance) {
    constexpr int64_t width = 16;
    constexpr int64_t height = 16;
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{width, height, 11.0F, 12.0F, 7.4F, 8.6F},
        zsplat::CameraPose{{0.99F, 0.06F, -0.09F, 0.03F},
                           {0.13F, -0.17F, 0.22F}});
    zsplat::RenderOptions options;
    options.background = {0.13F, 0.28F, 0.07F};
    options.mip_variance = variance;
    options.scale_modifier = 1.15F;

    CloudSpec spec{};
    spec.sh_degree = 3;
    spec.means = {-0.26F, 0.13F, 2.1F, 0.3F, 0.33F, 2.7F, 0.2F, -0.38F, 3.2F};
    spec.log_scales = {
        0.32F, 0.09F, 0.46F, 0.41F, 0.21F, 0.05F, 0.26F, 0.42F, 0.12F};
    spec.rotations = {1.5F,
                      -0.29F,
                      0.43F,
                      0.21F,
                      0.9F,
                      0.34F,
                      -0.42F,
                      0.54F,
                      1.2F,
                      -0.34F,
                      -0.26F,
                      0.22F};
    spec.sh_dc = {0.7F, 0.19F, -0.31F, -0.2F, 0.43F, 0.3F, 0.2F, -0.7F, 0.1F};
    spec.sh_rest.resize(3 * 15 * 3);
    for (size_t i = 0; i < spec.sh_rest.size(); ++i) {
        spec.sh_rest[i] = 0.15F * std::sin(0.73F * static_cast<float>(i + 1));
    }
    const auto cloud = make_cloud(spec, {0.12F, -0.26F, 0.43F});
    std::vector<float> weights(3 * width * height);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = 0.03F * (0.8F + std::cos(0.07F * static_cast<float>(i)));
    }

    zsplat::RenderContext forward;
    zt::Tensor image;
    zsplat::render(cloud, camera, options, forward, image);
    const auto baseline_radii = forward.radii.cpu();
    const auto baseline_last = forward.n_contrib.cpu();
    const auto baseline_points = forward.point_list.cpu();
    ASSERT_EQ(baseline_points.numel(), 3);
    zsplat::RenderGradients grads;
    zsplat::raster_backward(
        forward, to_cuda(weights, {3, height, width}), grads);

    const auto loss = [&]() {
        zsplat::RenderContext replay;
        zsplat::render(cloud, camera, options, replay, image);
        const auto radii = replay.radii.cpu();
        const auto last = replay.n_contrib.cpu();
        const auto points = replay.point_list.cpu();
        EXPECT_EQ(points.numel(), baseline_points.numel());
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(radii.data_ptr<int>()[i],
                      baseline_radii.data_ptr<int>()[i]);
            if (points.numel() == 3) {
                EXPECT_EQ(points.data_ptr<int>()[i],
                          baseline_points.data_ptr<int>()[i]);
            }
        }
        for (int i = 0; i < width * height; ++i) {
            EXPECT_EQ(last.data_ptr<int>()[i],
                      baseline_last.data_ptr<int>()[i]);
        }
        const auto host_image = image.cpu();
        const auto* rgb = host_image.data_ptr<float>();
        double result = 0.0;
        for (size_t i = 0; i < weights.size(); ++i) {
            result += static_cast<double>(rgb[i]) * weights[i];
        }
        return result;
    };

    const auto check = [&](const char* name,
                           const zt::Tensor& parameter,
                           const zt::Tensor& gradient) {
        ASSERT_EQ(parameter.sizes(), gradient.sizes());
        EXPECT_EQ(parameter.device(), gradient.device());
        EXPECT_EQ(gradient.scalar_type(), zt::kFloat);
        const auto baseline = parameter.cpu();
        const auto analytic = gradient.cpu();
        const auto flat = parameter.view({parameter.numel()});
        constexpr float epsilon = 0.004F;
        for (int64_t i = 0; i < flat.numel(); ++i) {
            SCOPED_TRACE(::testing::Message() << name << "[" << i << "]");
            const float original = baseline.data_ptr<float>()[i];
            const float plus = original + epsilon;
            const float minus = original - epsilon;
            auto element = flat.narrow(0, i, 1);
            element.fill_(plus);
            const double upper = loss();
            element.fill_(minus);
            const double lower = loss();
            element.fill_(original);
            const double numeric = (upper - lower) / (plus - minus);
            EXPECT_NEAR(analytic.data_ptr<float>()[i],
                        numeric,
                        0.01 * std::max(std::abs(numeric), 0.002));
        }
    };
    check("means", cloud.means(), grads.means);
    check("log_scales", cloud.log_scales(), grads.log_scales);
    check("rotations", cloud.rotations(), grads.rotations);
    check("opacity_logits", cloud.opacity_logits(), grads.opacity_logits);
    check("sh_dc", cloud.sh_dc(), grads.sh_dc);
    check("sh_rest", cloud.sh_rest(), grads.sh_rest);
}

TEST(RasterBackward, MatchesFiniteDifferencesForAllRawParameters) {
    check_parameter_gradients(0);
}
TEST(RasterBackward, MipMatchesFiniteDifferences) {
    check_parameter_gradients(0.3F);
}

TEST(RasterBackward, DifferentiatesDepthWithClampedEwaCoordinates) {
    // X/Z and Y/Z exceed the covariance FOV limits. The off-center
    // projection still reaches the pixel and keeps its lateral derivatives.
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{1, 1, 2.0F, 3.0F, -0.7F, 2.1F}, {});
    const auto cloud = make_cloud(single_gaussian(
        {1.4F, -1.2F, 2.0F}, {0.0F, -0.4F, 0.3F}, {1, 0.2F, 0.3F, 0}, 0));
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(cloud, camera, {}, context, image);
    ASSERT_EQ(elem_i(context.n_contrib, 0), 1);
    zsplat::RenderGradients grads;
    zsplat::raster_backward(context, to_cuda({1, 0, 0}, {3, 1, 1}), grads);
    EXPECT_NEAR(elem_f(grads.means, 0), elem_f(grads.means2D, 0), 1e-6);
    EXPECT_NEAR(elem_f(grads.means, 1), 1.5F * elem_f(grads.means2D, 1), 1e-6);
    auto depth = cloud.means().narrow(1, 2, 1);
    constexpr float epsilon = 0.004F;
    depth.fill_(2.0F + epsilon);
    zsplat::render(cloud, camera, {}, context, image);
    const float upper = elem_f(image, 0);
    depth.fill_(2.0F - epsilon);
    zsplat::render(cloud, camera, {}, context, image);
    const float lower = elem_f(image, 0);
    EXPECT_NEAR(elem_f(grads.means, 2), (upper - lower) / (2 * epsilon), 1e-5);
}

TEST(RasterBackward, BorrowedRowsMatchPackedSnapshots) {
    CloudSpec spec{};
    append_splat(spec, {-0.08F, 0.05F, 2.F}, 0.24F, {0.4F, 0.6F, 0.7F});
    append_splat(spec, {0.12F, -0.08F, 2.5F}, 0.32F, {0.7F, 0.3F, 0.5F});
    spec.sh_degree = 3;
    spec.sh_rest.resize(90);
    for (int i = 0; i < 90; ++i) {
        spec.sh_rest[static_cast<size_t>(i)] =
            0.001F * static_cast<float>(i - 45);
    }
    // All pixels are in one warp, so no inter-warp atomic reordering.
    const zsplat::PinholeCamera camera({4, 3, 9, 10, 2, 1.5F}, {});
    zsplat::RenderOptions options;
    options.mip_variance = 0.2F;
    const auto upstream = to_cuda(std::vector<float>(36, 0.25F), {3, 3, 4});
    const auto maps = to_cuda(std::vector<float>(24, 0.5F), {2, 3, 4});
    for (int degree : {0, 1, 2, 3}) {
        SCOPED_TRACE(degree);
        const auto full = make_cloud(spec);
        auto rest = full.sh_rest().slice(1, 0, zsplat::sh_rest_count(degree));
        const auto cloud = [&](const zt::Tensor& coeffs) {
            return zsplat::GaussianCloud(full.means(),
                                         full.log_scales(),
                                         full.rotations(),
                                         full.opacity_logits(),
                                         full.sh_dc(),
                                         coeffs,
                                         degree);
        };
        zsplat::RenderContext reference;
        zsplat::RenderContext training;
        zsplat::RenderContext snapshot;
        zt::Tensor image;
        zt::Tensor actual;
        zt::Tensor saved;
        zsplat::render(cloud(rest.clone()), camera, options, reference, image);
        zsplat::render(cloud(rest), camera, options, snapshot, saved);
        zsplat::RenderContext inference;
        zt::Tensor preview;
        zsplat::RasterForward::run(cloud(rest),
                                   camera,
                                   options,
                                   inference,
                                   preview,
                                   zsplat::RasterForward::Storage::ImageOnly);
        EXPECT_EQ((preview - image).abs().max().item<float>(), 0);
        EXPECT_FALSE(inference.final_T.defined());
        EXPECT_FALSE(inference.n_contrib.defined());
        const auto owners = full.means().GetBlob().use_count();
        zsplat::RasterForward::run(cloud(rest),
                                   camera,
                                   options,
                                   training,
                                   actual,
                                   zsplat::RasterForward::Storage::Borrow);
        EXPECT_FALSE(training.conic.defined());
        EXPECT_FALSE(training.tiles_touched.defined());
        EXPECT_FALSE(training.point_offsets.defined());
        EXPECT_TRUE(snapshot.conic.defined());
        EXPECT_TRUE(snapshot.tiles_touched.defined());
        EXPECT_TRUE(snapshot.point_offsets.defined());
        EXPECT_EQ(full.means().GetBlob().use_count(), owners + 1);
        EXPECT_EQ((image - actual).abs().max().item<float>(), 0.F);
        EXPECT_EQ((image - saved).abs().max().item<float>(), 0.F);
        zsplat::RenderGradients expected;
        zsplat::RenderGradients borrowed;
        zsplat::RenderGradients retained;
        zsplat::raster_backward(reference, upstream, expected, true, maps);
        zsplat::raster_backward(training, upstream, borrowed, true, maps);
        training = {};
        for (auto t : {
                 full.means(),
                 full.log_scales(),
                 full.rotations(),
                 full.sh_rest(),
             }) {
            t.fill_(0.F);
        }
        zsplat::raster_backward(snapshot, upstream, retained, true, maps);
        for (auto field : {
                 &zsplat::RenderGradients::means,
                 &zsplat::RenderGradients::means2D,
                 &zsplat::RenderGradients::log_scales,
                 &zsplat::RenderGradients::rotations,
                 &zsplat::RenderGradients::opacity_logits,
                 &zsplat::RenderGradients::sh_dc,
                 &zsplat::RenderGradients::sh_rest,
                 &zsplat::RenderGradients::density_scores,
                 &zsplat::RenderGradients::density_stats,
             }) {
            const auto& ref = expected.*field;
            for (const auto& result : {borrowed.*field, retained.*field}) {
                ASSERT_EQ(ref.sizes(), result.sizes());
                if (ref.numel() > 0) {
                    EXPECT_EQ((ref - result).abs().max().item<float>(), 0.F);
                }
            }
        }
    }
}

TEST(RasterBackward, HoldsForwardParametersAfterCloudIsUpdated) {
    CloudSpec spec = single_gaussian(
        {0.0F, 0.0F, 2.0F}, {-2.1F, -1.7F, -1.9F}, {1, 0, 1, 0}, 1);
    spec.sh_rest[1] = 0.4F;
    const auto cloud = make_cloud(spec);
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{2, 2, 8.0F, 10.0F, 0.8F, 0.9F}, {});
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(cloud, camera, {}, context, image);
    const auto upstream = zt::ones(image.sizes(), image.options());
    zsplat::RenderGradients before;
    zsplat::raster_backward(context, upstream, before);

    auto means = cloud.means();
    auto scales = cloud.log_scales();
    auto rotations = cloud.rotations();
    auto sh = cloud.sh_rest();
    means.fill_(0.0F);
    scales.fill_(0.0F);
    rotations.fill_(0.0F);
    sh.fill_(0.0F);
    zsplat::RenderGradients after;
    zsplat::raster_backward(context, upstream, after);
    for (auto field : {&zsplat::RenderGradients::means,
                       &zsplat::RenderGradients::log_scales,
                       &zsplat::RenderGradients::rotations,
                       &zsplat::RenderGradients::sh_rest}) {
        const auto original = (before.*field).cpu();
        const auto updated = (after.*field).cpu();
        for (int64_t i = 0; i < original.numel(); ++i) {
            EXPECT_NEAR(original.data_ptr<float>()[i],
                        updated.data_ptr<float>()[i],
                        1e-6);
        }
    }
}

TEST(RasterBackward, HandlesEmptyAndCulledCloudsAndValidatesUpstream) {
    const zsplat::PinholeCamera camera(
        zsplat::PinholeIntrinsics{1, 1, 16.0F, 16.0F, 0.5F, 0.5F}, {});
    CloudSpec spec{};
    zsplat::RenderContext context;
    zt::Tensor image;
    const auto upstream = to_cuda({1, 2, 3}, {3, 1, 1});
    zsplat::RenderGradients grads;
    EXPECT_THROW(zsplat::raster_backward(context, upstream, grads),
                 std::runtime_error);
    zsplat::raster_preprocess(make_cloud(spec), camera, {}, context);
    EXPECT_THROW(zsplat::raster_backward(context, upstream, grads),
                 std::runtime_error);
    for (int count : {0, 1}) {
        if (count != 0) {
            append_splat(spec, {0, 0, -1}, 0.125F, {0, 1, 0});
        }
        zsplat::render(make_cloud(spec), camera, {}, context, image);
        ASSERT_EQ(context.point_list.numel(), 0);
        EXPECT_THROW(zsplat::raster_backward(context, upstream.cpu(), grads),
                     std::runtime_error);
        EXPECT_THROW(
            zsplat::raster_backward(context, upstream.view({3}), grads),
            std::runtime_error);
        EXPECT_THROW(zsplat::raster_backward(
                         context,
                         zt::zeros({3, 1, 1}, image.options().dtype(zt::kInt)),
                         grads),
                     std::runtime_error);
        zsplat::raster_backward(context, upstream, grads);
        EXPECT_EQ(grads.sh_rest.size(1), 0);
        for (const auto& gradient : {grads.means,
                                     grads.log_scales,
                                     grads.rotations,
                                     grads.opacity_logits,
                                     grads.sh_dc,
                                     grads.sh_rest,
                                     grads.means2D}) {
            ASSERT_EQ(gradient.size(0), count);
            const auto host = gradient.cpu();
            for (int64_t i = 0; i < host.numel(); ++i) {
                EXPECT_FLOAT_EQ(host.data_ptr<float>()[i], 0.0F);
            }
        }
    }
}
