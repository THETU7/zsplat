#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/GaussianCloud.h"
#include "zsplat/PinholeCamera.h"
#include "zsplat/Raster.h"

#include <gtest/gtest.h>

namespace {

constexpr double kPi = 3.14159265358979323846;

// Shuts the zt CUDA memory pool down while spdlog is still alive. The pool's
// static destructor logs during process teardown, which races the shared
// spdlog registry's own destruction and can crash the test process on exit;
// the early shutdown makes the later destructor a no-op.
class RasterTestEnvironment : public ::testing::Environment {
public:
    ~RasterTestEnvironment() override { zt::Tensor::ShutdownMemoryPool(); }
};

[[maybe_unused]] const auto* kRasterTestEnvironment =
    ::testing::AddGlobalTestEnvironment(new RasterTestEnvironment);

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

// The ROADMAP stage-4 acceptance camera setup: a Gaussian at (2, 1, 4) must
// project to (400, 280), agreeing with PinholeCamera::project, and the
// degree-0 color with zero coefficients is the 0.5 offset.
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
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(make_cloud(spec), camera, {}, context, image);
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
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(make_cloud(spec, {-10.0F, 10.0F, std::log(49.0F), 10.0F}),
                   camera,
                   {},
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
