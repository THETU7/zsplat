#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/Camera.h"

#include <gtest/gtest.h>

namespace {

// Allocates a float32 tensor copied from `values`, viewed as `shape`.
zt::Tensor from_values(std::vector<float> values, std::vector<int64_t> shape) {
    zt::Tensor tensor = zt::empty(shape);
    std::copy(values.begin(), values.end(), tensor.data_ptr<float>());
    return tensor;
}

// A 640x480 camera with independent focal lengths
// and an off-center principal point, identity rotation, t = (-1, 0, 0).
zsplat::Camera test_camera() {
    zsplat::PinholeIntrinsics intrinsics;
    intrinsics.width = 640;
    intrinsics.height = 480;
    intrinsics.fx = 400.0F;
    intrinsics.fy = 320.0F;
    intrinsics.cx = 300.0F;
    intrinsics.cy = 200.0F;
    zsplat::CameraPose pose;
    pose.translation = {-1.0F, 0.0F, 0.0F};
    return {intrinsics, pose};
}

TEST(CameraTest, ProjectsWithOffCenterPrincipalPoint) {
    const zsplat::Camera camera = test_camera();
    const zt::Tensor pixels =
        camera.project(from_values({2.0F, 1.0F, 4.0F}, {1, 3}));
    ASSERT_EQ(pixels.dim(), 2);
    ASSERT_EQ(pixels.size(0), 1);
    ASSERT_EQ(pixels.size(1), 2);
    const float* uv = pixels.data_ptr<float>();
    EXPECT_NEAR(uv[0], 400.0F, 1e-4F);
    EXPECT_NEAR(uv[1], 280.0F, 1e-4F);
}

TEST(CameraTest, WorldToCameraAppliesPose) {
    const zsplat::Camera camera = test_camera();
    const zt::Tensor camera_points =
        camera.world_to_camera(from_values({2.0F, 1.0F, 4.0F}, {1, 3}));
    const float* xyz = camera_points.data_ptr<float>();
    EXPECT_NEAR(xyz[0], 1.0F, 1e-6F);
    EXPECT_NEAR(xyz[1], 1.0F, 1e-6F);
    EXPECT_NEAR(xyz[2], 4.0F, 1e-6F);
}

TEST(CameraTest, ProjectsBatchOfPoints) {
    const zsplat::Camera camera = test_camera();
    const zt::Tensor pixels = camera.project(
        from_values({2.0F, 1.0F, 4.0F, 4.0F, 8.0F, 8.0F}, {2, 3}));
    ASSERT_EQ(pixels.size(0), 2);
    ASSERT_EQ(pixels.size(1), 2);
    const float* uv = pixels.data_ptr<float>();
    EXPECT_NEAR(uv[0], 400.0F, 1e-4F);
    EXPECT_NEAR(uv[1], 280.0F, 1e-4F);
    EXPECT_NEAR(uv[2], 450.0F, 1e-4F);
    EXPECT_NEAR(uv[3], 520.0F, 1e-4F);
}

TEST(CameraTest, QuaternionMagnitudeDoesNotAffectRotation) {
    zsplat::CameraPose pose;
    pose.rotation_wxyz = {1, 0, 1, 0};
    const auto expected = zsplat::pose_rotation_matrix(pose);
    for (float scale : {1e-30F, 1e30F}) {
        pose.rotation_wxyz = {scale, 0, scale, 0};
        EXPECT_EQ(zsplat::pose_rotation_matrix(pose), expected);
    }
}

TEST(CameraTest, RotatesWithWxyzQuaternion) {
    // 90 degrees about y: world -x becomes camera +z, so the point lands on
    // the principal point. The quaternion is left unnormalized on purpose.
    zsplat::PinholeIntrinsics intrinsics;
    intrinsics.width = 640;
    intrinsics.height = 480;
    intrinsics.fx = 400.0F;
    intrinsics.fy = 320.0F;
    intrinsics.cx = 300.0F;
    intrinsics.cy = 200.0F;
    zsplat::CameraPose pose;
    const float half_root_two = std::sqrt(0.5F);
    pose.rotation_wxyz = {
        2.0F * half_root_two, 0.0F, 2.0F * half_root_two, 0.0F};
    const zsplat::Camera camera(intrinsics, pose);
    const zt::Tensor pixels =
        camera.project(from_values({-1.0F, 0.0F, 0.0F}, {1, 3}));
    const float* uv = pixels.data_ptr<float>();
    EXPECT_NEAR(uv[0], 300.0F, 1e-4F);
    EXPECT_NEAR(uv[1], 200.0F, 1e-4F);
}

TEST(CameraTest, PixelCoordinatesAreContinuous) {
    // The world point chosen so its projection is the top-left pixel center
    // (0.5, 0.5), pinning the continuous-coordinate convention.
    const zsplat::Camera camera = test_camera();
    const float x = 4.0F * (0.5F - 300.0F) / 400.0F;
    const float y = 4.0F * (0.5F - 200.0F) / 320.0F;
    const zt::Tensor pixels =
        camera.project(from_values({x + 1.0F, y, 4.0F}, {1, 3}));
    const float* uv = pixels.data_ptr<float>();
    EXPECT_NEAR(uv[0], 0.5F, 1e-4F);
    EXPECT_NEAR(uv[1], 0.5F, 1e-4F);
}

TEST(CameraTest, ProjectAllocatesNewTensor) {
    const zsplat::Camera camera = test_camera();
    const zt::Tensor world = from_values({2.0F, 1.0F, 4.0F}, {1, 3});
    const zt::Tensor pixels = camera.project(world);
    EXPECT_NE(pixels.GetBlob(), world.GetBlob());
    EXPECT_EQ(world.size(0), 1);
    EXPECT_EQ(world.data_ptr<float>()[0], 2.0F);
}

TEST(CameraTest, ProjectsEmptyPointSet) {
    const zsplat::Camera camera = test_camera();
    const zt::Tensor pixels = camera.project(zt::empty({0, 3}));
    EXPECT_EQ(pixels.size(0), 0);
    EXPECT_EQ(pixels.size(1), 2);
}

TEST(CameraTest, RejectsUndefinedPoints) {
    const zsplat::Camera camera = test_camera();
    EXPECT_THROW(camera.project(zt::Tensor{}), std::runtime_error);
}

TEST(CameraTest, RejectsWrongWidth) {
    const zsplat::Camera camera = test_camera();
    EXPECT_THROW(camera.project(zt::zeros({1, 2})), std::runtime_error);
}

TEST(CameraTest, RejectsWrongRank) {
    const zsplat::Camera camera = test_camera();
    EXPECT_THROW(camera.project(zt::zeros({3})), std::runtime_error);
}

TEST(CameraTest, RejectsWrongDtype) {
    const zsplat::Camera camera = test_camera();
    EXPECT_THROW(camera.project(zt::zeros({1, 3}, zt::dtype(zt::kInt))),
                 std::runtime_error);
}

TEST(CameraTest, ResizePreservesPoseAndScalesOffCenterIntrinsics) {
    const auto camera = test_camera();
    const auto resized = camera.resized(320, 960);
    EXPECT_EQ(resized.model(), zsplat::CameraModel::Pinhole);
    EXPECT_EQ(resized.width(), 320);
    EXPECT_EQ(resized.height(), 960);
    EXPECT_EQ(resized.pose().translation, camera.pose().translation);
    const auto& k = resized.intrinsics_as<zsplat::PinholeIntrinsics>();
    EXPECT_FLOAT_EQ(k.fx, 200);
    EXPECT_FLOAT_EQ(k.fy, 640);
    EXPECT_FLOAT_EQ(k.cx, 150);
    EXPECT_FLOAT_EQ(k.cy, 400);
    EXPECT_EQ(camera.width(), 640);
    EXPECT_THROW(camera.resized(0, 1), std::runtime_error);
}

TEST(CameraTest, UnprojectsRotatedAndTranslatedCamera) {
    zsplat::CameraPose pose;
    pose.rotation_wxyz = {1, 0, 1, 0};
    pose.translation = {1, -2, 3};
    const zsplat::Camera camera({640, 480, 400, 320, 300, 200}, pose);
    const auto world = from_values({-1, 2, 3, -5, 1, 4}, {2, 3});
    const auto pixels = camera.project(world);
    const auto result = camera.unproject(pixels, from_values({4, 8}, {2}));
    ASSERT_EQ(result.size(0), 2);
    ASSERT_EQ(result.size(1), 3);
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(
            result.data_ptr<float>()[i], world.data_ptr<float>()[i], 1e-5F);
    }
}

TEST(CameraTest, UnprojectChecksInputContract) {
    const auto camera = test_camera();
    const auto uv = zt::zeros({2, 2});
    EXPECT_THROW(camera.unproject(uv, zt::zeros({1})), std::runtime_error);
    EXPECT_THROW(camera.unproject(uv, zt::zeros({2, 1})), std::runtime_error);
    EXPECT_THROW(camera.unproject(uv, zt::zeros({2}, zt::dtype(zt::kInt))),
                 std::runtime_error);
    EXPECT_THROW(camera.unproject(zt::empty({2, 3}), zt::zeros({2})),
                 std::runtime_error);
    const auto world = camera.unproject(zt::empty({0, 2}), zt::empty({0}));
    EXPECT_EQ(world.size(0), 0);
    EXPECT_EQ(world.size(1), 3);
}

TEST(CameraTest, OrthographicSizeAndPositionAreIndependentOfDepth) {
    zsplat::CameraPose pose;
    pose.translation = {1, -1, 2};
    const zsplat::Camera camera(
        zsplat::OrthographicIntrinsics{640, 480, 100, 80, 300, 200}, pose);
    EXPECT_EQ(camera.model(), zsplat::CameraModel::Orthographic);
    EXPECT_THROW(camera.intrinsics_as<zsplat::PinholeIntrinsics>(),
                 std::runtime_error);
    const auto world = from_values({0, 2, 1, 0, 2, 8}, {2, 3});
    const auto pixels = camera.project(world);
    const auto restored = camera.unproject(pixels, from_values({3, 10}, {2}));
    for (int i = 0; i < 2; ++i) {
        EXPECT_FLOAT_EQ(pixels.data_ptr<float>()[2 * i], 400);
        EXPECT_FLOAT_EQ(pixels.data_ptr<float>()[2 * i + 1], 280);
    }
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(
            restored.data_ptr<float>()[i], world.data_ptr<float>()[i], 1.e-5F);
    const auto resized = camera.resized(1280, 240);
    EXPECT_EQ(resized.model(), zsplat::CameraModel::Orthographic);
    const auto uv = resized.project_point({1, 1, 20});
    EXPECT_FLOAT_EQ(uv[0], 800);
    EXPECT_FLOAT_EQ(uv[1], 140);
    const auto point = resized.unproject_pixel(uv[0], uv[1], 30);
    EXPECT_EQ(point, (std::array<float, 3>{1, 1, 30}));
}

TEST(CameraTest, PinholeScalarHelpersUseCameraSpace) {
    const auto camera = test_camera();
    const auto uv = camera.project_point({1, 1, 4});
    EXPECT_EQ(uv, (std::array<float, 2>{400, 280}));
    const auto p = camera.unproject_pixel(uv[0], uv[1], 8);
    EXPECT_EQ(p, (std::array<float, 3>{2, 2, 8}));
}

TEST(CameraTest, RejectsInvalidOrthographicScale) {
    zsplat::OrthographicIntrinsics k{640, 480, 0, 80, 300, 200};
    EXPECT_THROW(zsplat::Camera(k, {}), std::runtime_error);
    k.sx = 32;
    k.sy = std::numeric_limits<float>::infinity();
    EXPECT_THROW(zsplat::Camera(k, {}), std::runtime_error);
}

TEST(CameraTest, NonlinearProjectionRoundTripsAndResizes) {
    const std::array<zsplat::CameraIntrinsics, 4> lenses{
        zsplat::FisheyeIntrinsics{640, 480, 110, 105, 315, 211, {.01F, .001F}},
        zsplat::EquirectangularIntrinsics{640, 480},
        zsplat::OpenCVIntrinsics{
            640, 480, 110, 105, 315, 211, {.01F, .001F, .0001F}, {.01F, -.01F}},
        zsplat::ThinPrismFisheyeIntrinsics{640,
                                           480,
                                           110,
                                           105,
                                           315,
                                           211,
                                           {.01F, .001F, .0001F, .00001F},
                                           {.01F, -.01F},
                                           {.003F, .004F}}};
    zsplat::CameraPose pose;
    pose.translation = {1, 2, 3};
    const auto world = from_values({-1, -2, -1, -3, 0, -2}, {2, 3});
    for (const auto& lens : lenses) {
        const zsplat::Camera camera(lens, pose);
        const auto pixels = camera.project(world);
        const bool axial = camera.model() == zsplat::CameraModel::OpenCV;
        const auto result =
            camera.unproject(pixels, from_values({2, axial ? 1.F : 3.F}, {2}));
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(
                result.data_ptr<float>()[i], world.data_ptr<float>()[i], 1e-5F);
        const auto resized = camera.resized(320, 960);
        const auto p = resized.project_point({-2, 2, 1});
        EXPECT_NEAR(p[0], pixels.data_ptr<float>()[2] * .5F, 1e-4F);
        EXPECT_NEAR(p[1], pixels.data_ptr<float>()[3] * 2, 1e-4F);
    }
}

TEST(CameraTest, FisheyeHandlesRearHemisphereAndInvalidDirections) {
    const zsplat::Camera camera(
        zsplat::FisheyeIntrinsics{800, 800, 100, 100, 400, 400}, {});
    const auto uv = camera.project_point({1, 0, -1});
    EXPECT_NEAR(uv[0], 400 + 75 * std::acos(-1.), 1e-4);
    const auto point = camera.unproject_pixel(uv[0], uv[1], std::sqrt(2.F));
    EXPECT_NEAR(point[2], -1, 1e-6);
    EXPECT_TRUE(std::isnan(camera.project_point({0, 0, -1})[0]));
    EXPECT_TRUE(std::isnan(camera.unproject_pixel(0, 0, 1)[0]));
}

TEST(CameraTest, EquirectangularWrapsAtRearAndMapsPoles) {
    const zsplat::Camera camera(zsplat::EquirectangularIntrinsics{720, 360},
                                {});
    EXPECT_FLOAT_EQ(camera.project_point({1, 0, 0})[0], 540);
    EXPECT_FLOAT_EQ(camera.project_point({0, -1, 0})[1], 0);
    for (float u : {0.F, 720.F}) {
        const auto p = camera.unproject_pixel(u, 180, 3);
        EXPECT_NEAR(p[0], 0, 1e-6);
        EXPECT_FLOAT_EQ(p[2], -3);
    }
}

TEST(CameraTest, OpenCVRejectsUnsupportedRadialCoefficient) {
    const zsplat::OpenCVIntrinsics k{100, 100, 25, 25, 50, 50, {0, 0, 0, 1}};
    EXPECT_THROW(zsplat::Camera(k, {}), std::runtime_error);
}

TEST(CameraTest, ThinPrismTermsUseTheUndistortedAnglePlane) {
    const zsplat::Camera camera(
        zsplat::ThinPrismFisheyeIntrinsics{
            640, 480, 100, 120, 320, 240, {.1F}, {.01F, .02F}, {.03F, .04F}},
        {});
    // Unit angle on +x gives x' = 1.1 + 3*p2 + sx1 and y' = p1 + sy1.
    const auto uv = camera.project_point({std::sin(1.F), 0, std::cos(1.F)});
    EXPECT_NEAR(uv[0], 439, 1e-4);
    EXPECT_NEAR(uv[1], 246, 1e-4);
}

TEST(CameraTest, OpenCVInvertsVisiblePointsWhenNewtonOvershoots) {
    // The first full Newton step passes the radial fold at sqrt(2).
    for (float p : {0.F, .001F}) {
        const zsplat::OpenCVIntrinsics k{
            640, 200, 200, 200, 320, 100, {.5F, -.2F}, {p, 0}};
        const zsplat::Camera camera(k, {});
        const auto uv = camera.project_point({1.2F, 0, 1});
        EXPECT_NEAR(uv[0], 633.2672F, 1e-4F);
        EXPECT_NEAR(uv[1], 100 + 288 * p, 1e-4F);
        const auto point = camera.unproject_pixel(uv[0], uv[1], 1);
        EXPECT_NEAR(point[0], 1.2F, 1e-6F);
        EXPECT_NEAR(point[1], 0, 1e-6F);
    }
}

TEST(CameraTest, RejectsFoldedDistortionEvenWhenLocalSlopeRecovers) {
    zsplat::OpenCVIntrinsics k{640, 480, 100, 100, 320, 240, {-.25F}};
    const zsplat::Camera camera(k, {});
    EXPECT_NEAR(camera.distortion_limit_squared(), 4. / 3., 1e-6);
    EXPECT_FLOAT_EQ(camera.project_point({1, 0, 1})[0], 395);
    EXPECT_TRUE(std::isnan(camera.project_point({2, 0, 1})[0]));
    EXPECT_TRUE(std::isnan(camera.unproject_pixel(420, 240, 1)[0]));
    // The radial derivative is 1 - 3t + 1.25t^2. Both local slopes
    // are positive again at t = 4, beyond the second root.
    k.radial = {-1, .25F};
    const zsplat::Camera folded(k, {});
    EXPECT_NEAR(folded.distortion_limit_squared(), .4, 1e-6);
    EXPECT_TRUE(std::isnan(folded.project_point({2, 0, 1})[0]));
    k.radial = {1};
    k.tangential = {0, -2.F / 3};
    const zsplat::Camera mixed(k, {});
    EXPECT_TRUE(std::isnan(mixed.project_point({1.1F, 0, 1})[0]));
    EXPECT_TRUE(std::isfinite(mixed.project_point({0.01F, 0, 1})[0]));
    // Tangential folds must be checked even for zero radial coefficients.
    k.radial = {};
    k.tangential = {0, -.5F};
    const zsplat::Camera tangential(k, {});
    EXPECT_TRUE(std::isnan(tangential.project_point({2, 0, 1})[0]));
}

TEST(CameraTest, FisheyeRejectsRepeatedStationaryPoint) {
    // Derivative (1 - 15t)^2, with no sign change.
    const zsplat::Camera camera(
        zsplat::FisheyeIntrinsics{640, 480, 100, 100, 320, 240, {-10, 45}}, {});
    EXPECT_NEAR(camera.distortion_limit_squared(), 1. / 15., 1e-6);
    EXPECT_TRUE(std::isnan(camera.project_point({1, 0, 1})[0]));
}
}  // namespace
