#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/PinholeCamera.h"

#include <gtest/gtest.h>

namespace {

// Allocates a float32 tensor copied from `values`, viewed as `shape`.
zt::Tensor from_values(std::vector<float> values, std::vector<int64_t> shape) {
    zt::Tensor tensor = zt::empty(shape);
    std::copy(values.begin(), values.end(), tensor.data_ptr<float>());
    return tensor;
}

// The roadmap stage-1 acceptance camera: 640x480, independent focal lengths
// and an off-center principal point, identity rotation, t = (-1, 0, 0).
zsplat::PinholeCamera roadmap_camera() {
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

TEST(PinholeCameraTest, ProjectsRoadmapExample) {
    const zsplat::PinholeCamera camera = roadmap_camera();
    const zt::Tensor pixels =
        camera.project(from_values({2.0F, 1.0F, 4.0F}, {1, 3}));
    ASSERT_EQ(pixels.dim(), 2);
    ASSERT_EQ(pixels.size(0), 1);
    ASSERT_EQ(pixels.size(1), 2);
    const float* uv = pixels.data_ptr<float>();
    EXPECT_NEAR(uv[0], 400.0F, 1e-4F);
    EXPECT_NEAR(uv[1], 280.0F, 1e-4F);
}

TEST(PinholeCameraTest, WorldToCameraAppliesPose) {
    const zsplat::PinholeCamera camera = roadmap_camera();
    const zt::Tensor camera_points =
        camera.world_to_camera(from_values({2.0F, 1.0F, 4.0F}, {1, 3}));
    const float* xyz = camera_points.data_ptr<float>();
    EXPECT_NEAR(xyz[0], 1.0F, 1e-6F);
    EXPECT_NEAR(xyz[1], 1.0F, 1e-6F);
    EXPECT_NEAR(xyz[2], 4.0F, 1e-6F);
}

TEST(PinholeCameraTest, ProjectsBatchOfPoints) {
    const zsplat::PinholeCamera camera = roadmap_camera();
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

TEST(PinholeCameraTest, RotatesWithWxyzQuaternion) {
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
    const zsplat::PinholeCamera camera(intrinsics, pose);
    const zt::Tensor pixels =
        camera.project(from_values({-1.0F, 0.0F, 0.0F}, {1, 3}));
    const float* uv = pixels.data_ptr<float>();
    EXPECT_NEAR(uv[0], 300.0F, 1e-4F);
    EXPECT_NEAR(uv[1], 200.0F, 1e-4F);
}

TEST(PinholeCameraTest, PixelCoordinatesAreContinuous) {
    // The world point chosen so its projection is the top-left pixel center
    // (0.5, 0.5), pinning the continuous-coordinate convention.
    const zsplat::PinholeCamera camera = roadmap_camera();
    const float x = 4.0F * (0.5F - 300.0F) / 400.0F;
    const float y = 4.0F * (0.5F - 200.0F) / 320.0F;
    const zt::Tensor pixels =
        camera.project(from_values({x + 1.0F, y, 4.0F}, {1, 3}));
    const float* uv = pixels.data_ptr<float>();
    EXPECT_NEAR(uv[0], 0.5F, 1e-4F);
    EXPECT_NEAR(uv[1], 0.5F, 1e-4F);
}

TEST(PinholeCameraTest, ProjectAllocatesNewTensor) {
    const zsplat::PinholeCamera camera = roadmap_camera();
    const zt::Tensor world = from_values({2.0F, 1.0F, 4.0F}, {1, 3});
    const zt::Tensor pixels = camera.project(world);
    EXPECT_NE(pixels.GetBlob(), world.GetBlob());
    EXPECT_EQ(world.size(0), 1);
    EXPECT_EQ(world.data_ptr<float>()[0], 2.0F);
}

TEST(PinholeCameraTest, ProjectsEmptyPointSet) {
    const zsplat::PinholeCamera camera = roadmap_camera();
    const zt::Tensor pixels = camera.project(zt::empty({0, 3}));
    EXPECT_EQ(pixels.size(0), 0);
    EXPECT_EQ(pixels.size(1), 2);
}

TEST(PinholeCameraTest, RejectsUndefinedPoints) {
    const zsplat::PinholeCamera camera = roadmap_camera();
    EXPECT_THROW(camera.project(zt::Tensor{}), std::runtime_error);
}

TEST(PinholeCameraTest, RejectsWrongWidth) {
    const zsplat::PinholeCamera camera = roadmap_camera();
    EXPECT_THROW(camera.project(zt::zeros({1, 2})), std::runtime_error);
}

TEST(PinholeCameraTest, RejectsWrongRank) {
    const zsplat::PinholeCamera camera = roadmap_camera();
    EXPECT_THROW(camera.project(zt::zeros({3})), std::runtime_error);
}

TEST(PinholeCameraTest, RejectsWrongDtype) {
    const zsplat::PinholeCamera camera = roadmap_camera();
    EXPECT_THROW(camera.project(zt::zeros({1, 3}, zt::dtype(zt::kInt))),
                 std::runtime_error);
}

}  // namespace
