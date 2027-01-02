#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/Colmap.h"
#include "zsplat/Scene.h"

#include <gtest/gtest.h>

namespace {

// Little-endian writer for COLMAP binary records.
class BinWriter {
public:
    template<typename T>
    void put(T value) {
        const char* bytes = reinterpret_cast<const char*>(&value);
        buffer_.insert(buffer_.end(), bytes, bytes + sizeof(T));
    }
    void put_cstring(const std::string& value) {
        buffer_.insert(buffer_.end(), value.begin(), value.end());
        buffer_.push_back('\0');
    }
    void put_u16_be(uint16_t value) {  // JPEG multibyte fields are big-endian.
        buffer_.push_back(static_cast<char>(value >> 8));
        buffer_.push_back(static_cast<char>(value & 0xFF));
    }
    void write_to(const std::string& path) const {
        std::ofstream stream(path, std::ios::binary);
        stream.write(buffer_.data(),
                     static_cast<std::streamsize>(buffer_.size()));
    }

private:
    std::vector<char> buffer_;
};

struct KeyPoint {
    double x;
    double y;
    int64_t point3D_id;
};

struct RawImage {
    int32_t id;
    std::array<double, 4> qvec_wxyz;
    std::array<double, 3> tvec;
    int32_t camera_id;
    std::string name;
    std::vector<KeyPoint> points2D;
};

struct RawPoint {
    int64_t id;
    std::array<double, 3> xyz;
    std::array<uint8_t, 3> rgb;
};

void write_cameras(const std::string& path,
                   const std::vector<std::vector<double>>& intrinsics,
                   int32_t model_id = 1,
                   uint64_t width = 200,
                   uint64_t height = 100) {
    BinWriter writer;
    writer.put<uint64_t>(intrinsics.size());
    for (size_t i = 0; i < intrinsics.size(); ++i) {
        writer.put<int32_t>(static_cast<int32_t>(i + 1));  // camera id.
        writer.put<int32_t>(model_id);
        writer.put<uint64_t>(width);
        writer.put<uint64_t>(height);
        for (double param : intrinsics[i]) {
            writer.put<double>(param);
        }
    }
    writer.write_to(path);
}

void write_images(const std::string& path,
                  const std::vector<RawImage>& images) {
    BinWriter writer;
    writer.put<uint64_t>(images.size());
    for (const RawImage& image : images) {
        writer.put<int32_t>(image.id);
        for (double q : image.qvec_wxyz) writer.put<double>(q);
        for (double t : image.tvec) writer.put<double>(t);
        writer.put<int32_t>(image.camera_id);
        writer.put_cstring(image.name);
        writer.put<uint64_t>(image.points2D.size());
        for (const KeyPoint& keypoint : image.points2D) {
            writer.put<double>(keypoint.x);
            writer.put<double>(keypoint.y);
            writer.put<int64_t>(keypoint.point3D_id);
        }
    }
    writer.write_to(path);
}

void write_points(const std::string& path,
                  const std::vector<RawPoint>& points) {
    BinWriter writer;
    writer.put<uint64_t>(points.size());
    for (const RawPoint& point : points) {
        writer.put<int64_t>(point.id);
        for (double c : point.xyz) writer.put<double>(c);
        for (uint8_t c : point.rgb) writer.put<uint8_t>(c);
        writer.put<double>(0.5);  // Reprojection error.
        writer.put<uint64_t>(0);  // Empty track.
    }
    writer.write_to(path);
}

// Minimal JPEG carrying only SOI + SOF0 with the requested extent; the
// loader probes headers only.
void write_jpeg(const std::string& path, uint16_t width, uint16_t height) {
    BinWriter writer;
    writer.put<uint8_t>(0xFF);
    writer.put<uint8_t>(0xD8);  // SOI.
    writer.put<uint8_t>(0xFF);
    writer.put<uint8_t>(0xC0);  // SOF0.
    writer.put_u16_be(15);      // Segment length.
    writer.put<uint8_t>(8);     // Precision.
    writer.put_u16_be(height);
    writer.put_u16_be(width);
    writer.write_to(path);
}

std::vector<RawImage> two_camera_images() {
    return {
        RawImage{1,
                 {1.0, 0.0, 0.0, 0.0},
                 {0.1, 0.2, 0.3},
                 1,
                 "a.jpg",
                 {{10.0, 20.0, 7}, {30.0, 40.0, -1}, {50.0, 60.0, 9}}},
        RawImage{2,
                 {0.5, 0.5, 0.5, 0.5},
                 {-1.0, 0.0, 2.0},
                 1,
                 "b.jpg",
                 {{1.5, 2.5, 100}}},
        RawImage{5, {0.9, -0.1, -0.2, -0.05}, {0.0, 1.0, -2.0}, 2, "c.jpg", {}},
    };
}

std::vector<RawPoint> three_points() {
    return {
        RawPoint{7, {1.0, 2.0, 3.0}, {255, 0, 0}},
        RawPoint{9, {-1.5, 0.25, 10.0}, {0, 255, 0}},
        RawPoint{100, {0.0, 0.0, 0.0}, {1, 2, 3}},
    };
}

class ColmapTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string test_name =
            ::testing::UnitTest::GetInstance()->current_test_info()->name();
        sparse_dir_ = ::testing::TempDir() + "/" + test_name + "/sparse/0";
        image_dir_ = ::testing::TempDir() + "/" + test_name + "/images";
        ASSERT_EQ(
            std::system(("mkdir -p '" + sparse_dir_ + "' '" + image_dir_ + "'")
                            .c_str()),
            0);
    }

    zsplat::ColmapSparseOptions options() const { return {sparse_dir_, ""}; }

    zsplat::ColmapSparseOptions options_with_images() const {
        return {sparse_dir_, image_dir_};
    }

    void write_reference_model() const {
        write_cameras(
            sparse_dir_ + "/cameras.bin",
            {{{100.0, 90.0, 60.0, 40.0}}, {{50.0, 51.0, 25.0, 12.0}}});
        write_images(sparse_dir_ + "/images.bin", two_camera_images());
        write_points(sparse_dir_ + "/points3D.bin", three_points());
    }

    std::string sparse_dir_;
    std::string image_dir_;
};

TEST_F(ColmapTest, LoadsCamerasImagesAndPoints) {
    write_reference_model();
    const zsplat::Scene scene = zsplat::load_colmap_sparse(options());

    ASSERT_EQ(scene.cameras.size(), 2);
    EXPECT_EQ(scene.cameras[0].id, 1);
    const auto& first_k =
        std::get<zsplat::PinholeIntrinsics>(scene.cameras[0].intrinsics);
    EXPECT_EQ(first_k.width, 200);
    EXPECT_EQ(first_k.height, 100);
    EXPECT_FLOAT_EQ(first_k.fx, 100.0F);
    EXPECT_FLOAT_EQ(first_k.fy, 90.0F);
    EXPECT_FLOAT_EQ(first_k.cx, 60.0F);
    EXPECT_FLOAT_EQ(first_k.cy, 40.0F);
    const auto& second_k =
        std::get<zsplat::PinholeIntrinsics>(scene.cameras[1].intrinsics);
    EXPECT_FLOAT_EQ(second_k.fx, 50.0F);

    ASSERT_EQ(scene.images.size(), 3);
    const zsplat::Image& first = scene.images[0];
    EXPECT_EQ(first.id, 1);
    EXPECT_EQ(first.name, "a.jpg");
    EXPECT_EQ(first.camera_id, 1);
    EXPECT_EQ(first.pose.rotation_wxyz[0], 1.0F);
    EXPECT_EQ(first.pose.translation[0], 0.1F);
    ASSERT_EQ(first.keypoints.size(0), 3);
    ASSERT_EQ(first.keypoints.size(1), 2);
    EXPECT_FLOAT_EQ(first.keypoints.data_ptr<float>()[2], 30.0F);
    ASSERT_EQ(first.point3D_ids.size(0), 3);
    EXPECT_EQ(first.point3D_ids.data_ptr<int64_t>()[1], -1);
    const zsplat::Image& second = scene.images[1];
    EXPECT_FLOAT_EQ(second.pose.rotation_wxyz[3], 0.5F);
    EXPECT_FLOAT_EQ(second.pose.translation[2], 2.0F);
    EXPECT_EQ(scene.images[2].id, 5);
    EXPECT_EQ(scene.images[2].keypoints.size(0), 0);

    ASSERT_EQ(scene.points.xyz.size(0), 3);
    ASSERT_EQ(scene.points.rgb.size(1), 3);
    EXPECT_FLOAT_EQ(scene.points.xyz.data_ptr<float>()[3], -1.5F);
    EXPECT_EQ(scene.points.rgb.data_ptr<uint8_t>()[0], 255);
    EXPECT_EQ(scene.points.rgb.data_ptr<uint8_t>()[4], 255);
    EXPECT_EQ(scene.points.point_row(7), 0);
    EXPECT_EQ(scene.points.point_row(100), 2);
    EXPECT_EQ(scene.points.point_row(12345), -1);

    EXPECT_NE(scene.camera(2), nullptr);
    EXPECT_EQ(scene.camera(3), nullptr);
    EXPECT_EQ(scene.image(5)->name, "c.jpg");
    EXPECT_EQ(scene.image(3), nullptr);
}

TEST_F(ColmapTest, ReprojectsSyntheticObservations) {
    // Identity rotation, t = (0, 0, -5): points at z = 10 sit 5 units in
    // front of the camera, so their exact pixel positions are known.
    const std::vector<std::array<double, 3>> world = {
        {0.0, 0.0, 10.0}, {1.0, -2.0, 10.0}, {0.5, 1.0, 20.0}};
    std::vector<KeyPoint> observed;
    const int64_t point_ids[3] = {7, 9, 100};
    for (int i = 0; i < 3; ++i) {
        const double u = 60.0 + 100.0 * world[i][0] / (world[i][2] - 5.0);
        const double v = 40.0 + 90.0 * world[i][1] / (world[i][2] - 5.0);
        observed.push_back({u, v, point_ids[i]});
    }
    observed.push_back({1.0, 1.0, -1});  // Unassociated keypoint.
    write_cameras(sparse_dir_ + "/cameras.bin", {{{100.0, 90.0, 60.0, 40.0}}});
    write_images(
        sparse_dir_ + "/images.bin",
        {RawImage{
            1, {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, -5.0}, 1, "a.jpg", observed}});
    write_points(sparse_dir_ + "/points3D.bin",
                 {RawPoint{7, world[0], {255, 0, 0}},
                  RawPoint{9, world[1], {0, 255, 0}},
                  RawPoint{100, world[2], {1, 2, 3}}});

    const zsplat::Scene scene = zsplat::load_colmap_sparse(options());
    const zsplat::Image* image = scene.image(1);
    ASSERT_NE(image, nullptr);
    const zsplat::Camera camera = zsplat::camera_for(scene, *image);

    // Gather the world rows and expected pixels of the unique associations.
    std::unordered_set<int64_t> seen;
    std::vector<int64_t> rows;
    std::vector<float> expected;
    const int64_t num_keypoints = image->point3D_ids.size(0);
    for (int64_t k = 0; k < num_keypoints; ++k) {
        const int64_t point_id = image->point3D_ids.data_ptr<int64_t>()[k];
        if (point_id == -1 || !seen.insert(point_id).second) {
            continue;
        }
        rows.push_back(scene.points.point_row(point_id));
        expected.push_back(image->keypoints.data_ptr<float>()[2 * k]);
        expected.push_back(image->keypoints.data_ptr<float>()[2 * k + 1]);
    }
    ASSERT_EQ(rows.size(), 3);

    zt::Tensor world_tensor = zt::empty({3, 3});
    for (int i = 0; i < 3; ++i) {
        std::memcpy(world_tensor.data_ptr<float>() + 3 * i,
                    scene.points.xyz.data_ptr<float>() + 3 * rows[i],
                    3 * sizeof(float));
    }
    const zt::Tensor uv = camera.project(world_tensor);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(uv.data_ptr<float>()[2 * i], expected[2 * i], 1e-3F);
        EXPECT_NEAR(
            uv.data_ptr<float>()[2 * i + 1], expected[2 * i + 1], 1e-3F);
    }
}

TEST_F(ColmapTest, ScalesIntrinsicsToActualImageSize) {
    write_reference_model();
    write_jpeg(image_dir_ + "/a.jpg", 100, 50);
    write_jpeg(image_dir_ + "/b.jpg", 100, 50);
    // Image 5 uses camera 2 and stays at the cameras.bin size.
    write_jpeg(image_dir_ + "/c.jpg", 200, 100);

    const zsplat::Scene scene =
        zsplat::load_colmap_sparse(options_with_images());
    const zsplat::SceneCamera* camera = scene.camera(1);
    ASSERT_NE(camera, nullptr);
    const auto& rescaled =
        std::get<zsplat::PinholeIntrinsics>(camera->intrinsics);
    EXPECT_EQ(rescaled.width, 100);
    EXPECT_EQ(rescaled.height, 50);
    EXPECT_FLOAT_EQ(rescaled.fx, 50.0F);
    EXPECT_FLOAT_EQ(rescaled.fy, 45.0F);
    EXPECT_FLOAT_EQ(rescaled.cx, 30.0F);
    EXPECT_FLOAT_EQ(rescaled.cy, 20.0F);
    const auto& kept =
        std::get<zsplat::PinholeIntrinsics>(scene.camera(2)->intrinsics);
    EXPECT_FLOAT_EQ(kept.fx, 50.0F);
    EXPECT_EQ(kept.width, 200);
}

TEST_F(ColmapTest, RejectsInconsistentSizesForSharedCamera) {
    write_reference_model();
    write_jpeg(image_dir_ + "/a.jpg", 100, 50);
    write_jpeg(image_dir_ + "/b.jpg", 101, 50);
    write_jpeg(image_dir_ + "/c.jpg", 200, 100);
    EXPECT_THROW(zsplat::load_colmap_sparse(options_with_images()),
                 std::runtime_error);
}

TEST_F(ColmapTest, RejectsMissingImageFile) {
    write_reference_model();
    write_jpeg(image_dir_ + "/a.jpg", 100, 50);
    write_jpeg(image_dir_ + "/b.jpg", 100, 50);
    // c.jpg intentionally absent.
    EXPECT_THROW(zsplat::load_colmap_sparse(options_with_images()),
                 std::runtime_error);
}

TEST_F(ColmapTest, RejectsUnsupportedCameraModel) {
    write_cameras(sparse_dir_ + "/cameras.bin",
                  {{{100.0, 90.0, 60.0, 40.0, 0.0, 0.0, 0.0}}},
                  /*model_id=*/2);
    write_images(sparse_dir_ + "/images.bin", two_camera_images());
    write_points(sparse_dir_ + "/points3D.bin", three_points());
    EXPECT_THROW(zsplat::load_colmap_sparse(options()), std::runtime_error);
}

TEST_F(ColmapTest, RejectsUnknownCameraReference) {
    write_reference_model();
    write_cameras(sparse_dir_ + "/cameras.bin", {{{100.0, 90.0, 60.0, 40.0}}});
    EXPECT_THROW(zsplat::load_colmap_sparse(options()), std::runtime_error);
}

TEST_F(ColmapTest, RejectsUnknownPointReference) {
    write_reference_model();
    write_points(
        sparse_dir_ + "/points3D.bin",
        {RawPoint{7, {1, 2, 3}, {0, 0, 0}}, RawPoint{9, {1, 2, 3}, {0, 0, 0}}});
    EXPECT_THROW(zsplat::load_colmap_sparse(options()), std::runtime_error);
}

TEST_F(ColmapTest, RejectsTruncatedFiles) {
    write_reference_model();
    std::ifstream stream(sparse_dir_ + "/points3D.bin", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)),
                            std::istreambuf_iterator<char>());
    stream.close();
    bytes.resize(bytes.size() - 10);
    std::ofstream truncated(sparse_dir_ + "/points3D.bin", std::ios::binary);
    truncated.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    EXPECT_THROW(zsplat::load_colmap_sparse(options()), std::runtime_error);
}

}  // namespace
