#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/Init.h"

#include <gtest/gtest.h>

namespace {

constexpr double kShC0 = 0.28209479177387814;

zsplat::SparsePoints make_points(const std::vector<float>& xyz,
                                 const std::vector<uint8_t>& rgb) {
    const int64_t count = static_cast<int64_t>(xyz.size() / 3);
    zsplat::SparsePoints points;
    points.xyz = zt::empty({count, 3});
    for (size_t i = 0; i < xyz.size(); ++i) {
        points.xyz.data_ptr<float>()[i] = xyz[i];
    }
    points.rgb = zt::empty({count, 3}, zt::TensorOptions().dtype(zt::kByte));
    for (size_t i = 0; i < rgb.size(); ++i) {
        points.rgb.data_ptr<uint8_t>()[i] = rgb[i];
    }
    return points;
}

TEST(InitTest, AppliesPresetScaleAndOpacity) {
    auto points = make_points({0, 0, 0, 2, 0, 0}, {0, 0, 0, 0, 0, 0});
    auto cloud = zsplat::init_from_points(points, 3, .1F, .5F);
    EXPECT_NEAR(cloud.log_scales().exp().data_ptr<float>()[0], .2F, 1e-6);
    EXPECT_FLOAT_EQ(cloud.opacity_logits().data_ptr<float>()[0], 0);
    EXPECT_ANY_THROW(zsplat::init_from_points(points, 3, 0, .5F));
    EXPECT_ANY_THROW(zsplat::init_from_points(points, 3, 1, 1));
}

TEST(InitTest, CopiesCentersAndConvertsColors) {
    const zsplat::SparsePoints points =
        make_points({1, -2, 3, 4, 5, -6}, {0, 128, 255, 255, 0, 0});
    const zsplat::GaussianCloud cloud = zsplat::init_from_points(points);

    ASSERT_EQ(cloud.size(), 2);
    ASSERT_EQ(cloud.sh_degree(), 3);
    const float* means = cloud.means().data_ptr<float>();
    EXPECT_FLOAT_EQ(means[0], 1);
    EXPECT_FLOAT_EQ(means[5], -6);
    const float* dc = cloud.sh_dc().data_ptr<float>();
    const double expected0[6] = {(0 / 255.0 - 0.5) / kShC0,
                                 (128 / 255.0 - 0.5) / kShC0,
                                 (255 / 255.0 - 0.5) / kShC0,
                                 (255 / 255.0 - 0.5) / kShC0,
                                 (0 / 255.0 - 0.5) / kShC0,
                                 (0 / 255.0 - 0.5) / kShC0};
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(dc[i], expected0[i], 1e-6) << "channel " << i;
    }
    // SH2RGB inverts the conversion within quantization error.
    const uint8_t* rgb = points.rgb.data_ptr<uint8_t>();
    for (int i = 0; i < 6; ++i) {
        EXPECT_LE(std::abs((dc[i] * kShC0 + 0.5) * 255.0 -
                           static_cast<double>(rgb[i])),
                  1.0);
    }
}

TEST(InitTest, ZerosHigherOrdersAndIdentities) {
    const zsplat::SparsePoints points = make_points({0, 0, 0}, {10, 20, 30});
    const zsplat::GaussianCloud cloud = zsplat::init_from_points(points, 3);
    ASSERT_EQ(cloud.sh_rest().dim(), 3);
    ASSERT_EQ(cloud.sh_rest().size(1), 15);
    ASSERT_EQ(cloud.sh_rest().size(2), 3);
    EXPECT_EQ(cloud.sh_rest().numel(), 45);
    for (int64_t i = 0; i < cloud.sh_rest().numel(); ++i) {
        EXPECT_EQ(cloud.sh_rest().data_ptr<float>()[i], 0);
    }
    const float* rotations = cloud.rotations().data_ptr<float>();
    EXPECT_FLOAT_EQ(rotations[0], 1);
    EXPECT_FLOAT_EQ(rotations[1], 0);
    EXPECT_FLOAT_EQ(rotations[3], 0);
    EXPECT_NEAR(
        cloud.opacity_logits().data_ptr<float>()[0], std::log(0.1 / 0.9), 1e-6);
}

TEST(InitTest, ScalesFromThreeNearestPoints) {
    // Unit-square corners: every point's 3 nearest sit at squared distances
    // 1, 1 and 2, so the mean is 4/3.
    const zsplat::SparsePoints points = make_points(
        {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0},
        {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255});
    const zsplat::GaussianCloud cloud = zsplat::init_from_points(points);
    const float expected = static_cast<float>(0.5 * std::log(4.0 / 3.0));
    const float* scales = cloud.log_scales().data_ptr<float>();
    for (int i = 0; i < 12; ++i) {
        EXPECT_NEAR(scales[i], expected, 1e-6) << "element " << i;
    }
}

TEST(InitTest, ScaleWithFewerThanThreeNeighbors) {
    // Two points 2 units apart: one neighbor each, squared distance 4.
    const zsplat::SparsePoints points =
        make_points({0, 0, 0, 2, 0, 0}, {0, 0, 0, 0, 0, 0});
    const zsplat::GaussianCloud cloud = zsplat::init_from_points(points);
    const float expected = static_cast<float>(0.5 * std::log(4.0));
    EXPECT_NEAR(cloud.log_scales().data_ptr<float>()[0], expected, 1e-6);

    // A lone point falls back to the 1e-7 squared-distance clamp.
    const zsplat::SparsePoints single = make_points({5, 5, 5}, {0, 0, 0});
    const zsplat::GaussianCloud lone = zsplat::init_from_points(single);
    EXPECT_NEAR(lone.log_scales().data_ptr<float>()[0],
                static_cast<float>(0.5 * std::log(1e-7)),
                1e-6);
}

TEST(InitTest, AcceptsEmptyPoints) {
    const zsplat::SparsePoints points = make_points({}, {});
    const zsplat::GaussianCloud cloud = zsplat::init_from_points(points);
    EXPECT_EQ(cloud.size(), 0);
    EXPECT_EQ(cloud.sh_degree(), 3);
}

TEST(InitTest, ScalesMatchBruteForceNearestNeighbors) {
    // 137 deterministic pseudo-random points; a handful of rows are checked
    // against a brute-force 3-NN mean squared distance.
    std::vector<float> xyz;
    uint32_t state = 20261110;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) % 2000) / 100.0F - 10.0F;
    };
    for (int i = 0; i < 137 * 3; ++i) {
        xyz.push_back(next());
    }
    const zsplat::SparsePoints points =
        make_points(xyz, std::vector<uint8_t>(137 * 3, 128));
    const zsplat::GaussianCloud cloud = zsplat::init_from_points(points);

    for (int64_t n : {int64_t{0}, int64_t{5}, int64_t{61}, int64_t{136}}) {
        std::vector<double> distances;
        for (int64_t m = 0; m < 137; ++m) {
            if (m == n) {
                continue;
            }
            double d2 = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double d = xyz[3 * n + c] - xyz[3 * m + c];
                d2 += d * d;
            }
            distances.push_back(d2);
        }
        std::sort(distances.begin(), distances.end());
        const double mean = (distances[0] + distances[1] + distances[2]) / 3.0;
        const float expected =
            static_cast<float>(0.5 * std::log(std::max(mean, 1e-7)));
        EXPECT_NEAR(cloud.log_scales().data_ptr<float>()[3 * n], expected, 1e-5)
            << "point " << n;
    }
}

TEST(InitTest, HonorsDegreeParameter) {
    const zsplat::SparsePoints points = make_points({0, 0, 0}, {1, 2, 3});
    EXPECT_EQ(zsplat::init_from_points(points, 1).sh_rest().size(1), 3);
    EXPECT_EQ(zsplat::init_from_points(points, 0).sh_rest().numel(), 0);
    EXPECT_THROW(zsplat::init_from_points(points, 4), std::runtime_error);
}

TEST(InitTest, RejectsStridedPoints) {
    zsplat::SparsePoints points;
    // Sliced rows keep a gap between rows: a non-contiguous [2, 3] view.
    points.xyz = zt::zeros({4, 3}).slice(0, 0, 4, 3);
    points.rgb = zt::zeros({2, 3}, zt::TensorOptions().dtype(zt::kByte));
    EXPECT_FALSE(points.xyz.is_contiguous());
    EXPECT_THROW(zsplat::init_from_points(points), std::runtime_error);
}

}  // namespace
