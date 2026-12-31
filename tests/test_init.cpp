#include <cmath>
#include <cstdint>
#include <limits>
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

TEST(InitTest, MrnfUsesTwoNearestDistancesAndRobustBounds) {
    // The central 75% spans ranks 1..8 on each axis. Its median span is
    // 50, so the distant last point cannot start with a scale above 5.
    const auto points =
        make_points({0,  0,  0, 1,  0,  0, 3,  0,  0, 10, 5,  0, 20,  10,  0,
                     30, 20, 0, 40, 30, 0, 50, 40, 0, 60, 50, 0, 990, 990, 0},
                    std::vector<uint8_t>(30, 128));
    for (float multiplier : {.1F, .2F}) {
        auto cloud = zsplat::init_mrnf_from_points(points, 2, multiplier, .5F);
        EXPECT_EQ(cloud.sh_degree(), 2);
        EXPECT_FLOAT_EQ(cloud.opacity_logits().data_ptr<float>()[0], 0);
        const auto scales = cloud.log_scales().exp();
        const auto* s = scales.data_ptr<float>();
        const auto ratio = multiplier / .1F;
        for (int axis = 0; axis < 3; ++axis) {
            EXPECT_NEAR(s[axis], ratio, 1e-6);
            EXPECT_NEAR(s[3 + axis], .75F * ratio, 1e-6);
            EXPECT_NEAR(s[6 + axis], 1.25F * ratio, 1e-6);
            EXPECT_NEAR(s[27 + axis], 5.F * ratio, 2e-6);
        }
    }
}

TEST(InitTest, MrnfLearningRatesUsePointSpanWithoutOutliers) {
    std::vector<float> xyz;
    for (int i = -5; i <= 5; ++i) {
        const float x = std::abs(i) < 5 ? float(i) : 1000.F * float(i);
        xyz.insert(xyz.end(), {x, 3.F * x, 2.F * x});
    }
    auto points = make_points(xyz, std::vector<uint8_t>(33));
    EXPECT_FLOAT_EQ(zsplat::mrnf_scene_extent(points), 16.F);
    points.xyz.slice(1, 1, 3).fill_(0.F);
    EXPECT_FLOAT_EQ(zsplat::mrnf_scene_extent(points), 8.F);
    points.xyz.fill_(0.F);
    EXPECT_FLOAT_EQ(zsplat::mrnf_scene_extent(points, 7.F), 7.F);
    EXPECT_ANY_THROW(zsplat::mrnf_scene_extent(points, 0.F));
}

TEST(InitTest, MrnfHandlesTinyAndDegenerateSeeds) {
    using zsplat::init_mrnf_from_points;
    for (int n : {0, 1, 2}) {
        auto points =
            make_points(std::vector<float>(3 * n), std::vector<uint8_t>(3 * n));
        auto actual = init_mrnf_from_points(points, 0, .1F, .5F);
        auto expected = zsplat::init_from_points(points, 0, .1F, .5F);
        ASSERT_EQ(actual.size(), n);
        for (int i = 0; i < 3 * n; ++i)
            EXPECT_FLOAT_EQ(actual.log_scales().data_ptr<float>()[i],
                            expected.log_scales().data_ptr<float>()[i]);
    }
    auto points = make_points(std::vector<float>(9), std::vector<uint8_t>(9));
    auto cloud = init_mrnf_from_points(points, 0, .1F, .5F);
    for (int i = 0; i < 9; ++i)
        EXPECT_FLOAT_EQ(cloud.log_scales().data_ptr<float>()[i],
                        std::log(.001F));
    points.xyz.data_ptr<float>()[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_ANY_THROW(init_mrnf_from_points(points, 0, .1F, .5F));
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
