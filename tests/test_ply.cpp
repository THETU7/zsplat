#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/GaussianCloud.h"
#include "zsplat/Ply.h"

#include <gtest/gtest.h>

namespace {

std::string temp_path(const std::string& name) {
    return ::testing::TempDir() + "/" + name + ".ply";
}

// Writes a binary little-endian PLY whose vertex element lists `properties`
// as float32 in that order; each row holds one float per property.
void write_test_ply(
    const std::string& path,
    const std::vector<std::string>& properties,
    const std::vector<std::vector<float>>& rows,
    const std::string& format_line = "format binary_little_endian 1.0") {
    std::string header = "ply\n" + format_line + "\nelement vertex " +
                         std::to_string(rows.size()) + "\n";
    for (const std::string& property : properties) {
        header += "property float " + property + "\n";
    }
    header += "end_header\n";
    std::ofstream stream(path, std::ios::binary);
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const std::vector<float>& row : rows) {
        stream.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
}

// A 3-gaussian cloud where every parameter value encodes its own position:
// sh_rest(n, k, c) = 1000 * n + 100 * k + c, so a wrong channel order or
// coefficient order shows up as a permutation of the expected value.
zsplat::GaussianCloud make_cloud(int sh_degree) {
    const int64_t n = 3;
    const int64_t rest = zsplat::sh_rest_count(sh_degree);
    zt::Tensor means = zt::empty({n, 3});
    zt::Tensor log_scales = zt::empty({n, 3});
    zt::Tensor rotations = zt::empty({n, 4});
    zt::Tensor opacity_logits = zt::empty({n, 1});
    zt::Tensor sh_dc = zt::empty({n, 3});
    zt::Tensor sh_rest = zt::empty({n, rest, 3});
    for (int64_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            means.data_ptr<float>()[3 * i + c] = static_cast<float>(10 * i + c);
            log_scales.data_ptr<float>()[3 * i + c] =
                static_cast<float>(-5 + i + c);
            sh_dc.data_ptr<float>()[3 * i + c] =
                static_cast<float>(0.5F * i - c);
        }
        for (int q = 0; q < 4; ++q) {
            rotations.data_ptr<float>()[4 * i + q] =
                static_cast<float>(i + 0.125F * q);
        }
        opacity_logits.data_ptr<float>()[i] = -2.0F * i + 0.5F;
        for (int64_t k = 0; k < rest; ++k) {
            for (int c = 0; c < 3; ++c) {
                sh_rest.data_ptr<float>()[(i * rest + k) * 3 + c] =
                    static_cast<float>(1000 * i + 100 * k + c);
            }
        }
    }
    return {means,
            log_scales,
            rotations,
            opacity_logits,
            sh_dc,
            sh_rest,
            sh_degree};
}

void expect_exact(const zt::Tensor& actual, const zt::Tensor& expected) {
    ASSERT_EQ(actual.dim(), expected.dim());
    for (int64_t d = 0; d < expected.dim(); ++d) {
        ASSERT_EQ(actual.size(d), expected.size(d)) << "dim " << d;
    }
    ASSERT_EQ(actual.numel(), expected.numel());
    if (expected.numel() == 0) {
        return;
    }
    EXPECT_TRUE(std::equal(expected.data_ptr<float>(),
                           expected.data_ptr<float>() + expected.numel(),
                           actual.data_ptr<float>()))
        << "tensors differ";
}

class PlyRoundTripTest : public ::testing::TestWithParam<int> {};

TEST_P(PlyRoundTripTest, PreservesEveryFieldExactly) {
    const int sh_degree = GetParam();
    const zsplat::GaussianCloud cloud = make_cloud(sh_degree);
    const std::string path =
        temp_path("roundtrip_deg" + std::to_string(sh_degree));
    zsplat::save_gaussian_ply(path, cloud);
    const zsplat::GaussianCloud loaded = zsplat::load_gaussian_ply(path);

    EXPECT_EQ(loaded.size(), cloud.size());
    EXPECT_EQ(loaded.sh_degree(), cloud.sh_degree());
    expect_exact(loaded.means(), cloud.means());
    expect_exact(loaded.log_scales(), cloud.log_scales());
    expect_exact(loaded.rotations(), cloud.rotations());
    expect_exact(loaded.opacity_logits(), cloud.opacity_logits());
    expect_exact(loaded.sh_dc(), cloud.sh_dc());
    // The encoding 1000*n + 100*k + c only survives if both the channel
    // grouping and the coefficient order match the property suffixes.
    expect_exact(loaded.sh_rest(), cloud.sh_rest());
}

INSTANTIATE_TEST_SUITE_P(Degrees,
                         PlyRoundTripTest,
                         ::testing::Values(0, 1, 2, 3));

TEST(PlyTest, EmptyCloudRoundTrip) {
    const zsplat::GaussianCloud cloud(zt::empty({0, 3}),
                                      zt::empty({0, 3}),
                                      zt::empty({0, 4}),
                                      zt::empty({0, 1}),
                                      zt::empty({0, 3}),
                                      zt::empty({0, 8, 3}),
                                      2);
    const std::string path = temp_path("empty");
    zsplat::save_gaussian_ply(path, cloud);
    const zsplat::GaussianCloud loaded = zsplat::load_gaussian_ply(path);
    EXPECT_EQ(loaded.size(), 0);
    EXPECT_EQ(loaded.sh_degree(), 2);
}

TEST(PlyTest, ReadsPropertiesInAnyOrder) {
    // coffee.ply-style layout: scales before the SH terms, no normals.
    write_test_ply(temp_path("shuffled"),
                   {"x",
                    "y",
                    "z",
                    "scale_0",
                    "scale_1",
                    "scale_2",
                    "f_dc_0",
                    "f_dc_1",
                    "f_dc_2",
                    "opacity",
                    "rot_0",
                    "rot_1",
                    "rot_2",
                    "rot_3"},
                   {{1, 2, 3, -4, -5, -6, 7, 8, 9, -10, 11, 12, 13, 14}});
    const zsplat::GaussianCloud loaded =
        zsplat::load_gaussian_ply(temp_path("shuffled"));
    ASSERT_EQ(loaded.size(), 1);
    EXPECT_EQ(loaded.sh_degree(), 0);
    const float* means = loaded.means().data_ptr<float>();
    EXPECT_FLOAT_EQ(means[0], 1);
    EXPECT_FLOAT_EQ(means[2], 3);
    const float* scales = loaded.log_scales().data_ptr<float>();
    EXPECT_FLOAT_EQ(scales[0], -4);
    EXPECT_FLOAT_EQ(scales[2], -6);
    const float* dc = loaded.sh_dc().data_ptr<float>();
    EXPECT_FLOAT_EQ(dc[0], 7);
    EXPECT_FLOAT_EQ(dc[2], 9);
    EXPECT_FLOAT_EQ(loaded.opacity_logits().data_ptr<float>()[0], -10);
    const float* rotations = loaded.rotations().data_ptr<float>();
    EXPECT_FLOAT_EQ(rotations[3], 14);
}

TEST(PlyTest, RejectsAsciiFormat) {
    write_test_ply(temp_path("ascii"),
                   {"x"},
                   {{1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
                   "format ascii 1.0");
    EXPECT_THROW(zsplat::load_gaussian_ply(temp_path("ascii")),
                 std::runtime_error);
}

TEST(PlyTest, RejectsBigEndianFormat) {
    write_test_ply(temp_path("be"),
                   {"x"},
                   {{1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
                   "format binary_big_endian 1.0");
    EXPECT_THROW(zsplat::load_gaussian_ply(temp_path("be")),
                 std::runtime_error);
}

TEST(PlyTest, RejectsMissingRequiredField) {
    // No opacity column.
    write_test_ply(temp_path("no_opacity"),
                   {"x",
                    "y",
                    "z",
                    "f_dc_0",
                    "f_dc_1",
                    "f_dc_2",
                    "scale_0",
                    "scale_1",
                    "scale_2",
                    "rot_0",
                    "rot_1",
                    "rot_2",
                    "rot_3"},
                   {{1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}});
    EXPECT_THROW(zsplat::load_gaussian_ply(temp_path("no_opacity")),
                 std::runtime_error);
}

TEST(PlyTest, RejectsMalformedRestCounts) {
    // Two f_rest properties per channel match no supported degree.
    write_test_ply(
        temp_path("bad_count"),
        {"x",        "y",        "z",        "f_dc_0",   "f_dc_1",
         "f_dc_2",   "f_rest_0", "f_rest_1", "f_rest_2", "f_rest_3",
         "f_rest_4", "f_rest_5", "opacity",  "scale_0",  "scale_1",
         "scale_2",  "rot_0",    "rot_1",    "rot_2",    "rot_3"},
        {{1, 2, 3, 0, 0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 1, 0, 0, 0}});
    EXPECT_THROW(zsplat::load_gaussian_ply(temp_path("bad_count")),
                 std::runtime_error);

    // Sparse indices (f_rest_3..5 without f_rest_0..2) must not load.
    write_test_ply(
        temp_path("sparse"),
        {"x",        "y",        "z",        "f_dc_0",   "f_dc_1",
         "f_dc_2",   "f_rest_3", "f_rest_4", "f_rest_5", "f_rest_6",
         "f_rest_7", "f_rest_8", "opacity",  "scale_0",  "scale_1",
         "scale_2",  "rot_0",    "rot_1",    "rot_2",    "rot_3"},
        {{1, 2, 3, 0, 0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 1, 0, 0, 0}});
    EXPECT_THROW(zsplat::load_gaussian_ply(temp_path("sparse")),
                 std::runtime_error);
}

TEST(PlyTest, RejectsNonFloatField) {
    const std::string path = temp_path("double_opacity");
    const std::string header =
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property double opacity\nproperty float f_dc_0\nproperty float "
        "f_dc_1\nproperty float f_dc_2\nproperty float scale_0\nproperty "
        "float scale_1\nproperty float scale_2\nproperty float rot_0\n"
        "property float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n";
    std::ofstream stream(path, std::ios::binary);
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    const char row[52] = {};  // 11 floats + 1 double.
    stream.write(row, sizeof(row));
    EXPECT_THROW(zsplat::load_gaussian_ply(path), std::runtime_error);
}

TEST(PlyTest, SkipsLeadingElementAndExtraProperties) {
    const std::string path = temp_path("leading_element");
    std::string header =
        "ply\nformat binary_little_endian 1.0\n"
        "element meta 2\nproperty float version\n"
        "element vertex 1\nproperty float x\nproperty float y\nproperty "
        "float z\nproperty float quality\nproperty float f_dc_0\nproperty "
        "float f_dc_1\nproperty float f_dc_2\nproperty float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float "
        "scale_2\nproperty float rot_0\nproperty float rot_1\nproperty "
        "float rot_2\nproperty float rot_3\nend_header\n";
    std::ofstream stream(path, std::ios::binary);
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    const float meta[2] = {1.0F, 2.0F};
    stream.write(reinterpret_cast<const char*>(meta), sizeof(meta));
    const float row[17] = {
        9, 8, 7, 0, -1, -2, -3, 0.5F, 4, 3, 2, 1, 0, 0, 0, 1, 0};
    stream.write(reinterpret_cast<const char*>(row), sizeof(row));
    stream.close();
    const zsplat::GaussianCloud loaded = zsplat::load_gaussian_ply(path);
    ASSERT_EQ(loaded.size(), 1);
    EXPECT_FLOAT_EQ(loaded.means().data_ptr<float>()[1], 8);
    EXPECT_FLOAT_EQ(loaded.sh_dc().data_ptr<float>()[0], -1);
    EXPECT_FLOAT_EQ(loaded.opacity_logits().data_ptr<float>()[0], 0.5F);
}

TEST(PlyTest, SavesStridedMeansView) {
    // Slicing every third row yields a non-contiguous [2, 3] view; saving
    // must read through the strides.
    zt::Tensor storage = zt::arange(12, zt::dtype(zt::kFloat)).reshape({4, 3});
    zt::Tensor means = storage.slice(0, 0, 4, 3);  // Rows 0 and 3.
    ASSERT_EQ(means.size(0), 2);
    ASSERT_FALSE(means.is_contiguous());
    const zsplat::GaussianCloud cloud(means,
                                      zt::zeros({2, 3}),
                                      zt::ones({2, 4}),
                                      zt::zeros({2, 1}),
                                      zt::zeros({2, 3}),
                                      zt::zeros({2, 8, 3}),
                                      2);
    const std::string path = temp_path("strided");
    zsplat::save_gaussian_ply(path, cloud);
    const zsplat::GaussianCloud loaded = zsplat::load_gaussian_ply(path);
    ASSERT_EQ(loaded.size(), 2);
    const float* values = loaded.means().data_ptr<float>();
    EXPECT_FLOAT_EQ(values[0], 0);
    EXPECT_FLOAT_EQ(values[2], 2);
    EXPECT_FLOAT_EQ(values[3], 9);
    EXPECT_FLOAT_EQ(values[5], 11);
}

}  // namespace
