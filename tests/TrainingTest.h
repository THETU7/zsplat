#pragma once

#include <chrono>
#include <filesystem>
#include <string>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/Training.h"

#include <gtest/gtest.h>

namespace zsplat_test {
class TrainingTest : public testing::Test {
protected:
    const std::filesystem::path path_ =
        std::filesystem::temp_directory_path() /
        ("zsplat-training-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));

    void TearDown() override {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }
};

inline zsplat::GaussianCloud test_cloud(const zt::Device& device, int degree) {
    const auto options = zt::TensorOptions().device(device);
    auto means = zt::zeros({3, 3}, options);
    means.slice(1, 2, 3).fill_(3.0F);
    means[0].slice(0, 0, 1).fill_(-0.5F);
    means[1].slice(0, 0, 1).fill_(0.5F);
    auto scales = zt::full({3, 3}, -2.0F, options);
    scales[1].slice(0, 0, 1).fill_(-1.0F);
    auto rotations = zt::zeros({3, 4}, options);
    rotations.slice(1, 0, 1).fill_(1.0F);
    auto opacity = zt::full({3, 1}, 1.0F, options);
    opacity[2].fill_(-10.0F);
    const auto dc = zt::full({3, 3}, 0.4F, options);
    const auto rest = zt::zeros({3, zsplat::sh_rest_count(degree), 3}, options);
    return {means, scales, rotations, opacity, dc, rest, degree};
}

using Preset = zsplat::TrainingPreset;
using Policy = zsplat::DensityPolicy;

}  // namespace zsplat_test
