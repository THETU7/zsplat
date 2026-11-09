#include <stdexcept>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/GaussianCloud.h"

#include <gtest/gtest.h>

namespace {

class GaussianCloudTest : public ::testing::Test {
protected:
    zt::Tensor means = zt::zeros({2, 3});
    zt::Tensor log_scales = zt::zeros({2, 3});
    zt::Tensor rotations = zt::ones({2, 4});
    zt::Tensor opacity_logits = zt::zeros({2, 1});
    zt::Tensor sh_dc = zt::zeros({2, 3});

    zsplat::GaussianCloud make_cloud() const {
        return {means, log_scales, rotations, opacity_logits, sh_dc};
    }
};

TEST_F(GaussianCloudTest, PreservesParameterStorageAndStrides) {
    means = zt::arange(6, zt::dtype(zt::kFloat)).reshape({3, 2}).transpose();
    const auto cloud = make_cloud();
    EXPECT_EQ(cloud.size(), 2);
    EXPECT_EQ(cloud.means().GetBlob(), means.GetBlob());
    EXPECT_EQ(cloud.means().stride(1), means.stride(1));
    EXPECT_EQ(cloud.log_scales().GetBlob(), log_scales.GetBlob());
    EXPECT_EQ(cloud.rotations().GetBlob(), rotations.GetBlob());
    EXPECT_EQ(cloud.opacity_logits().GetBlob(), opacity_logits.GetBlob());
    EXPECT_EQ(cloud.sh_dc().GetBlob(), sh_dc.GetBlob());
}

TEST(GaussianCloud, AcceptsEmptyCloud) {
    const zsplat::GaussianCloud cloud(zt::empty({0, 3}),
                                      zt::empty({0, 3}),
                                      zt::empty({0, 4}),
                                      zt::empty({0, 1}),
                                      zt::empty({0, 3}));
    EXPECT_EQ(cloud.size(), 0);
}

TEST_F(GaussianCloudTest, RejectsUndefinedMeans) {
    means = zt::Tensor{};
    EXPECT_THROW(make_cloud(), std::runtime_error);
}

TEST_F(GaussianCloudTest, RejectsMismatchedRows) {
    log_scales = zt::zeros({1, 3});
    EXPECT_THROW(make_cloud(), std::runtime_error);
}

TEST_F(GaussianCloudTest, RejectsWrongQuaternionWidth) {
    rotations = zt::zeros({2, 3});
    EXPECT_THROW(make_cloud(), std::runtime_error);
}

TEST_F(GaussianCloudTest, RejectsWrongRank) {
    opacity_logits = zt::zeros({2});
    EXPECT_THROW(make_cloud(), std::runtime_error);
}

TEST_F(GaussianCloudTest, RejectsWrongDtype) {
    sh_dc = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    EXPECT_THROW(make_cloud(), std::runtime_error);
}

TEST_F(GaussianCloudTest, RejectsDifferentDeviceIndex) {
    sh_dc = zt::zeros({2, 3}, zt::TensorOptions().device(zt::Device("cpu:1")));
    EXPECT_THROW(make_cloud(), std::runtime_error);
}

}  // namespace
