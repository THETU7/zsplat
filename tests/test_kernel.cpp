#include <cmath>

#include "ztensor/zt/TensorFactories.h"

#include "kernel/Adam.h"
#include "kernel/common/AdamStep.h"
#include "kernel/common/Quaternion.h"
#include "kernel/common/Sampling.h"
#include "kernel/common/SHBasis.h"
#include "kernel/Density.h"
#include "kernel/Photometric.h"
#include "kernel/Raster.h"

#include <gtest/gtest.h>

namespace zsplat_test {
namespace common = zsplat::kernel::common;

TEST(CommonMath, QuaternionUsesScalarFirstAndHandlesZeroNorm) {
    const float raw[] = {2, 0, 0, 2};
    float q[4] = {};
    EXPECT_FLOAT_EQ(common::normalize_quaternion(raw, q), std::sqrt(8.F));
    float rotation[3][3];
    common::quaternion_matrix(q, rotation);
    EXPECT_NEAR(rotation[0][0], 0.F, 1e-6F);
    EXPECT_NEAR(rotation[1][0], 1.F, 1e-6F);
    EXPECT_NEAR(rotation[0][1], -1.F, 1e-6F);
    EXPECT_EQ(rotation[2][2], 1.F);
    const float zero[4] = {};
    EXPECT_EQ(common::normalize_quaternion(zero, q), 0.F);
}

TEST(CommonMath, SamplingPreservesSeedRowAndAxis) {
    EXPECT_NEAR(common::race(42, 17, .25F), 5.264173909850465, 1e-14);
    EXPECT_NEAR(common::normal_draw(42, 1, 17), .3176345464464425, 1e-14);
    const float scales[] = {1.F, 2.F, 2.F};
    EXPECT_EQ(common::longest(scales), 1);
    EXPECT_EQ(common::opacity(0.F), .5F);
}

TEST(CommonMath, AdamRoundsProductsBeforeAdding) {
    // The rounded product is 1, while a fused subtraction retains the residual.
    const float x = 1.F + 0x1p-13F;
    const float y = 1.F - 0x1p-13F;
    EXPECT_EQ(common::add_rn(common::mul_rn(x, y), -1.F), 0.F);
    EXPECT_EQ(common::fma_rn(x, y, -1.F), -0x1p-26F);
    float m = 0.F, v = 0.F;
    const auto step = common::adam_step(.01F, 1);
    EXPECT_FLOAT_EQ(common::adam_update(1.F, m, v, 2.F, step), .99F);
    EXPECT_EQ(m, 2.F * (1.F - .9F));
    EXPECT_EQ(v, 4.F * (1.F - .999F));
}

TEST(CommonMath, SHDerivativesMatchAllNonconstantSlots) {
    float xyz[] = {.36F, -.48F, .8F};
    float basis[16];
    common::SHGradient gradient[16]{};
    common::sh_basis(xyz[0], xyz[1], xyz[2], basis, gradient);
    EXPECT_FLOAT_EQ(basis[0], .28209479177387814F);
    EXPECT_FLOAT_EQ(basis[2], .4886025119029199F * xyz[2]);
    constexpr float delta = 0x1p-10F;
    for (int axis = 0; axis < 3; ++axis) {
        float plus[16], minus[16];
        const float initial = xyz[axis];
        xyz[axis] = initial + delta;
        common::sh_basis(xyz[0], xyz[1], xyz[2], plus);
        xyz[axis] = initial - delta;
        common::sh_basis(xyz[0], xyz[1], xyz[2], minus);
        xyz[axis] = initial;
        for (int i = 1; i < 16; ++i) {
            const auto& g = gradient[i];
            const float components[] = {g.x, g.y, g.z};
            EXPECT_NEAR(
                components[axis], (plus[i] - minus[i]) / (2 * delta), 1e-4F)
                << "slot " << i << ", axis " << axis;
        }
    }
}

TEST(KernelDispatch, CpuUsesTensorPhotometricPath) {
    const auto image = zt::ones({3, 8, 8});
    const auto target = zt::zeros_like(image);
    zt::Tensor gradient, reference;
    const auto expected = zsplat::kernel::photometric_tensor(
        image, target, .2F, reference, nullptr);
    const auto actual = zsplat::kernel::training_photometric(
        image, target, .2F, gradient, nullptr, {});
    EXPECT_EQ(actual.item<float>(), expected.item<float>());
    EXPECT_EQ((gradient - reference).abs().max().item<float>(), 0.F);
    EXPECT_TRUE(gradient.is_cpu());
}

TEST(KernelDispatch, UnsupportedCpuKernelsFailBeforeUpdatingParameters) {
    auto parameter = zt::ones({2, 3});
    auto first = zt::zeros_like(parameter);
    auto second = zt::zeros_like(parameter);
    const auto gradient = zt::ones_like(parameter);
    EXPECT_FALSE(zsplat::kernel::supports_raster(parameter.device()));
    EXPECT_ANY_THROW(zsplat::kernel::free_bytes(parameter.device()));
    EXPECT_ANY_THROW(zsplat::kernel::adam(
        parameter, first, second, gradient, .01F, 1, false));
    EXPECT_EQ(parameter.sum().item<float>(), 6.F);
    EXPECT_EQ(first.sum().item<float>(), 0.F);
    EXPECT_EQ(second.sum().item<float>(), 0.F);
}

}  // namespace zsplat_test
