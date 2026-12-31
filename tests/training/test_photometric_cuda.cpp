#include <algorithm>
#include <cmath>
#include <random>

#include "kernel/Photometric.h"
#include "raster/RasterInternal.h"
#include "TrainingTest.h"

namespace zsplat_test {
namespace {
void check_loss(const zt::Tensor& x,
                const zt::Tensor& y,
                float weight,
                bool with_contrast) {
    SCOPED_TRACE(::testing::Message()
                 << x.size(1) << "x" << x.size(2) << " weight=" << weight
                 << " contrast=" << with_contrast);
    zt::Tensor reference;
    zt::Tensor grad;
    zt::Tensor reference_map;
    zt::Tensor map;
    auto expected = zsplat::kernel::photometric_tensor(
        x, y, weight, reference, with_contrast ? &reference_map : nullptr);
    auto actual = zsplat::photometric_loss(
        x, y, weight, grad, with_contrast ? &map : nullptr);
    if (weight == 1.F)
        EXPECT_EQ(zsplat::kernel::evaluation_dssim(x, y).item<float>(),
                  actual.item<float>());
    EXPECT_TRUE(actual.sizes() == expected.sizes());
    EXPECT_TRUE(actual.device() == x.device());
    EXPECT_TRUE(grad.sizes() == x.sizes());
    EXPECT_NEAR(actual.item<float>(), expected.item<float>(), 2e-5F);
    EXPECT_EQ((grad - reference).abs().max().item<float>(), 0.F);
    if (with_contrast) {
        EXPECT_TRUE(map.sizes() == x.sizes());
        EXPECT_EQ((map - reference_map).abs().max().item<float>(), 0.F);
    }
}

TEST_F(TrainingTest, HoldoutMseMatchesTargetOnlyEdgeMask) {
    const zt::Device cuda(zt::kCUDA);
    const auto opt = zt::TensorOptions().device(cuda);
    for (int h : {1, 3, 33}) {
        for (int w : {1, 17, 42}) {
            auto target = zt::zeros({3, h, w + 1}, opt);
            if (w > 1) target[0].slice(1, 1, w).fill_(.75F);
            if (h > 1) target[2].slice(0, 1, h).fill_(.75F);
            target = target.slice(2, 0, w);
            auto image = zt::full({3, h, w}, .25F, opt);
            image[1][0][0].fill_(1.F);
            const auto errors = zsplat::kernel::evaluation_mse(image, target);
            const auto diff = image - target;
            const auto squared = diff * diff;
            auto mask = zt::zeros({h, w}, opt);
            for (int dim : {1, 2}) {
                const auto n = target.size(dim);
                if (n == 1) continue;
                auto edge =
                    (target.slice(dim, 1, n) - target.slice(dim, 0, n - 1))
                        .abs()
                        .mean({0});
                auto dst = mask.slice(dim - 1, 1, n);
                dst.copy_(dst.maximum(edge));
            }
            mask = (mask > .1F).to(zt::kFloat);
            EXPECT_NEAR(errors[0], squared.mean().item<float>(), 1e-6F);
            EXPECT_NEAR(
                errors[1],
                ((squared * mask).sum() / (3.F * mask.sum().maximum(1.F)))
                    .item<float>(),
                1e-6F);
            const auto exact = zsplat::kernel::evaluation_mse(target, target);
            EXPECT_EQ(exact[0], 0.F);
            EXPECT_EQ(exact[1], 0.F);
        }
    }
    auto flat = zt::zeros({3, 1, 2}, opt);
    flat.slice(2, 1, 2).fill_(.1F);
    EXPECT_EQ(zsplat::kernel::evaluation_mse(zt::ones_like(flat), flat)[1],
              0.F);
    EXPECT_ANY_THROW(zsplat::kernel::evaluation_mse(flat, flat[0]));
    EXPECT_ANY_THROW(zsplat::kernel::evaluation_mse(flat, flat.cpu()));
}

TEST_F(TrainingTest, HoldoutDssimUsesCompleteWindowsPerAxis) {
    using zsplat::kernel::evaluation_dssim;
    const zt::Device cuda(zt::kCUDA);
    // For a unit impulse against black, E[X] and E[X^2] both equal the
    // Gaussian weight of that pixel. The other two channels match exactly.
    const auto tap = [](int d) {
        return std::abs(d) > 5 ? 0. : std::exp(-d * d / 4.5);
    };
    double norm = 0.;
    for (int i = -5; i <= 5; ++i) norm += tap(i);
    for (int h : {1, 10, 11, 33}) {
        for (int w : {1, 10, 11, 38}) {
            SCOPED_TRACE(::testing::Message() << w << "x" << h);
            const int px = std::min(4, w - 1), py = std::min(3, h - 1);
            auto image = zt::zeros({3, h, w + 1});
            image[1][py][px].fill_(1.F);
            auto x = image.slice(2, 0, w);
            auto y = zt::zeros_like(x);
            auto gpu = image.to(cuda).slice(2, 0, w);
            auto target = y.to(cuda);
            const int dx = w > 10 ? 5 : 0, dy = h > 10 ? 5 : 0;
            double error = 0.;
            for (int row = dy; row < h - dy; ++row) {
                for (int col = dx; col < w - dx; ++col) {
                    const double m =
                        tap(row - py) * tap(col - px) / (norm * norm);
                    const double den = (m * m + .0001) * (m - m * m + .0009);
                    error += 1. - .0001 * .0009 / den;
                }
            }
            const double expected =
                .5 * error / (3 * (w - 2 * dx) * (h - 2 * dy));
            EXPECT_NEAR(
                evaluation_dssim(x, y, true).item<float>(), expected, 2e-6);
            EXPECT_NEAR(evaluation_dssim(gpu, target, true).item<float>(),
                        expected,
                        2e-6);
            EXPECT_NEAR(
                evaluation_dssim(gpu, gpu, true).item<float>(), 0.F, 2e-6);
        }
    }
}

TEST_F(TrainingTest, FusedPhotometricMatchesTensorPath) {
    // Reproducible inputs across runs.
    std::mt19937 rng(42);  // NOLINT(bugprone-random-generator-seed)
    std::uniform_real_distribution<float> sample(0.F, 1.F);
    const zt::Device cuda(zt::kCUDA);
    for (int h : {1, 3, 16, 17, 39}) {
        int w = h == 1 || h == 16 ? h : h + 4;
        auto x = zt::empty({3, h, w});
        auto y = zt::empty_like(x);
        for (int64_t i = 0; i < x.numel(); ++i) {
            x.data_ptr<float>()[i] = (sample(rng) * 1.2F) - .1F;
            y.data_ptr<float>()[i] =
                i % 5 != 0 ? sample(rng) : x.data_ptr<float>()[i];
        }
        auto a = x.to(cuda);
        auto b = y.to(cuda);
        for (float weight : {0.F, .2F, 1.F}) {
            check_loss(a, b, weight, true);
            check_loss(a, b, weight, false);
        }
        check_loss(a, a, .2F, true);
    }
}

TEST_F(TrainingTest, FusedPhotometricFlatRegionsAndStridedViews) {
    auto x = zt::full({3, 33, 34}, .75F).to(zt::Device(zt::kCUDA));
    auto y = zt::full_like(x, .75001F);
    check_loss(x, y, .2F, true);
    y[0][0][0].fill_(0.F);
    y[1][16][16].fill_(1.F);
    check_loss(x, y, 1.F, true);
    check_loss(x.slice(2, 1, 33), y.slice(2, 1, 33), .2F, true);
    for (int axis : {1, 2})
        check_loss(x.slice(axis, 0, 1).contiguous(),
                   y.slice(axis, 0, 1).contiguous(),
                   1.F,
                   true);
}

TEST_F(TrainingTest, PhotometricStripsMatchFullWorkspaceExactly) {
    // A single plane's adjoints just exceed 48 MiB. Exercise both strip
    // directions, incomplete tiles and sharp transitions at the seam.
    const zt::Device cuda(zt::kCUDA);
    for (bool wide : {true, false}) {
        const int w = wide ? 2203 : 1911;
        const int h = wide ? 1911 : 2203;
        SCOPED_TRACE(::testing::Message() << w << "x" << h);
        const auto required =
            zsplat::RasterWorkspace::photometric_scratch(w * h);
        ASSERT_LT(required, 3 * w * h);
        const auto sequence = zt::arange(3 * w * h, zt::dtype(zt::kFloat))
                                  .to(cuda)
                                  .view({3, h, w});
        auto x = .5F + .5F * sequence.sin();
        auto y = .5F + .5F * sequence.cos();
        zt::Tensor expected_grad, expected_map, grad, map;
        auto expected = zsplat::kernel::training_photometric(
            x,
            y,
            .2F,
            expected_grad,
            &expected_map,
            zt::empty({3 * x.numel()}, x.options()));
        auto dirty = zt::full({required + 2}, 37.F, x.options());
        auto scratch = dirty.narrow(0, 1, required);
        auto actual = zsplat::kernel::training_photometric(
            x, y, .2F, grad, &map, scratch);
        EXPECT_EQ(actual.item<float>(), expected.item<float>());
        EXPECT_EQ((grad - expected_grad).abs().max().item<float>(), 0.F);
        EXPECT_EQ((map - expected_map).abs().max().item<float>(), 0.F);
        EXPECT_EQ(dirty[0].item<float>(), 37.F);
        EXPECT_EQ(dirty[required + 1].item<float>(), 37.F);
        EXPECT_ANY_THROW(zsplat::kernel::training_photometric(
            x, y, .2F, grad, nullptr, scratch.narrow(0, 0, required - 1)));
    }
}

TEST_F(TrainingTest, FusedPhotometricMeanIncludesEveryTile) {
    // The five-pixel black border makes each repeated tile independent
    // for the forward filter. Compare with a small tensor reduction to
    // avoid long chains of single-precision atomic additions.
    const zt::Device cuda(zt::kCUDA);
    auto x = zt::zeros({3, 16, 16});
    auto y = zt::zeros_like(x);
    x[0].slice(0, 5, 10).slice(1, 5, 11).fill_(.7F);
    y[1].slice(0, 6, 11).slice(1, 6, 9).fill_(.4F);
    x[2][8][8].fill_(.2F);
    y[2][8][8].fill_(.3F);
    zt::Tensor grad;
    auto expected = zsplat::kernel::photometric_tensor(
        x.to(cuda), y.to(cuda), .2F, grad, nullptr);
    auto a = x.repeat({1, 48, 80}).to(cuda);
    auto b = y.repeat({1, 48, 80}).to(cuda);
    ASSERT_TRUE(a.is_contiguous() && b.is_contiguous());
    auto actual = zsplat::photometric_loss(a, b, .2F, grad);
    EXPECT_NEAR(actual.item<float>(), expected.item<float>(), 2e-6F);
}

TEST_F(TrainingTest, FusedPhotometricFiniteDifferencesAcrossTiles) {
    auto x = zt::full({3, 17, 19}, .35F);
    auto y = zt::full_like(x, .6F);
    y[1][15][16].fill_(.15F);
    const zt::Device cuda(zt::kCUDA);
    auto target = y.to(cuda);
    zt::Tensor grad;
    zt::Tensor unused;
    zsplat::photometric_loss(x.to(cuda), target, .2F, grad);
    auto host = grad.cpu();
    constexpr float eps = .002F;
    for (int p : {0, (17 * 19) + (15 * 19) + 16, (3 * 17 * 19) - 1}) {
        auto& pixel = x.data_ptr<float>()[p];
        pixel = .35F + eps;
        auto plus = zsplat::photometric_loss(x.to(cuda), target, .2F, unused);
        pixel = .35F - eps;
        auto minus = zsplat::photometric_loss(x.to(cuda), target, .2F, unused);
        pixel = .35F;
        auto numeric = (plus.item<float>() - minus.item<float>()) / (2 * eps);
        EXPECT_NEAR(host.data_ptr<float>()[p], numeric, 3e-5F);
    }
}
}  // namespace
}  // namespace zsplat_test
