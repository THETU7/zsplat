#include "kernel/Photometric.h"
#include "TrainingTest.h"

namespace zsplat_test {
namespace {
using zsplat::kernel::correction_photometric;

TEST(CorrectionLoss, ClippingIsOneSidedAndRequiresAllThreeChannels) {
    auto target = zt::full({3, 1, 5}, .01F);
    target.slice(2, 1, 2).fill_(.99F);
    target.slice(2, 2, 3).fill_(0.F);
    target[0][0][2].fill_(1.F);
    target.slice(2, 4, 5).fill_(.99F);
    auto corrected = zt::full_like(target, .5F);
    corrected.slice(2, 0, 1).fill_(.26F);
    corrected.slice(2, 1, 2).fill_(.74F);
    corrected.slice(2, 3, 4).fill_(0.F);
    corrected.slice(2, 4, 5).fill_(1.F);
    zt::Tensor grad, raw_grad;
    auto loss = correction_photometric(
        corrected, corrected, target, 0.F, grad, raw_grad, nullptr, {});
    EXPECT_NEAR(loss.item<float>(), (.25F * (.12F + .15F) + .5F) / 5.F, 1e-6F);
    EXPECT_NEAR(grad[0][0][0].item<float>(), .12F / 15.F, 1e-7F);
    EXPECT_NEAR(grad[0][0][1].item<float>(), -.15F / 15.F, 1e-7F);
    EXPECT_NEAR(grad[0][0][2].item<float>(), -1.F / 15.F, 1e-7F);
    EXPECT_NEAR(grad[1][0][2].item<float>(), 1.F / 15.F, 1e-7F);
    EXPECT_EQ(grad.slice(2, 3, 5).abs().max().item<float>(), 0.F);
    EXPECT_EQ(raw_grad.abs().max().item<float>(), 0.F);
    EXPECT_ANY_THROW(correction_photometric(
        corrected, corrected[0], target, .2F, grad, raw_grad, nullptr, {}));
}

struct Images {
    zt::Tensor corrected = zt::empty({3, 17, 21});
    zt::Tensor raw = zt::empty_like(corrected);
    zt::Tensor target = zt::empty_like(corrected);

    Images() {
        for (int64_t i = 0; i < raw.numel(); ++i) {
            corrected.data_ptr<float>()[i] = .6F + .02F * float(i % 9);
            raw.data_ptr<float>()[i] = .05F + .09F * float(i % 11);
            target.data_ptr<float>()[i] = .1F + .03F * float(i % 13);
        }
        target.slice(2, 0, 1).fill_(10.F / 255.F);
        target.slice(2, 19, 21).fill_(249.F / 255.F);
        target.slice(2, 8, 10).fill_(1.F);
    }
};

TEST(CorrectionLoss, BothImageGradientsDifferentiateTheMaskedObjective) {
    Images images;
    zt::Tensor grad, raw_grad, contrast;
    auto loss = [&](const zt::Tensor& corrected, const zt::Tensor& raw) {
        return correction_photometric(corrected,
                                      raw,
                                      images.target,
                                      .2F,
                                      grad,
                                      raw_grad,
                                      &contrast,
                                      {})
            .item<float>();
    };
    EXPECT_GT(loss(images.corrected, images.raw), 0.F);
    EXPECT_EQ(contrast.slice(2, 8, 10).abs().max().item<float>(), 0.F);
    EXPECT_EQ(raw_grad.slice(2, 8, 10).abs().max().item<float>(), 0.F);
    const auto corrected_norm = grad.abs().sum().item<float>();
    const auto raw_norm = raw_grad.abs().sum().item<float>();
    EXPECT_GT(raw_norm, 0.F);
    constexpr float eps = .001F;
    const auto dx = grad.sign() * eps;
    const auto dr = raw_grad.sign() * eps;
    const auto dc = loss(images.corrected + dx, images.raw) -
                    loss(images.corrected - dx, images.raw);
    const auto ds = loss(images.corrected, images.raw + dr) -
                    loss(images.corrected, images.raw - dr);
    EXPECT_NEAR(dc / (2.F * eps), corrected_norm, 5e-4F);
    EXPECT_NEAR(ds / (2.F * eps), raw_norm, 5e-4F);
}

#ifdef BUILD_CUDA_MODULE
TEST(CorrectionLoss, CudaScratchAndFullImageMatchTensorReference) {
    Images images;
    const zt::Device cuda(zt::kCUDA);
    auto x = images.corrected.to(cuda);
    auto r = images.raw.to(cuda);
    auto y = images.target.to(cuda);
    for (const float weight : {0.F, .2F, 1.F}) {
        zt::Tensor grad, raw_grad, contrast;
        const auto loss = correction_photometric(images.corrected,
                                                 images.raw,
                                                 images.target,
                                                 weight,
                                                 grad,
                                                 raw_grad,
                                                 &contrast,
                                                 {});
        for (int size : {3, 4, 7}) {
            zt::Tensor dx, dr, cs;
            auto workspace = zt::empty({size * r.numel()}, r.options());
            auto actual =
                correction_photometric(x, r, y, weight, dx, dr, &cs, workspace);
            EXPECT_NE(dx.GetBlob(), workspace.GetBlob());
            EXPECT_EQ(dr.GetBlob() == workspace.GetBlob(),
                      weight > 0 && size != 4);
            EXPECT_EQ(cs.GetBlob() == workspace.GetBlob(),
                      weight > 0 && size == 7);
            EXPECT_NEAR(actual.item<float>(), loss.item<float>(), 2e-5F);
            EXPECT_LT((dx.cpu() - grad).abs().max().item<float>(), 2e-5F);
            EXPECT_LT((dr.cpu() - raw_grad).abs().max().item<float>(), 2e-5F);
            EXPECT_LT((cs.cpu() - contrast).abs().max().item<float>(), 2e-5F);
        }
    }
}
#endif
}  // namespace
}  // namespace zsplat_test
