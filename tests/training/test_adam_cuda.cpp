#include <cmath>
#include <fstream>
#include <iterator>

#include "training/AdamCUDA.h"
#include "TrainingTest.h"

namespace zsplat_test {
namespace {
void expect_same(const zt::Tensor& actual, const zt::Tensor& expected) {
    ASSERT_TRUE(actual.sizes() == expected.sizes());
    if (actual.numel() != 0) {
        EXPECT_EQ((actual - expected).abs().max().item<float>(), 0.F);
    }
}

TEST_F(TrainingTest, AdamMatchesTensorOperationsAndPreservesInactiveSH) {
    const zt::Device cuda(zt::kCUDA);
    constexpr int rows = 37;
    auto values = zt::empty({rows, 15, 3});
    for (int64_t i = 0; i < values.numel(); ++i) {
        values.data_ptr<float>()[i] =
            static_cast<float>(((i * 71) % 101) - 50) / 43.F;
    }
    const auto initial = values.to(cuda);
    for (bool stage : {false, true}) {
        for (int active : {0, 3, 8, 15}) {
            for (uint64_t step : {1, 2001, 15401}) {
                SCOPED_TRACE(::testing::Message()
                             << stage << " " << active << " " << step);
                auto p = initial.clone();
                auto m = initial * .07F;
                auto v = initial.abs() * .003F;
                const auto old_p = p;
                const auto old_m = m;
                const auto old_v = v;
                auto grad = (initial * -.43F).slice(1, 0, active).contiguous();
                constexpr float rate = .000125F;
                auto ref_p = p.clone();
                auto ref_m = m.clone();
                auto ref_v = v.clone();
                if (active != 0) {
                    constexpr float b1 = .9F;
                    constexpr float b2 = .999F;
                    const auto t = static_cast<double>(step);
                    const auto c1 = static_cast<float>(1 - std::pow(b1, t));
                    const auto c2 = static_cast<float>(1 - std::pow(b2, t));
                    auto a = b1 * m.slice(1, 0, active) + (1.F - b1) * grad;
                    auto b =
                        b2 * v.slice(1, 0, active) + (1.F - b2) * (grad * grad);
                    ref_m.slice(1, 0, active).copy_(a);
                    ref_v.slice(1, 0, active).copy_(b);
                    ref_p.slice(1, 0, active)
                        .copy_(p.slice(1, 0, active) -
                               (rate / c1) * a / ((b / c2).sqrt() + 1e-8F));
                }
                zsplat::detail::adam_cuda(p, m, v, grad, rate, step, stage);
                EXPECT_EQ(p.GetBlob() == old_p.GetBlob(), !stage || !active);
                EXPECT_EQ(m.GetBlob() == old_m.GetBlob(), !stage || !active);
                EXPECT_EQ(v.GetBlob() == old_v.GetBlob(), !stage || !active);
                expect_same(p, ref_p);
                expect_same(m, ref_m);
                expect_same(v, ref_v);
                if (stage) {
                    expect_same(old_p, initial);
                    expect_same(old_m, initial * .07F);
                    expect_same(old_v, initial.abs() * .003F);
                }
                zsplat::detail::adam_cuda(p, m, v, grad, 0.F, step, stage);
                expect_same(p, ref_p);
                expect_same(m, ref_m);
                expect_same(v, ref_v);
            }
        }
    }
}

TEST_F(TrainingTest, AdamReusesStorageUntilSnapshotOrTrainerCopy) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({20, 16, 21, 20, 10, 8}, {});
    const auto target =
        zt::full({3, 16, 20}, .4F, zt::TensorOptions().device(cuda));
    zsplat::TrainingOptions options;
    options.sh_interval = 1;
    options.densify_interval = 0;
    options.opacity_reset_interval = 0;
    zsplat::Trainer trainer(test_cloud(cuda, 3), options);
    const auto* address = trainer.cloud().sh_rest().data_ptr<float>();
    trainer.step(camera, target);
    EXPECT_EQ(address, trainer.cloud().sh_rest().data_ptr<float>());
    EXPECT_EQ(trainer.storage_allocations(), 1U);
    {
        const auto held = trainer.active_cloud();
        const auto rest = held.sh_rest().clone();
        const auto means = held.means().clone();
        trainer.step(camera, target);
        EXPECT_NE(address, trainer.cloud().sh_rest().data_ptr<float>());
        expect_same(held.sh_rest(), rest);
        expect_same(held.means(), means);
    }
    auto copy = trainer;
    const auto saved = copy.cloud().sh_rest().clone();
    trainer.step(camera, target);
    expect_same(copy.cloud().sh_rest(), saved);
    EXPECT_EQ(copy.iteration(), 2U);
    EXPECT_EQ(trainer.storage_allocations(), 3U);
    copy.step(camera, target);
    EXPECT_LT((trainer.cloud().sh_rest() - copy.cloud().sh_rest())
                  .abs()
                  .max()
                  .item<float>(),
              1e-6F);
}

TEST_F(TrainingTest, AdamSnapshotsAndResumedStateAgreeThroughRefine) {
    const zt::Device cuda(zt::kCUDA);
    // A single pixel avoids any variation in atomic gradient accumulation.
    const zsplat::PinholeCamera camera({1, 1, 2, 2, .5F, .5F}, {});
    auto target = zt::full({3, 1, 1}, .4F, zt::TensorOptions().device(cuda));
    zsplat::TrainingOptions options;
    options.sh_interval = 2;
    options.densify_from = 3;
    options.densify_until = 6;
    options.densify_interval = 3;
    options.densify_grad_threshold = 0;
    options.clone_scale_fraction = .2F;
    options.opacity_reset_interval = 5;
    options.dssim_weight = 0;
    options.rotations_lr = 0;
    zsplat::Trainer trainer(test_cloud(cuda, 3), options);
    auto checkpoint = [&](const zsplat::Trainer& t) {
        t.save_checkpoint(path_.string());
        std::ifstream file(path_, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    trainer.step(camera, target);
    checkpoint(trainer);
    for (int i = 2; i <= 7; ++i) {
        auto resumed = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        const auto snapshot = resumed.cloud();
        auto saved = snapshot.sh_rest().clone();
        const auto result = trainer.step(camera, target);
        resumed.step(camera, target);
        if (i == 3) {
            EXPECT_GT(result.cloned + result.split + result.pruned, 0);
        }
        expect_same(snapshot.sh_rest(), saved);
        auto expected = checkpoint(trainer);
        EXPECT_TRUE(checkpoint(resumed) == expected) << i;
    }
}
}  // namespace
}  // namespace zsplat_test
