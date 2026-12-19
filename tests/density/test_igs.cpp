#include <algorithm>
#include <cmath>
#include <fstream>

#include "density/Density.h"
#include "TrainingTest.h"

namespace zsplat_test {
TEST_F(TrainingTest, IgsBudgetAndLegacyCheckpoint) {
    auto o = training_preset(Preset::Igs, 1, 30000, 1000);
    EXPECT_EQ(o.reset_opacity, .1F);
    EXPECT_EQ(zsplat::igs_target(o, 100, 499), 100);
    for (int i = 1; i <= 29; ++i) {
        EXPECT_EQ(zsplat::igs_target(o, 100, i * 500),
                  1000 - (29 - i) * (29 - i));
    }
    EXPECT_EQ(zsplat::igs_target(o, 1200, 500), 1000);
    o.igs_budget = false;
    o.reset_opacity = .01F;
    const zt::Device cpu(zt::kCPU);
    zsplat::Trainer(test_cloud(cpu, 0), o).save_checkpoint(path_.string());
    auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cpu);
    EXPECT_FALSE(restored.options().scheduled_igs());
    EXPECT_EQ(restored.options().window_width(), 6);
    EXPECT_EQ(restored.options().reset_opacity, .01F);
}

#ifdef BUILD_CUDA_MODULE
TEST_F(TrainingTest, IgsViewMediansAndFallbackTiers) {
    const zt::Device cuda(zt::kCUDA);
    auto opt = zt::TensorOptions().device(cuda);
    auto o = training_preset(Preset::Igs, 1, 30000, 11);
    auto logits = zt::zeros({8, 1}, opt), scales = zt::zeros({8, 3}, opt),
         rot = zt::zeros({8, 4}, opt);
    rot.slice(1, 0, 1).fill_(1);
    scales[0][1].fill_(std::log(2.F));
    auto w = zt::zeros({8, 2}, opt);
    auto scores = zt::zeros_like(w);
    scores[0][0].fill_(5);
    scores[1][1].fill_(2);
    scores[2][1].fill_(6);
    auto stats = zt::ones({8, 5}, opt);
    w = zsplat::density_cuda::accumulate(w, stats, scores);
    scores[0][0].fill_(1);
    scores[1][1].fill_(30);
    scores[2][1].fill_(0);
    w = zsplat::density_cuda::accumulate(w, stats, scores);
    EXPECT_EQ(w[0][0].item<float>(), 5);
    EXPECT_NEAR(w[1][1].item<float>(), 4.F / 3, 1e-6);
    EXPECT_EQ(w[2][1].item<float>(), 1);
    zsplat::TrainingStep step{};
    auto run = [&] {
        step = {};
        step.iteration = 14500;
        auto plan = zsplat::density_cuda::refine(
            o, w, logits, scales, rot, zt::zeros({8}, opt), step);
        auto index = plan.index.cpu();
        std::array<bool, 8> seen{};
        for (int i = 8; i < index.numel(); ++i) {
            auto src = index.data_ptr<int64_t>()[i];
            EXPECT_FALSE(seen.at(size_t(src)));
            seen.at(size_t(src)) = true;
        }
        EXPECT_TRUE(std::isfinite(plan.logits.abs().max().item<float>()));
        EXPECT_TRUE(std::isfinite(plan.shrink.abs().max().item<float>()));
        return plan;
    };
    auto plan = run();
    EXPECT_EQ(step.candidates, 1);
    EXPECT_EQ(step.edge_fallback, 2);
    EXPECT_EQ(step.uniform_fallback, 0);
    EXPECT_EQ(plan.index[8].item<int64_t>(), 0);
    for (int i : {0, 8}) {
        EXPECT_FALSE(plan.keep[i].item<bool>());
        EXPECT_NEAR(plan.logits[i].sigmoid().item<float>(), .3F, 1e-6);
        EXPECT_NEAR(
            plan.offsets[i][1].item<float>(), i == 0 ? 1.F : -1.F, 1e-6);
        for (int j = 0; j < 3; ++j)
            EXPECT_NEAR(plan.shrink[i][j].item<float>(),
                        std::log(j == 1 ? .5F : .85F),
                        1e-6);
    }
    w[0].fill_(0);
    run();
    EXPECT_EQ(step.edge_fallback, 2);
    EXPECT_EQ(step.uniform_fallback, 1);
    w.fill_(0);
    run();
    EXPECT_EQ(step.uniform_fallback, 3);
    w[6][0].fill_(9);
    EXPECT_EQ(run().index[8].item<int64_t>(), 6);
    EXPECT_EQ(step.uniform_fallback, 2);
    o.max_gaussians = 9;
    for (int i = 0; i < 8; ++i) w[i][0].fill_(8 - i);
    w[7][1].fill_(1e8F);
    for (int i = 0; i < 4; ++i) w[i][1].fill_(i == 2 ? 1e6F : 1.F);
    for (o.seed = 0; o.seed < 5; ++o.seed) {
        auto selected = run();
        EXPECT_EQ(step.candidates, 4);
        EXPECT_EQ(selected.index[8].item<int64_t>(), 2);
    }
}

TEST_F(TrainingTest, IgsRecoveryProtectsOnlyFirstRefineAfterReset) {
    const zt::Device cuda(zt::kCUDA);
    auto cloud = test_cloud(cuda, 0);
    auto o = training_preset(Preset::Igs, 1, 30000, 3);
    auto opt = cloud.means().options();
    auto run = [&](uint64_t iteration, bool grow) {
        zsplat::TrainingStep step{};
        step.iteration = iteration;
        auto plan = zsplat::density_cuda::refine(o,
                                                 zt::zeros({3, 2}, opt),
                                                 cloud.opacity_logits(),
                                                 cloud.log_scales(),
                                                 cloud.rotations(),
                                                 zt::zeros({3}, opt),
                                                 step,
                                                 grow);
        EXPECT_EQ(plan.index.numel(), 3 - step.pruned + step.split);
        EXPECT_EQ(step.igs_recovery, iteration == 3500);
        return step;
    };
    EXPECT_EQ(run(3000, true).refilled, 1);
    EXPECT_EQ(run(3500, true).pruned, 0);
    EXPECT_EQ(run(4000, false).pruned, 1);
    o.max_gaussians = 100;
    auto shortfall = run(14500, true);
    EXPECT_EQ(shortfall.igs_target, 100);
    EXPECT_EQ(shortfall.split, 2);
}

TEST_F(TrainingTest, IgsResumesBudgetAndMomentsAcrossResets) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({1, 1, 2, 2, .5, .5}, {});
    auto target = zt::full({3, 1, 1}, .7F, zt::TensorOptions().device(cuda));
    auto o = training_preset(Preset::Igs, 1, 30, 9);
    o.densify_from = 2;
    o.densify_interval = 2;
    o.opacity_reset_interval = 4;
    o.grow_until = o.densify_until = 10;
    o.seed = 312;
    auto snapshot = [&](const zsplat::Trainer& t) {
        t.save_checkpoint(path_.string());
        std::ifstream file(path_, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    zsplat::Trainer continuous(test_cloud(cuda, 1), o),
        split(test_cloud(cuda, 1), o);
    const int64_t targets[] = {0, 6, 8, 8, 9}, actual[] = {3, 4, 8, 8, 9};
    for (int i = 1; i <= 10; ++i) {
        auto a = continuous.step(camera, target);
        auto b = split.step(camera, target);
        EXPECT_EQ(a.igs_target, b.igs_target);
        EXPECT_EQ(a.igs_recovery, i == 6);
        EXPECT_EQ(a.igs_recovery, b.igs_recovery);
        EXPECT_EQ(a.split, b.split);
        EXPECT_EQ(a.pruned, b.pruned);
        if (i % 2 == 0 && i < 10) {
            EXPECT_EQ(a.igs_target, targets[i / 2]);
            EXPECT_EQ(a.gaussians, actual[i / 2]);
        }
        auto expected = snapshot(continuous);
        EXPECT_TRUE(snapshot(split) == expected) << i;
        split = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
    }
}

#endif

}  // namespace zsplat_test
