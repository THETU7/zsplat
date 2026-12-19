#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

#include "density/Density.h"
#include "training/ColmapTraining.h"
#include "TrainingTest.h"
#include "zsplat/Ply.h"

namespace zsplat_test {
TEST_F(TrainingTest, TopologyReordersMomentsAndAppendsIndependentSeeds) {
    for (int degree : {0, 1}) {
        auto cloud = test_cloud(zt::Device(zt::kCPU), degree);
        zsplat::DensityParameters params{cloud.means(),
                                         cloud.log_scales(),
                                         cloud.rotations(),
                                         cloud.opacity_logits(),
                                         cloud.sh_dc(),
                                         cloud.sh_rest()};
        auto first = params, second = params;
        zsplat::DensityPlan plan;
        plan.index = zt::zeros({2}, zt::TensorOptions().dtype(zt::kLong));
        plan.index[0].fill_(1);
        plan.keep = zt::zeros({2, 1}, zt::TensorOptions().dtype(zt::kBool));
        plan.keep[0].fill_(true);
        for (size_t i = 0; i < params.size(); ++i)
            plan.seeds[i] = params[i].slice(0, 2, 3);
        zsplat::apply_density_plan(plan, params, first, second);
        EXPECT_EQ(params[5].size(0), 3);
        EXPECT_FLOAT_EQ(params[0].data_ptr<float>()[0], .5F);
        EXPECT_FLOAT_EQ(params[0].data_ptr<float>()[3], -.5F);
        EXPECT_FLOAT_EQ(params[3].data_ptr<float>()[2], -10.F);
        for (auto* moment : {&first, &second}) {
            EXPECT_FLOAT_EQ((*moment)[0].data_ptr<float>()[0], .5F);
            EXPECT_EQ((*moment)[0].slice(0, 1, 3).abs().max().item<float>(), 0);
        }
        plan = {};
        plan.index = zt::empty({0}, zt::TensorOptions().dtype(zt::kLong));
        zsplat::apply_density_plan(plan, params, first, second);
        EXPECT_EQ(params[0].size(0), 0);
    }
}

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

TEST_F(TrainingTest, ReservedRowsMatchGatherForEveryAdamBuffer) {
    const zt::Device cuda(zt::kCUDA);
    auto cloud = test_cloud(cuda, 3);
    auto opt = cloud.means().options();
    zsplat::DensityParameters original{cloud.means(),
                                       cloud.log_scales(),
                                       cloud.rotations(),
                                       cloud.opacity_logits(),
                                       cloud.sh_dc(),
                                       cloud.sh_rest()};
    auto params = original, first = original, second = original;
    for (auto& t : first) t = t + 1.F;
    for (auto& t : second) t = t - 2.F;
    auto m = first, v = second;
    zsplat::DensityPlan plan;
    plan.index = zt::zeros({4}, opt.dtype(zt::kLong));
    plan.index[0].fill_(2);
    plan.index[2].fill_(1);
    plan.keep = zt::zeros({4, 1}, opt.dtype(zt::kBool));
    plan.keep.slice(0, 0, 2).fill_(true);
    plan.logits = zt::full({4, 1}, .7F, opt);
    plan.offsets = zt::full({4, 3}, .25F, opt);
    plan.shrink = zt::full({4, 1}, -.5F, opt);
    zsplat::apply_density_plan(plan, params, first, second);
    for (size_t i = 0; i < 6; ++i) {
        auto check = [&](const zt::Tensor& src,
                         const zt::Tensor& expected,
                         bool moment) {
            auto dest = zt::empty_like(expected);
            zsplat::density_cuda::write_density_rows(
                plan, i, src, dest, moment);
            EXPECT_EQ((dest - expected).abs().max().item<float>(), 0);
        };
        check(original[i], params[i], false);
        check(m[i], first[i], true);
        check(v[i], second[i], true);
    }
}

TEST_F(TrainingTest, FullExchangesReuseStorageAndPreserveSnapshots) {
    const zt::Device cuda(zt::kCUDA);
    auto cloud = test_cloud(cuda, 1);
    auto logits = cloud.opacity_logits();
    logits.fill_(0.F);
    zsplat::TrainingOptions o;
    o.density_policy = zsplat::DensityPolicy::Mrnf;
    o.densify_from = o.densify_interval = 1;
    o.max_gaussians = 3;
    o.clone_scale_fraction = 1;
    o.dssim_weight = 0;
    o.rotations_lr = 0;
    zsplat::Trainer trainer(cloud, o);
    const zsplat::PinholeCamera camera({8, 8, 8, 8, 4, 4}, {});
    auto target = zt::ones({3, 8, 8}, logits.options());
    auto address = trainer.cloud().means().data_ptr();
    auto sh = trainer.cloud().sh_rest().data_ptr();
    int64_t exchanges = 0;
    for (int i = 0; i < 12; ++i) {
        auto step = trainer.step(camera, target);
        exchanges += step.exchanged;
        EXPECT_EQ(step.gaussians, 3);
        EXPECT_EQ(step.memory.allocations, 1u);
        EXPECT_EQ(address, trainer.cloud().means().data_ptr());
        EXPECT_EQ(sh, trainer.cloud().sh_rest().data_ptr());
    }
    EXPECT_GT(exchanges, 1);
    auto held = trainer.cloud();
    auto before = held.means().clone();
    trainer.step(camera, target);
    EXPECT_NE(address, trainer.cloud().means().data_ptr());
    EXPECT_EQ((before - held.means()).abs().max().item<float>(), 0);
}

TEST_F(TrainingTest, BudgetAllowsPartialGrowthAndKeepsMcmcRelocation) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({8, 8, 8, 8, 4, 4}, {});
    auto target = zt::ones({3, 8, 8}, zt::TensorOptions().device(cuda));
    auto cloud = test_cloud(cuda, 0);
    auto mcmc = training_preset(Preset::Mcmc, 1, 30, 12);
    mcmc.densify_from = mcmc.densify_interval = 1;
    zsplat::Trainer relocate(cloud, mcmc);
    relocate.set_refine_budget(1);
    auto limited = relocate.step(camera, target);
    EXPECT_EQ(limited.relocated, 1);
    EXPECT_EQ(limited.memory.requested, 1);
    EXPECT_EQ(limited.appended, 0);
    EXPECT_EQ(limited.gaussians, 3);

    auto logits = cloud.opacity_logits();
    logits.fill_(1.F);
    zsplat::TrainingOptions o;
    o.densify_from = o.densify_interval = 1;
    o.densify_grad_threshold = 0;
    zsplat::Trainer t(cloud, o);
    // Base workspace, four new degree-zero rows, and one plan output.
    t.set_refine_budget((8U << 20) + 3 * 256 + 4 * 180 + 128);
    auto partial = t.step(camera, target);
    EXPECT_EQ(partial.memory.requested, 3);
    EXPECT_EQ(partial.appended, 1);
    EXPECT_STREQ(partial.memory.limit, "budget");
    EXPECT_EQ(partial.gaussians, 4);
    EXPECT_EQ(t.capacity(), 4);
    EXPECT_EQ(partial.memory.temporary_bytes +
                  t.capacity() * partial.memory.row_bytes,
              partial.memory.available_bytes);
}

TEST_F(TrainingTest, LowBudgetRefillsThenResumesWithOnlyActiveRows) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({1, 1, 2, 2, .5, .5}, {});
    auto target = zt::full({3, 1, 1}, .7F, zt::TensorOptions().device(cuda));
    auto o = training_preset(Preset::Igs, 1, 30, 12);
    o.densify_from = o.densify_interval = 1;
    o.grow_until = o.densify_until = 10;
    o.opacity_reset_interval = 0;
    zsplat::Trainer t(test_cloud(cuda, 1), o);
    t.set_refine_budget(1);
    auto limited = t.step(camera, target);
    EXPECT_EQ(limited.refilled, 1);
    EXPECT_EQ(limited.appended, 0);
    EXPECT_EQ(limited.memory.requested, 1);
    EXPECT_STREQ(limited.memory.limit, "budget");
    EXPECT_EQ(limited.memory.row_bytes, 296);
    t.save_checkpoint(path_.string());
    auto resumed = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
    auto grown = resumed.step(camera, target);
    EXPECT_GT(grown.appended, 0);
    EXPECT_GT(resumed.capacity(), grown.gaussians);
    EXPECT_EQ(resumed.active_cloud().size(), grown.gaussians);
    zsplat::save_gaussian_ply(path_.string(), resumed.cloud());
    EXPECT_EQ(zsplat::load_gaussian_ply(path_.string()).size(),
              grown.gaussians);
    resumed.save_checkpoint(path_.string());
    auto packed = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
    EXPECT_EQ(packed.capacity(), grown.gaussians);
    auto next = resumed.step(camera, target);
    auto same = packed.step(camera, target);
    EXPECT_EQ(next.gaussians, same.gaussians);
    EXPECT_FLOAT_EQ(next.loss, same.loss);
    EXPECT_EQ(next.memory.allocations, grown.memory.allocations);
    EXPECT_EQ((packed.cloud().means() - resumed.cloud().means())
                  .abs()
                  .max()
                  .item<float>(),
              0);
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

TEST_F(TrainingTest, McmcReplaysEntireStateAcrossWindows) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({1, 1, 2, 2, .5, .5}, {});
    auto target = zt::full({3, 1, 1}, .7F, zt::TensorOptions().device(cuda));
    auto o = training_preset(Preset::Mcmc, 1, 30, 10);
    o.densify_from = 3;
    o.densify_interval = 3;
    o.seed = 312;
    for (auto spec : {"", "preset,exposure=.001"}) {
        zsplat::configure_losses(o, spec);
        auto snapshot = [&](const zsplat::Trainer& t) {
            t.save_checkpoint(path_.string());
            std::ifstream file(path_, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(file), {});
        };
        zsplat::Trainer continuous(test_cloud(cuda, 1), o),
            split(test_cloud(cuda, 1), o);
        for (int i = 1; i <= 9; ++i) {
            auto a = continuous.step(camera, target, i % 2);
            auto b = split.step(camera, target, i % 2);
            EXPECT_EQ(a.appended, b.appended);
            EXPECT_EQ(a.relocated, b.relocated);
            if (i % 3 == 0) EXPECT_EQ(a.appended, 1);
            // One pixel avoids nondeterministic parallel reductions. Include
            // both Adam moments, the partial window and all parameters.
            auto expected = snapshot(continuous);
            EXPECT_TRUE(snapshot(split) == expected) << i;
            split = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        }
    }
}
TEST_F(TrainingTest, McmcJointCopiesMatchCpuAndResetBothMoments) {
    const zt::Device cuda(zt::kCUDA);
    auto cloud = test_cloud(cuda, 1);
    auto o = training_preset(Preset::Mcmc, 1, 100, 4);
    auto logits = cloud.opacity_logits().clone();
    logits[0].fill_(0);
    auto opt = logits.options();
    auto window = zt::zeros({3, 1}, opt);
    auto stats = zt::ones({3, 5}, opt);
    auto scores = zt::zeros({3, 2}, opt);
    scores[0].fill_(2);
    window = zsplat::density_cuda::accumulate(window, stats, scores);
    scores[0].fill_(1);
    window = zsplat::density_cuda::accumulate(window, stats, scores);
    EXPECT_EQ(window[0][0].item<float>(), 2);
    zsplat::TrainingStep step{};
    auto run = [&] {
        step = {};
        return zsplat::density_cuda::refine(o,
                                            window,
                                            logits,
                                            cloud.log_scales(),
                                            cloud.rotations(),
                                            zt::zeros({3}, opt),
                                            step);
    };
    auto plan = run();
    EXPECT_EQ(step.candidates, 1);
    EXPECT_EQ(step.relocated, 1);
    EXPECT_EQ(step.pruned, 1);
    EXPECT_EQ(step.refilled, 1);
    EXPECT_EQ(step.appended, 1);
    EXPECT_EQ(plan.window.abs().max().item<float>(), 0);
    zsplat::DensityParameters params{cloud.means(),
                                     cloud.log_scales(),
                                     cloud.rotations(),
                                     logits,
                                     cloud.sh_dc(),
                                     cloud.sh_rest()};
    auto original = params, first = params, second = params;
    for (auto* group : {&first, &second})
        for (auto& t : *group) t = zt::ones_like(t);
    zsplat::apply_density_plan(plan, params, first, second);
    const double p = 1 - std::cbrt(.5);
    const double shift = std::log(
        .5 / (3 * p - 3 * p * p / std::sqrt(2.) + p * p * p / std::sqrt(3.)));
    double transmission = 1;
    for (int i : {0, 2, 3}) {
        double alpha = params[3][i].sigmoid().item<float>();
        EXPECT_NEAR(alpha, p, 1e-6);
        transmission *= 1 - alpha;
        for (size_t j = 0; j < params.size(); ++j) {
            if (j != 3)
                EXPECT_LT(
                    (params[j][i] - original[j][0] - float(j == 1 ? shift : 0))
                        .abs()
                        .max()
                        .item<float>(),
                    1e-6F);
            for (auto* group : {&first, &second}) {
                EXPECT_EQ((*group)[j][i].abs().max().item<float>(), 0);
                EXPECT_EQ((*group)[j][1].min().item<float>(), 1);
            }
        }
    }
    EXPECT_NEAR(1 - transmission, .5, 1e-6);
    o.max_gaussians = 3;
    window.fill_(0);
    auto fallback = run();
    EXPECT_EQ(step.candidates, 2);
    EXPECT_EQ(step.relocated, 1);
    EXPECT_EQ(step.appended, 0);
    EXPECT_LT(fallback.index[2].item<int64_t>(), 2);
    logits[1].fill_(-12);
    o.mcmc_sampling = zsplat::McmcSampling::Opacity;
    auto full = run();
    EXPECT_EQ(step.relocated, 2);
    EXPECT_EQ(step.appended, 0);
    EXPECT_EQ(full.index.max().item<int64_t>(), 0);
    EXPECT_NEAR(full.logits[0].sigmoid().item<float>(), p, 1e-6);
    logits.fill_(-12);
    EXPECT_FALSE(run().index.defined());
    EXPECT_EQ(step.candidates + step.relocated + step.appended, 0);
}

TEST_F(TrainingTest, McmcNoiseRotatesWithCovarianceAndTracksRate) {
    auto opt = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto means = zt::zeros({128, 3}, opt);
    auto rotations = zt::zeros({128, 4}, opt);
    rotations.slice(1, 0, 1).fill_(1);
    auto scales = zt::full({128, 3}, -5.F, opt);
    scales.slice(1, 0, 1).fill_(-2.F);
    auto draw = [&](float lr) {
        return zsplat::density_cuda::mcmc_noise(
            means, zt::full({128, 1}, -6.F, opt), scales, rotations, lr, 123);
    };
    auto x = draw(.0001F);
    EXPECT_GT(x.slice(1, 0, 1).abs().max().item<float>(),
              100 * x.slice(1, 1, 3).abs().max().item<float>());
    rotations.slice(1, 3, 4).fill_(1);
    auto y = draw(.0001F);
    EXPECT_LT((x.slice(1, 0, 1) - y.slice(1, 1, 2)).abs().max().item<float>(),
              1e-6F);
    EXPECT_EQ((y - 2 * draw(.00005F)).abs().max().item<float>(), 0);
    EXPECT_EQ(means.abs().max().item<float>(), 0);
}

TEST_F(TrainingTest, MrnfViewScoresAndNoise) {
    const auto device = zt::Device(zt::kCUDA);
    auto opt = test_cloud(device, 0).means().options();
    auto stats = zt::zeros({2, 5}, opt);
    stats[0][3].fill_(2);
    stats[0][4].fill_(.5F);
    auto scores = zt::ones({2, 2}, opt);
    scores[0][0].fill_(32);
    auto w = zt::zeros({2, 11}, opt);
    auto fold = [&] {
        w = zsplat::density_cuda::accumulate(
            w, stats, scores, zt::ones({2}, opt.dtype(zt::kInt)), .1F);
    };
    fold();
    stats.zero_();
    stats[1][3].fill_(1);
    fold();
    auto h = w.cpu();
    EXPECT_NEAR(h[0][0].item<float>(), 2, 1e-5);
    EXPECT_FLOAT_EQ(h[0][1].item<float>(), .5F);
    EXPECT_NEAR(h[0][3].item<float>(), .5 * std::exp2(-1. / 800), 1e-6);
    EXPECT_FLOAT_EQ(h[0][8].item<float>(), 1);
    EXPECT_FLOAT_EQ(h[1][0].item<float>(), 1);
    EXPECT_FLOAT_EQ(h[1][9].item<float>(), 1);
    EXPECT_FLOAT_EQ(h[1][10].item<float>(), .1F);
    auto p = zt::zeros({2, 3}, opt), l = zt::zeros({2, 1}, opt);
    l[0].fill_(-6);
    auto noise = [&] {
        return zsplat::density_cuda::perturb(p, l, p, w, .001F, 42);
    };
    auto a = noise();
    EXPECT_GT(a[0].abs().sum().item<float>(), 0);
    EXPECT_EQ(a[1].abs().sum().item<float>(), 0);
    EXPECT_EQ((a - noise()).abs().sum().item<float>(), 0);
}

TEST_F(TrainingTest, MrnfCapacityAndContributionHistory) {
    const auto device = zt::Device(zt::kCUDA);
    auto opt = test_cloud(device, 0).means().options();
    constexpr int n = 200;
    auto o = training_preset(Preset::Mrnf, 1, 30000, n);
    o.training_views = 326;
    std::vector<float> data(n * 11);
    for (int i = 0; i < n; ++i) {
        auto w = data.data() + 11 * i;
        w[0] = w[8] = i < 40 ? 1 : 0;
        w[2] = w[4] = 1;
        w[3] = .4F;
        w[5] = 3;
        w[9] = 40;
    }
    data[199 * 11 + 3] = data[197 * 11 + 3] = .001F;
    data[198 * 11 + 5] = 0;
    data[196 * 11 + 2] = .001F;
    data[195 * 11 + 6] = 4;
    data[195 * 11 + 7] = 2;
    data[195 * 11 + 10] = 1;
    auto l = zt::zeros({n, 1}, opt), s = zt::zeros({n, 3}, opt),
         q = zt::zeros({n, 4}, opt);
    s[199][0].fill_(3);
    q.slice(1, 0, 1).fill_(1);
    zsplat::TrainingStep step{};
    auto run = [&](int cap, int iter, bool grow, uint64_t first = 0) {
        o.max_gaussians = cap;
        step = {};
        step.iteration = iter;
        return zsplat::density_cuda::refine(
            o,
            zt::from_blob(data.data(), {n, 11}).to(device),
            l,
            s,
            q,
            zt::zeros({n}, opt),
            step,
            grow,
            first);
    };
    auto full = run(n, 1000, true);
    EXPECT_EQ(full.first_cap, 1000);
    EXPECT_EQ(step.retired, 3);
    EXPECT_EQ(step.pruned, 3);
    EXPECT_EQ(step.exchanged, 8);
    EXPECT_EQ(step.refilled, 11);
    auto ids = full.index.cpu();
    ASSERT_EQ(ids.numel(), n);
    for (int i = 0; i < n; i++) {
        EXPECT_GE(ids[i].item<int64_t>(), 0);
        EXPECT_LT(ids[i].item<int64_t>(), n);
    }
    EXPECT_EQ(ids[199].item<int64_t>(), 199);
    EXPECT_EQ(ids[198].item<int64_t>(), 198);
    EXPECT_LT(ids[197].item<int64_t>(), 40);
    EXPECT_LT(ids[196].item<int64_t>(), 40);
    EXPECT_EQ(full.window[197].sum().item<float>(), 0);
    EXPECT_FLOAT_EQ(full.window[195][6].item<float>(), 3);
    EXPECT_FLOAT_EQ(full.window[195][7].item<float>(), 2);
    auto alpha = 1 / (1 + std::exp(-full.logits[197].item<float>()));
    EXPECT_NEAR(
        2 * alpha - alpha * alpha, .5 - .004 * (1 - 1000. / 30000), 1e-6);
    EXPECT_NEAR((full.shrink[197][0] - full.shrink[197][1]).item<float>(),
                std::log(.7),
                1e-6);
    run(201, 1000, true);
    EXPECT_EQ(step.exchanged, 8);
    // All three growth slots were consumed by retirement.
    EXPECT_EQ(step.appended, 0);
    run(300, 1000, true);
    EXPECT_EQ(step.appended, 3);
    EXPECT_EQ(step.exchanged, 0);
    run(n, 27499, true, 1000);
    EXPECT_EQ(step.exchanged + step.retired, 0);
    l[199].fill_(-12);
    auto late = run(n, 28000, false, 1000);
    EXPECT_EQ(step.pruned, 1);
    EXPECT_EQ(step.split + step.exchanged, 0);
    EXPECT_LT(late.shrink[195][0].item<float>(), -.1F);
}

TEST_F(TrainingTest, VanillaSplitUsesSeededLocalSamples) {
    const auto cloud = test_cloud(zt::Device(zt::kCUDA), 0);
    const auto ones = zt::ones({3}, cloud.means().options());
    auto o = training_preset(Preset::Vanilla);
    auto sample = [&](uint64_t seed) {
        o.seed = seed;
        zsplat::TrainingStep result{};
        return zsplat::density_cuda::plan_density(o,
                                                  ones,
                                                  cloud.log_scales(),
                                                  cloud.rotations(),
                                                  ones,
                                                  ones,
                                                  ones,
                                                  result)
            .offsets;
    };
    auto first = sample(123);
    EXPECT_EQ((first - sample(123)).abs().max().item<float>(), 0);
    EXPECT_GT((first - sample(124)).abs().max().item<float>(), 0);
    EXPECT_GT(first.slice(1, 1, 3).abs().max().item<float>(), 0);
    o = training_preset(Preset::Legacy);
    EXPECT_EQ(sample(123).slice(1, 1, 3).abs().max().item<float>(), 0);
}

TEST_F(TrainingTest, DensitySelectionMatchesCpuReference) {
    const zt::Device cuda(zt::kCUDA);
    const auto cloud = test_cloud(cuda, 0);
    auto opt = cloud.means().options();
    auto ones = zt::ones({3}, opt);
    zsplat::TrainingOptions config;
    config.clone_scale_fraction = .2F;
    config.densify_grad_threshold = 0;
    auto run = [&](std::array<float, 3> scores,
                   int budget,
                   zsplat::DensityPolicy policy) {
        config.density_policy = policy;
        config.max_gaussians = budget;
        zsplat::TrainingStep step{};
        auto plan = zsplat::density_cuda::plan_density(
            config,
            ones,
            cloud.log_scales(),
            cloud.rotations(),
            zt::from_blob(scores.data(), {3}).to(cuda),
            ones,
            ones,
            step);
        std::vector<int64_t> expected;
        for (int64_t i = 0; i < 3; ++i)
            if (policy != zsplat::DensityPolicy::Weighted ||
                scores[static_cast<size_t>(i)] > 0)
                expected.push_back(i);
        if (policy == zsplat::DensityPolicy::TopK)
            std::stable_sort(
                expected.begin(), expected.end(), [&](auto a, auto b) {
                    return scores[static_cast<size_t>(a)] >
                           scores[static_cast<size_t>(b)];
                });
        expected.resize(std::min(expected.size(),
                                 static_cast<size_t>(std::max(0, budget - 3))));
        std::sort(expected.begin(), expected.end());
        ASSERT_EQ(step.cloned + step.split,
                  static_cast<int64_t>(expected.size()));
        if (expected.empty()) {
            EXPECT_FALSE(plan.index.defined());
            return;
        }
        expected.insert(expected.begin(), {0, 1, 2});
        auto ids = plan.index.cpu(), keep = plan.keep.cpu(),
             offset = plan.offsets.cpu(), shrink = plan.shrink.cpu();
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(ids.data_ptr<int64_t>()[i], expected[i]);
            const bool split = expected[i] == 1 && step.split;
            EXPECT_EQ(keep.data_ptr<bool>()[i], i < 3 && !split);
            EXPECT_NEAR(offset.data_ptr<float>()[3 * i],
                        split ? (i == 1 ? .5F : -.5F) * std::exp(-1.F) : 0,
                        1e-6);
            EXPECT_NEAR(
                shrink.data_ptr<float>()[i], split ? -std::log(1.6F) : 0, 1e-6);
        }
    };
    using P = zsplat::DensityPolicy;
    std::array<float, 3> scores{1, 2, 3};
    do {
        run(scores, 4, P::Legacy);
        run(scores, 4, P::TopK);
    } while (std::next_permutation(scores.begin(), scores.end()));
    run({1, 3, 3}, 4, P::TopK);
    run(scores, 3, P::TopK);
    run(scores, 2, P::Legacy);
    run({0, 0, 0}, 7, P::Weighted);
    run({2, 0, 4}, 7, P::Weighted);
    run(scores, 7, P::TopK);
}

TEST_F(TrainingTest, MapScoresAndExchangeProtectNewAndCoveredRows) {
    const zt::Device device(zt::kCUDA);
    auto opt = zt::TensorOptions().device(device);
    auto cloud = test_cloud(device, 0);
    auto zeros = zt::zeros({3}, opt);
    auto logits = zt::zeros({3, 1}, opt);
    auto flat = zt::zeros({3, 2, 2}, opt);
    auto maps = zsplat::density_cuda::density_maps(flat, flat);
    EXPECT_EQ(maps.abs().max().item<float>(), 0);
    auto target = flat.clone();
    target.slice(2, 1, 2).fill_(1);
    auto response = zsplat::density_cuda::density_maps(flat, target).cpu();
    EXPECT_EQ(response.data_ptr<float>()[1], 1);
    EXPECT_EQ(response.data_ptr<float>()[5], .5F);
    // Equal-depth sources. Only row 0 carries error, row 1 is a large
    // surface with a low peak. Row 2 becomes eligible after warmup.
    std::array<float, 18> values{
        1, 0, 1, .4F, 1, 2, 0, 0, .01F, .01F, 1, 2, 0, 0, .2F, .2F, 1, 1};
    zsplat::TrainingOptions config;
    config.max_gaussians = 3;
    config.clone_scale_fraction = .2F;
    config.density_policy = zsplat::DensityPolicy::Mrnf;
    zsplat::TrainingStep step{};
    auto run = [&] {
        step = {};
        return zsplat::density_cuda::refine(
            config,
            zt::from_blob(values.data(), {3, 6}).to(device),
            logits,
            cloud.log_scales(),
            cloud.rotations(),
            zeros,
            step);
    };
    auto warm = run();
    EXPECT_EQ(step.exchanged, 0);
    EXPECT_EQ(warm.logits.cpu().data_ptr<float>()[1], 0);
    values[17] = 2;
    auto plan = run();
    ASSERT_EQ(step.exchanged, 1);
    EXPECT_EQ(step.refilled, 1);
    EXPECT_EQ(step.appended, 0);
    EXPECT_EQ(step.pruned, 0);
    EXPECT_EQ(plan.index.cpu().data_ptr<int64_t>()[2], 0);
    EXPECT_EQ(plan.index.cpu().data_ptr<int64_t>()[1], 1);
    EXPECT_FALSE(plan.keep.cpu().data_ptr<bool>()[2]);
    EXPECT_FALSE(plan.keep.cpu().data_ptr<bool>()[0]);
    EXPECT_EQ(plan.window.cpu().data_ptr<float>()[17], 0);
    float alpha = plan.logits.sigmoid().cpu().data_ptr<float>()[0];
    EXPECT_NEAR(1 - (1 - alpha) * (1 - alpha), .5F * .996F, 1e-6);
    config.density_policy = zsplat::DensityPolicy::Igs;
    config.max_gaussians = 4;
    for (config.seed = 0; config.seed < 5; config.seed++) {
        auto igs = run();
        EXPECT_EQ(step.candidates, 1);
        EXPECT_EQ(igs.index.cpu().data_ptr<int64_t>()[3], 0);
    }
    values[0] = 0;
    run();
    EXPECT_EQ(step.candidates, 0);
    EXPECT_EQ(step.split, 0);
    config.density_policy = zsplat::DensityPolicy::Edge;
    values[7] = 1;
    auto edge = run();
    EXPECT_EQ(edge.index.cpu().data_ptr<int64_t>()[3], 1);
    config.density_policy = zsplat::DensityPolicy::Mcmc;
    config.max_gaussians = 3;
    logits[1].fill_(-12);
    auto relocated = run();
    EXPECT_EQ(step.pruned, 1);
    EXPECT_EQ(step.relocated, 1);
    EXPECT_EQ(step.refilled, 1);
    EXPECT_EQ(step.appended, 0);
    auto src = relocated.index.cpu().data_ptr<int64_t>()[1];
    ASSERT_NE(src, 1);
    EXPECT_FALSE(relocated.keep.cpu().data_ptr<bool>()[src]);
    EXPECT_FALSE(relocated.keep.cpu().data_ptr<bool>()[1]);
    EXPECT_EQ(relocated.offsets.abs().max().item<float>(), 0);
    config.position_noise = true;
    EXPECT_GT(run().offsets.abs().max().item<float>(), 0);
}
TEST_F(TrainingTest, PersistentResidualSelectsOnlyItsOwnSide) {
    const zt::Device cuda(zt::kCUDA);
    auto cloud = test_cloud(cuda, 0);
    const zsplat::PinholeCamera camera({80, 32, 80, 80, 40, 16}, {});
    zsplat::RenderContext ctx;
    zt::Tensor image;
    zsplat::render(cloud, camera, {}, ctx, image);
    auto target = image.clone();
    // Change only the far left of the image, outside the right splat.
    target.slice(2, 15, 19).fill_(1);
    auto maps = zsplat::density_cuda::density_maps(image, target);
    zsplat::RenderGradients grads;
    zsplat::raster_backward(ctx, zt::zeros_like(image), grads, true, maps);
    auto window = zt::zeros({3, 6}, image.options());
    for (int i = 0; i < 3; ++i)
        window = zsplat::density_cuda::accumulate(
            window, grads.density_stats, grads.density_scores);
    auto stats = window.cpu();
    EXPECT_GT(stats.data_ptr<float>()[0], 0);
    EXPECT_EQ(stats.data_ptr<float>()[6], 0);
    EXPECT_EQ(stats.data_ptr<float>()[4], 3);
    EXPECT_EQ(stats.data_ptr<float>()[10], 3);
    zsplat::TrainingOptions options;
    options.max_gaussians = 3;
    options.density_policy = zsplat::DensityPolicy::Error;
    zsplat::TrainingStep step{};
    auto plan = zsplat::density_cuda::refine(options,
                                             window,
                                             cloud.opacity_logits(),
                                             cloud.log_scales(),
                                             cloud.rotations(),
                                             ctx.radii.to(zt::kFloat),
                                             step);
    ASSERT_EQ(step.refilled, 1);
    EXPECT_EQ(plan.index.cpu().data_ptr<int64_t>()[2], 0);
}

TEST_F(TrainingTest, MapWindowCheckpointAndStop) {
    const zt::Device cuda(zt::kCUDA);
    zsplat::TrainingOptions options;
    options.density_policy = zsplat::DensityPolicy::Mrnf;
    options.position_noise = true;
    options.max_gaussians = 3;
    options.densify_from = options.densify_interval = 2;
    options.densify_until = 9;
    options.dssim_weight = 0;
    options.clone_scale_fraction = 1;
    zsplat::Trainer trainer(test_cloud(cuda, 0), options);
    const zsplat::PinholeCamera camera({20, 16, 21, 20, 10, 8}, {});
    auto target = zt::full({3, 16, 20}, .4F, zt::TensorOptions().device(cuda));
    // Break vertical symmetry so near-zero signed gradients do not
    // dominate Adam's first update through roundoff in atomic reductions.
    target.slice(1, 0, 8).fill_(.9F);
    int64_t exchanged = 0;
    for (int i = 1; i <= 10; ++i) {
        trainer.save_checkpoint(path_.string());
        auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        EXPECT_TRUE(restored.options().position_noise);
        auto bytes = [&] {
            std::ifstream stream(path_, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(stream), {});
        };
        const auto original = bytes();
        restored.save_checkpoint(path_.string());
        EXPECT_TRUE(original == bytes());
        auto a = trainer.step(camera, target),
             b = restored.step(camera, target);
        EXPECT_EQ(a.gaussians, 3);
        EXPECT_EQ(a.exchanged, b.exchanged);
        EXPECT_EQ(a.refilled, b.refilled);
        EXPECT_LT((trainer.cloud().means() - restored.cloud().means())
                      .abs()
                      .max()
                      .item<float>(),
                  1e-5F);
        if (i >= 9) EXPECT_EQ(a.exchanged, 0);
        exchanged += a.exchanged;
    }
    EXPECT_GT(exchanged, 0);
}

TEST_F(TrainingTest, WeightedAbsResumesInsideWindow) {
    const zt::Device cuda(zt::kCUDA);
    zsplat::TrainingOptions options;
    options.density_policy = zsplat::DensityPolicy::Weighted;
    options.abs_gradient = true;
    options.max_gaussians = 3;
    options.densify_interval = options.densify_from = 2;
    options.densify_grad_threshold = 0;
    options.dssim_weight = 0;
    zsplat::Trainer trainer(test_cloud(cuda, 0), options);
    const zsplat::PinholeCamera camera({20, 16, 21, 20, 10, 8}, {});
    auto target = zt::full({3, 16, 20}, .4F, zt::TensorOptions().device(cuda));
    // Avoid a cancelling vertical gradient amplified by Adam near zero.
    target.slice(1, 0, 8).fill_(.9F);
    trainer.step(camera, target);
    trainer.save_checkpoint(path_.string());
    auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
    EXPECT_EQ(restored.options().density_policy, options.density_policy);
    EXPECT_TRUE(restored.options().abs_gradient);
    auto a = trainer.step(camera, target), b = restored.step(camera, target);
    EXPECT_EQ(a.split, 1);
    EXPECT_EQ(b.split, 1);
    EXPECT_LT((trainer.cloud().means() - restored.cloud().means())
                  .abs()
                  .max()
                  .item<float>(),
              1e-5F);
}

#endif

}  // namespace zsplat_test
