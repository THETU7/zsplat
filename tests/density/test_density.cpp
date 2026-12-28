#include <algorithm>
#include <cmath>

#include "density/Density.h"
#include "TrainingTest.h"
#include "zsplat/Ply.h"

namespace zsplat_test {
TEST(RefineBudgetTest, BoundedReserveRespectsExpansionAndReuse) {
    zsplat::RefineMemory memory;
    memory.row_bytes = 494;
    zsplat::RefineBudget limits{{}, 500000};
    EXPECT_EQ(limits.capacity(250000, 250000, memory, 1, 500000, true), 500000);
    EXPECT_EQ(limits.capacity(250000, 250000, memory, 1, 500000, false),
              312500);
    EXPECT_EQ(limits.capacity(200000, 200000, memory, 1, 500000, true), 250000);
    EXPECT_EQ(limits.capacity(300000, 300000, memory, 1, 600000, true), 375000);
    EXPECT_EQ(limits.capacity(300000, 250000, memory, 1, 500000, true), 300000);
    limits.expansion = 2000;
    EXPECT_EQ(limits.capacity(250000, 250000, memory, 1, 500000, true), 252000);
}

TEST(RefineBudgetTest, StageSHOnlyWithinNearCapBudget) {
    zsplat::RefineBudget limits{{}, 300000};
    EXPECT_EQ(limits.sh_capacity(200000, 250000, 500000, 494), 500000);
    EXPECT_EQ(limits.sh_capacity(200000, 249999, 500000, 494), 249999);
    EXPECT_EQ(limits.sh_capacity(200000, 250000, 500000, 600), 250000);
    --limits.expansion;
    EXPECT_EQ(limits.sh_capacity(200000, 250000, 500000, 494), 250000);
}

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

TEST(DensityStep, PresetsAndPolicyOverridesKeepTheirOwnHooks) {
    auto mrnf = training_preset(Preset::Mrnf);
    auto early = zsplat::density_step(mrnf, mrnf.grow_until - 1, true);
    EXPECT_TRUE(early.contrast && early.maps && early.perturb_before);
    EXPECT_FALSE(early.noise_after);
    EXPECT_FALSE(
        zsplat::density_step(mrnf, mrnf.grow_until, true).perturb_before);
    auto mcmc = training_preset(Preset::Mcmc);
    auto error = zsplat::density_step(mcmc, 1, true);
    EXPECT_TRUE(error.maps && error.contrast && error.noise_after);
    mcmc.mcmc_sampling = zsplat::McmcSampling::Opacity;
    auto opacity = zsplat::density_step(mcmc, 1, true);
    EXPECT_FALSE(opacity.maps || opacity.contrast || opacity.perturb_before);
    EXPECT_TRUE(
        zsplat::density_step(mcmc, mcmc.total_steps, false).noise_after);
    auto igs = training_preset(Preset::Igs);
    EXPECT_TRUE(zsplat::density_step(igs, 1, true).contrast);
    for (auto policy : {Policy::Igs, Policy::Mrnf, Policy::Mcmc}) {
        zsplat::TrainingOptions legacy;
        legacy.density_policy = policy;
        auto step = zsplat::density_step(legacy, 1, true);
        EXPECT_TRUE(step.maps);
        EXPECT_FALSE(step.contrast || step.perturb_before || step.noise_after);
    }
}

#ifdef BUILD_CUDA_MODULE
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
    original[5][0].fill_(.123F);
    original[5][1].fill_(-.567F);
    original[5][2].fill_(1.789F);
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
            if (i == 5) {
                const auto type = moment ? zt::kBFloat16 : zt::kHalf;
                auto packed =
                    zt::empty(expected.sizes(), expected.options().dtype(type));
                zsplat::density_cuda::write_density_rows(
                    plan, i, src.to(type), packed, moment);
                EXPECT_EQ(
                    (packed.to(zt::kFloat) - expected.to(type).to(zt::kFloat))
                        .abs()
                        .max()
                        .item<float>(),
                    0);
            }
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

#endif

}  // namespace zsplat_test
