#include <algorithm>
#include <cmath>
#include <fstream>

#include "density/Density.h"
#include "training/ColmapTraining.h"
#include "TrainingTest.h"

namespace zsplat_test {
#ifdef BUILD_CUDA_MODULE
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

#endif

}  // namespace zsplat_test
