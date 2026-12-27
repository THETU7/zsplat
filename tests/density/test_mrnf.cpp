#include <algorithm>
#include <cmath>
#include <vector>

#include "density/Density.h"
#include "TrainingTest.h"

namespace zsplat_test {
#ifdef BUILD_CUDA_MODULE
TEST_F(TrainingTest, MrnfEntropyUsesFullVisibilityCounts) {
    const zt::Device device(zt::kCUDA);
    const auto cloud = test_cloud(device, 0);
    auto options = training_preset(Preset::Mrnf);
    options.entropy = .5F;
    zsplat::Trainer trainer(cloud, options);
    const zsplat::PinholeCamera camera({20, 16, 21, 20, 10, 8}, {});
    const auto target = zt::full({3, 16, 20}, .4F, cloud.means().options());
    const auto result = trainer.step(camera, target);
    // Both contributing logits are 1. The third is below the alpha cutoff.
    const double expected =
        std::log1p(std::exp(-1.)) + 1. / (1. + std::exp(1.));
    EXPECT_NEAR(result.losses.entropy, options.entropy * expected, 1e-6);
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
    // A unit-scale row exceeds the legacy cutoff but is below six
    // times the median. Emission must use the same cutoff as ranking.
    data[195 * 11 + 3] = .1F;
    auto growing = run(300, 1000, true);
    EXPECT_EQ(growing.index[195].item<int64_t>(), 195);
    EXPECT_NEAR(growing.logits[195].sigmoid().item<float>(),
                .5F - .004F * (1.F - 1000.F / 30000.F),
                1e-6F);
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

#endif

}  // namespace zsplat_test
