#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <vector>

#include "density/Density.h"
#include "training/TrainingEvaluation.h"
#include "training/TrainingInternal.h"
#include "TrainingTest.h"

namespace zsplat_test {
#ifdef BUILD_CUDA_MODULE
TEST_F(TrainingTest, StagedSHSurvivesGrowthAndResumesFromActiveRows) {
    const zt::Device cuda(zt::kCUDA);
    const auto base = test_cloud(cuda, 3);
    auto opacity = zt::full({300, 1}, -4.F, base.means().options());
    const zsplat::GaussianCloud cloud(base.means().repeat({100, 1}),
                                      base.log_scales().repeat({100, 1}),
                                      base.rotations().repeat({100, 1}),
                                      opacity,
                                      base.sh_dc().repeat({100, 1}),
                                      base.sh_rest().repeat({100, 1, 1}),
                                      3);
    const zsplat::PinholeCamera camera({4, 3, 4, 4, 2, 1.5F}, {});
    auto target = zt::full({3, 3, 4}, .8F, opacity.options());
    for (bool compressed : {false, true}) {
        auto o = training_preset(Preset::Mrnf, 1, 100, 700);
        o.compact_sh = o.sparse_sh = true;
        o.compact_adam = compressed;
        o.densify_interval = 4;
        o.grow_fraction = .6F;
        o.training_views = 4;
        zsplat::Trainer t(cloud, o);
        for (int i = 0; i < 4; ++i) t.step(camera, target);
        ASSERT_EQ(t.capacity(), 556);
        EXPECT_EQ(zsplat::TrainingEvaluation::sh_capacity(t), 700);
        const auto buffers = [](const auto& trainer) {
            auto c = zsplat::TrainingEvaluation::prepare(trainer).compact;
            return std::array<const void*, 3>{c.parameter.data_ptr(),
                                              c.first.data_ptr(),
                                              c.second.data_ptr()};
        };
        const auto before = buffers(t);
        t.save_checkpoint(path_.string());
        auto resumed = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        EXPECT_LT(resumed.capacity(), t.capacity());
        EXPECT_EQ(zsplat::TrainingEvaluation::sh_capacity(resumed),
                  resumed.capacity());
        {
            auto copy = t;
            for (int i = 4; i < 8; ++i) copy.step(camera, target);
            EXPECT_NE(before, buffers(copy));
            EXPECT_EQ(t.iteration(), 4u);
            EXPECT_EQ(before, buffers(t));
            EXPECT_EQ((t.cloud().sh_rest() - resumed.cloud().sh_rest())
                          .abs()
                          .max()
                          .item<float>(),
                      0.F);
        }
        for (int i = 4; i < 8; ++i) {
            auto a = t.step(camera, target);
            auto b = resumed.step(camera, target);
            EXPECT_EQ(a.gaussians, b.gaussians);
            EXPECT_FLOAT_EQ(a.loss, b.loss);
        }
        ASSERT_EQ(t.capacity(), 700);
        EXPECT_EQ(before, buffers(t));
        EXPECT_EQ((t.cloud().sh_rest() - resumed.cloud().sh_rest())
                      .abs()
                      .max()
                      .item<float>(),
                  0.F);
    }
}

TEST_F(TrainingTest, InPlaceSHRefillAndOrderedCompactionMatchSnapshot) {
    using Mapping = zsplat::DensityPlan::Mapping;
    const zt::Device cuda(zt::kCUDA);
    for (const auto mode : {Mapping::Refill, Mapping::Compact}) {
        // Cross the 4 MiB chunk boundary even with one-byte moments.
        const int64_t n = mode == Mapping::Refill ? 7 : 100003;
        std::vector<int64_t> rows(n);
        if (mode == Mapping::Refill)
            rows = {3, 1, 2, 3, 2, 5, 1};
        else
            for (int64_t i = 0; i < n; ++i) rows[i] = i + 2;
        zsplat::DensityPlan plan;
        plan.mapping = mode;
        plan.index = zt::from_blob(
                         rows.data(), {n}, zt::TensorOptions().dtype(zt::kLong))
                         .to(cuda);
        plan.keep = zt::ones({n, 1}, plan.index.options().dtype(zt::kBool));
        if (mode == Mapping::Refill) {
            plan.keep.fill_(false);
            plan.keep[5].fill_(true);
        }
        const auto before = mode == Mapping::Refill ? n - 1 : n + 2;
        for (auto type : {zt::kByte, zt::kHalf, zt::kBFloat16}) {
            const bool moment = type != zt::kHalf;
            auto data = zt::empty({std::max(n, before), 15, 3},
                                  zt::TensorOptions().dtype(type));
            auto* raw = static_cast<unsigned char*>(data.data_ptr());
            for (std::size_t i = 0; i < data.numel() * data.element_size(); ++i)
                raw[i] = static_cast<unsigned char>(i * 37 + i / 256);
            auto storage = data.to(cuda);
            auto src = storage.slice(0, 0, before);
            auto dst = storage.slice(0, 0, n);
            auto expected = zt::empty_like(dst);
            zsplat::density_cuda::write_density_rows(
                plan, 5, src, expected, moment);
            zsplat::density_cuda::write_density_rows(plan, 5, src, dst, moment);
            const auto a = dst.cpu(), b = expected.cpu();
            const auto* first = static_cast<const unsigned char*>(a.data_ptr());
            EXPECT_TRUE(
                std::equal(first,
                           first + a.numel() * a.element_size(),
                           static_cast<const unsigned char*>(b.data_ptr())));
        }
    }
}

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
        zsplat::DensityParameters params{};
        params[zsplat::kMeans] = p.clone();
        params[zsplat::kOpacity] = l;
        params[zsplat::kLogScales] = p;
        auto history = w.clone();
        auto maximum = zt::zeros({2}, opt);
        zsplat::RenderGradients g;
        g.density_stats = zt::zeros_like(stats);
        g.density_scores = scores;
        zsplat::density_cuda::update_mrnf(history,
                                          maximum,
                                          params,
                                          g,
                                          zt::zeros({2}, opt.dtype(zt::kInt)),
                                          .1F,
                                          .001F,
                                          42);
        return params[zsplat::kMeans];
    };
    auto a = noise();
    EXPECT_GT(a[0].abs().sum().item<float>(), 0);
    EXPECT_EQ(a[1].abs().sum().item<float>(), 0);
    EXPECT_EQ((a - noise()).abs().sum().item<float>(), 0);
}

TEST_F(TrainingTest, MrnfFusedWindowAndNoisePreserveSourceRowKeys) {
    constexpr int n = 513;
    const auto opt = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    zsplat::DensityParameters p{};
    auto& means = p[zsplat::kMeans];
    auto& logits = p[zsplat::kOpacity];
    auto& scales = p[zsplat::kLogScales];
    means = zt::zeros({n, 3}, opt);
    logits = zt::full({n, 1}, -100.F, opt);
    scales = zt::zeros_like(means);
    zsplat::RenderGradients g;
    g.density_stats = zt::ones({n, 5}, opt);
    g.density_scores = zt::ones({n, 2}, opt);
    auto initial = zt::ones({n, 11}, opt);
    initial.slice(1, 4, 5).zero_();
    // Full block, mixed eligibility, then one active lane in the tail.
    g.density_stats[257].zero_();
    g.density_stats[258].zero_();
    initial[258][4].fill_(2.F);
    logits[259].fill_(-1.5F);
    logits[260].fill_(-1.6F);
    scales[261].fill_(-10.F);
    auto radius = zt::full({n}, 7, opt.dtype(zt::kInt));
    auto max_radius = zt::zeros({n}, opt);
    max_radius[0].fill_(12.F);
    auto expected = zsplat::density_cuda::accumulate(
        initial, g.density_stats, g.density_scores, radius, .25F);
    auto run = [&](float lr, uint64_t seed) {
        auto window = initial.clone();
        means.zero_();
        zsplat::density_cuda::update_mrnf(
            window, max_radius, p, g, radius, .25F, lr, seed);
        EXPECT_EQ((window - expected).abs().max().item<float>(), 0);
        EXPECT_EQ(max_radius[0].item<float>(), 12);
        EXPECT_EQ(max_radius[257].item<float>(), 7);
        return means.cpu();
    };
    // Box-Muller reference from the original seed, source row and axis.
    auto a = run(.001F, 42);
    EXPECT_NEAR(a[0][0].item<float>(), -.13107195F, 1e-7F);
    EXPECT_NEAR(a[255][1].item<float>(), .01182864F, 1e-7F);
    EXPECT_NEAR(a[256][2].item<float>(), .03105935F, 1e-7F);
    EXPECT_NEAR(a[512][0].item<float>(), -.00472944F, 1e-7F);
    EXPECT_EQ(a[257].abs().sum().item<float>(), 0);
    EXPECT_GT(a[258].abs().sum().item<float>(), 0);
    EXPECT_EQ(a[259].abs().sum().item<float>(), 0);
    EXPECT_EQ(a[260].abs().sum().item<float>(), 0);
    EXPECT_NEAR(a[261].abs().max().item<float>(), std::exp(-10.F), 1e-10F);
    EXPECT_EQ((a - run(.001F, 42)).abs().max().item<float>(), 0);
    EXPECT_GT((a - run(.001F, 43)).abs().max().item<float>(), 0);
    EXPECT_EQ(run(0, 42).abs().max().item<float>(), 0);
    auto edge = run(.1F, 42);
    EXPECT_EQ(edge[259].abs().sum().item<float>(), 0);
    EXPECT_GT(edge[260].abs().sum().item<float>(), 0);
    EXPECT_GT(run(1.F, 42)[259].abs().sum().item<float>(), 0);
}

TEST_F(TrainingTest, MrnfWindowIsolatedOnCopyFailureAndResume) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({1, 1, 2, 2, .5, .5}, {});
    auto cloud = test_cloud(cuda, 3);
    auto logits = cloud.opacity_logits();
    logits.fill_(-4.F);
    auto o = training_preset(Preset::Mrnf, 1, 30, 10);
    o.compact_sh = o.sparse_sh = true;
    o.densify_interval = 4;
    o.seed = 312;
    auto target = zt::full({3, 1, 1}, .8F, cloud.means().options());
    auto bytes = [&](const zsplat::Trainer& t) {
        t.save_checkpoint(path_.string());
        std::ifstream file(path_, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    for (bool packed : {false, true}) {
        SCOPED_TRACE(packed);
        o.compact_adam = packed;
        o.training_views = 12;
        zsplat::Trainer a(cloud, o);
        a.step(camera, target);
        const auto before = bytes(a);
        auto invalid =
            zt::full_like(target, std::numeric_limits<float>::quiet_NaN());
        EXPECT_ANY_THROW(a.step(camera, invalid));
        EXPECT_TRUE(bytes(a) == before);
        auto b = a;
        const auto snapshot = b.cloud();
        a.step(camera, target);
        EXPECT_TRUE(bytes(b) == before);
        EXPECT_EQ(
            (b.cloud().means() - snapshot.means()).abs().max().item<float>(),
            0);
        b.step(camera, target);
        EXPECT_TRUE(bytes(a) == bytes(b));
        // Include the final MRNF window and both steps without density
        // maps. The same workspace switches from 16 to 9 floats per row.
        ASSERT_EQ(o.densify_until, 29U);
        for (int i = 3; i <= 30; ++i) {
            b = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
            a.step(camera, target);
            b.step(camera, target);
            const auto expected = bytes(a);
            EXPECT_TRUE(expected == bytes(b)) << i;
        }
    }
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
    using Mapping = zsplat::DensityPlan::Mapping;
    EXPECT_EQ(run(n, 1000, true).mapping, Mapping::General);
    o.compact_sh = true;
    auto full = run(n, 1000, true);
    EXPECT_EQ(full.mapping, Mapping::Refill);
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
    const auto keep = full.keep.cpu();
    for (int i = 0; i < n; ++i) {
        const auto parent = ids.data_ptr<int64_t>()[i];
        ASSERT_GE(parent, 0);
        ASSERT_LT(parent, n);
        EXPECT_EQ(ids.data_ptr<int64_t>()[parent], parent);
        if (parent != i) {
            EXPECT_FALSE(keep.data_ptr<bool>()[i]);
            EXPECT_FALSE(keep.data_ptr<bool>()[parent]);
        }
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
    ASSERT_EQ(late.mapping, Mapping::Compact);
    const auto compact = late.index.cpu();
    const auto retained = late.keep.cpu();
    for (int64_t i = 0; i < compact.numel(); ++i) {
        EXPECT_GE(compact.data_ptr<int64_t>()[i], i);
        EXPECT_TRUE(retained.data_ptr<bool>()[i]);
    }
    l.slice(0, 60, n).fill_(-12);
    const auto partial = run(n, 1000, true);
    ASSERT_GT(step.refilled, 0);
    ASSERT_LT(step.refilled, step.pruned);
    EXPECT_EQ(partial.mapping, Mapping::General);
    EXPECT_LT(late.shrink[195][0].item<float>(), -.1F);
}

#endif

}  // namespace zsplat_test
