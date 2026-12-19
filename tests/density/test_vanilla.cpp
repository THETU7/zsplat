#include <algorithm>
#include <cmath>
#include <vector>

#include "density/Density.h"
#include "TrainingTest.h"

namespace zsplat_test {
#ifdef BUILD_CUDA_MODULE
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
