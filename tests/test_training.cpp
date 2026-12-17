#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#include "ztensor/zt/TensorFactories.h"

#include "../src/Density.h"
#include "zsplat/Training.h"

#include <gtest/gtest.h>

namespace {

class TrainingTest : public testing::Test {
protected:
    const std::filesystem::path path_ =
        std::filesystem::temp_directory_path() /
        ("zsplat-training-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));

    void TearDown() override {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }
};

zsplat::GaussianCloud test_cloud(const zt::Device& device, int degree) {
    const auto options = zt::TensorOptions().device(device);
    auto means = zt::zeros({3, 3}, options);
    means.slice(1, 2, 3).fill_(3.0F);
    means[0].slice(0, 0, 1).fill_(-0.5F);
    means[1].slice(0, 0, 1).fill_(0.5F);
    auto scales = zt::full({3, 3}, -2.0F, options);
    scales[1].slice(0, 0, 1).fill_(-1.0F);
    auto rotations = zt::zeros({3, 4}, options);
    rotations.slice(1, 0, 1).fill_(1.0F);
    auto opacity = zt::full({3, 1}, 1.0F, options);
    opacity[2].fill_(-10.0F);
    const auto dc = zt::full({3, 3}, 0.4F, options);
    const auto rest = zt::zeros({3, zsplat::sh_rest_count(degree), 3}, options);
    return {means, scales, rotations, opacity, dc, rest, degree};
}

TEST_F(TrainingTest, SmoothingPreservesVolumeAndResumesFromRawParameters) {
    const zt::Device cpu(zt::kCPU);
    zsplat::TrainingOptions options;
    options.render.stop_the_pop_binning = false;  // v5
    options.render.mip_variance = 0.1F;
    for (float f : {5.F, 10.F})
        options.smoothing_views.emplace_back(
            zsplat::PinholeIntrinsics{16, 16, f, f, 8, 8},
            zsplat::CameraPose{});
    const zsplat::Trainer trainer(test_cloud(cpu, 2), options);
    trainer.save_checkpoint(path_.string());
    const auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cpu);
    EXPECT_FALSE(restored.options().render.stop_the_pop_binning);
    EXPECT_FLOAT_EQ(restored.options().render.mip_variance, 0.1F);
    ASSERT_EQ(restored.options().smoothing_views.size(), 2u);
    const float raw = std::exp(-2.F);
    const float filtered = std::sqrt(raw * raw + 0.2F * 0.3F * 0.3F);
    for (const auto& cloud : {trainer.active_cloud(), restored.cloud()}) {
        EXPECT_NEAR(
            cloud.log_scales().data_ptr<float>()[0], std::log(filtered), 1e-6);
        EXPECT_NEAR(cloud.opacity_logits().sigmoid().data_ptr<float>()[0],
                    std::pow(raw / filtered, 3) / (1 + std::exp(-1.F)),
                    1e-6);
    }
}

TEST_F(TrainingTest, StopThePopBinningCheckpoint) {
    const zt::Device cpu(zt::kCPU);
    zsplat::TrainingOptions options;
    EXPECT_TRUE(options.render.stop_the_pop_binning);
    for (bool enabled : {false, true}) {
        options.render.stop_the_pop_binning = enabled;
        const zsplat::Trainer trainer(test_cloud(cpu, 2), options);
        trainer.save_checkpoint(path_.string());
        const auto restored =
            zsplat::Trainer::load_checkpoint(path_.string(), cpu);
        EXPECT_EQ(restored.options().render.stop_the_pop_binning, enabled);
        EXPECT_EQ(restored.options().render.mip_variance, 0);
        EXPECT_TRUE(restored.options().smoothing_views.empty());
    }
}

TEST_F(TrainingTest, PhotometricGradientMatchesFiniteDifferences) {
    auto prediction = zt::full({3, 7, 9}, 0.4F);
    auto target = zt::full({3, 7, 9}, 0.65F);
    target[0][1][1].fill_(0.2F);
    target[2][4][4].fill_(0.3F);
    for (const float weight : {0.0F, 0.2F, 1.0F}) {
        zt::Tensor gradient;
        zsplat::photometric_loss(prediction, target, weight, gradient);
        const auto* analytic = gradient.data_ptr<float>();
        auto* pixels = prediction.data_ptr<float>();
        constexpr float epsilon = 2e-3F;
        for (const int i : {0, 10, 62, 166, 188}) {
            const float before = pixels[i];
            zt::Tensor unused;
            pixels[i] = before + epsilon;
            const float plus =
                zsplat::photometric_loss(prediction, target, weight, unused)
                    .item<float>();
            pixels[i] = before - epsilon;
            const float minus =
                zsplat::photometric_loss(prediction, target, weight, unused)
                    .item<float>();
            pixels[i] = before;
            EXPECT_NEAR(analytic[i], (plus - minus) / (2 * epsilon), 8e-5F);
        }
    }
    zt::Tensor gradient;
    EXPECT_NEAR(
        zsplat::photometric_loss(target, target, 0.2F, gradient).item<float>(),
        0.0F,
        1e-7F);
    EXPECT_LT(gradient.abs().max().item<float>(), 1e-6F);
}

TEST_F(TrainingTest, CheckpointRestoresInitialCloudAndRejectsTruncation) {
    const zt::Device cpu(zt::kCPU);
    zsplat::TrainingOptions options;
    options.render.stop_the_pop_binning = false;
    options.render.warp_reduce_gradients = false;
    options.render.split_backward_tiles = false;
    options.sh_interval = 0;
    options.seed = 43;
    const auto initial = test_cloud(cpu, 2);
    // V1 through V3 predate warp reduction and backward tile splitting.
    for (int version : {1, 2, 3}) {
        SCOPED_TRACE(version);
        options.render.tight_tile_culling = version >= 2;
        options.render.two_stage_tile_sort = version >= 3;
        const zsplat::Trainer trainer(initial, options);
        trainer.save_checkpoint(path_.string());
        trainer.save_checkpoint(path_.string());
        const auto restored =
            zsplat::Trainer::load_checkpoint(path_.string(), cpu);
        EXPECT_EQ(restored.options().render.tight_tile_culling, version >= 2);
        EXPECT_EQ(restored.options().render.two_stage_tile_sort, version >= 3);
        EXPECT_FALSE(restored.options().render.stop_the_pop_binning);
        EXPECT_FALSE(restored.options().render.warp_reduce_gradients);
        EXPECT_FALSE(restored.options().render.split_backward_tiles);
        EXPECT_EQ(restored.iteration(), 0U);
        EXPECT_EQ(restored.active_sh_degree(), 2);
        EXPECT_EQ(restored.sample_view(27), trainer.sample_view(27));
        EXPECT_EQ(restored.cloud().size(), initial.size());
        EXPECT_EQ((restored.cloud().means() - initial.means())
                      .abs()
                      .max()
                      .item<float>(),
                  0.0F);
        EXPECT_NE(restored.cloud().means().data_ptr(),
                  initial.means().data_ptr());
    }

    std::filesystem::resize_file(path_, std::filesystem::file_size(path_) - 1);
    EXPECT_THROW(zsplat::Trainer::load_checkpoint(path_.string(), cpu),
                 std::runtime_error);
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

#ifdef BUILD_CUDA_MODULE

TEST_F(TrainingTest, OptimizesSingleViewAndFreezesZeroRateParameters) {
    const auto initial = test_cloud(zt::Device(zt::kCUDA), 0);
    const zsplat::PinholeCamera camera({20, 16, 21, 20, 10, 8}, {});
    zsplat::RenderContext context;
    zt::Tensor target;
    auto target_cloud = zsplat::GaussianCloud(initial.means(),
                                              initial.log_scales(),
                                              initial.rotations(),
                                              initial.opacity_logits(),
                                              initial.sh_dc() + 0.6F,
                                              initial.sh_rest(),
                                              0);
    zsplat::render(target_cloud, camera, {}, context, target);

    zsplat::TrainingOptions options;
    options.means_lr = 0;
    options.log_scales_lr = 0;
    options.rotations_lr = 0;
    options.opacity_lr = 0;
    options.sh_dc_lr = 0.04F;
    options.densify_interval = 0;
    options.opacity_reset_interval = 0;
    zsplat::Trainer trainer(initial, options);
    const float first = trainer.step(camera, target).loss;
    for (int step = 0; step < 12; ++step) {
        trainer.step(camera, target);
    }
    const auto last = trainer.step(camera, target);
    EXPECT_LT(last.loss, 0.35F * first);
    EXPECT_EQ(last.gaussians, 3);
    EXPECT_EQ(
        (trainer.cloud().means() - initial.means()).abs().max().item<float>(),
        0.0F);
}

TEST_F(TrainingTest, ResumeMatchesContinuousTrainingAfterDensityChanges) {
    const zt::Device cuda(zt::kCUDA);
    const auto initial = test_cloud(cuda, 2);
    const zsplat::PinholeCamera camera({20, 16, 21, 20, 10, 8}, {});
    const auto target =
        zt::full({3, 16, 20}, 0.4F, zt::TensorOptions().device(cuda));

    zsplat::TrainingOptions options;
    options.dssim_weight = 0;
    options.sh_interval = 2;
    options.densify_from = 2;
    options.densify_until = 5;
    options.densify_interval = 2;
    options.densify_grad_threshold = 0;
    options.clone_scale_fraction = 0.2F;
    options.opacity_reset_interval = 5;
    zsplat::Trainer trainer(initial, options);
    trainer.step(camera, target);
    EXPECT_EQ(trainer.active_sh_degree(), 0);
    const auto density = trainer.step(camera, target);
    EXPECT_EQ(density.cloned, 1);
    EXPECT_EQ(density.split, 1);
    EXPECT_EQ(density.pruned, 1);
    EXPECT_EQ(density.gaussians, 4);

    trainer.step(camera, target);
    EXPECT_EQ(trainer.active_sh_degree(), 1);
    trainer.save_checkpoint(path_.string());
    auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
    EXPECT_TRUE(restored.options().render.tight_tile_culling);
    EXPECT_TRUE(restored.options().render.two_stage_tile_sort);
    EXPECT_TRUE(restored.options().render.warp_reduce_gradients);
    EXPECT_TRUE(restored.options().render.split_backward_tiles);
    EXPECT_EQ(restored.active_sh_degree(), trainer.active_sh_degree());
    EXPECT_EQ(restored.sample_view(19), trainer.sample_view(19));
    const auto continuous = trainer.step(camera, target);
    const auto resumed = restored.step(camera, target);
    EXPECT_EQ(continuous.iteration, resumed.iteration);
    EXPECT_EQ(continuous.gaussians, resumed.gaussians);
    EXPECT_EQ(continuous.cloned, resumed.cloned);
    EXPECT_EQ(continuous.split, resumed.split);
    EXPECT_EQ(continuous.pruned, resumed.pruned);
    EXPECT_GT(continuous.cloned + continuous.split, 0);
    EXPECT_EQ(trainer.active_sh_degree(), 2);
    EXPECT_EQ(restored.active_sh_degree(), 2);
    EXPECT_NEAR(continuous.loss, resumed.loss, 1e-6F);

    const auto a = trainer.cloud();
    const auto b = restored.cloud();
    EXPECT_LT((a.means() - b.means()).abs().max().item<float>(), 1e-6F);
    EXPECT_LT((a.log_scales() - b.log_scales()).abs().max().item<float>(),
              1e-6F);
    // Atomic gradient accumulation can change Adam's quaternion update
    // slightly across separate launches.
    EXPECT_LT((a.rotations() - b.rotations()).abs().max().item<float>(), 1e-5F);
    EXPECT_LT((a.sh_dc() - b.sh_dc()).abs().max().item<float>(), 1e-6F);
    EXPECT_LT((a.sh_rest() - b.sh_rest()).abs().max().item<float>(), 1e-6F);
    EXPECT_LT(
        (a.opacity_logits() - b.opacity_logits()).abs().max().item<float>(),
        1e-6F);

    trainer.step(camera, target);
    EXPECT_LE(trainer.cloud().opacity_logits().sigmoid().max().item<float>(),
              options.reset_opacity + 1e-7F);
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
        auto plan = zsplat::raster_cuda::plan_density(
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
    auto maps = zsplat::raster_cuda::density_maps(flat, flat);
    EXPECT_EQ(maps.abs().max().item<float>(), 0);
    auto target = flat.clone();
    target.slice(2, 1, 2).fill_(1);
    auto response = zsplat::raster_cuda::density_maps(flat, target).cpu();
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
        return zsplat::raster_cuda::refine(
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
    auto maps = zsplat::raster_cuda::density_maps(image, target);
    zsplat::RenderGradients grads;
    zsplat::raster_backward(ctx, zt::zeros_like(image), grads, true, maps);
    auto window = zt::zeros({3, 6}, image.options());
    for (int i = 0; i < 3; ++i)
        window = zsplat::raster_cuda::accumulate(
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
    auto plan = zsplat::raster_cuda::refine(options,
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

}  // namespace
