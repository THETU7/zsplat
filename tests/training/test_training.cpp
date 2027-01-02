#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <vector>

#include "kernel/Appearance.h"
#include "kernel/common/Appearance.h"
#include "training/ColmapTraining.h"
#include "training/TrainingEvaluation.h"
#include "training/TrainingLoss.h"
#include "TrainingTest.h"
#include "zsplat/Ply.h"

namespace zsplat_test {
TEST(Appearance, PixelGradientsIncludeCameraAndGridGuidance) {
    using namespace zsplat::kernel::isp;
    for (bool combined : {false, true}) {
        constexpr int n = 9;
        float image[n * 3]{}, target[n * 3]{};
        const int i = 2;
        image[i] = .27F;
        image[n + i] = .39F;
        image[2 * n + i] = .67F;
        float weights[] = {.38F, -.29F, .51F};
        std::fill_n(target, n * 3, .4F);
        std::vector<float> p(base + grid_size), dp(p.size());
        for (int j = 0; j < base + grid_size; j++)
            p[j] = .026F * std::sin(j * .23F);
        for (int c = 0; c < 3; c++) p[frame_size + c * 5 + 2] = -.13F;
        Pixel pixel{3,
                    3,
                    image,
                    target,
                    p.data(),
                    p.data() + frame_size,
                    combined ? p.data() + base : nullptr,
                    combined};
        auto objective = [&] {
            float data[n * 3]{};
            pixel.run<false>(i, data, nullptr, nullptr);
            float value = 0;
            for (int c = 0; c < 3; c++) value += weights[c] * data[i + c * n];
            return value;
        };
        auto derivative = [&](float& parameter) {
            float saved = parameter;
            parameter = saved + .0005F;
            float plus = objective();
            parameter = saved - .0005F;
            float minus = objective();
            parameter = saved;
            return (plus - minus) / .001F;
        };
        float grad[n * 3]{};
        for (int c = 0; c < 3; c++) grad[i + c * n] = weights[c];
        pixel.run<true>(i, grad, dp.data(), dp.data() + base);
        for (int c = 0; c < 3; c++)
            EXPECT_NEAR(grad[i + c * n], derivative(image[i + c * n]), .0004F);
        int active = 0;
        for (int j = 0; j < base + grid_size; j++) {
            if (j >= base && dp[j] == 0) continue;
            if (j >= base) ++active;
            EXPECT_NEAR(dp[j], derivative(p[j]), .0004F) << j;
        }
        EXPECT_EQ(active, combined ? 72 : 0);
    }
}

TEST(Appearance, ClippedTargetsImposeOneSidedBounds) {
    using namespace zsplat::kernel::isp;
    float params[base]{}, dp[base]{}, input[] = {.998F, .002F, .45F},
                                      target[] = {1, 0, 1}, data[3]{};
    Pixel pixel{
        1, 1, input, target, params, params + frame_size, nullptr, true};
    pixel.run<false>(0, data, nullptr, nullptr);
    EXPECT_FLOAT_EQ(data[0], 1);
    EXPECT_FLOAT_EQ(data[1], 0);
    EXPECT_LT(data[2], .5F);
    std::fill_n(data, 3, 1.F);
    pixel.run<true>(0, data, dp, nullptr);
    EXPECT_NEAR(data[0], 0, 1e-6);
    EXPECT_NEAR(data[1], 0, 1e-6);
    EXPECT_NEAR(data[2], 1, 1e-6);
}

TEST(ColmapTraining, ExposureModesOverrideOnlyLegacyGain) {
    zsplat::ColmapTrainingConfig c;
    c.preset = "mrnf";
    c.losses = "preset";
    EXPECT_STREQ(exposure_name(resolve_training(c, 1)), "simple");
    for (auto mode : {"off", "simple", "ppisp", "exposure_correction"}) {
        c.exposure_mode = mode;
        auto options = resolve_training(c, 1);
        EXPECT_STREQ(exposure_name(options), mode);
        EXPECT_GT(options.gradient, 0);
        if (options.uses_isp()) EXPECT_EQ(options.exposure, 0);
    }
    c.grid_start = 0;
    EXPECT_THROW(resolve_training(c, 1), std::invalid_argument);
    c.grid_start = 2;
    EXPECT_EQ(resolve_training(c, 1).grid_start, 2U);
    c.exposure_mode = "ppisp";
    EXPECT_THROW(resolve_training(c, 1), std::invalid_argument);
    c.grid_start.reset();
    c.exposure_mode = "other";
    EXPECT_THROW(resolve_training(c, 1), std::invalid_argument);
    c.losses = "";
    c.preset = "legacy";
    c.exposure_mode = "ppisp";
    c.checkpoint = "saved.ckpt";
    EXPECT_THROW(resolve_training(c, 1), std::invalid_argument);
}

TEST(RasterWorkspace, LargeImagesBoundAdjointsButNeverTruncateScreenRows) {
    using Workspace = zsplat::RasterWorkspace;
    constexpr int64_t limit = 12 * 1024 * 1024;
    EXPECT_EQ(Workspace::photometric_scratch(limit / 9), limit / 9 * 9);
    EXPECT_EQ(Workspace::photometric_scratch(limit / 9 + 1), limit);
    for (int64_t pixels : {2594 * 1681, 5187 * 3361}) {
        EXPECT_EQ(Workspace::capacity(pixels, 500000, 500000), limit);
        EXPECT_EQ(Workspace::capacity(pixels, 1000000, limit / 16), limit);
        EXPECT_EQ(Workspace::capacity(pixels, 1000000, limit / 16 + 1),
                  limit + 16);
    }
}

TEST_F(TrainingTest, CustomParametersScaleOnceAndSurviveCheckpoint) {
    zsplat::ColmapTrainingConfig c;
    c.preset = "mrnf";
    c.max_gaussians = 650000;
    c.total_steps = 3000;
    c.parameters = {{"means_lr", 0.00012},
                    {"means_lr_end", 0.000002},
                    {"densify_from", 25},
                    {"densify_until", 1800},
                    {"grow_until", 1500},
                    {"sh_interval", 0},
                    {"opacity_reset_interval", 0},
                    {"densify_interval", 40},
                    {"init_scale", 0.25},
                    {"dssim_weight", 0.35},
                    {"max_screen_radius", 48}};
    const auto o = resolve_training(c, 2);
    EXPECT_EQ(o.max_gaussians, 650000);
    EXPECT_FLOAT_EQ(o.means_lr, 0.00024F);
    EXPECT_FLOAT_EQ(o.means_lr_end, 0.000004F);
    EXPECT_EQ(o.densify_interval, 40U);
    EXPECT_TRUE(training_schedule(o, 40, 3).grow);
    EXPECT_EQ(training_schedule(o, 1, 3).sh_degree, 3);
    const zt::Device cpu(zt::kCPU);
    zsplat::Trainer(test_cloud(cpu, 3), o).save_checkpoint(path_.string());
    auto loaded = zsplat::Trainer::load_checkpoint(path_.string(), cpu);
    for (const auto& field : zsplat::training_parameters)
        EXPECT_EQ(field.read(loaded.options()), field.read(o)) << field.name;
}

TEST(ColmapTraining, RejectInvalidCustomParameters) {
    zsplat::ColmapTrainingConfig c;
    for (const auto& pair :
         zsplat::TrainingOverrides{{"unknown", 1},
                                   {"densify_interval", 1.5},
                                   {"init_scale", 1},
                                   {"sh_interval", -1},
                                   {"min_opacity", 0.1},
                                   {"dssim_weight", 1.1},
                                   {"means_lr", NAN},
                                   {"max_screen_radius", 2147483648.}}) {
        c.parameters = {pair};
        EXPECT_THROW(resolve_training(c, 1), std::invalid_argument)
            << pair.first;
    }
    c.parameters = {{"sh_interval", 0}};
    c.checkpoint = "saved.ckpt";
    EXPECT_THROW(resolve_training(c, 1), std::invalid_argument);
    c.checkpoint.clear();
    c.preset = "vanilla";
    c.parameters = {{"grow_until", 17000}};
    EXPECT_THROW(resolve_training(c, 1), std::invalid_argument);
}

TEST(ColmapTraining, MrnfLogRadiusUsesRelativeExtentAndHonorsOverrides) {
    zsplat::ColmapTrainingConfig c;
    c.preset = "mrnf";
    EXPECT_EQ(resolve_training(c, 3, 0).log_radius, 0);
    EXPECT_EQ(resolve_training(c, 3, 4).log_radius, 0);
    EXPECT_FLOAT_EQ(resolve_training(c, 3, 2).log_radius, .00005F);
    EXPECT_FLOAT_EQ(resolve_training(c, 30, 20).log_radius, .00005F);
    EXPECT_FLOAT_EQ(resolve_training(c, 3, 1).log_radius, .0001F);
    EXPECT_EQ(resolve_training(c, 3, 1).log_scale, 0);
    for (auto spec : {"preset", "scale=.001", "log_scale=0", "log_radius=0"}) {
        c.losses = spec;
        const auto o = resolve_training(c, 3, 1);
        EXPECT_EQ(o.log_scale, 0);
        EXPECT_EQ(o.log_radius, 0);
    }
    c.losses = "log_scale=.0002";
    EXPECT_FLOAT_EQ(resolve_training(c, 3, 4).log_scale, .0002F);
    EXPECT_EQ(resolve_training(c, 3, 1).log_radius, 0);
    c.losses = "log_radius=.0002";
    EXPECT_FLOAT_EQ(resolve_training(c, 3, 1).log_radius, .0002F);
    c.losses.clear();
    c.density_policy = "topk";
    EXPECT_EQ(resolve_training(c, 3, 1).log_scale, 0);
    EXPECT_EQ(resolve_training(c, 3, 1).log_radius, 0);
}

TEST(ColmapTraining, MrnfDefaultsAndPrecisionOverrides) {
    zsplat::ColmapTrainingConfig config;
    for (auto preset : zsplat::preset_names) {
        config.preset = preset;
        auto options = zsplat::resolve_training(config, 1);
        EXPECT_EQ(options.compact_sh, config.preset == "mrnf");
        EXPECT_EQ(options.sparse_sh, config.preset == "mrnf");
        EXPECT_FALSE(options.compact_adam);
    }
    config.preset = "mrnf";
    config.compact_sh = false;
    auto fp32 = zsplat::resolve_training(config, 1);
    EXPECT_FALSE(fp32.compact_sh);
    EXPECT_FALSE(fp32.sparse_sh);
    config.sparse_sh = true;
    EXPECT_THROW(zsplat::resolve_training(config, 1), std::invalid_argument);
    config.compact_sh.reset();
    config.sparse_sh = false;
    auto dense = zsplat::resolve_training(config, 1);
    EXPECT_TRUE(dense.compact_sh);
    EXPECT_FALSE(dense.sparse_sh);
    config.preset = "legacy";
    config.checkpoint = "training.ckpt";
    EXPECT_THROW(zsplat::resolve_training(config, 1), std::invalid_argument);
}

TEST_F(TrainingTest, CompactSHCheckpointAndPlyKeepFloatPublicContract) {
    const zt::Device cpu(zt::kCPU);
    auto initial = test_cloud(cpu, 3);
    auto rest = initial.sh_rest();
    rest.fill_(.12345F);
    zsplat::ColmapTrainingConfig config;
    config.sparse_sh = true;
    EXPECT_THROW(zsplat::resolve_training(config, 1), std::invalid_argument);
    config.compact_sh = true;
    auto o = zsplat::resolve_training(config, 1);
    config.checkpoint = path_;
    EXPECT_THROW(zsplat::resolve_training(config, 1), std::invalid_argument);
    zsplat::Trainer(initial).save_checkpoint(path_.string());
    const auto bytes = std::filesystem::file_size(path_);
    zsplat::Trainer trainer(initial, o);
    trainer.save_checkpoint(path_.string());
    EXPECT_EQ(bytes + 9 - 3 * 45 * 6, std::filesystem::file_size(path_));
    auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cpu);
    EXPECT_TRUE(restored.options().compact_sh);
    EXPECT_TRUE(restored.options().sparse_sh);
    EXPECT_EQ(restored.active_cloud().sh_rest().numel(), 0);
    auto cloud = restored.cloud();
    EXPECT_EQ(cloud.sh_rest().scalar_type(), zt::kFloat);
    EXPECT_LT((cloud.sh_rest() - rest).abs().max().item<float>(), .0001F);
    std::filesystem::resize_file(path_, std::filesystem::file_size(path_) - 1);
    EXPECT_THROW(zsplat::Trainer::load_checkpoint(path_.string(), cpu),
                 std::runtime_error);
    zsplat::save_gaussian_ply(path_.string(),
                              zsplat::TrainingEvaluation::host_cloud(restored));
    auto ply = zsplat::load_gaussian_ply(path_.string());
    EXPECT_EQ((cloud.sh_rest() - ply.sh_rest()).abs().max().item<float>(), 0);
}

TEST_F(TrainingTest, CompactAdamVersionAndPayload) {
    const zt::Device cpu(zt::kCPU);
    auto cloud = test_cloud(cpu, 3);
    zsplat::ColmapTrainingConfig config;
    config.compact_adam = true;
    EXPECT_THROW(zsplat::resolve_training(config, 1), std::invalid_argument);
    config.compact_sh = true;
    auto options = zsplat::resolve_training(config, 1);
    options.compact_adam = false;
    zsplat::Trainer(cloud, options).save_checkpoint(path_.string());
    const auto old = std::filesystem::file_size(path_);
    EXPECT_FALSE(zsplat::Trainer::load_checkpoint(path_.string(), cpu)
                     .options()
                     .compact_adam);
    options.compact_adam = true;
    zsplat::Trainer(cloud, options).save_checkpoint(path_.string());
    EXPECT_EQ(old - 146 * cloud.size(), std::filesystem::file_size(path_));
    EXPECT_TRUE(zsplat::Trainer::load_checkpoint(path_.string(), cpu)
                    .options()
                    .compact_adam);
    std::filesystem::resize_file(path_, old);
    EXPECT_ANY_THROW(zsplat::Trainer::load_checkpoint(path_.string(), cpu));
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
        auto loss =
            zsplat::photometric_loss(prediction, target, weight, gradient);
        zt::Tensor selected_gradient, contrast;
        auto selected = zsplat::photometric_loss(
            prediction, target, weight, selected_gradient, &contrast);
        EXPECT_FLOAT_EQ(loss.item<float>(), selected.item<float>());
        EXPECT_EQ((gradient - selected_gradient).abs().sum().item<float>(), 0);
        EXPECT_GT(contrast[0][1][1].item<float>(), 0);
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

TEST_F(TrainingTest, PresetSnapshotsAndCheckpoint) {
    struct Expected {
        Preset preset;
        Policy policy;
        int64_t cap;
        uint64_t from, interval, grow, stop, reset, sh;
        float init_scale, opacity, means, scale, rotation, alpha, dc, end,
            scale_end;
    };
    const Expected snapshots[] = {{Preset::Vanilla,
                                   Policy::Legacy,
                                   1000000,
                                   500,
                                   100,
                                   15000,
                                   15000,
                                   3000,
                                   1000,
                                   1,
                                   .1F,
                                   .00016F,
                                   .005F,
                                   .001F,
                                   .05F,
                                   .0025F,
                                   .0000016F,
                                   .005F},
                                  {Preset::Mrnf,
                                   Policy::Mrnf,
                                   5000000,
                                   0,
                                   163,
                                   27500,
                                   28500,
                                   0,
                                   1,
                                   .1F,
                                   .5F,
                                   .0000217871F,
                                   .00828016F,
                                   .0015F,
                                   .025F,
                                   .005F / std::sqrt(5.F),
                                   .0000002F,
                                   .005F},
                                  {Preset::Mcmc,
                                   Policy::Mcmc,
                                   1000000,
                                   500,
                                   100,
                                   25000,
                                   25000,
                                   0,
                                   1000,
                                   .1F,
                                   .5F,
                                   .000016F,
                                   .005F,
                                   .001F,
                                   .025F,
                                   .0025F,
                                   .00000016F,
                                   .005F},
                                  {Preset::Igs,
                                   Policy::Igs,
                                   4000000,
                                   500,
                                   500,
                                   15000,
                                   15000,
                                   3000,
                                   1000,
                                   .1F,
                                   .1F,
                                   .000016F,
                                   .02F,
                                   .0015F,
                                   .025F,
                                   .005F,
                                   .0000016F,
                                   .002F}};
    const zt::Device cpu(zt::kCPU);
    for (auto x : snapshots) {
        SCOPED_TRACE(static_cast<int>(x.preset));
        auto o = zsplat::training_preset(x.preset, 2);
        zsplat::Trainer(test_cloud(cpu, 3), o).save_checkpoint(path_.string());
        const auto restored =
            zsplat::Trainer::load_checkpoint(path_.string(), cpu);
        const auto& r = restored.options();
        EXPECT_EQ(r.preset, x.preset);
        if (x.preset == Preset::Mcmc) {
            EXPECT_EQ(r.mcmc_sampling, zsplat::McmcSampling::Error);
            EXPECT_TRUE(r.position_noise);
        }
        EXPECT_EQ(r.density_policy, x.policy);
        EXPECT_EQ(r.total_steps, 30000u);
        EXPECT_EQ(r.max_gaussians, x.cap);
        EXPECT_EQ(r.densify_from, x.from);
        EXPECT_EQ(r.densify_interval, x.interval);
        EXPECT_EQ(r.grow_until, x.grow);
        EXPECT_EQ(r.densify_until, x.stop);
        EXPECT_EQ(r.opacity_reset_interval, x.reset);
        EXPECT_EQ(r.sh_interval, x.sh);
        EXPECT_FLOAT_EQ(r.init_scale, x.init_scale);
        EXPECT_FLOAT_EQ(r.init_opacity, x.opacity);
        auto first = training_schedule(r, 1, 3),
             last = training_schedule(r, 30000, 3);
        EXPECT_FLOAT_EQ(first.rates[0], x.means * 2);
        EXPECT_FLOAT_EQ(first.rates[1], x.scale);
        EXPECT_FLOAT_EQ(first.rates[2], x.rotation);
        EXPECT_FLOAT_EQ(first.rates[3], x.alpha);
        EXPECT_FLOAT_EQ(first.rates[4], x.dc);
        EXPECT_FLOAT_EQ(first.rates[5], x.dc / 20);
        EXPECT_FLOAT_EQ(last.rates[0], x.end * 2);
        EXPECT_FLOAT_EQ(last.rates[1], x.scale_end);
        float late = x.preset == Preset::Mrnf ? .3F : 1.F;
        EXPECT_FLOAT_EQ(last.rates[3], late * x.alpha);
        EXPECT_FLOAT_EQ(last.rates[4], late * x.dc);
        EXPECT_FLOAT_EQ(last.rates[5], late * (x.dc / 20));
        EXPECT_FALSE(last.reset);
        EXPECT_FALSE(last.refine);
        EXPECT_ANY_THROW(training_schedule(r, 30001, 3));
        for (uint64_t i = 1; i <= 30000; i++) {
            auto at = training_schedule(r, i, 3);
            ASSERT_EQ(at.sh_degree,
                      static_cast<int>(std::min<uint64_t>(3, i / x.sh)));
            bool due = i >= x.from && i < x.stop && i % x.interval == 0;
            ASSERT_EQ(at.refine, due);
            ASSERT_EQ(at.grow, due && i < x.grow);
            ASSERT_EQ(at.reset, x.reset && i % x.reset == 0 && i < x.stop);
        }
    }
}

TEST(TrainingSchedule, ScalesOnceAndSeparatesGrowthFromPruning) {
    auto o = zsplat::training_preset(Preset::Mrnf, 1, 15000, 1000000);
    EXPECT_FLOAT_EQ(o.grow_fraction, .0758F);
    EXPECT_FLOAT_EQ(o.sh_dc_lr, .005F);
    EXPECT_EQ(o.densify_interval, 82u);
    EXPECT_EQ(o.grow_until, 13750u);
    EXPECT_EQ(o.densify_until, 14250u);
    EXPECT_EQ(o.sh_interval, 1u);
    EXPECT_TRUE(training_schedule(o, 13776, 3).refine);
    EXPECT_FALSE(training_schedule(o, 13776, 3).grow);
    EXPECT_FLOAT_EQ(training_schedule(o, 13750, 3).rates[3], o.opacity_lr);
    EXPECT_LT(training_schedule(o, 13751, 3).rates[3], o.opacity_lr);
    EXPECT_FLOAT_EQ(zsplat::training_preset(Preset::Mrnf).grow_fraction, .12F);
    auto legacy = zsplat::training_preset(Preset::Legacy, 2);
    EXPECT_TRUE(training_schedule(legacy, 33000, 3).reset);
    EXPECT_EQ(training_schedule(legacy, 1, 3).rates,
              training_schedule(legacy, 40000, 3).rates);
    EXPECT_ANY_THROW(zsplat::training_preset(Preset::Legacy, 1, 99));
    EXPECT_ANY_THROW(zsplat::training_preset(Preset::Mrnf, -1));
}

TEST_F(TrainingTest, MrnfShuffleCoversEveryViewAndRebuildsAfterResume) {
    const zt::Device cpu(zt::kCPU);
    auto options = zsplat::training_preset(Preset::Mrnf);
    options.training_views = 17;
    options.seed = 42;
    const auto cloud = test_cloud(cpu, 3);
    const zsplat::Trainer trainer(cloud, options);
    EXPECT_ANY_THROW(trainer.sample_view(0));
    auto epoch = [](const zsplat::Trainer& t, uint64_t offset) {
        std::vector<std::size_t> order;
        for (uint64_t i = 0; i < 17; ++i)
            order.push_back(t.sample_view(17, offset + i));
        return order;
    };
    const auto first = epoch(trainer, 0);
    const auto second = epoch(trainer, 17);
    EXPECT_NE(first, second);
    for (auto order : {first, second}) {
        std::sort(order.begin(), order.end());
        for (std::size_t i = 0; i < order.size(); ++i) EXPECT_EQ(order[i], i);
    }
    EXPECT_EQ(trainer.sample_view(1, 17), 0u);
    EXPECT_EQ(trainer.sample_view(17), first.front());
    trainer.save_checkpoint(path_.string());
    const auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cpu);
    EXPECT_TRUE(restored.options().use_mrnf_updates());
    EXPECT_EQ(epoch(restored, 17), second);
    EXPECT_EQ(epoch(restored, 0), first);

    // The V10 policy uses independent draws with replacement, like Vanilla.
    options.legacy_mrnf_updates = true;
    zsplat::Trainer(cloud, options).save_checkpoint(path_.string());
    const auto old = zsplat::Trainer::load_checkpoint(path_.string(), cpu);
    EXPECT_FALSE(old.options().use_mrnf_updates());
    EXPECT_FALSE(old.options().use_compact_split());
    auto vanilla = zsplat::training_preset(Preset::Vanilla);
    vanilla.seed = options.seed;
    EXPECT_EQ(epoch(old, 0), epoch(zsplat::Trainer(cloud, vanilla), 0));
    EXPECT_NE(epoch(old, 0), first);
}

TEST_F(TrainingTest, BenchmarkSplitAndSeed) {
    const zt::Device cpu(zt::kCPU);
    zsplat::ColmapTrainingConfig config;
    config.benchmark = true;
    EXPECT_ANY_THROW(resolve_training(config, 1));
    config.preset = "vanilla";
    config.seed = -1;
    EXPECT_ANY_THROW(resolve_training(config, 1));
    config.seed = 17;
    auto options = resolve_training(config, 1);
    options.benchmark_ids = {9, 2, 7};
    options.exposure = .01F;
    zsplat::Trainer(test_cloud(cpu, 3), options)
        .save_checkpoint(path_.string());
    auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cpu);
    EXPECT_EQ(restored.options().seed, 17U);
    EXPECT_EQ(restored.options().benchmark_ids, options.benchmark_ids);
    config.checkpoint = path_;
    config.preset = "legacy";
    EXPECT_ANY_THROW(resolve_training(config, 1));
}

TEST_F(TrainingTest, OptionalLossConfigurationAndCheckpoint) {
    zsplat::ColmapTrainingConfig config;
    config.preset = "mrnf";
    config.losses = "preset,depth=0,opacity=0.02";
    auto o = resolve_training(config, 2);
    EXPECT_EQ(o.depth, 0);
    EXPECT_FLOAT_EQ(o.opacity_regularization, .02F);
    EXPECT_GT(o.exposure, 0);
    const zt::Device cpu(zt::kCPU);
    const auto roundtrip = [&] {
        zsplat::Trainer(test_cloud(cpu, 1), o).save_checkpoint(path_.string());
        auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cpu);
        for (auto f : zsplat::loss_fields)
            EXPECT_EQ(o.*f.value, restored.options().*f.value);
        EXPECT_EQ(restored.options().legacy_mrnf_split, o.legacy_mrnf_split);
        EXPECT_TRUE(restored.options().use_mrnf_updates());
        std::ifstream file(path_, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    EXPECT_EQ(o.log_scale, 0);
    EXPECT_EQ(o.log_radius, 0);
    const auto legacy = roundtrip();
    const auto v13 = legacy.find("ZSTRAI13");
    ASSERT_NE(v13, std::string::npos);
    // V13 has exactly eleven weights followed by an empty exposure table.
    const auto inner = v13 + 8 + 11 * sizeof(float) + sizeof(uint64_t);
    ASSERT_EQ(legacy.substr(inner, 8), "ZSTRAI22");
    // V19 preserves its original split rule with the same payload.
    auto v19 = legacy;
    v19.replace(inner, 8, "ZSTRAI19");
    o.legacy_mrnf_split = true;
    EXPECT_EQ(roundtrip(), v19);
    const auto base = config.losses;
    config.losses = base + ",log_scale=.09";
    o = resolve_training(config, 2);
    EXPECT_FLOAT_EQ(o.log_scale, .09F);
    const auto extended = roundtrip();
    EXPECT_EQ(extended.substr(0, 8), "ZSTRAI20");
    EXPECT_EQ(extended.substr(8 + sizeof(float)), legacy);
    config.losses = base + ",log_radius=.07";
    o = resolve_training(config, 2);
    EXPECT_FLOAT_EQ(o.log_radius, .07F);
    const auto radius = roundtrip();
    EXPECT_EQ(radius.substr(0, 8), "ZSTRAI21");
    EXPECT_EQ(radius.substr(8 + sizeof(float)), legacy);
    for (auto bad : {"unknown=1",
                     "sh=1,sh=2",
                     "gradient=-1",
                     "log_scale=-1",
                     "log_radius=-1",
                     "log_scale=.01,log_radius=.02",
                     "scale_decay=1.1",
                     "exposure=nan",
                     "fine=1x",
                     "scale="}) {
        config.losses = bad;
        EXPECT_ANY_THROW(resolve_training(config, 2));
    }
    config.checkpoint = path_;
    config.preset = "legacy";
    config.losses = "rank=0";
    EXPECT_ANY_THROW(resolve_training(config, 2));
}

TEST(TrainingLoss, ExposureChainAndZeroWeightsMatchPhotometric) {
    auto raw = zt::full({3, 4, 5}, .3F);
    raw[0][1][2].fill_(.45F);
    auto target = zt::full({3, 4, 5}, .7F);
    zt::Tensor baseline;
    auto original =
        zsplat::photometric_loss(raw, target, .2F, baseline).item<float>();
    auto grad = baseline.clone();
    zsplat::TrainingStep step{};
    zsplat::detail::structure_loss(raw - target, {}, grad, step);
    EXPECT_EQ((grad - baseline).abs().sum().item<float>(), 0);
    EXPECT_EQ(original + step.losses.gradient + step.losses.fine, original);
    float derivative = 0;
    auto eval = [&](float log_gain) {
        step.exposure_gain = std::exp(log_gain);
        auto corrected = raw * step.exposure_gain;
        float photo = zsplat::photometric_loss(corrected, target, .2F, grad)
                          .item<float>();
        derivative = zsplat::detail::exposure_backward(
            corrected, log_gain, .02F, grad, step);
        return photo + step.losses.exposure;
    };
    eval(.1F);
    auto analytic = derivative;
    auto pixel = grad[0][1][2].item<float>();
    constexpr float eps = .002F;
    auto plus = eval(.1F + eps);
    auto minus = eval(.1F - eps);
    EXPECT_NEAR(analytic, (plus - minus) / (2 * eps), 1e-4F);
    raw[0][1][2].fill_(.45F + eps);
    plus = eval(.1F);
    raw[0][1][2].fill_(.45F - eps);
    minus = eval(.1F);
    EXPECT_NEAR(pixel, (plus - minus) / (2 * eps), 1e-4F);
}

TEST(TrainingLoss, StructureFiniteDifferencesAndDisabledPath) {
    auto residual = zt::zeros({3, 3, 4});
    auto* x = residual.data_ptr<float>();
    for (int i = 0; i < 36; ++i) x[i] = float((i + 1) * (i + 1)) * .001F;
    for (auto field :
         {&zsplat::LossWeights::gradient, &zsplat::LossWeights::fine}) {
        zsplat::TrainingOptions o;
        zt::Tensor grad;
        auto eval = [&]() {
            grad = zt::ones_like(residual);
            zsplat::TrainingStep step{};
            zsplat::detail::structure_loss(residual, o, grad, step);
            return step.losses.*field;
        };
        EXPECT_EQ(eval(), 0);
        EXPECT_EQ((grad - 1.F).abs().sum().item<float>(), 0);
        o.*field = .7F;
        EXPECT_GT(eval(), 0);
        auto analytic = grad - 1.F;
        constexpr float eps = .0005F;
        for (auto i : {0, 1, 5, 11, 24, 35}) {
            float v = x[i];
            x[i] = v + eps;
            float plus = eval();
            x[i] = v - eps;
            float minus = eval();
            x[i] = v;
            EXPECT_NEAR(analytic.data_ptr<float>()[i],
                        (plus - minus) / (2 * eps),
                        4e-5F);
        }
    }
}

TEST(TrainingLoss, RawParameterFiniteDifferencesAndVisibility) {
    auto cloud = test_cloud(zt::Device(zt::kCPU), 1);
    auto rest = cloud.sh_rest();
    rest.fill_(.4F);
    auto o = training_preset(Preset::Mrnf, 2, 11);
    o.scale_decay = 1;
    zsplat::RenderGradients g;
    auto eval = [&](uint64_t iteration) {
        g.log_scales = zt::zeros_like(cloud.log_scales());
        g.opacity_logits = zt::zeros_like(cloud.opacity_logits());
        g.sh_dc = zt::zeros_like(cloud.sh_dc());
        g.sh_rest = zt::zeros_like(rest);
        g.density_stats = zt::zeros({3, 5});
        g.density_stats[0][2].fill_(4.F);
        zsplat::TrainingStep step{};
        step.iteration = iteration;
        zsplat::detail::regularize(cloud, o, g, step);
        return step;
    };
    using W = zsplat::LossWeights;
    auto check = [&](zsplat::LossField::Member field,
                     zt::Tensor x,
                     zt::Tensor& grad,
                     int i) {
        o.*field = .7F;
        auto step = eval(6);
        EXPECT_GT(step.losses.*field, 0);
        float analytic = grad.data_ptr<float>()[i];
        auto& value = x.data_ptr<float>()[i];
        float v = value;
        constexpr float eps = .002F;
        value = v + eps;
        float plus = eval(6).losses.*field;
        value = v - eps;
        float minus = eval(6).losses.*field;
        value = v;
        EXPECT_NEAR(analytic, (plus - minus) / (2 * eps), 6e-5F);
        o.*field = 0;
    };
    check(&W::scale_regularization, cloud.log_scales(), g.log_scales, 3);
    check(&W::rank, cloud.log_scales(), g.log_scales, 3);
    check(&W::opacity_regularization,
          cloud.opacity_logits(),
          g.opacity_logits,
          0);
    check(&W::entropy, cloud.opacity_logits(), g.opacity_logits, 0);
    EXPECT_EQ(g.opacity_logits[1].item<float>(), 0);
    check(&W::dc, cloud.sh_dc(), g.sh_dc, 0);
    check(&W::sh, rest, g.sh_rest, 1);
    o.scale_regularization = 1;
    EXPECT_EQ(eval(1).scale_weight, 1);
    EXPECT_EQ(eval(6).scale_weight, .5F);
    EXPECT_EQ(eval(11).losses.scale_regularization, 0);

    o.scale_regularization = 0;
    o.log_scale = .09F;
    const float cutoff = std::log(o.scene_extent) + std::log(1e-5F);
    cloud.log_scales()[0][0].fill_(cutoff - 1.F);
    cloud.log_scales()[0][1].fill_(cutoff);
    EXPECT_FLOAT_EQ(eval(6).losses.log_scale, .01F * (-13.F - 7.F * cutoff));
    for (int i = 0; i < 9; ++i)
        EXPECT_FLOAT_EQ(g.log_scales.data_ptr<float>()[i], i < 2 ? 0.F : .01F);

    auto logs = cloud.log_scales();
    auto& axis = logs.data_ptr<float>()[2];
    const auto derivative = g.log_scales.data_ptr<float>()[2];
    axis += .1F;
    const float plus = eval(6).losses.log_scale;
    axis -= .2F;
    const float minus = eval(6).losses.log_scale;
    axis += .1F;
    EXPECT_NEAR((plus - minus) / .2F, derivative, 1e-6F);
    const float original = eval(6).losses.log_scale;
    o.scene_extent *= 10.F;
    logs += std::log(10.F);
    EXPECT_NEAR(eval(6).losses.log_scale, original, 1e-6F);

    o.log_scale = 0;
    const float floor = std::log(o.scene_extent) + std::log(1e-5F);
    // Axis lengths in units of the floor after clamping are (1,1,2),
    // (e,e,2e) and (1,1,1). Clamped axes still contribute to the RMS.
    logs.fill_(floor - 1.F);
    logs[0][1].fill_(floor);
    logs[0][2].fill_(floor + std::log(2.F));
    logs[1].fill_(floor + 1.F);
    logs[1][2].fill_(floor + 1.F + std::log(2.F));
    check(&W::log_radius, logs, g.log_scales, 3);
    o.log_radius = .09F;
    EXPECT_NEAR(eval(6).losses.log_radius, .03F * (1.F + std::log(2.F)), 1e-6F);
    const float expected[] = {0, 0, .02F, .005F, .005F, .02F, 0, 0, 0};
    for (int i = 0; i < 9; ++i)
        EXPECT_NEAR(g.log_scales.data_ptr<float>()[i], expected[i], 1e-7F) << i;

    // Directly exponentiating the squared lengths would overflow here.
    logs.fill_(60.F);
    EXPECT_NEAR(eval(6).losses.log_radius, .09F * (60.F - floor), 1e-6F);
    EXPECT_FLOAT_EQ(g.log_scales.data_ptr<float>()[0], .01F);
}

#ifdef BUILD_CUDA_MODULE
TEST_F(TrainingTest, CudaRejectsOrthographicBeforeRenderingOrUpdating) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera(
        zsplat::OrthographicIntrinsics{20, 16, 12, 12, 10, 8}, {});
    const auto cloud = test_cloud(cuda, 3);
    zsplat::RenderContext context;
    zt::Tensor image;
    EXPECT_THROW(zsplat::render(cloud, camera, {}, context, image),
                 std::runtime_error);
    EXPECT_FALSE(image.defined());
    zsplat::Trainer trainer(cloud);
    const auto target = zt::zeros({3, 16, 20}, cloud.means().options());
    EXPECT_THROW(trainer.step(camera, target), std::runtime_error);
    EXPECT_EQ(trainer.iteration(), 0);
}

TEST_F(TrainingTest, LogScaleIncludesCulledRowsAndRespectsFrozenRate) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({1, 1, 2, 2, .5F, .5F}, {});
    auto initial = test_cloud(cuda, 3);
    initial.means()[0][2].fill_(-1.F);
    const float cutoff = std::log(1e-5F);
    initial.log_scales()[0][0].fill_(cutoff - 1.F);
    initial.log_scales()[0][1].fill_(cutoff);
    const auto target = zt::full({3, 1, 1}, .7F, initial.means().options());
    auto o = training_preset(Preset::Mrnf, 1, 30000, 100);
    o.sh_interval = 0;
    o.compact_sh = o.sparse_sh = true;
    auto check = [&](zsplat::LossField::Member field, float expected) {
        o.*field = .09F;
        zsplat::Trainer fused(initial, o), staged(initial, o);
        // A held snapshot forces the reference through detached Adam.
        const auto snapshot = staged.cloud();
        const auto step = fused.step(camera, target);
        const auto reference = staged.step(camera, target);
        EXPECT_FLOAT_EQ(step.losses.*field, expected);
        EXPECT_FLOAT_EQ(step.losses.*field, reference.losses.*field);
        EXPECT_FLOAT_EQ(step.loss, step.photometric + step.losses.*field);
        const auto scales = fused.cloud().log_scales();
        EXPECT_EQ(
            (scales - staged.cloud().log_scales()).abs().max().item<float>(),
            0);
        EXPECT_EQ(scales[0][0].item<float>(), cutoff - 1.F);
        EXPECT_EQ(scales[0][1].item<float>(), cutoff);
        EXPECT_NEAR(scales[0][2].item<float>(), -2.F - o.log_scales_lr, 1e-6F);

        auto fixed = o;
        fixed.log_scales_lr = 0;
        zsplat::Trainer frozen(initial, fixed);
        EXPECT_FLOAT_EQ(frozen.step(camera, target).losses.*field,
                        step.losses.*field);
        EXPECT_EQ((frozen.cloud().log_scales() - snapshot.log_scales())
                      .abs()
                      .max()
                      .item<float>(),
                  0);
        o.*field = 0;
    };
    check(&zsplat::LossWeights::log_scale, .01F * (-13.F - 7.F * cutoff));
    const float axis2 = std::exp(2.F * (-2.F - cutoff));
    const float radius =
        .015F *
        (std::log((axis2 + 2.F) / 3.F) +
         std::log(axis2 * (std::exp(2.F) + 2.F) / 3.F) + std::log(axis2));
    check(&zsplat::LossWeights::log_radius, radius);

    // First-step Adam hides gradient magnitudes unless they approach epsilon.
    // For the culled row's 1:1:2 axes the gradients are (1,1,4) * epsilon.
    o.log_radius = 18e-15F;
    initial.log_scales()[0].fill_(-2.F);
    initial.log_scales()[0][2].fill_(-2.F + std::log(2.F));
    zsplat::Trainer fused(initial, o), staged(initial, o);
    const auto snapshot = staged.cloud();
    for (auto* trainer : {&fused, &staged}) {
        trainer->step(camera, target);
        const auto delta =
            snapshot.log_scales()[0] - trainer->cloud().log_scales()[0];
        EXPECT_NEAR(delta[0].item<float>(), .5F * o.log_scales_lr, 1e-6F);
        EXPECT_NEAR(delta[2].item<float>(), .8F * o.log_scales_lr, 1e-6F);
    }
}

TEST_F(TrainingTest, CompactSHReplayMatchesDenseAfterCullingAndResume) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeIntrinsics intrinsics{20, 16, 21, 20, 10, 8};
    const zsplat::Camera visible(intrinsics, {});
    zsplat::CameraPose shifted;
    shifted.translation[0] = -2.F;
    const zsplat::Camera partial(intrinsics, shifted);
    shifted.translation[2] = -5.F;
    const zsplat::Camera hidden(intrinsics, shifted);
    auto target = zt::full({3, 16, 20}, .9F, zt::TensorOptions().device(cuda));
    auto cloud = test_cloud(cuda, 3);
    zsplat::TrainingOptions o;
    o.sh_interval = o.densify_interval = 0;
    o.means_lr = o.log_scales_lr = o.opacity_lr = o.rotations_lr = o.sh_dc_lr =
        0;
    o.dssim_weight = 0;
    o.compact_sh = true;
    zsplat::RenderContext context;
    zt::Tensor image;
    render(cloud, partial, o.render, context, image);
    ASSERT_EQ(context.radii[0].item<int>(), 0);
    ASSERT_GT(context.radii[1].item<int>(), 0);
    ASSERT_GT(context.point_list.numel(), 0);
    for (bool packed : {false, true}) {
        SCOPED_TRACE(packed);
        o.compact_adam = packed;
        o.sparse_sh = false;
        zsplat::Trainer dense(cloud, o);
        o.sparse_sh = true;
        zsplat::Trainer sparse(cloud, o);
        dense.step(visible, target);
        sparse.step(visible, target);
        const auto before = sparse.cloud().sh_rest()[0].clone();
        ASSERT_GT(before.abs().max().item<float>(), 0);
        for (int i = 2; i <= 20; ++i) {
            const auto& camera =
                i == 14 ? hidden : (i == 6 || i == 20 ? visible : partial);
            auto a = dense.step(camera, target);
            auto b = sparse.step(camera, target);
            EXPECT_NEAR(a.loss, b.loss, 1e-6);
            if (i == 4) {
                sparse.save_checkpoint(path_.string());
                sparse = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
                EXPECT_GT((sparse.cloud().sh_rest()[0] - before)
                              .abs()
                              .max()
                              .item<float>(),
                          0);
            }
            if (i == 11) {
                auto view = zsplat::TrainingEvaluation::prepare(sparse);
                EXPECT_EQ(view.cloud.sh_degree(), 0);
                EXPECT_EQ(view.compact.parameter.scalar_type(), zt::kHalf);
                EXPECT_FALSE(view.compact.pending.defined());
                for (const auto& pose : {partial, visible, hidden}) {
                    render(
                        dense.active_cloud(), pose, o.render, context, image);
                    EXPECT_EQ(
                        (view.render(pose) - image).abs().max().item<float>(),
                        0);
                }
                auto host = zsplat::TrainingEvaluation::host_cloud(sparse);
                EXPECT_TRUE(host.means().device().is_cpu());
                EXPECT_EQ((dense.cloud().sh_rest().cpu() - host.sh_rest())
                              .abs()
                              .max()
                              .item<float>(),
                          0);
            }
            if (i == 6 || i == 8 || i == 14 || i == 16 || i == 20)
                EXPECT_EQ((dense.cloud().sh_rest() - sparse.cloud().sh_rest())
                              .abs()
                              .max()
                              .item<float>(),
                          0);
        }
    }
}

TEST_F(TrainingTest, CompactSHRegularizationAndFrozenRate) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({20, 16, 21, 20, 10, 8}, {});
    auto target = zt::full({3, 16, 20}, .4F, zt::TensorOptions().device(cuda));
    auto cloud = test_cloud(cuda, 2);
    auto rest = cloud.sh_rest();
    rest.fill_(.25F);
    zsplat::TrainingOptions o;
    o.sh_interval = 0;
    o.compact_sh = o.sparse_sh = true;
    o.sh = .1F;
    zsplat::Trainer train(cloud, o);
    EXPECT_GT(train.step(camera, target).losses.sh, 0);
    EXPECT_GT((train.cloud().sh_rest() - rest).abs().max().item<float>(), 0);
    o.sh_rest_lr = 0;
    zsplat::Trainer frozen(cloud, o);
    frozen.step(camera, target);
    EXPECT_EQ((frozen.cloud().sh_rest() - rest).abs().max().item<float>(), 0);
}

TEST_F(TrainingTest, CompactSHBandsSnapshotsAndRefine) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({20, 16, 21, 20, 10, 8}, {});
    auto target = zt::full({3, 16, 20}, .9F, zt::TensorOptions().device(cuda));
    zsplat::TrainingOptions o;
    o.compact_sh = o.sparse_sh = true;
    o.sh_interval = 1;
    o.densify_interval = o.densify_from = 5;
    o.densify_until = 11;
    o.densify_grad_threshold = 0;
    o.clone_scale_fraction = .2F;
    o.dssim_weight = 0;
    zsplat::Trainer trainer(test_cloud(cuda, 3), o);
    trainer.step(camera, target);
    auto rest = trainer.cloud().sh_rest();
    EXPECT_GT(rest.abs().max().item<float>(), 0);
    EXPECT_EQ(rest.slice(1, 3, 15).abs().max().item<float>(), 0);
    {
        const auto snapshot = trainer.cloud();
        trainer.step(camera, target);
        EXPECT_EQ((snapshot.sh_rest() - rest).abs().max().item<float>(), 0);
        EXPECT_GT((trainer.cloud().sh_rest() - rest).abs().max().item<float>(),
                  0);
    }
    for (int i = 3; i <= 10; ++i) {
        const auto step = trainer.step(camera, target);
        if (i == 5) {
            EXPECT_EQ(step.gaussians, 4);
            EXPECT_EQ(step.memory.row_bytes, 4 * (3 * 14 + 3) + 270);
            trainer.save_checkpoint(path_.string());
            trainer = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        }
        EXPECT_TRUE(std::isfinite(step.loss));
    }
    EXPECT_GT(trainer.cloud().sh_rest().abs().max().item<float>(), 0);
}

TEST(Appearance, DeviceAdamMatchesGridEdgeReference) {
    using namespace zsplat::kernel;
    using namespace zsplat::kernel::isp;
    const zt::Device cuda(zt::kCUDA);
    const auto options = zt::TensorOptions().device(cuda);
    AppearanceBuffers previous, next;
    auto grid = zt::zeros({3, grid_size});
    auto* x = grid.data_ptr<float>();
    auto adjoint = zt::zeros({base + grid_size});
    auto* g = adjoint.data_ptr<float>() + base;
    for (int i = 0; i < grid_size; ++i) {
        x[i] = .1F * std::sin(.31F * i);
        x[i + grid_size] = .0001F;
        x[i + 2 * grid_size] = .00001F;
        g[i] = .0003F * std::cos(.11F * i);
    }
    previous[0] = zt::zeros({3, frame_size}, options);
    previous[1] = zt::zeros({3, camera_size}, options);
    previous[2] = grid.to(cuda);
    for (size_t i = 0; i < 3; ++i) next[i] = zt::empty_like(previous[i]);
    auto step = common::adam_step(.001F, 13);
    auto stats = appearance_adam_cuda(previous,
                                      next,
                                      {step, step, step},
                                      true,
                                      adjoint.to(cuda),
                                      zt::full({1}, .5F, options))
                     .cpu();
    // CPU reference visits every undirected edge once, updating both endpoints.
    constexpr float weight = 10.F / grid_size;
    double energy = 0;
    for (int i = 0; i < grid_size; i++) {
        auto edge = [&](int stride) {
            float d = x[i] - x[i - stride];
            energy += weight * d * d;
            g[i] += 2 * weight * d;
            g[i - stride] -= 2 * weight * d;
        };
        if (i / 9 % side) edge(9);
        if (i / (9 * side) % side) edge(9 * side);
        if (i >= 9 * side * side) edge(9 * side * side);
    }
    EXPECT_FLOAT_EQ(stats.data_ptr<float>()[0], .5F);
    EXPECT_NEAR(stats.data_ptr<float>()[1], energy, 1e-6);
    EXPECT_FLOAT_EQ(stats.data_ptr<float>()[2], 1.F);
    EXPECT_EQ((previous[2].cpu() - grid).abs().max().item<float>(), 0);
    for (int i = 0; i < grid_size; i++) {
        x[i] = common::adam_update(
            x[i], x[i + grid_size], x[i + 2 * grid_size], g[i], step);
    }
    EXPECT_LT((next[2].cpu() - grid).abs().max().item<float>(), 1e-7F);
}

TEST(Appearance, GridGradientMatchesSerialAtPartialTileEdges) {
    using namespace zsplat::kernel;
    using namespace zsplat::kernel::isp;
    const zt::Device cuda(zt::kCUDA);
    constexpr int w = 267, h = 131, n = w * h;
    auto input = zt::zeros({3, h, w});
    auto gradient = zt::zeros_like(input);
    auto pixels = input.data_ptr<float>();
    auto d = gradient.data_ptr<float>();
    for (int i = 0; i < 3 * n; i++) {
        pixels[i] = .02F + .96F * ((i % 53) / 52.F);
        d[i] = std::sin(.071F * i) / n;
    }
    AppearanceBuffers states;
    auto options = zt::TensorOptions().device(cuda);
    states[0] = zt::zeros({3, frame_size}, options);
    states[1] = zt::zeros({3, camera_size}, options);
    states[2] = zt::zeros({3, grid_size}, options);
    for (bool correction : {false, true}) {
        auto serial_gradient = gradient.clone();
        auto gpu_gradient = gradient.to(cuda);
        auto adjoint = zt::zeros({base + grid_size}, options);
        if (correction) {
            auto values = zt::zeros({3, grid_size});
            for (int i = 0; i < grid_size; i++)
                values.data_ptr<float>()[i] = .02F * std::sin(i * .013F);
            states[2] = values.to(cuda);
        }
        appearance_cuda(input.to(cuda),
                        {},
                        states,
                        true,
                        gpu_gradient,
                        adjoint,
                        correction);
        auto reference = zt::zeros({base + grid_size});
        float* sums = reference.data_ptr<float>();
        std::vector<float> params(base + grid_size);
        auto grid = states[2].cpu();
        std::copy_n(grid.data_ptr<float>(), grid_size, params.data() + base);
        float* buffer = serial_gradient.data_ptr<float>();
        Pixel pixel{w,
                    h,
                    pixels,
                    nullptr,
                    params.data(),
                    params.data() + frame_size,
                    params.data() + base,
                    true};
        for (int i = 0; i < n; ++i) {
            float partial[base]{};
            if (correction)
                pixel.run<true, false, true>(i, buffer, partial, sums + base);
            else
                pixel.run<true>(i, buffer, partial, sums + base);
            for (int j = 0; j < base; j++) sums[j] += partial[j];
        }
        EXPECT_LT(
            (gpu_gradient.cpu() - serial_gradient).abs().max().item<float>(),
            1e-8F);
        EXPECT_LT((adjoint.cpu() - reference).abs().max().item<float>(), 1e-6F);
    }
}

TEST(Appearance, DenseFrameAdamAndSkippedGridSteps) {
    using namespace zsplat::kernel;
    using namespace zsplat::kernel::isp;
    const zt::Device cuda(zt::kCUDA);
    auto options = zt::TensorOptions().device(cuda);
    auto frames = zt::zeros({2, 3, frame_size});
    frames.data_ptr<float>()[frame_size] = .25F;
    frames.data_ptr<float>()[2 * frame_size] = .0625F;
    auto grid = zt::zeros({3, grid_size});
    float* x = grid.data_ptr<float>();
    x[0] = .1F;
    x[grid_size] = .003F;
    x[2 * grid_size] = .00004F;
    AppearanceBuffers previous{frames.to(cuda),
                               zt::zeros({1, 3, camera_size}, options),
                               grid.to(cuda)},
        next;
    for (int i = 0; i < 3; ++i) next[i] = zt::empty_like(previous[i]);
    auto adam = common::adam_step(.001F, 21);
    CorrectionStep step{
        1, 0, 3, adam, adam, std::pow(.9F, 12.F), std::pow(.999F, 12.F)};
    auto stats = correction_adam_cuda(previous,
                                      next,
                                      step,
                                      zt::zeros({base + grid_size}, options),
                                      zt::full({1}, .4F, options))
                     .cpu();
    const auto updated = next[0].cpu();
    const float* f = updated.data_ptr<float>();
    // The unsampled frame still follows its momentum. Projection redistributes
    // the exposure shift to the second frame without changing either moment.
    EXPECT_FLOAT_EQ(f[frame_size], .225F);
    EXPECT_LT(f[0], 0);
    EXPECT_FLOAT_EQ(f[0], -f[3 * frame_size]);
    EXPECT_FLOAT_EQ(f[4 * frame_size], 0);
    constexpr float weight =
        10.F / (9 * 3) * (2.F / (8 * 16 * 15) + 1.F / (7 * 16 * 16));
    EXPECT_NEAR(stats.data_ptr<float>()[1], .01F * weight, 1e-10);
    auto result = next[2].cpu();
    const auto* p = result.data_ptr<float>();
    EXPECT_NEAR(p[grid_size], .003F * step.decay1 + .1F * .2F * weight, 1e-9);
    EXPECT_NEAR(p[2 * grid_size],
                .00004F * step.decay2 + .001F * .04F * weight * weight,
                1e-10);
    double sum = 0;
    for (int i = 0; i < grid_size; i += 9) sum += p[i];
    EXPECT_NEAR(sum, 0, 1e-6);
}

TEST_F(TrainingTest, AppearanceLearnsAndResumesWithCameraAndFrameIds) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({3, 3, 2, 2, 1.5, 1.5}, {});
    const auto cloud = test_cloud(cuda, 0);
    for (auto mode :
         {zsplat::ExposureMode::PPISP, zsplat::ExposureMode::Correction}) {
        zsplat::TrainingOptions o;
        o.exposure_mode = mode;
        o.grid_start = 3;
        o.dssim_weight = 0;
        o.means_lr = o.rotations_lr = o.opacity_lr = o.log_scales_lr =
            o.sh_dc_lr = 0;
        o.densify_interval = 0;
        zsplat::Trainer trainer(cloud, o);
        zsplat::RenderContext context;
        zt::Tensor image;
        render(cloud, camera, o.render, context, image);
        auto dark = image * .8F;
        EXPECT_ANY_THROW(trainer.step(camera, dark));
        EXPECT_ANY_THROW(trainer.step(camera, dark, 2, -1));
        if (mode == zsplat::ExposureMode::Correction) {
            EXPECT_ANY_THROW(
                trainer.register_exposure_views({19, 19}, {5, 5}, 2));
            trainer.register_exposure_views({19, 7}, {5, 5}, 3);
        }
        auto first = trainer.step(camera, dark, 19, 5);
        for (int i = 0; i < 70; i++) trainer.step(camera, dark, 19, 5);
        EXPECT_LT(trainer.exposure_gain(19), 1);
        if (mode == zsplat::ExposureMode::Correction)
            EXPECT_NEAR(trainer.exposure_gain(19) * trainer.exposure_gain(7),
                        1.F,
                        1e-6);
        EXPECT_EQ(trainer.exposure_gain(20), 1);
        EXPECT_LT(trainer.step(camera, dark, 19, 5).photometric,
                  first.photometric);
        auto unknown =
            zsplat::TrainingEvaluation::camera_response(trainer, 7, image);
        EXPECT_EQ((unknown - image).abs().max().item<float>(), 0);
        auto known =
            zsplat::TrainingEvaluation::camera_response(trainer, 5, image);
        EXPECT_GT((known - image).abs().max().item<float>(), 0);
        if (mode == zsplat::ExposureMode::Correction) {
            // Two centered frames interpolate exactly to a neutral frame.
            auto middle = zsplat::TrainingEvaluation::nearest_response(
                trainer, 5, 19, 7, .5F, image);
            auto left = zsplat::TrainingEvaluation::nearest_response(
                trainer, 5, 19, 19, 0.F, image);
            EXPECT_LT((middle - known).abs().max().item<float>(), 1e-6F);
            EXPECT_GT((middle - left).abs().max().item<float>(), 1e-6F);
            EXPECT_ANY_THROW(trainer.register_exposure_views({4}, {5}, 1));
        }
        trainer.save_checkpoint(path_.string());
        auto other = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        auto snapshot = trainer;
        auto saved_gain = snapshot.exposure_gain(19);
        EXPECT_EQ(other.options().exposure_mode, mode);
        EXPECT_EQ(other.options().grid_start, 3U);
        for (int i = 0; i < 4; i++) {
            auto a = trainer.step(camera, dark, 19, 5);
            auto b = other.step(camera, dark, 19, 5);
            EXPECT_NEAR(a.loss, b.loss, 1e-6);
            EXPECT_NEAR(a.exposure_gain, b.exposure_gain, 1e-6);
        }
        EXPECT_FLOAT_EQ(snapshot.exposure_gain(19), saved_gain);
        auto cpu = zsplat::Trainer::load_checkpoint(path_.string(),
                                                    zt::Device(zt::kCPU));
        EXPECT_NEAR(cpu.exposure_gain(19), saved_gain, 1e-6);
        cpu.save_checkpoint(path_.string());
        auto restored = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        EXPECT_NEAR(snapshot.step(camera, dark, 19, 5).loss,
                    restored.step(camera, dark, 19, 5).loss,
                    1e-6);
        std::filesystem::resize_file(path_, 50);
        EXPECT_ANY_THROW(
            zsplat::Trainer::load_checkpoint(path_.string(), cuda));
    }
}

TEST_F(TrainingTest, CorrectionAcceptsStreamingViewsAndRetainsGridClock) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({3, 3, 2, 2, 1.5, 1.5}, {});
    zsplat::TrainingOptions options;
    options.exposure_mode = zsplat::ExposureMode::Correction;
    options.grid_start = 1;
    options.densify_interval = 0;
    zsplat::Trainer trainer(test_cloud(cuda, 0), options);
    const auto target =
        zt::full({3, 3, 3}, .45F, zt::TensorOptions().device(cuda));
    trainer.step(camera, target, 31, 2);
    EXPECT_EQ(trainer.exposure_gain(31), 1.F);
    for (int i = 0; i < 6; ++i) trainer.step(camera, target, 100 + i, i % 2);
    trainer.save_checkpoint(path_.string());
    auto resumed = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
    for (int i = 0; i < 3; ++i) {
        auto step = trainer.step(camera, target, 31, 2);
        auto other = resumed.step(camera, target, 31, 2);
        EXPECT_NEAR(step.exposure_gain, other.exposure_gain, 1e-6F);
        EXPECT_NEAR(step.loss, other.loss, 1e-6F);
    }
}

TEST_F(TrainingTest, CorrectionGridEvictionMatchesResidentAndResumedState) {
    struct GridSetting {
        const char* name = "ZSPLAT_GRID_CACHE";
        bool present = std::getenv(name) != nullptr;
        std::string old = present ? std::getenv(name) : "";
        void set(const char* value) const {
#ifdef _WIN32
            ASSERT_EQ(_putenv_s(name, value ? value : ""), 0);
#else
            ASSERT_EQ(value ? setenv(name, value, 1) : unsetenv(name), 0);
#endif
        }
        ~GridSetting() { set(present ? old.c_str() : nullptr); }
    } setting;
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({3, 3, 2, 2, 1.5, 1.5}, {});
    const auto cloud = test_cloud(cuda, 0);
    zsplat::TrainingOptions options;
    options.exposure_mode = zsplat::ExposureMode::Correction;
    options.grid_start = 1;
    options.densify_interval = 0;
    const auto target =
        zt::full({3, 3, 3}, .45F, zt::TensorOptions().device(cuda));
    setting.set("all");
    zsplat::Trainer resident(cloud, options);
    setting.set(nullptr);
    zsplat::Trainer cached(cloud, options);
    const auto compare = [&](auto& a, auto& b, int id) {
        auto image = target * (.6F + .1F * id);
        const auto x = a.step(camera, image, id, 1);
        const auto y = b.step(camera, image, id, 1);
        EXPECT_NEAR(x.loss, y.loss, 1e-6F);
        EXPECT_NEAR(x.exposure_gain, y.exposure_gain, 1e-6F);
    };
    for (int i = 0; i < 6; ++i)
        for (int id : {1, 2, 3, 2, 2, 4, 1}) compare(resident, cached, id);
    // A failed readback validation must not commit the pending eviction,
    // the frame update, or the Gaussian step. Retry against the control.
    const auto invalid = target * std::numeric_limits<float>::quiet_NaN();
    EXPECT_ANY_THROW(cached.step(camera, invalid, 3, 1));
    EXPECT_EQ(cached.iteration(), resident.iteration());
    compare(resident, cached, 3);
    auto snapshot = cached;
    cached.save_checkpoint(path_.string());
    setting.set("all");
    auto loaded = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
    for (int id : {3, 4, 2, 1}) compare(resident, cached, id);
    for (int id : {2, 4, 1, 3}) compare(loaded, snapshot, id);
    resident.save_checkpoint(path_.string());
    setting.set("2");
    auto cold = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
    for (int id : {1, 4, 1, 3, 2, 4}) compare(resident, cold, id);
}

TEST_F(TrainingTest, ExposureUsesStableIdsAndResumesAdam) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({1, 1, 2, 2, .5, .5}, {});
    auto cloud = test_cloud(cuda, 0);
    zsplat::TrainingOptions o;
    o.dssim_weight = 0;
    o.exposure = .001F;
    o.means_lr = o.rotations_lr = o.opacity_lr = o.log_scales_lr = o.sh_dc_lr =
        0;
    o.densify_interval = 0;
    zsplat::Trainer trainer(cloud, o);
    zsplat::RenderContext context;
    zt::Tensor image;
    render(cloud, camera, o.render, context, image);
    EXPECT_ANY_THROW(trainer.step(camera, image));
    auto dark = image * .8F, bright = image * 1.2F;
    for (int i = 0; i < 100; ++i) {
        trainer.step(camera, dark, 17);
        trainer.step(camera, bright, 9000000001LL);
        if (i == 30) {
            trainer.save_checkpoint(path_.string());
            auto other = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
            trainer.step(camera, dark, 17);
            other.step(camera, dark, 17);
            EXPECT_EQ(trainer.exposure_gain(17), other.exposure_gain(17));
            trainer = std::move(other);
        }
    }
    EXPECT_NEAR(trainer.exposure_gain(17), .8F, .01F);
    EXPECT_NEAR(trainer.exposure_gain(9000000001LL), 1.2F, .01F);
    EXPECT_EQ(trainer.exposure_gain(1), 1);
}

TEST(TrainingLoss, DepthFiniteDifferencesIncludeBlendAndCenter) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({1, 1, 2, 2, .5, .5}, {});
    auto cloud = test_cloud(cuda, 0);
    auto z = cloud.means()[1][2];
    auto logit = cloud.opacity_logits()[0];
    z.fill_(4.F);
    zsplat::RenderGradients g;
    auto eval = [&]() {
        zsplat::RenderContext context;
        zt::Tensor image;
        render(cloud, camera, {}, context, image);
        raster_backward(context, zt::zeros_like(image), g);
        zsplat::TrainingStep step{};
        zsplat::detail::depth_loss(cloud, camera, context, 2, .7F, g, step);
        return step.losses.depth;
    };
    auto check = [&](zt::Tensor x, zt::Tensor& grad, int index) {
        EXPECT_GT(eval(), 0);
        float analytic = grad.reshape({grad.numel()})[index].item<float>();
        float v = x.item<float>();
        constexpr float eps = .01F;
        x.fill_(v + eps);
        float plus = eval();
        x.fill_(v - eps);
        float minus = eval();
        x.fill_(v);
        EXPECT_NEAR(analytic, (plus - minus) / (2 * eps), 1e-4F);
    };
    check(z, g.means, 5);
    check(logit, g.opacity_logits, 0);
}

TEST_F(TrainingTest, PlannedResumeAcrossRefineAndReset) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::Camera camera({20, 16, 21, 20, 10, 8}, {});
    auto target = zt::full({3, 16, 20}, .4F, zt::TensorOptions().device(cuda));
    target.slice(1, 0, 8).fill_(.9F);
    for (auto preset :
         {Preset::Vanilla, Preset::Igs, Preset::Mrnf, Preset::Mcmc}) {
        SCOPED_TRACE(static_cast<int>(preset));
        auto o = training_preset(preset, 1, 10, 6);
        o.densify_from = 2;
        o.densify_interval = 2;
        o.grow_until = 4;
        o.densify_until = 8;
        o.opacity_reset_interval = 3;
        o.densify_grad_threshold = 0;
        o.sh_interval = 2;
        zsplat::Trainer a(test_cloud(cuda, 2), o);
        a.step(camera, target);
        a.save_checkpoint(path_.string());
        auto b = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        for (int i = 2; i <= 10; i++) {
            if (i == 3 || i == 4 || i == 7) {
                b.save_checkpoint(path_.string());
                b = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
            }
            auto x = a.step(camera, target), y = b.step(camera, target);
            EXPECT_EQ(x.gaussians, y.gaussians);
            EXPECT_EQ(x.split, y.split);
            EXPECT_EQ(x.relocated, y.relocated);
            EXPECT_EQ(x.appended, y.appended);
            EXPECT_EQ(x.candidates, y.candidates);
            if (preset == Preset::Mcmc && i == 2) {
                EXPECT_EQ(x.relocated, 1);
                EXPECT_EQ(x.appended, 1);
            }
            EXPECT_EQ(x.pruned, y.pruned);
            EXPECT_EQ(a.active_sh_degree(), std::min(i / 2, 2));
            EXPECT_EQ(a.active_sh_degree(), b.active_sh_degree());
            if (i == 2) EXPECT_GT(x.split + x.relocated, 0);
            if (i >= 4)
                EXPECT_EQ(x.split + x.cloned + x.relocated + x.exchanged, 0);
            if (i == 3 || i == 6)
                EXPECT_LE(
                    b.cloud().opacity_logits().sigmoid().max().item<float>(),
                    o.reset_opacity + 1e-6F);
            EXPECT_LT((a.cloud().means() - b.cloud().means())
                          .abs()
                          .max()
                          .item<float>(),
                      1e-5F);
        }
        EXPECT_ANY_THROW(b.step(camera, target));
        EXPECT_EQ(b.iteration(), 10u);
    }
}

TEST_F(TrainingTest, OptimizesSingleViewAndFreezesZeroRateParameters) {
    const auto initial = test_cloud(zt::Device(zt::kCUDA), 0);
    const zsplat::Camera camera({20, 16, 21, 20, 10, 8}, {});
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
    const zsplat::Camera camera({20, 16, 21, 20, 10, 8}, {});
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

#endif

}  // namespace zsplat_test
