#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#include "ztensor/zt/TensorFactories.h"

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

#endif

}  // namespace
