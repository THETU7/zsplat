#include <algorithm>
#include <cmath>
#include <fstream>

#include "density/Density.h"
#include "TrainingTest.h"

namespace zsplat_test {
#ifdef BUILD_CUDA_MODULE
TEST_F(TrainingTest, DensityMapsConsumeOnlyUniquePredictions) {
    const auto opt = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    const auto target = zt::arange(3 * 39 * 51, opt).view({3, 39, 51}).cos();
    for (bool with_contrast : {false, true}) {
        auto image = target.sin();
        const auto snapshot = image.clone();
        auto contrast = with_contrast ? image.abs() : zt::Tensor{};
        const auto reference =
            zsplat::density_cuda::density_maps(image, target, contrast);
        ASSERT_NE(reference.GetBlob(), image.GetBlob());
        EXPECT_EQ((snapshot - image).abs().max().item<float>(), 0.F);
        auto shared = image.clone();
        const auto plane = shared.narrow(0, 0, 1);
        auto separate = zsplat::density_cuda::density_maps(
            std::move(shared), target, contrast);
        ASSERT_NE(separate.GetBlob(), plane.GetBlob());
        EXPECT_EQ((plane - snapshot.narrow(0, 0, 1)).abs().max().item<float>(),
                  0.F);
        EXPECT_EQ((separate - reference).abs().max().item<float>(), 0.F);
        const auto* address = image.data_ptr<float>();
        auto actual = zsplat::density_cuda::density_maps(
            std::move(image), target, contrast);
        EXPECT_EQ(actual.data_ptr<float>(), address);
        EXPECT_EQ((actual - reference).abs().max().item<float>(), 0.F);
    }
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

#endif

}  // namespace zsplat_test
