#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

#include "kernel/Adam.h"
#include "raster/RasterInternal.h"
#include "training/TrainingEvaluation.h"
#include "TrainingTest.h"

namespace zsplat_test {
namespace {
void expect_same(const zt::Tensor& actual, const zt::Tensor& expected) {
    ASSERT_TRUE(actual.sizes() == expected.sizes());
    if (actual.numel() != 0) {
        EXPECT_EQ((actual - expected).abs().max().item<float>(), 0.F);
    }
}

TEST_F(TrainingTest, MrnfRecoversOnlyClampedChannelsThatNeedBrightening) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({1, 1, 2, 2, .5F, .5F}, {});
    auto target = zt::zeros({3, 1, 1}, zt::TensorOptions().device(cuda));
    target[0].fill_(1.F);
    for (int degree : {0, 3}) {
        // The first splat is clamped to black. A second splat behind it
        // makes the pixel too dark in red and too bright in green and blue.
        auto initial = test_cloud(cuda, degree);
        initial.sh_dc()[0].fill_(-2.F);
        initial.means()[1][2].fill_(3.1F);
        for (bool legacy : {false, true}) {
            SCOPED_TRACE(::testing::Message() << degree << " " << legacy);
            auto o = training_preset(Preset::Mrnf, 1, 100, 300);
            o.densify_interval = o.sh_interval = 0;
            o.dssim_weight = 0.F;
            o.legacy_mrnf_updates = legacy;
            zsplat::Trainer trainer(initial, o);
            trainer.step(camera, target);
            const auto dc = trainer.cloud().sh_dc()[0].cpu();
            if (legacy)
                EXPECT_EQ(dc[0].item<float>(), -2.F);
            else
                EXPECT_GT(dc[0].item<float>(), -2.F);
            EXPECT_EQ(dc[1].item<float>(), -2.F);
            EXPECT_EQ(dc[2].item<float>(), -2.F);
        }
    }
}

TEST_F(TrainingTest, AdamResolvesSmallGradientsWithMrnfEpsilon) {
    const auto opts = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto grad = zt::full({1, 3}, 1e-10F, opts);
    for (auto dtype : {zt::kFloat, zt::kBFloat16}) {
        auto p = zt::zeros_like(grad);
        auto m = zt::zeros_like(grad).to(dtype);
        auto v = zt::zeros_like(grad).to(dtype);
        zsplat::kernel::adam(p, m, v, grad, 1.F, 1, false, nullptr, 1e-15F);
        EXPECT_NEAR(p[0][0].item<float>(), -1.F / 1.00001F, 1e-6F);
    }
}

TEST_F(TrainingTest, AdamMatchesTensorOperationsAndPreservesInactiveSH) {
    const zt::Device cuda(zt::kCUDA);
    constexpr int rows = 37;
    auto values = zt::empty({rows, 15, 3});
    for (int64_t i = 0; i < values.numel(); ++i) {
        values.data_ptr<float>()[i] =
            static_cast<float>(((i * 71) % 101) - 50) / 43.F;
    }
    const auto initial = values.to(cuda);
    for (bool stage : {false, true}) {
        for (int active : {0, 3, 8, 15}) {
            for (uint64_t step : {1, 2001, 15401}) {
                SCOPED_TRACE(::testing::Message()
                             << stage << " " << active << " " << step);
                auto p = initial.clone();
                auto m = initial * .07F;
                auto v = initial.abs() * .003F;
                const auto old_p = p;
                const auto old_m = m;
                const auto old_v = v;
                auto grad = (initial * -.43F).slice(1, 0, active).contiguous();
                constexpr float rate = .000125F;
                auto ref_p = p.clone();
                auto ref_m = m.clone();
                auto ref_v = v.clone();
                if (active != 0) {
                    constexpr float b1 = .9F;
                    constexpr float b2 = .999F;
                    const auto t = static_cast<double>(step);
                    const auto c1 = static_cast<float>(1 - std::pow(b1, t));
                    const auto c2 = static_cast<float>(1 - std::pow(b2, t));
                    auto a = b1 * m.slice(1, 0, active) + (1.F - b1) * grad;
                    auto b =
                        b2 * v.slice(1, 0, active) + (1.F - b2) * (grad * grad);
                    ref_m.slice(1, 0, active).copy_(a);
                    ref_v.slice(1, 0, active).copy_(b);
                    ref_p.slice(1, 0, active)
                        .copy_(p.slice(1, 0, active) -
                               (rate / c1) * a / ((b / c2).sqrt() + 1e-8F));
                }
                zsplat::kernel::adam(p, m, v, grad, rate, step, stage);
                EXPECT_EQ(p.GetBlob() == old_p.GetBlob(), !stage || !active);
                EXPECT_EQ(m.GetBlob() == old_m.GetBlob(), !stage || !active);
                EXPECT_EQ(v.GetBlob() == old_v.GetBlob(), !stage || !active);
                expect_same(p, ref_p);
                expect_same(m, ref_m);
                expect_same(v, ref_v);
                if (stage) {
                    expect_same(old_p, initial);
                    expect_same(old_m, initial * .07F);
                    expect_same(old_v, initial.abs() * .003F);
                }
                zsplat::kernel::adam(p, m, v, grad, 0.F, step, stage);
                expect_same(p, ref_p);
                expect_same(m, ref_m);
                expect_same(v, ref_v);
            }
        }
    }
}

template<typename Update>
void check_adam_views(const std::array<zt::Tensor, 4>& inputs,
                      const std::array<zt::Tensor, 4>& expected,
                      Update update) {
    for (bool stage : {false, true}) {
        // Align all buffers, offset each independently, then mix offsets.
        for (std::size_t shifted = 0; shifted <= inputs.size() + 1; ++shifted) {
            SCOPED_TRACE(::testing::Message() << stage << " " << shifted);
            std::array<zt::Tensor, 4> storage;
            std::array<zt::Tensor, 4> views;
            std::array<zt::Tensor, 4> saved;
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const auto n = inputs[i].numel();
                int offset = shifted == i + 1 ? 5 : 4;
                if (shifted > inputs.size()) {
                    offset += static_cast<int>(i);
                }
                storage[i] = zt::full({n + 9}, -17.F, inputs[i].options());
                auto view = storage[i].slice(0, offset, offset + n);
                views[i] = view.view(inputs[i].sizes());
                views[i].copy_(inputs[i]);
                saved[i] = storage[i].clone();
                if (!stage) {
                    saved[i]
                        .slice(0, offset, offset + n)
                        .view(inputs[i].sizes())
                        .copy_(expected[i]);
                }
            }
            update(views, stage);
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                SCOPED_TRACE(i);
                EXPECT_EQ(views[i].GetBlob() == storage[i].GetBlob(),
                          !stage || i == 3);
                expect_same(views[i], expected[i]);
                // Also check the original snapshots and both guard bands.
                expect_same(storage[i], saved[i]);
            }
        }
    }
}

TEST_F(TrainingTest, CompactColorReplacesDcClampFlagsAndMatchesImageOnly) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({20, 16, 21, 20, 10, 8}, {});
    const auto cloud = test_cloud(cuda, 3);
    // Invert both clamp decisions from the preceding DC-only pass.
    cloud.sh_dc().slice(1, 1, 2).fill_(-4.F);
    cloud.sh_rest().slice(1, 1, 2).slice(2, 0, 1).fill_(-2.F);
    cloud.sh_rest().slice(1, 1, 2).slice(2, 1, 2).fill_(2.F);
    zsplat::RenderContext reference;
    zt::Tensor expected;
    render(cloud, camera, {}, reference, expected);
    ASSERT_TRUE(reference.clamped[0][0].item<bool>());
    ASSERT_FALSE(reference.clamped[0][1].item<bool>());

    for (bool packed : {false, true}) {
        SCOPED_TRACE(packed);
        zsplat::TrainingOptions options;
        options.sh_interval = 0;
        options.compact_sh = options.sparse_sh = true;
        options.compact_adam = packed;
        zsplat::Trainer trainer(cloud, options);
        auto view = zsplat::TrainingEvaluation::prepare(trainer);
        zsplat::RenderContext context;
        zt::Tensor image;
        zsplat::RasterForward::run(view.cloud,
                                   camera,
                                   options.render,
                                   context,
                                   image,
                                   zsplat::RasterForward::Storage::Borrow,
                                   &view.compact);
        expect_same(context.clamped.to(zt::kFloat),
                    reference.clamped.to(zt::kFloat));
        expect_same(image, expected);
        expect_same(view.render(camera), expected);
    }
}

TEST_F(TrainingTest, CompactSHMomentsEncodeSignZeroAndInactiveBands) {
    const auto options = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto p = zt::zeros({257, 15, 3}, options.dtype(zt::kHalf));
    auto first = zt::zeros(p.sizes(), options.dtype(zt::kByte));
    auto second = zt::zeros_like(first);
    auto g = zt::ones({257, 3, 3}, options);
    g.slice(1, 1, 2).fill_(-1.F);
    g.slice(1, 2, 3).zero_();
    zsplat::kernel::compact_adam(
        p, first, second, g, 9, false, .001F, 1, false, nullptr);
    const auto a = first.cpu(), b = second.cpu();
    for (int i = 0; i < 257 * 45; ++i) {
        const auto m = a.data_ptr<uint8_t>()[i], v = b.data_ptr<uint8_t>()[i];
        if (i % 45 >= 6) {
            ASSERT_EQ(m, 0);
            ASSERT_EQ(v, 0);
            continue;
        }
        EXPECT_EQ(bool(m & 128), i % 45 >= 3);
        // First step with unit gradient has |m|=0.1, v=0.001.
        // Both stored codes must be adjacent to their exact values.
        EXPECT_TRUE((m & 127) == 80 || (m & 127) == 81);
        EXPECT_TRUE(v == 172 || v == 173);
    }
}

TEST_F(TrainingTest, CompactAdamMatchesFirstStepAndDecaysMaskedHistory) {
    const auto opts = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto a = zt::zeros({257, 3}, opts), b = a.clone();
    auto m = zt::zeros_like(a), v = m.clone();
    auto u = zt::zeros({257, 3}, opts.dtype(zt::kBFloat16)), w = u.clone();
    const auto mask = zt::ones({257}, opts.dtype(zt::kInt));
    auto g = zt::full_like(a, .03F);
    zsplat::kernel::adam(a, m, v, g, .01F, 1, false);
    zsplat::kernel::adam(b, u, w, g, .01F, 1, false);
    EXPECT_EQ((a - b).abs().max().item<float>(), 0);
    auto old = b;
    const auto hidden = zt::zeros_like(mask);
    zsplat::kernel::adam(b, u, w, g, .01F, 2, true, &hidden);
    zsplat::kernel::adam(a, m, v, zt::zeros_like(g), .01F, 2, false);
    EXPECT_GT((old - b).abs().min().item<float>(), .005F);
    EXPECT_LT((a - b).abs().max().item<float>(), .0001F);
}

TEST_F(TrainingTest, MaskedAdamMatchesZeroFilledDenseRows) {
    const zt::Device cuda(zt::kCUDA);
    constexpr uint64_t step = 15401;
    constexpr float rate = .000125F;
    constexpr float b1 = .9F;
    constexpr float b2 = .999F;
    const auto c1 =
        static_cast<float>(1 - std::pow(b1, static_cast<double>(step)));
    const auto c2 =
        static_cast<float>(1 - std::pow(b2, static_cast<double>(step)));
    // Check all dense group widths with nonzero history and masked rows
    // spanning adjacent blocks. The unread gradient has a finite sentinel.
    for (int width : {1, 3, 4}) {
        for (int rows : {1025, 1026}) {
            SCOPED_TRACE(::testing::Message() << rows << "x" << width);
            const auto values = zt::arange(rows * width, zt::dtype(zt::kFloat))
                                    .to(cuda)
                                    .view({rows, width}) *
                                .0001F;
            const auto p = values - .25F;
            const auto m = values * .07F + .01F;
            const auto v = values * .003F + .001F;
            auto gradient = values * -.43F;
            gradient.slice(0, 256, 512).fill_(0.F);
            const auto a = b1 * m + (1.F - b1) * gradient;
            const auto b = b2 * v + (1.F - b2) * (gradient * gradient);
            const auto next = p - (rate / c1) * a / ((b / c2).sqrt() + 1e-8F);
            auto radii = zt::ones(
                {rows}, zt::TensorOptions().device(cuda).dtype(zt::kInt));
            radii.slice(0, 256, 512).fill_(0);
            gradient.slice(0, 256, 512).fill_(42.F);
            const auto update = [&radii](auto& views, bool stage) {
                zsplat::kernel::adam(views[0],
                                     views[1],
                                     views[2],
                                     views[3],
                                     rate,
                                     step,
                                     stage,
                                     &radii);
            };
            check_adam_views(
                {p, m, v, gradient}, {next, a, b, gradient}, update);
        }
    }
}

TEST_F(TrainingTest, FactoredSHAdamMatchesDenseWithOffsetViews) {
    const zt::Device cuda(zt::kCUDA);
    // Neither the row count nor the 45-float row width is warp aligned.
    constexpr int rows = 259;
    constexpr float rate = .000125F;
    constexpr uint64_t step = 2001;
    const auto sequence = [&cuda](int n) {
        return zt::arange(n, zt::dtype(zt::kFloat)).to(cuda);
    };
    const auto values = sequence(rows * 45).view({rows, 15, 3}) * .0001F;
    auto factors = sequence(rows * 6).view({rows, 6}) * .001F - .7F;
    // At the north pole only the order-zero harmonics survive.
    factors.slice(1, 3, 5).fill_(0.F);
    factors.slice(1, 5, 6).fill_(1.F);
    auto basis = zt::zeros({1, 15, 1}, zt::TensorOptions().device(cuda));
    basis.slice(1, 1, 2).fill_(.4886025119029199F);
    basis.slice(1, 5, 6).fill_(2.F * .31539156525252005F);
    basis.slice(1, 11, 12).fill_(2.F * .3731763325901154F);
    // Invisible rows must still decay both moments and update the parameter.
    factors.slice(0, 64, 128).slice(1, 0, 3).fill_(0.F);
    factors.slice(1, 1, 2).fill_(0.F);
    const std::array<zt::Tensor, 4> inputs = {
        values - .5F,
        values * .07F + .01F,
        values * .003F + .001F,
        factors,
    };
    for (int active : {3, 8, 15}) {
        const auto dense =
            basis.slice(1, 0, active) * factors.slice(1, 0, 3).unsqueeze(1);
        auto p = inputs[0].clone();
        auto m = inputs[1].clone();
        auto v = inputs[2].clone();
        zsplat::kernel::adam(p, m, v, dense, rate, step, false);
        const std::array<zt::Tensor, 4> expected = {p, m, v, factors};
        SCOPED_TRACE(active);
        auto radii =
            zt::ones({rows}, zt::TensorOptions().device(cuda).dtype(zt::kInt));
        radii.slice(0, 64, 128).fill_(0);
        auto masked = inputs;
        masked[3] = factors.clone();
        masked[3].slice(0, 64, 128).fill_(42.F);
        check_adam_views(masked,
                         {p, m, v, masked[3]},
                         [active, &radii](auto& views, bool stage) {
                             zsplat::kernel::adam_sh(views[0],
                                                     views[1],
                                                     views[2],
                                                     views[3],
                                                     active,
                                                     rate,
                                                     step,
                                                     stage,
                                                     &radii);
                         });
        check_adam_views(inputs, expected, [active](auto& views, bool stage) {
            zsplat::kernel::adam_sh(views[0],
                                    views[1],
                                    views[2],
                                    views[3],
                                    active,
                                    rate,
                                    step,
                                    stage);
        });
    }
}

TEST_F(TrainingTest, FactoredSHAdamMatchesPublicRasterBackward) {
    const zt::Device cuda(zt::kCUDA);
    const auto options = zt::TensorOptions().device(cuda);
    const auto full = test_cloud(cuda, 3);
    full.sh_dc().slice(1, 0, 1).fill_(-4.F);
    full.sh_rest().slice(1, 0, 15).fill_(.01F);
    // A single warp keeps atomics deterministic across both backward passes.
    const auto upstream = zt::full({3, 3, 4}, .25F, options);
    for (bool hidden : {false, true}) {
        zsplat::CameraPose pose;
        pose.translation = {.07F, .12F, hidden ? -4.F : 0.F};
        const zsplat::PinholeCamera camera({4, 3, 6, 6, 2, 1.5F}, pose);
        for (int degree : {1, 2, 3}) {
            SCOPED_TRACE(::testing::Message() << hidden << " " << degree);
            const auto active = static_cast<int>(zsplat::sh_rest_count(degree));
            const zsplat::GaussianCloud cloud(
                full.means(),
                full.log_scales(),
                full.rotations(),
                full.opacity_logits(),
                full.sh_dc(),
                full.sh_rest().slice(1, 0, active),
                degree);
            zsplat::RenderContext context;
            zt::Tensor image;
            zsplat::render(cloud, camera, {}, context, image);
            ASSERT_EQ(context.point_list.numel() == 0, hidden);
            zsplat::RenderGradients dense;
            zsplat::RenderGradients compact;
            zt::Tensor factors;
            zsplat::raster_backward(context, upstream, dense, true);
            zsplat::RasterBackward::run(context,
                                        upstream,
                                        compact,
                                        zsplat::RasterBackward::Density::Full,
                                        {},
                                        &factors);
            ASSERT_FALSE(compact.sh_rest.defined());
            ASSERT_EQ(factors.size(0), full.size());
            ASSERT_EQ(factors.size(1), 6);
            {
                SCOPED_TRACE("compact.sh_dc");
                expect_same(compact.sh_dc, dense.sh_dc);
            }
            {
                SCOPED_TRACE("compact.means");
                expect_same(compact.means, dense.means);
            }
            {
                SCOPED_TRACE("compact.density_stats");
                expect_same(compact.density_stats, dense.density_stats);
            }
            EXPECT_EQ(dense.sh_rest.slice(2, 0, 1).abs().max().item<float>(),
                      0.F);
            EXPECT_EQ(dense.sh_rest.abs().max().item<float>() == 0.F, hidden);

            auto p = full.sh_rest().clone();
            auto m = zt::full(p.sizes(), hidden ? .07F : 0.F, options);
            auto v = zt::full(p.sizes(), hidden ? .003F : 0.F, options);
            auto ref_p = p.clone();
            auto ref_m = m.clone();
            auto ref_v = v.clone();
            constexpr float rate = .000125F;
            constexpr uint64_t step = 15401;
            zsplat::kernel::adam(
                ref_p, ref_m, ref_v, dense.sh_rest, rate, step, false);
            zsplat::kernel::adam_sh(
                p, m, v, factors, active, rate, step, false);
            {
                SCOPED_TRACE("p");
                expect_same(p, ref_p);
            }
            {
                SCOPED_TRACE("m");
                expect_same(m, ref_m);
            }
            {
                SCOPED_TRACE("v");
                expect_same(v, ref_v);
            }
        }
    }
}

TEST_F(TrainingTest, SHUpdatesMatchDenseBackwardThroughVisibilityChanges) {
    const zt::Device cuda(zt::kCUDA);
    const auto initial = test_cloud(cuda, 3);
    initial.means()[1].slice(0, 2, 3).fill_(2.F);
    initial.sh_rest().slice(1, 0, 15).fill_(.01F);
    zsplat::TrainingOptions options;
    options.sh_interval = 1;
    options.densify_interval = 0;
    options.dssim_weight = 0.F;
    zsplat::Trainer inplace(initial, options);
    zsplat::Trainer staged(initial, options);

    // Both trainers own copies. Update the reference independently with
    // the public rasterizer and materialized gradients on a single warp.
    using Groups = std::array<zt::Tensor, 6>;
    auto parameters = [](const zsplat::GaussianCloud& cloud) {
        return Groups{
            cloud.means(),
            cloud.log_scales(),
            cloud.rotations(),
            cloud.opacity_logits(),
            cloud.sh_dc(),
            cloud.sh_rest(),
        };
    };
    auto p = parameters(initial);
    Groups m;
    Groups v;
    for (std::size_t i = 0; i < p.size(); ++i) {
        m[i] = zt::zeros_like(p[i]);
        v[i] = zt::zeros_like(p[i]);
    }
    const auto target = zt::zeros({3, 3, 4}, initial.means().options());
    for (uint64_t step = 1; step <= 5; ++step) {
        SCOPED_TRACE(step);
        const auto schedule = zsplat::training_schedule(options, step, 3);
        const int degree = schedule.sh_degree;
        const zsplat::GaussianCloud active(
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5].slice(1, 0, zsplat::sh_rest_count(degree)),
            degree);
        zsplat::CameraPose pose;
        if (step == 4) {
            pose.translation = {.5F, 0.F, -2.25F};
        }
        const zsplat::PinholeCamera camera({4, 3, 6, 6, 2, 1.5F}, pose);
        zsplat::RenderContext context;
        zt::Tensor prediction;
        zt::Tensor image_gradient;
        zsplat::render(active, camera, options.render, context, prediction);
        zsplat::photometric_loss(prediction, target, 0.F, image_gradient);
        zsplat::RenderGradients g;
        zsplat::raster_backward(context, image_gradient, g);
        if (step == 4) {
            ASSERT_GT(context.radii[0].item<int>(), 0);
            ASSERT_EQ(context.radii[1].item<int>(), 0);
            ASSERT_GT(m[5][1].abs().max().item<float>(), 0.F);
        }
        const Groups gradients{
            g.means,
            g.log_scales,
            g.rotations,
            g.opacity_logits,
            g.sh_dc,
            g.sh_rest,
        };
        const auto snapshot = staged.cloud();
        const auto saved = snapshot.sh_rest().clone();
        const auto* address = inplace.cloud().sh_rest().data_ptr<float>();
        inplace.step(camera, target);
        staged.step(camera, target);
        EXPECT_EQ(address, inplace.cloud().sh_rest().data_ptr<float>());
        expect_same(snapshot.sh_rest(), saved);
        const auto a = parameters(inplace.cloud());
        const auto b = parameters(staged.cloud());
        for (std::size_t i = 0; i < p.size(); ++i) {
            SCOPED_TRACE(i);
            zsplat::kernel::adam(
                p[i], m[i], v[i], gradients[i], schedule.rates[i], step, false);
            expect_same(a[i], p[i]);
            expect_same(b[i], p[i]);
        }
    }
}

TEST_F(TrainingTest, MaskedAdamPreservesHiddenRowsAndRespectsDCLoss) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({4, 3, 6, 6, 2, 1.5F}, {});
    const auto target = zt::zeros({3, 3, 4}, zt::TensorOptions().device(cuda));
    for (float weight : {0.F, .25F}) {
        SCOPED_TRACE(weight);
        const auto initial = test_cloud(cuda, 3);
        initial.means()[1].slice(0, 2, 3).fill_(-3.F);
        zsplat::TrainingOptions options;
        options.sh_interval = 0;
        options.dc = weight;
        options.densify_interval = 0;
        options.dssim_weight = 0.F;
        zsplat::Trainer trainer(initial, options);
        const auto held = trainer.cloud();
        trainer.step(camera, target);
        const auto updated = trainer.cloud();
        // The visible row ensures the backward kernel runs. The culled
        // row receives only the optional DC regularizer.
        ASSERT_GT(
            (updated.sh_dc()[0] - held.sh_dc()[0]).abs().max().item<float>(),
            0.F);
        auto p = held.sh_dc()[1].clone().view({1, 3});
        auto m = zt::zeros_like(p);
        auto v = zt::zeros_like(p);
        const auto gradient = p * ((2.F * weight) / 9.F);
        zsplat::kernel::adam(p, m, v, gradient, options.sh_dc_lr, 1, false);
        expect_same(updated.sh_dc()[1], p[0]);
        expect_same(updated.means()[1], held.means()[1]);
        expect_same(updated.sh_rest()[1], held.sh_rest()[1]);
    }
}

TEST_F(TrainingTest, SHRegularizationUsesDenseGradientOnHiddenRows) {
    const zt::Device cuda(zt::kCUDA);
    const auto initial = test_cloud(cuda, 3);
    initial.sh_rest().slice(1, 0, 15).fill_(.125F);
    zsplat::TrainingOptions options;
    options.sh_interval = 0;
    options.sh = .25F;
    options.densify_interval = 0;
    options.dssim_weight = 0.F;
    zsplat::Trainer trainer(initial, options);
    zsplat::CameraPose pose;
    pose.translation[2] = -4.F;
    const zsplat::PinholeCamera camera({4, 3, 6, 6, 2, 1.5F}, pose);
    const auto target = zt::zeros({3, 3, 4}, zt::TensorOptions().device(cuda));
    const auto held = trainer.cloud();
    const auto step = trainer.step(camera, target);
    EXPECT_EQ(step.losses.sh, .25F * .125F * .125F);

    auto p = initial.sh_rest().clone();
    auto m = zt::zeros_like(p);
    auto v = zt::zeros_like(p);
    const auto gradient =
        p * (2.F * options.sh / static_cast<float>(p.numel()));
    zsplat::kernel::adam(p, m, v, gradient, options.sh_rest_lr, 1, false);
    expect_same(trainer.cloud().sh_rest(), p);
    expect_same(held.sh_rest(), initial.sh_rest());
}

TEST_F(TrainingTest, AdamReusesStorageUntilSnapshotOrTrainerCopy) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({20, 16, 21, 20, 10, 8}, {});
    const auto target =
        zt::full({3, 16, 20}, .4F, zt::TensorOptions().device(cuda));
    zsplat::TrainingOptions options;
    options.sh_interval = 1;
    options.densify_interval = 0;
    options.opacity_reset_interval = 0;
    zsplat::Trainer trainer(test_cloud(cuda, 3), options);
    const auto* address = trainer.cloud().sh_rest().data_ptr<float>();
    trainer.step(camera, target);
    EXPECT_EQ(address, trainer.cloud().sh_rest().data_ptr<float>());
    EXPECT_EQ(trainer.storage_allocations(), 1U);
    {
        const auto held = trainer.active_cloud();
        const auto rest = held.sh_rest().clone();
        const auto means = held.means().clone();
        trainer.step(camera, target);
        EXPECT_NE(address, trainer.cloud().sh_rest().data_ptr<float>());
        expect_same(held.sh_rest(), rest);
        expect_same(held.means(), means);
    }
    auto copy = trainer;
    const auto saved = copy.cloud().sh_rest().clone();
    trainer.step(camera, target);
    expect_same(copy.cloud().sh_rest(), saved);
    EXPECT_EQ(copy.iteration(), 2U);
    EXPECT_EQ(trainer.storage_allocations(), 3U);
    copy.step(camera, target);
    EXPECT_LT((trainer.cloud().sh_rest() - copy.cloud().sh_rest())
                  .abs()
                  .max()
                  .item<float>(),
              1e-6F);
}

TEST_F(TrainingTest, FusedGeometryMatchesStagedAdamThroughCulling) {
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeIntrinsics intrinsics{1, 1, 2, 2, .5F, .5F};
    const zsplat::PinholeCamera visible(intrinsics, {});
    zsplat::CameraPose shifted;
    shifted.translation[0] = -.5F;
    shifted.translation[2] = -1.8F;
    const zsplat::PinholeCamera partial(intrinsics, shifted);
    const auto initial = test_cloud(cuda, 3);
    initial.means()[0].slice(0, 2, 3).fill_(1.7F);
    const auto target = zt::full({3, 1, 1}, .7F, initial.means().options());
    const auto bytes = [&](const auto& trainer) {
        trainer.save_checkpoint(path_.string());
        std::ifstream file(path_, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    for (bool compact : {false, true}) {
        SCOPED_TRACE(compact);
        auto o = training_preset(Preset::Mrnf, 1, 30000, 100);
        o.training_views = 12;
        o.sh_interval = 0;
        o.compact_sh = o.sparse_sh = compact;
        o.rotations_lr = 0;
        zsplat::RenderContext context;
        zt::Tensor image;
        render(initial, visible, o.render, context, image);
        ASSERT_GT(context.radii[0].item<int>(), 0);
        render(initial, partial, o.render, context, image);
        ASSERT_EQ(context.radii[0].item<int>(), 0);
        ASSERT_GT(context.radii[1].item<int>(), 0);
        ASSERT_GT(context.point_list.numel(), 0);
        zsplat::Trainer fused(initial, o), staged(initial, o);
        for (int i = 0; i < 12; ++i) {
            // Holding the model forces detached updates in the reference.
            const auto snapshot = staged.cloud();
            const auto& camera = i > 0 && i < 10 ? partial : visible;
            fused.step(camera, target);
            staged.step(camera, target);
        }
        // Includes both Adam moments, MRNF history and all SH bands.
        EXPECT_TRUE(bytes(fused) == bytes(staged));
    }
}

TEST_F(TrainingTest, MrnfInPlaceRefineMatchesDetachedAdamState) {
    // A single pixel makes the gradient reduction deterministic. A held
    // snapshot forces the reference to stage all three Adam outputs.
    const zt::Device cuda(zt::kCUDA);
    const zsplat::PinholeCamera camera({1, 1, 2, 2, .5F, .5F}, {});
    const auto target =
        zt::full({3, 1, 1}, .7F, zt::TensorOptions().device(cuda));
    auto checkpoint = [&](const zsplat::Trainer& trainer) {
        trainer.save_checkpoint(path_.string());
        std::ifstream file(path_, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    // Include a nonzero prior alongside the image gradients. A one-ULP
    // difference in either update path can survive in the Adam moments.
    for (auto [degree, radius] :
         {std::pair{0, 0.F}, std::pair{3, 0.F}, std::pair{3, .0001F}}) {
        SCOPED_TRACE(degree);
        SCOPED_TRACE(radius);
        auto o = training_preset(Preset::Mrnf, 1, 30, 12);
        o.log_radius = radius;
        o.grow_fraction = .5F;
        o.densify_from = o.densify_interval = 1;
        o.grow_until = 8;
        o.densify_until = 10;
        o.rotations_lr = 0.F;
        const auto initial = test_cloud(cuda, degree);
        zsplat::Trainer inplace(initial, o);
        zsplat::Trainer staged(initial, o);
        int64_t reused = 0, grown = 0;
        for (int i = 1; i <= 10; ++i) {
            SCOPED_TRACE(i);
            const auto held = staged.cloud();
            const auto saved = held.means().clone();
            const auto saved_sh = held.sh_rest().clone();
            const auto capacity = inplace.capacity();
            const auto address = inplace.cloud().means().data_ptr();
            const auto step = inplace.step(camera, target);
            staged.step(camera, target);
            expect_same(held.means(), saved);
            expect_same(held.sh_rest(), saved_sh);
            // Compare the entire serialized state, including retained and
            // reset moments, inactive SH and the MRNF history.
            ASSERT_TRUE(checkpoint(inplace) == checkpoint(staged));
            if (capacity == inplace.capacity()) {
                EXPECT_EQ(address, inplace.cloud().means().data_ptr());
                reused += step.split;
            } else {
                grown += step.appended;
            }
        }
        EXPECT_GT(grown, 0);
        EXPECT_GT(reused, 0);
    }
}

TEST_F(TrainingTest, AdamSnapshotsAndResumedStateAgreeThroughRefine) {
    const zt::Device cuda(zt::kCUDA);
    // A single pixel avoids any variation in atomic gradient accumulation.
    const zsplat::PinholeCamera camera({1, 1, 2, 2, .5F, .5F}, {});
    auto target = zt::full({3, 1, 1}, .4F, zt::TensorOptions().device(cuda));
    zsplat::TrainingOptions options;
    options.sh_interval = 2;
    options.densify_from = 3;
    options.densify_until = 6;
    options.densify_interval = 3;
    options.densify_grad_threshold = 0;
    options.clone_scale_fraction = .2F;
    options.opacity_reset_interval = 5;
    options.dssim_weight = 0;
    options.rotations_lr = 0;
    zsplat::Trainer trainer(test_cloud(cuda, 3), options);
    auto checkpoint = [&](const zsplat::Trainer& t) {
        t.save_checkpoint(path_.string());
        std::ifstream file(path_, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    trainer.step(camera, target);
    checkpoint(trainer);
    for (int i = 2; i <= 7; ++i) {
        auto resumed = zsplat::Trainer::load_checkpoint(path_.string(), cuda);
        const auto snapshot = resumed.cloud();
        auto saved = snapshot.sh_rest().clone();
        const auto result = trainer.step(camera, target);
        resumed.step(camera, target);
        if (i == 3) {
            EXPECT_GT(result.cloned + result.split + result.pruned, 0);
        }
        expect_same(snapshot.sh_rest(), saved);
        auto expected = checkpoint(trainer);
        EXPECT_TRUE(checkpoint(resumed) == expected) << i;
    }

    // No snapshot is held. Reject a nonfinite loss before the in-place
    // SH update can change any coefficient or moment.
    const auto before = checkpoint(trainer);
    target.fill_(std::numeric_limits<float>::quiet_NaN());
    EXPECT_THROW(trainer.step(camera, target), std::runtime_error);
    EXPECT_EQ(checkpoint(trainer), before);
}
}  // namespace
}  // namespace zsplat_test
