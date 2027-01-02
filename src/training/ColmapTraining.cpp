#include "ColmapTraining.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <tuple>

#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "cuda/JpegDecoder.h"
#include "kernel/Photometric.h"
#include "TrainingEvaluation.h"
#include "TrainingInternal.h"
#include "zsplat/Colmap.h"
#include "zsplat/Init.h"
#include "zsplat/Ply.h"

namespace zsplat {
namespace {

GaussianCloud upload(const GaussianCloud& cloud, const zt::Device& device) {
    return GaussianCloud(cloud.means().to(device),
                         cloud.log_scales().to(device),
                         cloud.rotations().to(device),
                         cloud.opacity_logits().to(device),
                         cloud.sh_dc().to(device),
                         cloud.sh_rest().to(device),
                         cloud.sh_degree());
}

struct Scores {
    float psnr, ssim, edge_mse;
};

Scores score(const zt::Tensor& image,
             const zt::Tensor& target,
             bool corrected = false) {
    const auto [mse, edge_mse] = kernel::evaluation_mse(image, target);
    // LichtFeld limits PSNR to 100 dB and averages complete SSIM windows.
    const float psnr =
        -10.F * std::log10(corrected ? std::max(mse, 1e-10F) : mse);
    const auto dssim = kernel::evaluation_dssim(image, target, corrected);
    return {psnr, 1.F - 2.F * dssim.item<float>(), edge_mse};
}

using Clock = std::chrono::steady_clock;

void synchronize() {
    ZT_CHECK(cudaStreamSynchronize(zt::cuda::GetStream()) == cudaSuccess,
             "benchmark synchronization failed");
}

struct FrameBlend {
    int64_t left, right;
    float fraction;
};

// Without capture times, LichtFeld brackets a photo by filename within
// its camera and folder. Held-out photos count towards the spacing too.
std::vector<std::optional<FrameBlend>> nearest_frames(
    const Trainer& trainer,
    const std::vector<ColmapTrainingView>& views,
    size_t held) {
    using Group = std::pair<int64_t, std::filesystem::path>;
    std::map<Group, std::vector<size_t>> groups;
    for (size_t i = 0; i < views.size(); ++i) {
        const auto& view = views[i];
        if (i >= held && !TrainingEvaluation::has_frame(trainer, view.id))
            continue;
        auto folder = std::filesystem::path(view.name).parent_path();
        groups[{view.camera_id, folder.lexically_normal()}].push_back(i);
    }
    std::vector<std::optional<FrameBlend>> result(held);
    for (auto& entry : groups) {
        auto& group = entry.second;
        std::sort(group.begin(), group.end(), [&](size_t a, size_t b) {
            return std::tie(views[a].name, views[a].id) <
                   std::tie(views[b].name, views[b].id);
        });
        std::vector<size_t> train;
        for (size_t i = 0; i < group.size(); ++i)
            if (group[i] >= held) train.push_back(i);
        if (train.empty()) continue;
        for (size_t i = 0; i < group.size(); ++i) {
            if (group[i] >= held) continue;
            auto next = std::lower_bound(train.begin(), train.end(), i);
            auto left = next == train.begin() ? *next : *std::prev(next);
            auto right = next == train.end() ? left : *next;
            float weight = left == right ? 0.F
                                         : static_cast<float>(i - left) /
                                               static_cast<float>(right - left);
            result[group[i]] = FrameBlend{
                views[group[left]].id, views[group[right]].id, weight};
        }
    }
    return result;
}

// Apply the ISP before clamping the render. A missing bracket falls back to
// the shared camera response, which can alias the raw tensor for a new camera.
HoldoutResult evaluate_view(const Trainer& trainer,
                            const ColmapTrainingView& view,
                            const std::optional<FrameBlend>& blend,
                            zt::Tensor& image,
                            const zt::Tensor& target,
                            Scores* camera_scores = nullptr) {
    const bool corrected = TrainingEvaluation::uses_correction(trainer);
    zt::Tensor camera;
    if ((camera_scores && trainer.options().uses_isp()) ||
        (corrected && !blend))
        camera =
            TrainingEvaluation::camera_response(trainer, view.camera_id, image);
    zt::Tensor nearest;
    if (corrected) {
        nearest = blend ? TrainingEvaluation::nearest_response(trainer,
                                                               view.camera_id,
                                                               blend->left,
                                                               blend->right,
                                                               blend->fraction,
                                                               image)
                        : camera;
    }
    image.clamp_(zt::Scalar(0.F), zt::Scalar(1.F));
    const auto raw = score(image, target);
    if (camera_scores) {
        if (camera.defined()) {
            camera.clamp_(zt::Scalar(0.F), zt::Scalar(1.F));
            *camera_scores = score(camera, target);
        } else
            *camera_scores = raw;
    }
    auto primary = raw;
    if (corrected) {
        // Match LichtFeld's JPEG precision and valid-window SSIM. Keep
        // the original floating-point render intact for raw scores and PLY.
        nearest = nearest.clamp(zt::Scalar(0.F), zt::Scalar(1.F));
        nearest = nearest.mul(255.F).add(.5F).trunc().div(255.F);
        primary = score(nearest, target, true);
    }
    return {view.id,
            {trainer.iteration(),
             1,
             primary.psnr,
             primary.ssim,
             raw.psnr,
             raw.ssim,
             corrected},
            raw.edge_mse,
            {}};
}

struct Benchmark {
    std::ofstream curve, rounds, metrics;
    std::optional<HoldoutResult> preview;
    std::vector<int> birth;
    std::vector<std::optional<FrameBlend>> blends;
    int round = 0;
    std::array<int64_t, 3> counts{};

    void start(const std::filesystem::path& dir,
               const std::vector<ColmapTrainingView>& views,
               size_t held,
               const Trainer& trainer) {
        std::ofstream split(dir / "split.tsv");
        split << "set\tid\tname\n";
        for (size_t i = 0; i < views.size(); ++i)
            split << (i < held ? "test" : "train") << '\t' << views[i].id
                  << '\t' << views[i].name << '\n';
        split.close();
        curve.open(dir / "curve.csv");
        rounds.open(dir / "refine.csv");
        metrics.open(dir / "views.csv");
        ZT_CHECK(split && curve && rounds && metrics,
                 "cannot open benchmark output");
        curve << "step,seconds,active,capacity,fps";
        rounds << "step,ms,born,eligible,survived,limit\n";
        metrics << "step,id,psnr,ssim,edge_mse,camera_psnr,camera_ssim";
        if (TrainingEvaluation::uses_correction(trainer)) {
            blends = nearest_frames(trainer, views, held);
            metrics << ",nearest_psnr,nearest_ssim,raw_psnr,raw_ssim"
                    << std::setprecision(9);
            curve << ",psnr,ssim,raw_psnr,raw_ssim" << std::setprecision(9);
        }
        curve << '\n';
        metrics << '\n';
        birth.resize(static_cast<size_t>(TrainingEvaluation::size(trainer)),
                     -1);
    }
    void trace(const TrainingStep& r, bool mcmc) {
        ++round;
        int64_t born = 0;
        if (r.source_rows.defined()) {
            auto index = r.source_rows.cpu(), keep = r.retained.cpu();
            std::vector<int> next(static_cast<size_t>(r.gaussians));
            for (size_t i = 0; i < next.size(); ++i) {
                auto src = static_cast<size_t>(index.data_ptr<int64_t>()[i]);
                // MCMC also resets the moments of surviving donors.
                if (mcmc ? i == src : keep.data_ptr<bool>()[i])
                    next[i] = birth.at(src);
                else {
                    next[i] = round;
                    ++born;
                }
            }
            birth.swap(next);
        }
        auto slot = static_cast<size_t>(round % 3);
        counts[slot] = born;
        rounds << r.iteration << ',' << r.memory.milliseconds << ',' << born
               << ',' << counts[(slot + 1) % 3] << ','
               << (round > 2 ? std::count(birth.begin(), birth.end(), round - 2)
                             : 0)
               << ',' << r.memory.limit << std::endl;
        ZT_CHECK(rounds.good(), "cannot write refine.csv");
    }
    EvaluationSummary evaluate(const ColmapTrainingConfig& c,
                               const Trainer& t,
                               const std::vector<ColmapTrainingView>& views,
                               size_t held,
                               detail::JpegDecoder& decoder,
                               double elapsed,
                               bool keep_preview) {
        auto evaluation = TrainingEvaluation::prepare(t);
        auto step = t.iteration();
        auto render_at = [&](size_t i) {
            return evaluation.render(views[i].camera);
        };
        render_at(0);
        synchronize();
        auto start = Clock::now();
        for (size_t i = 0; i < held; ++i) render_at(i);
        synchronize();
        auto fps = static_cast<double>(held) /
                   std::chrono::duration<double>(Clock::now() - start).count();
        auto dir = c.output / std::to_string(step);
        bool export_images = step == 7000 || step == c.steps;
        if (export_images) std::filesystem::create_directories(dir);
        EvaluationSummary mean{step, held, 0, 0, 0, 0, !blends.empty()};
        for (size_t i = 0; i < held; ++i) {
            auto& v = views[i];
            // The renderer owns a fresh image. Reuse it for metrics and
            // export, and decode the target after raster scratch retires.
            auto image = render_at(i);
            auto target =
                decoder.load((c.images / v.name).string(),
                             v.camera.intrinsics_as<PinholeIntrinsics>());
            Scores camera{};
            auto result =
                evaluate_view(t,
                              v,
                              mean.corrected ? blends[i] : std::nullopt,
                              image,
                              target,
                              &camera);
            const auto& scores = result.scores;
            mean.psnr += scores.psnr;
            mean.ssim += scores.ssim;
            mean.raw_psnr += scores.raw_psnr;
            mean.raw_ssim += scores.raw_ssim;
            metrics << step << ',' << v.id << ',' << scores.psnr << ','
                    << scores.ssim << ',' << result.edge_mse << ','
                    << camera.psnr << ',' << camera.ssim;
            if (mean.corrected)
                metrics << ',' << scores.psnr << ',' << scores.ssim << ','
                        << scores.raw_psnr << ',' << scores.raw_ssim;
            metrics << '\n';
            if (export_images) {
                std::ofstream f(dir / (std::to_string(v.id) + ".rgb"),
                                std::ios::binary);
                auto cpu = image.contiguous().cpu();
                f << cpu.size(2) << ' ' << cpu.size(1) << '\n';
                f.write(reinterpret_cast<const char*>(cpu.data_ptr<float>()),
                        cpu.numel() * 4);
                f.close();
                ZT_CHECK(f.good(), "cannot write evaluation image");
                if (keep_preview && i == 0 && step == c.steps) {
                    result.rgb = std::move(cpu);
                    preview = std::move(result);
                }
            }
        }
        mean.psnr /= held;
        mean.ssim /= held;
        mean.raw_psnr /= held;
        mean.raw_ssim /= held;
        metrics.flush();
        curve << step << ',' << elapsed << ',' << evaluation.cloud.size() << ','
              << t.capacity() << ',' << fps;
        if (mean.corrected)
            curve << ',' << mean.psnr << ',' << mean.ssim << ','
                  << mean.raw_psnr << ',' << mean.raw_ssim;
        curve << std::endl;
        ZT_CHECK(curve && metrics, "cannot write benchmark metrics");
        return mean;
    }
};

float camera_extent(const std::vector<ColmapTrainingView>& views, size_t held) {
    std::vector<std::array<float, 3>> centers;
    std::array<float, 3> average{};
    for (auto view = views.begin() + static_cast<ptrdiff_t>(held);
         view != views.end();
         ++view) {
        const auto rotation = pose_rotation_matrix(view->camera.pose());
        const auto& t = view->camera.pose().translation;
        std::array<float, 3> center{};
        for (std::size_t axis = 0; axis < center.size(); ++axis) {
            center[axis] = -(rotation[axis] * t[0] + rotation[3 + axis] * t[1] +
                             rotation[6 + axis] * t[2]);
            average[axis] +=
                center[axis] / static_cast<float>((views.size() - held));
        }
        centers.push_back(center);
    }
    float extent = 0.0F;
    for (const auto& center : centers) {
        extent = std::max(extent,
                          std::hypot(center[0] - average[0],
                                     center[1] - average[1],
                                     center[2] - average[2]));
    }
    return 1.1F * extent;
}

}  // namespace

ColmapTrainingResult train_colmap(const ColmapTrainingConfig& config,
                                  const ColmapTrainingHooks& hooks,
                                  bool evaluate_holdout) {
    ZT_CHECK(config.steps > 0, "steps must be a positive integer");
    ZT_CHECK(config.device.is_cuda(), "COLMAP training requires CUDA");
    const zt::CUDAScopedDevice scoped(config.device);
    const bool prefetch =
        detail::jpeg_prefetch_enabled(std::getenv("ZSPLAT_JPEG_PREFETCH"));
    JpegCache cache(jpeg_cache_limit(std::getenv("ZSPLAT_JPEG_CACHE_MIB")));
    auto scene = load_colmap_sparse(
        {(config.scene / "sparse/0").string(), config.images.string()});
    ZT_CHECK(scene.images.size() >= 2, "need training and held-out views");
    std::sort(scene.images.begin(),
              scene.images.end(),
              [](const Image& a, const Image& b) { return a.id < b.id; });
    std::vector<ColmapTrainingView> views;
    views.reserve(scene.images.size());
    for (const auto& image : scene.images)
        views.push_back(
            {image.id, image.name, camera_for(scene, image), image.camera_id});

    std::optional<Trainer> restored;
    if (!config.checkpoint.empty())
        restored.emplace(Trainer::load_checkpoint(config.checkpoint.string(),
                                                  config.device));
    size_t held = 1;
    std::vector<int64_t> ids;
    if (config.benchmark ||
        (restored && !restored->options().benchmark_ids.empty())) {
        std::sort(views.begin(), views.end(), [](const auto& a, const auto& b) {
            return a.name < b.name;
        });
        for (const auto& view : views) {
            ZT_CHECK(view.name.find_first_of("\t\n\r") == std::string::npos,
                     "invalid benchmark filename");
            ids.push_back(view.id);
        }
        ZT_CHECK(!restored || ids == restored->options().benchmark_ids,
                 "checkpoint benchmark split mismatch");
        std::vector<ColmapTrainingView> ordered;
        for (bool test : {true, false})
            for (size_t i = 0; i < views.size(); ++i)
                if ((i % 8 == 0) == test) ordered.push_back(views[i]);
        held = (views.size() + 7) / 8;
        views.swap(ordered);
    }
    const auto stopped = [&] {
        return hooks.stop_requested && hooks.stop_requested();
    };
    if (stopped()) return {};
    const auto camera_radius = camera_extent(views, held);
    auto extent = camera_radius > 0.F ? camera_radius : 1.F;
    if (config.preset == "mrnf" &&
        (config.density_policy.empty() || config.density_policy == "mrnf"))
        extent = mrnf_scene_extent(scene.points, extent);
    auto settings = resolve_training(config, extent, camera_radius);
    ZT_CHECK(config.checkpoint.empty() ||
                 (config.mip_variance == 0 && !config.smooth_3d &&
                  !config.stop_the_pop_binning.has_value()),
             "resume uses the checkpoint raster settings");
    settings.benchmark_ids = std::move(ids);
    if (settings.adaptive_mrnf()) settings.training_views = views.size() - held;
    if (config.stop_the_pop_binning.has_value())
        settings.render.stop_the_pop_binning = *config.stop_the_pop_binning;
    settings.render.mip_variance = config.mip_variance;
    if (config.smooth_3d) {
        for (size_t i = held; i < views.size(); ++i)
            settings.smoothing_views.push_back(views[i].camera);
    }
    const auto initialize =
        settings.use_mrnf_updates() ? init_mrnf_from_points : init_from_points;
    auto trainer = config.checkpoint.empty()
                       ? Trainer(upload(initialize(scene.points,
                                                   3,
                                                   settings.init_scale,
                                                   settings.init_opacity),
                                        config.device),
                                 settings)
                       : std::move(*restored);
    if (trainer.options().exposure_mode == ExposureMode::Correction &&
        config.checkpoint.empty()) {
        std::vector<int64_t> images, cameras;
        for (size_t i = held; i < views.size(); ++i) {
            images.push_back(views[i].id);
            cameras.push_back(views[i].camera_id);
        }
        trainer.register_exposure_views(images, cameras, views.size());
    }
    ZT_CHECK(config.steps <=
                 std::numeric_limits<uint64_t>::max() - trainer.iteration(),
             "training iteration would overflow");
    if (stopped()) return {};
    ZT_CHECK(
        !trainer.options().total_steps ||
            config.steps <= trainer.options().total_steps - trainer.iteration(),
        "requested steps exceed remaining training plan");
    trainer.set_refine_budget(static_cast<uint64_t>(config.refine_mib) << 20);
    if (hooks.ready) hooks.ready(views, scene.points.xyz, trainer);

    std::filesystem::create_directories(config.output);
    detail::JpegDecoder decoder(
        cache, config.device, prefetch && config.steps > 1);
    const auto checkpoint = (config.output / "training.ckpt").string();
    Benchmark bench;
    if (config.benchmark) {
        trainer.trace_refine(true);
        bench.start(config.output, views, held, trainer);
        synchronize();
    }
    auto started = Clock::now();
    for (uint64_t i = 0; i < config.steps; ++i) {
        if (stopped()) return {};
        const auto& view =
            views[held + trainer.sample_view(views.size() - held)];
        auto target =
            decoder.load((config.images / view.name).string(),
                         view.camera.intrinsics_as<PinholeIntrinsics>());
        // Evaluation uses the same decoder for held-out views. Do not
        // leave a speculative training target pending across that boundary.
        const auto step = trainer.iteration() + 1;
        const bool evaluate =
            config.benchmark &&
            (step % 1000 == 0 || step == settings.grow_until ||
             step == settings.densify_until || step == config.steps);
        if (decoder.enabled() && !evaluate && i + 1 < config.steps) {
            const auto next = trainer.sample_view(views.size() - held, 1);
            const auto& upcoming = views[held + next];
            decoder.prefetch(
                (config.images / upcoming.name).string(),
                upcoming.camera.intrinsics_as<PinholeIntrinsics>());
        }
        const auto result =
            trainer.step(view.camera, target, view.id, view.camera_id);
        // Rendering the holdouts and saving snapshots no longer need the
        // training target. Its RGB block can serve the first evaluation.
        target = {};
        if (hooks.step) hooks.step(result, view.id, trainer);
        if (config.benchmark) {
            if (result.memory.row_bytes)
                bench.trace(result, settings.multi_mcmc());
            if (evaluate) {
                synchronize();
                auto now = Clock::now();
                const auto scores = bench.evaluate(
                    config,
                    trainer,
                    views,
                    held,
                    decoder,
                    std::chrono::duration<double>(now - started).count(),
                    evaluate_holdout);
                if (hooks.evaluated) hooks.evaluated(scores);
                started += Clock::now() - now;
            }
        }
        if (i != config.steps - 1 && result.iteration % 1000 == 0)
            trainer.save_checkpoint(checkpoint);
    }
    ZT_CHECK(cudaStreamSynchronize(zt::cuda::GetStream()) == cudaSuccess,
             "training synchronization failed");
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - started;
    const auto rate = static_cast<double>(config.steps) / elapsed.count();
    ZT_LOG_INFO("JPEG cache: {} hits, {} misses, {} evictions, {} bytes",
                cache.hits(),
                cache.misses(),
                cache.evictions(),
                cache.used_bytes());

    if (stopped()) return {};
    if (hooks.finished) hooks.finished(trainer);
    if (stopped()) return {};
    trainer.save_checkpoint(checkpoint);
    save_gaussian_ply((config.output / "model.ply").string(),
                      TrainingEvaluation::host_cloud(trainer));
    if (config.benchmark) return {true, std::move(bench.preview), rate};
    const bool corrected = TrainingEvaluation::uses_correction(trainer);
    if (!evaluate_holdout && !(hooks.evaluated && corrected))
        return {true, {}, rate};

    const auto& holdout = views.front();
    std::optional<FrameBlend> blend;
    if (corrected) blend = nearest_frames(trainer, views, held).front();
    auto image = TrainingEvaluation::prepare(trainer).render(holdout.camera);
    const auto target =
        decoder.load((config.images / holdout.name).string(),
                     holdout.camera.intrinsics_as<PinholeIntrinsics>());
    auto result = evaluate_view(trainer, holdout, blend, image, target);
    if (hooks.evaluated) hooks.evaluated(result.scores);
    if (!evaluate_holdout) return {true, {}, rate};
    result.rgb = image.cpu();
    return {true, std::move(result), rate};
}

}  // namespace zsplat
