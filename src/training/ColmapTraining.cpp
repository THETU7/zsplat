#include "ColmapTraining.h"

#include <nvjpeg.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>

#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "zsplat/Colmap.h"
#include "zsplat/Init.h"
#include "zsplat/Ply.h"

namespace zsplat {
namespace {

void check_jpeg(nvjpegStatus_t status, const std::string& context) {
    ZT_CHECK(status == NVJPEG_STATUS_SUCCESS,
             "nvJPEG failed for {} (status {})",
             context,
             static_cast<int>(status));
}

class JpegDecoder {
public:
    JpegDecoder() {
        nvjpegHandle_t handle = nullptr;
        check_jpeg(nvjpegCreateSimple(&handle), "decoder initialization");
        handle_.reset(handle);
        nvjpegJpegState_t state = nullptr;
        check_jpeg(nvjpegJpegStateCreate(handle, &state), "decoder state");
        state_.reset(state);
    }

    zt::Tensor load(const std::string& path,
                    const PinholeIntrinsics& intrinsics,
                    const zt::Device& device) const {
        std::ifstream file(path, std::ios::binary);
        ZT_CHECK(file.good(), "could not open {}", path);
        const std::vector<unsigned char> bytes(
            (std::istreambuf_iterator<char>(file)),
            std::istreambuf_iterator<char>());
        ZT_CHECK(!bytes.empty() && !file.bad(), "could not read {}", path);

        int components = 0;
        nvjpegChromaSubsampling_t subsampling{};
        std::array<int, NVJPEG_MAX_COMPONENT> widths{};
        std::array<int, NVJPEG_MAX_COMPONENT> heights{};
        check_jpeg(nvjpegGetImageInfo(handle_.get(),
                                      bytes.data(),
                                      bytes.size(),
                                      &components,
                                      &subsampling,
                                      widths.data(),
                                      heights.data()),
                   path);
        const int64_t width = widths[0];
        const int64_t height = heights[0];
        ZT_CHECK(width == intrinsics.width && height == intrinsics.height,
                 "JPEG dimensions do not match the camera for {}",
                 path);

        auto pixels =
            zt::empty({3, height, width},
                      zt::TensorOptions().dtype(zt::kByte).device(device));
        nvjpegImage_t output{};
        for (std::size_t channel = 0; channel < 3; ++channel) {
            output.channel[channel] =
                pixels.data_ptr<uint8_t>() +
                channel * static_cast<std::size_t>(height * width);
            output.pitch[channel] = static_cast<std::size_t>(width);
        }
        const auto stream = zt::cuda::GetStream();
        check_jpeg(nvjpegDecode(handle_.get(),
                                state_.get(),
                                bytes.data(),
                                bytes.size(),
                                NVJPEG_OUTPUT_RGB,
                                &output,
                                stream),
                   path);
        const auto status = cudaStreamSynchronize(stream);
        ZT_CHECK(status == cudaSuccess,
                 "could not decode {}: {}",
                 path,
                 cudaGetErrorString(status));
        return pixels.to(zt::kFloat) / 255.0F;
    }

private:
    std::unique_ptr<nvjpegHandle, decltype(&nvjpegDestroy)> handle_{
        nullptr, nvjpegDestroy};
    std::unique_ptr<nvjpegJpegState, decltype(&nvjpegJpegStateDestroy)> state_{
        nullptr, nvjpegJpegStateDestroy};
};

GaussianCloud upload(const GaussianCloud& cloud, const zt::Device& device) {
    return GaussianCloud(cloud.means().to(device),
                         cloud.log_scales().to(device),
                         cloud.rotations().to(device),
                         cloud.opacity_logits().to(device),
                         cloud.sh_dc().to(device),
                         cloud.sh_rest().to(device),
                         cloud.sh_degree());
}

zt::Tensor render_view(const GaussianCloud& cloud,
                       const PinholeCamera& camera,
                       const RenderOptions& options = {}) {
    RenderContext context;
    zt::Tensor image;
    render(cloud, camera, options, context, image);
    return image;
}

HoldoutResult score(const zt::Tensor& image,
                    const zt::Tensor& target,
                    int64_t id) {
    const auto diff = image.clamp(zt::Scalar(0.0F), zt::Scalar(1.0F)) - target;
    const float psnr = -10.0F * std::log10((diff * diff).mean().item<float>());
    // Fixed target-only edge mask: RGB mean change > 0.1 on either axis.
    auto mask = zt::zeros_like(target[0]);
    for (int dim : {1, 2}) {
        auto n = target.size(dim);
        if (n < 2) continue;
        auto edge = (target.slice(dim, 1, n) - target.slice(dim, 0, n - 1))
                        .abs()
                        .mean({0});
        auto dst = mask.slice(dim - 1, 1, n);
        dst.copy_(dst.maximum(edge));
    }
    mask = (mask > .1F).to(zt::kFloat);
    auto edge_mse =
        ((diff * diff * mask).sum() / (3.F * mask.sum().maximum(1.F)))
            .item<float>();
    return {id, psnr, edge_mse, {}};
}
using Clock = std::chrono::steady_clock;

void synchronize() {
    ZT_CHECK(cudaStreamSynchronize(zt::cuda::GetStream()) == cudaSuccess,
             "benchmark synchronization failed");
}

struct Benchmark {
    std::ofstream curve, rounds, metrics;
    std::vector<int> birth;
    int round = 0;
    std::array<int64_t, 3> counts{};

    void start(const std::filesystem::path& dir,
               const std::vector<ColmapTrainingView>& views,
               size_t held,
               int64_t initial) {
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
        curve << "step,seconds,active,capacity,fps\n";
        rounds << "step,ms,born,eligible,survived,limit\n";
        metrics << "step,id,psnr,ssim,edge_mse\n";
        birth.resize(static_cast<size_t>(initial), -1);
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
    void evaluate(const ColmapTrainingConfig& c,
                  const Trainer& t,
                  const std::vector<ColmapTrainingView>& views,
                  size_t held,
                  const JpegDecoder& decoder,
                  double elapsed) {
        auto cloud = t.active_cloud();
        auto step = t.iteration();
        auto render_at = [&](size_t i) {
            return render_view(cloud, views[i].camera, t.options().render);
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
        for (size_t i = 0; i < held; ++i) {
            auto& v = views[i];
            auto target = decoder.load(
                (c.images / v.name).string(), v.camera.intrinsics(), c.device);
            auto image = render_at(i).clamp(zt::Scalar(0.F), zt::Scalar(1.F));
            zt::Tensor grad;
            float ssim =
                1.F -
                2.F * photometric_loss(image, target, 1.F, grad).item<float>();
            auto scores = score(image, target, v.id);
            metrics << step << ',' << v.id << ',' << scores.psnr << ',' << ssim
                    << ',' << scores.edge_mse << '\n';
            if (export_images) {
                std::ofstream f(dir / (std::to_string(v.id) + ".rgb"),
                                std::ios::binary);
                auto cpu = image.contiguous().cpu();
                f << cpu.size(2) << ' ' << cpu.size(1) << '\n';
                f.write(reinterpret_cast<const char*>(cpu.data_ptr<float>()),
                        cpu.numel() * 4);
                f.close();
                ZT_CHECK(f.good(), "cannot write evaluation image");
            }
        }
        metrics.flush();
        curve << step << ',' << elapsed << ',' << cloud.size() << ','
              << t.capacity() << ',' << fps << std::endl;
        ZT_CHECK(curve && metrics, "cannot write benchmark metrics");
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
    return extent > 0.0F ? 1.1F * extent : 1.0F;
}

}  // namespace

ColmapTrainingResult train_colmap(const ColmapTrainingConfig& config,
                                  const ColmapTrainingHooks& hooks,
                                  bool evaluate_holdout) {
    ZT_CHECK(config.steps > 0, "steps must be a positive integer");
    ZT_CHECK(config.device.is_cuda(), "COLMAP training requires CUDA");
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
            {image.id, image.name, pinhole_camera_for(scene, image)});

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
    auto settings = resolve_training(config, camera_extent(views, held));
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
    auto trainer = config.checkpoint.empty()
                       ? Trainer(upload(init_from_points(scene.points,
                                                         3,
                                                         settings.init_scale,
                                                         settings.init_opacity),
                                        config.device),
                                 settings)
                       : std::move(*restored);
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
    JpegDecoder decoder;
    const auto checkpoint = (config.output / "training.ckpt").string();
    Benchmark bench;
    if (config.benchmark) {
        trainer.trace_refine(true);
        bench.start(config.output, views, held, trainer.active_cloud().size());
        synchronize();
    }
    auto started = Clock::now();
    for (uint64_t i = 0; i < config.steps; ++i) {
        if (stopped()) return {};
        const auto& view =
            views[held + trainer.sample_view(views.size() - held)];
        const auto target = decoder.load((config.images / view.name).string(),
                                         view.camera.intrinsics(),
                                         config.device);
        const auto result = trainer.step(view.camera, target, view.id);
        if (hooks.step) hooks.step(result, view.id, trainer);
        if (config.benchmark) {
            auto step = result.iteration;
            if (result.memory.row_bytes)
                bench.trace(result, settings.multi_mcmc());
            if (step % 1000 == 0 || step == settings.grow_until ||
                step == settings.densify_until || step == config.steps) {
                synchronize();
                auto now = Clock::now();
                bench.evaluate(
                    config,
                    trainer,
                    views,
                    held,
                    decoder,
                    std::chrono::duration<double>(now - started).count());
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

    if (stopped()) return {};
    if (hooks.finished) hooks.finished(trainer);
    if (stopped()) return {};
    trainer.save_checkpoint(checkpoint);
    save_gaussian_ply((config.output / "model.ply").string(), trainer.cloud());
    if (!evaluate_holdout) return {true, {}, rate};

    const auto& holdout = views.front();
    const auto image = render_view(
        trainer.active_cloud(), holdout.camera, trainer.options().render);
    const auto target = decoder.load((config.images / holdout.name).string(),
                                     holdout.camera.intrinsics(),
                                     config.device);
    auto result = score(image, target, holdout.id);
    result.rgb = image.cpu();
    return {true, result, rate};
}

}  // namespace zsplat
