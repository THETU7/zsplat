#include "ColmapTraining.h"

#include <nvjpeg.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>

#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "JpegCache.h"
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
    explicit JpegDecoder(JpegCache& cache) : cache_(cache) {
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
        const auto bytes = cache_.load(path);

        int components = 0;
        nvjpegChromaSubsampling_t subsampling{};
        std::array<int, NVJPEG_MAX_COMPONENT> widths{};
        std::array<int, NVJPEG_MAX_COMPONENT> heights{};
        check_jpeg(nvjpegGetImageInfo(handle_.get(),
                                      bytes->data(),
                                      bytes->size(),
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
                                bytes->data(),
                                bytes->size(),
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
    JpegCache& cache_;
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

float camera_extent(const std::vector<ColmapTrainingView>& views) {
    std::vector<std::array<float, 3>> centers;
    std::array<float, 3> average{};
    for (auto view = views.begin() + 1; view != views.end(); ++view) {
        const auto rotation = pose_rotation_matrix(view->camera.pose());
        const auto& t = view->camera.pose().translation;
        std::array<float, 3> center{};
        for (std::size_t axis = 0; axis < center.size(); ++axis) {
            center[axis] = -(rotation[axis] * t[0] + rotation[3 + axis] * t[1] +
                             rotation[6 + axis] * t[2]);
            average[axis] +=
                center[axis] / static_cast<float>((views.size() - 1));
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
            {image.id, image.name, pinhole_camera_for(scene, image)});

    const auto stopped = [&] {
        return hooks.stop_requested && hooks.stop_requested();
    };
    if (stopped()) return {};
    auto settings = resolve_training(config, camera_extent(views));
    ZT_CHECK(config.checkpoint.empty() ||
                 (config.mip_variance == 0 && !config.smooth_3d &&
                  !config.stop_the_pop_binning.has_value()),
             "resume uses the checkpoint raster settings");
    if (settings.adaptive_mrnf()) settings.training_views = views.size() - 1;
    if (config.stop_the_pop_binning.has_value())
        settings.render.stop_the_pop_binning = *config.stop_the_pop_binning;
    settings.render.mip_variance = config.mip_variance;
    if (config.smooth_3d) {
        for (size_t i = 1; i < views.size(); ++i)
            settings.smoothing_views.push_back(views[i].camera);
    }
    auto trainer = config.checkpoint.empty()
                       ? Trainer(upload(init_from_points(scene.points,
                                                         3,
                                                         settings.init_scale,
                                                         settings.init_opacity),
                                        config.device),
                                 settings)
                       : Trainer::load_checkpoint(config.checkpoint.string(),
                                                  config.device);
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
    JpegDecoder decoder(cache);
    const auto checkpoint = (config.output / "training.ckpt").string();
    const auto started = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < config.steps; ++i) {
        if (stopped()) return {};
        const auto& view = views[1 + trainer.sample_view(views.size() - 1)];
        const auto target = decoder.load((config.images / view.name).string(),
                                         view.camera.intrinsics(),
                                         config.device);
        const auto result = trainer.step(view.camera, target, view.id);
        if (hooks.step) hooks.step(result, view.id, trainer);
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
    save_gaussian_ply((config.output / "model.ply").string(), trainer.cloud());
    if (!evaluate_holdout) return {true, {}, rate};

    const auto& holdout = views.front();
    const auto image = render_view(
        trainer.active_cloud(), holdout.camera, trainer.options().render);
    const auto target = decoder.load((config.images / holdout.name).string(),
                                     holdout.camera.intrinsics(),
                                     config.device);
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
    return {true, HoldoutResult{holdout.id, psnr, edge_mse, image.cpu()}, rate};
}

}  // namespace zsplat
