#include <nvjpeg.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "Ppm.h"
#include "zsplat/Colmap.h"
#include "zsplat/Init.h"
#include "zsplat/Ply.h"
#include "zsplat/Training.h"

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
                    const zsplat::PinholeIntrinsics& intrinsics) const {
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

        auto pixels = zt::empty(
            {3, height, width},
            zt::TensorOptions().dtype(zt::kByte).device(zt::Device(zt::kCUDA)));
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

zsplat::GaussianCloud upload(const zsplat::GaussianCloud& cloud) {
    return zsplat::GaussianCloud(cloud.means().cuda(),
                                 cloud.log_scales().cuda(),
                                 cloud.rotations().cuda(),
                                 cloud.opacity_logits().cuda(),
                                 cloud.sh_dc().cuda(),
                                 cloud.sh_rest().cuda(),
                                 cloud.sh_degree());
}

zt::Tensor render_view(const zsplat::GaussianCloud& cloud,
                       const zsplat::PinholeCamera& camera,
                       const zsplat::RenderOptions& options = {}) {
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(cloud, camera, options, context, image);
    return image;
}

uint64_t parse_steps(const std::string& arg) {
    ZT_CHECK(!arg.empty() &&
                 arg.find_first_not_of("0123456789") == std::string::npos,
             "steps must be a positive integer");
    const auto steps = std::stoull(arg);
    ZT_CHECK(steps > 0, "steps must be a positive integer");
    return steps;
}

void train_synthetic(uint64_t steps) {
    const auto options = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto means = zt::zeros({1, 3}, options);
    means.slice(1, 2, 3).fill_(3.0F);
    auto rotations = zt::zeros({1, 4}, options);
    rotations.slice(1, 0, 1).fill_(1.0F);
    const auto scales = zt::full({1, 3}, -1.5F, options);
    const auto opacity = zt::full({1, 1}, 1.0F, options);
    const auto empty = zt::empty({1, 0, 3}, options);
    const zsplat::PinholeCamera camera({24, 20, 22, 22, 12, 10}, {});
    const auto target_dc = zt::full({1, 3}, 0.8F, options);
    const auto target = render_view(
        {means, scales, rotations, opacity, target_dc, empty, 0}, camera);
    const auto initial_dc = zt::full({1, 3}, -0.8F, options);
    zsplat::TrainingOptions settings;
    settings.means_lr = 0;
    settings.log_scales_lr = 0;
    settings.rotations_lr = 0;
    settings.opacity_lr = 0;
    settings.sh_dc_lr = 0.03F;
    settings.dssim_weight = 0;
    settings.densify_interval = 0;
    settings.opacity_reset_interval = 0;
    zsplat::Trainer trainer(
        {means, scales, rotations, opacity, initial_dc, empty, 0}, settings);
    const float first = trainer.step(camera, target).loss;
    for (uint64_t step = 1; step < steps; ++step) {
        trainer.step(camera, target);
    }
    zt::Tensor gradient;
    const float last =
        zsplat::photometric_loss(
            render_view(trainer.active_cloud(), camera), target, 0, gradient)
            .item<float>();
    ZT_CHECK(last < first, "synthetic training loss did not decrease");
    std::cout << "iteration " << trainer.iteration() << ", L1 " << first
              << " -> " << last << '\n';
}

float camera_extent(const std::vector<zsplat::PinholeCamera>& cameras) {
    std::vector<std::array<float, 3>> centers;
    std::array<float, 3> average{};
    for (const auto& camera : cameras) {
        const auto rotation = zsplat::pose_rotation_matrix(camera.pose());
        const auto& t = camera.pose().translation;
        std::array<float, 3> center{};
        for (std::size_t axis = 0; axis < center.size(); ++axis) {
            center[axis] = -(rotation[axis] * t[0] + rotation[3 + axis] * t[1] +
                             rotation[6 + axis] * t[2]);
            average[axis] += center[axis] / static_cast<float>(cameras.size());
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

void train_scene(const std::filesystem::path& scene_dir,
                 const std::filesystem::path& image_dir,
                 const std::filesystem::path& output_dir,
                 uint64_t steps,
                 const std::string& checkpoint) {
    auto scene = zsplat::load_colmap_sparse(
        {(scene_dir / "sparse/0").string(), image_dir.string()});
    ZT_CHECK(scene.images.size() >= 2, "need training and held-out views");
    std::sort(scene.images.begin(),
              scene.images.end(),
              [](const zsplat::Image& a, const zsplat::Image& b) {
                  return a.id < b.id;
              });
    const auto& holdout = scene.images.front();
    std::vector<zsplat::PinholeCamera> cameras;
    for (std::size_t i = 1; i < scene.images.size(); ++i) {
        cameras.push_back(zsplat::pinhole_camera_for(scene, scene.images[i]));
    }
    zsplat::TrainingOptions settings;
    settings.scene_extent = camera_extent(cameras);
    settings.means_lr *= settings.scene_extent;
    auto trainer =
        checkpoint.empty()
            ? zsplat::Trainer(upload(zsplat::init_from_points(scene.points)),
                              settings)
            : zsplat::Trainer::load_checkpoint(checkpoint,
                                               zt::Device(zt::kCUDA));
    std::filesystem::create_directories(output_dir);
    JpegDecoder decoder;
    const auto checkpoint_path = (output_dir / "training.ckpt").string();
    for (uint64_t i = 0; i < steps; ++i) {
        const auto index = trainer.sample_view(cameras.size());
        const auto& view = scene.images[index + 1];
        const auto& camera = cameras[index];
        const auto target =
            decoder.load((image_dir / view.name).string(), camera.intrinsics());
        const auto result = trainer.step(camera, target);
        if (i != steps - 1 && result.iteration % 1000 == 0) {
            trainer.save_checkpoint(checkpoint_path);
        }
        if (i == 0 || i == steps - 1 || result.iteration % 100 == 0) {
            std::cout << "iteration " << result.iteration << ", image "
                      << view.id << ", loss " << result.loss << ", gaussians "
                      << result.gaussians << ", cloned " << result.cloned
                      << ", split " << result.split << ", pruned "
                      << result.pruned << '\n'
                      << std::flush;
        }
    }

    trainer.save_checkpoint(checkpoint_path);
    zsplat::save_gaussian_ply((output_dir / "model.ply").string(),
                              trainer.cloud());
    const auto camera = zsplat::pinhole_camera_for(scene, holdout);
    const auto image =
        render_view(trainer.active_cloud(), camera, trainer.options().render);
    const auto target =
        decoder.load((image_dir / holdout.name).string(), camera.intrinsics());
    const auto diff = image.clamp(zt::Scalar(0.0F), zt::Scalar(1.0F)) - target;
    const float psnr = -10.0F * std::log10((diff * diff).mean().item<float>());
    zsplat_example::write_ppm(image.cpu(),
                              (output_dir / "holdout.ppm").string());
    std::cout << "held-out image " << holdout.id << ", PSNR " << psnr
              << " dB\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && argc <= 3 && std::string(argv[1]) == "synthetic") {
            train_synthetic(argc == 3 ? parse_steps(argv[2]) : 40);
            return 0;
        }
        if ((argc == 6 || argc == 7) && std::string(argv[1]) == "colmap") {
            train_scene(argv[2],
                        argv[3],
                        argv[4],
                        parse_steps(argv[5]),
                        argc == 7 ? argv[6] : "");
            return 0;
        }
        std::cerr << "usage: zsplat_train synthetic [steps]\n"
                  << "       zsplat_train colmap <scene_dir> <image_dir> "
                     "<output_dir> <steps> [checkpoint]\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
    }
    return 1;
}
