#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Stream.h"

#include "Ppm.h"
#include "zsplat/Colmap.h"
#include "zsplat/Init.h"
#include "zsplat/Ply.h"
#include "zsplat/Raster.h"

namespace {

std::string scene_path(const std::string& scene) {
    // Accept a local scene path as well as a name under ZSPLAT_DATA_ROOT.
    if (std::ifstream(scene + "/sparse/0/cameras.bin")) {
        return scene;
    }
    if (const char* root = std::getenv("ZSPLAT_DATA_ROOT")) {
        return std::string(root) + "/" + scene;
    }
    std::ifstream config(".env.local");
    const std::string key = "ZSPLAT_DATA_ROOT";
    for (std::string line; std::getline(config, line);) {
        const auto equals = line.find('=');
        const auto begin = line.find_first_not_of(" \t");
        if (equals == std::string::npos || begin == std::string::npos ||
            line.compare(begin, key.size(), key) != 0 ||
            line.find_first_not_of(" \t", begin + key.size()) != equals) {
            continue;
        }
        const auto first = line.find_first_not_of(" \t\r", equals + 1);
        if (first != std::string::npos) {
            return line.substr(first,
                               line.find_last_not_of(" \t\r") - first + 1) +
                   "/" + scene;
        }
    }
    throw std::runtime_error("pass a scene path or set ZSPLAT_DATA_ROOT");
}

enum class Comparison { None, TileCoverage, TileSort, StopThePop, Backward };

void report_gradient_errors(const zsplat::RenderGradients& reference,
                            const zsplat::RenderGradients& candidate) {
    const auto report = [](const char* name,
                           const zt::Tensor& expected,
                           const zt::Tensor& actual) {
        if (expected.numel() == 0) {
            return;
        }
        const auto baseline = expected.cpu();
        const auto result = actual.cpu();
        double squared_error = 0;
        double squared_norm = 0;
        for (int64_t i = 0; i < baseline.numel(); ++i) {
            const double value = baseline.data_ptr<float>()[i];
            const double delta = result.data_ptr<float>()[i] - value;
            squared_error += delta * delta;
            squared_norm += value * value;
        }
        if (!std::isfinite(squared_error)) {
            throw std::runtime_error("non-finite gradient");
        }
        std::cout << "  " << name << " L2 error " << std::sqrt(squared_error)
                  << ", relative "
                  << std::sqrt(squared_error / std::max(squared_norm, 1e-30))
                  << '\n';
    };
    report("means", reference.means, candidate.means);
    report("log_scales", reference.log_scales, candidate.log_scales);
    report("rotations", reference.rotations, candidate.rotations);
    report(
        "opacity_logits", reference.opacity_logits, candidate.opacity_logits);
    report("sh_dc", reference.sh_dc, candidate.sh_dc);
    report("sh_rest", reference.sh_rest, candidate.sh_rest);
    report("means2D", reference.means2D, candidate.means2D);
}

void compare_backward(const zsplat::GaussianCloud& cloud,
                      const zsplat::PinholeCamera& camera) {
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(cloud, camera, {}, context, image);
    const auto stream = zt::cuda::GetStream();
    ZT_CUDA_CHECK(cudaStreamSynchronize(stream));
    constexpr int warmups = 3;
    constexpr int trials = 11;
    constexpr std::array names{"pixel", "warp", "split", "warp+split"};
    std::array<std::array<double, trials>, names.size()> timings{};
    std::array<zsplat::RenderGradients, names.size()> gradients;
    for (int trial = 0; trial < warmups + trials; ++trial) {
        for (size_t pass = 0; pass < names.size(); ++pass) {
            const auto mode = (trial + pass) % names.size();
            context.options.warp_reduce_gradients = (mode & 1) != 0;
            context.options.split_backward_tiles = (mode & 2) != 0;
            // Use the derivative of 0.5 * sum(image^2) for every mode.
            const auto start = std::chrono::steady_clock::now();
            zsplat::raster_backward(context, image, gradients[mode]);
            ZT_CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start);
            if (trial >= warmups) {
                timings[mode][trial - warmups] = elapsed.count();
            }
        }
    }
    std::cout << context.camera.width << 'x' << context.camera.height << ", "
              << cloud.size() << " Gaussians, median of " << trials
              << " backward passes\n";
    for (size_t mode = 0; mode < names.size(); ++mode) {
        auto& times = timings[mode];
        std::sort(times.begin(), times.end());
        std::cout << names[mode] << ": " << times[trials / 2] << " ms\n";
        if (mode != 0) {
            report_gradient_errors(gradients[0], gradients[mode]);
        }
    }
}

void compare_tiles(const zsplat::GaussianCloud& cloud,
                   const zsplat::PinholeCamera& camera,
                   Comparison comparison) {
    constexpr int warmups = 3;
    constexpr int trials = 11;
    std::array<std::array<double, trials>, 2> timings{};
    std::array<zsplat::RenderContext, 2> contexts;
    std::array<zt::Tensor, 2> images;
    std::array<zsplat::RenderOptions, 2> options;
    const bool compare_sort = comparison == Comparison::TileSort;
    const bool compare_binning = comparison == Comparison::StopThePop;
    options[0].tight_tile_culling = compare_sort || compare_binning;
    options[0].two_stage_tile_sort = compare_binning;
    options[1].two_stage_tile_sort = compare_sort || compare_binning;
    options[0].stop_the_pop_binning = false;
    options[1].stop_the_pop_binning = compare_binning;
    const auto stream = zt::cuda::GetStream();
    ZT_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int trial = 0; trial < warmups + trials; ++trial) {
        for (int pass = 0; pass < 2; ++pass) {
            const int mode = (trial + pass) % 2;
            const auto start = std::chrono::steady_clock::now();
            zsplat::render(
                cloud, camera, options[mode], contexts[mode], images[mode]);
            ZT_CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start);
            if (trial >= warmups) {
                timings[mode][trial - warmups] = elapsed.count();
            }
        }
    }
    for (auto& samples : timings) {
        std::sort(samples.begin(), samples.end());
    }
    if (compare_sort) {
        const auto expected = contexts[0].point_list.cpu();
        const auto actual = contexts[1].point_list.cpu();
        const auto expected_ranges = contexts[0].tile_ranges.cpu();
        const auto actual_ranges = contexts[1].tile_ranges.cpu();
        if (expected.numel() != actual.numel() ||
            (expected.numel() > 0 &&
             !std::equal(expected.data_ptr<int>(),
                         expected.data_ptr<int>() + expected.numel(),
                         actual.data_ptr<int>())) ||
            !std::equal(
                expected_ranges.data_ptr<int>(),
                expected_ranges.data_ptr<int>() + expected_ranges.numel(),
                actual_ranges.data_ptr<int>())) {
            throw std::runtime_error("tile ranges or Gaussian order differ");
        }
    }
    const auto reference = images[0].cpu();
    const auto candidate = images[1].cpu();
    float max_error = 0.0F;
    for (int64_t i = 0; i < reference.numel(); ++i) {
        const float error = std::abs(reference.data_ptr<float>()[i] -
                                     candidate.data_ptr<float>()[i]);
        if (!std::isfinite(error)) {
            throw std::runtime_error(
                "render comparison produced non-finite pixels");
        }
        max_error = std::max(max_error, error);
    }
    const auto& intrinsics = camera.intrinsics();
    const auto reference_tiles = contexts[0].point_list.numel();
    const auto tight_tiles = contexts[1].point_list.numel();
    const auto reference_ms = timings[0][trials / 2];
    const auto tight_ms = timings[1][trials / 2];
    std::cout << intrinsics.width << 'x' << intrinsics.height << ", "
              << cloud.size() << " Gaussians, median of " << trials
              << " synchronized forward passes per mode (no RGB readback)\n"
              << std::fixed << std::setprecision(3)
              << (compare_binning ? "tight:     "
                  : compare_sort  ? "packed:    "
                                  : "reference: ")
              << reference_tiles << " tile instances, " << reference_ms
              << " ms\n"
              << (compare_binning ? "balanced:  "
                  : compare_sort  ? "two-stage: "
                                  : "tight:     ")
              << tight_tiles << " tile instances, " << tight_ms << " ms\n"
              << "max RGB difference: " << std::defaultfloat << max_error
              << '\n';
    if (compare_binning && (max_error != 0 || tight_tiles > reference_tiles))
        throw std::runtime_error(
            "balanced binning changed pixels or increased the instance count");
}

void render_scene(const std::string& scene_dir,
                  const char* image_arg,
                  const char* ply_path,
                  Comparison comparison,
                  float mip_variance) {
    const zsplat::Scene scene =
        zsplat::load_colmap_sparse({scene_dir + "/sparse/0", ""});
    if (scene.images.empty()) {
        throw std::runtime_error("scene has no registered images");
    }
    const zsplat::Image* view =
        &*std::min_element(scene.images.begin(),
                           scene.images.end(),
                           [](const zsplat::Image& a, const zsplat::Image& b) {
                               return a.id < b.id;
                           });
    if (image_arg != nullptr) {
        const std::string arg = image_arg;
        size_t consumed = 0;
        const int64_t image_id = std::stoll(arg, &consumed);
        if (consumed != arg.size()) {
            throw std::runtime_error("invalid image ID " + arg);
        }
        view = scene.image(image_id);
        if (view == nullptr) {
            throw std::runtime_error("unknown image ID " + arg);
        }
    }
    const zsplat::PinholeCamera camera =
        zsplat::pinhole_camera_for(scene, *view);
    const auto host = ply_path == nullptr
                          ? zsplat::init_from_points(scene.points)
                          : zsplat::load_gaussian_ply(ply_path);
    const zt::Device cuda(zt::kCUDA);
    const zsplat::GaussianCloud cloud(host.means().to(cuda),
                                      host.log_scales().to(cuda),
                                      host.rotations().to(cuda),
                                      host.opacity_logits().to(cuda),
                                      host.sh_dc().to(cuda),
                                      host.sh_rest().to(cuda),
                                      host.sh_degree());
    if (comparison != Comparison::None) {
        std::cout << "COLMAP image " << view->id << '\n';
        if (comparison == Comparison::Backward) {
            compare_backward(cloud, camera);
        } else {
            compare_tiles(cloud, camera, comparison);
        }
        return;
    }
    zsplat::RenderContext context;
    zt::Tensor image;
    const auto start = std::chrono::steady_clock::now();
    zsplat::RenderOptions options;
    options.mip_variance = mip_variance;
    zsplat::render(cloud, camera, options, context, image);
    const zt::Tensor host_image = image.cpu();
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start);
    const std::string path = "render_" + std::to_string(view->id) + ".ppm";
    zsplat_example::write_ppm(host_image, path);
    std::cout << path << " (" << context.camera.width << 'x'
              << context.camera.height << "), " << context.point_list.numel()
              << " tile instances, " << elapsed.count()
              << " ms including image readback\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: zsplat_render_check <scene> [image_id]"
                     " [--compare-tiles | --compare-sort | --compare-backward "
                     "| --compare-binning] "
                     "[--ply path] [--mip-variance pixels_squared]\n";
        return 1;
    }
    try {
        const char* image_arg = nullptr;
        const char* ply_path = nullptr;
        float mip = 0;
        auto comparison = Comparison::None;
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--compare-tiles" && comparison == Comparison::None) {
                comparison = Comparison::TileCoverage;
            } else if (arg == "--compare-sort" &&
                       comparison == Comparison::None) {
                comparison = Comparison::TileSort;
            } else if (arg == "--compare-binning" &&
                       comparison == Comparison::None) {
                comparison = Comparison::StopThePop;
            } else if (arg == "--compare-backward" &&
                       comparison == Comparison::None) {
                comparison = Comparison::Backward;
            } else if (arg == "--mip-variance" && i + 1 < argc) {
                const std::string value = argv[++i];
                size_t end = 0;
                mip = std::stof(value, &end);
                if (end != value.size())
                    throw std::invalid_argument("invalid Mip variance");
            } else if (arg == "--ply" && ply_path == nullptr && i + 1 < argc) {
                ply_path = argv[++i];
            } else if (image_arg == nullptr && arg.substr(0, 2) != "--") {
                image_arg = argv[i];
            } else {
                throw std::runtime_error("unexpected argument " +
                                         std::string(arg));
            }
        }
        if (comparison != Comparison::None && mip != 0)
            throw std::invalid_argument(
                "comparison benchmarks use the original filter");
        render_scene(scene_path(argv[1]), image_arg, ply_path, comparison, mip);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
