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

void compare_tile_binning(const zsplat::GaussianCloud& cloud,
                          const zsplat::PinholeCamera& camera) {
    constexpr int warmups = 3;
    constexpr int trials = 11;
    std::array<std::array<double, trials>, 2> timings{};
    std::array<zsplat::RenderContext, 2> contexts;
    std::array<zt::Tensor, 2> images;
    std::array<zsplat::RenderOptions, 2> options;
    options[0].tight_tile_culling = false;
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
    const auto reference = images[0].cpu();
    const auto tight = images[1].cpu();
    float max_error = 0.0F;
    for (int64_t i = 0; i < reference.numel(); ++i) {
        const float error = std::abs(reference.data_ptr<float>()[i] -
                                     tight.data_ptr<float>()[i]);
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
              << "reference: " << reference_tiles << " tile instances, "
              << reference_ms << " ms\n"
              << "tight:     " << tight_tiles << " tile instances, " << tight_ms
              << " ms\n"
              << "max RGB difference: " << std::defaultfloat << max_error
              << '\n';
}

void render_scene(const std::string& scene_dir,
                  const char* image_arg,
                  const char* ply_path,
                  bool compare_tiles) {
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
    if (compare_tiles) {
        std::cout << "COLMAP image " << view->id << '\n';
        compare_tile_binning(cloud, camera);
        return;
    }
    zsplat::RenderContext context;
    zt::Tensor image;
    const auto start = std::chrono::steady_clock::now();
    zsplat::render(cloud, camera, {}, context, image);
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
                     " [--compare-tiles] [--ply path]\n";
        return 1;
    }
    try {
        const char* image_arg = nullptr;
        const char* ply_path = nullptr;
        bool compare_tiles = false;
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--compare-tiles" && !compare_tiles) {
                compare_tiles = true;
            } else if (arg == "--ply" && ply_path == nullptr && i + 1 < argc) {
                ply_path = argv[++i];
            } else if (image_arg == nullptr && arg.substr(0, 2) != "--") {
                image_arg = argv[i];
            } else {
                throw std::runtime_error("unexpected argument " +
                                         std::string(arg));
            }
        }
        render_scene(scene_path(argv[1]), image_arg, ply_path, compare_tiles);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
