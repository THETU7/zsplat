#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "zsplat/Colmap.h"
#include "zsplat/Init.h"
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

void write_ppm(const zt::Tensor& image, const std::string& path) {
    const int64_t height = image.size(1);
    const int64_t width = image.size(2);
    const int64_t plane = width * height;
    const float* rgb = image.data_ptr<float>();
    std::ofstream output(path, std::ios::binary);
    output << "P6\n" << width << ' ' << height << "\n255\n";
    std::vector<unsigned char> row(static_cast<size_t>(3 * width));
    for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float value = rgb[c * plane + y * width + x];
                row[3 * x + c] = static_cast<unsigned char>(std::lround(
                    255.0F * std::fmin(1.0F, std::fmax(0.0F, value))));
            }
        }
        output.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(row.size()));
    }
    output.close();
    if (!output) {
        throw std::runtime_error("could not write " + path);
    }
}

void render_scene(const std::string& scene_dir, const char* image_arg) {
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
    const zsplat::GaussianCloud host = zsplat::init_from_points(scene.points);
    const zt::Device cuda(zt::kCUDA);
    const zsplat::GaussianCloud cloud(host.means().to(cuda),
                                      host.log_scales().to(cuda),
                                      host.rotations().to(cuda),
                                      host.opacity_logits().to(cuda),
                                      host.sh_dc().to(cuda),
                                      host.sh_rest().to(cuda),
                                      host.sh_degree());
    zsplat::RenderContext context;
    zt::Tensor image;
    const auto start = std::chrono::steady_clock::now();
    zsplat::render(cloud, camera, {}, context, image);
    const zt::Tensor host_image = image.cpu();
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start);
    const std::string path = "render_" + std::to_string(view->id) + ".ppm";
    write_ppm(host_image, path);
    std::cout << path << " (" << context.camera.width << 'x'
              << context.camera.height << "), " << context.point_list.numel()
              << " tile instances, " << elapsed.count()
              << " ms including image readback\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "usage: zsplat_render_check <scene> [image_id]\n";
        return 1;
    }
    int status = 0;
    try {
        render_scene(scene_path(argv[1]), argc == 3 ? argv[2] : nullptr);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        status = 1;
    }
    zt::Tensor::ShutdownMemoryPool();
    return status;
}
