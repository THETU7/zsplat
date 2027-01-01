#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <QImage>
#include <string>
#include <vector>

#include "GaussianRaster.h"
#include "zsplat/Ply.h"

namespace zsplat::viewer {
namespace {

PinholeCamera read_camera(const char* path) {
    std::ifstream input(path);
    PinholeIntrinsics k;
    CameraPose pose;
    input >> k.width >> k.height >> k.fx >> k.fy >> k.cx >> k.cy;
    for (auto& value : pose.rotation_wxyz) input >> value;
    for (auto& value : pose.translation) input >> value;
    ZT_CHECK(input && (input >> std::ws).eof(),
             "Expected width height fx fy cx cy qw qx qy qz tx ty tz in {}",
             path);
    return PinholeCamera(k, pose);
}

GaussianCloud to_cuda(const GaussianCloud& cpu) {
    const zt::Device device(zt::kCUDA);
    return GaussianCloud(cpu.means().to(device),
                         cpu.log_scales().to(device),
                         cpu.rotations().to(device),
                         cpu.opacity_logits().to(device),
                         cpu.sh_dc().to(device),
                         cpu.sh_rest().to(device),
                         cpu.sh_degree());
}

void save_png(const zt::Tensor& rgb, const std::string& path) {
    const auto host = rgb.to(zt::Device(zt::kCPU));
    const auto* data = host.data_ptr<float>();
    const auto plane = host.size(1) * host.size(2);
    QImage image(static_cast<int>(host.size(2)),
                 static_cast<int>(host.size(1)),
                 QImage::Format_RGB888);
    ZT_CHECK(!image.isNull(), "Cannot allocate image for {}", path);
    for (int y = 0; y < image.height(); ++y) {
        auto* row = image.scanLine(y);
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                const float v = data[c * plane + y * image.width() + x];
                ZT_CHECK(std::isfinite(v), "Non-finite RGB in {}", path);
                *row++ = static_cast<uchar>(
                    std::lround(255.0F * std::clamp(v, 0.0F, 1.0F)));
            }
        }
    }
    ZT_CHECK(image.save(QString::fromStdString(path)), "Cannot save {}", path);
}

struct Errors {
    size_t mismatch = 0, common = 0;
    double total = 0, maximum = 0;

    bool valid(bool a, bool b) {
        mismatch += a != b;
        return a && b;
    }

    void add(double error) {
        ++common;
        total += error;
        maximum = std::max(maximum, error);
    }

    void depth(float a, float b) {
        ZT_CHECK(std::isfinite(a) && std::isfinite(b) && a >= 0 && b >= 0,
                 "Invalid depth");
        if (valid(a > 0, b > 0)) add(std::abs(a - b));
    }

    bool report(const char* label, double tolerance, double p99 = -1) const {
        ZT_CHECK(common > 0, "No common valid pixels for {}", label);
        const double mean = total / static_cast<double>(common);
        std::cout << label << " mask_diff=" << mismatch << " common=" << common
                  << " mae=" << mean << " max=" << maximum;
        if (p99 >= 0) std::cout << " p99=" << p99;
        std::cout << '\n';
        // Small float differences can flip visibility and median decisions
        // at isolated pixels. Gate on mask agreement and aggregate errors.
        return mismatch <= common / 1000 && mean <= tolerance;
    }
};

bool compare(const GaussianRaster::GeometryFrame& frame,
             const RenderOutputs& maps) {
    const zt::Device cpu(zt::kCPU);
    const auto median = maps.median_depth.to(cpu);
    const auto expected = maps.expected_depth.to(cpu);
    const auto alpha = maps.alpha.to(cpu);
    const auto normals = maps.depth_normal.to(cpu);
    const auto* normal = normals.data_ptr<float>();
    const auto count = frame.expected_depth.size();
    Errors med, exp, angle;
    std::vector<double> degrees;
    degrees.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const float* pixel = frame.pixels.data() + 4 * i;
        med.depth(pixel[3], median.data_ptr<float>()[i]);
        const float opacity = alpha.data_ptr<float>()[i];
        const float z = expected.data_ptr<float>()[i];
        ZT_CHECK(std::isfinite(opacity) && std::isfinite(z),
                 "Non-finite CUDA alpha or expected depth");
        exp.depth(frame.expected_depth[i], opacity >= 0.02F ? z : 0.0F);

        // Invert vksplat_compose.comp's right/up/toward-camera encoding.
        const bool black = pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0;
        double dot = 0, aa = 0, bb = 0;
        for (size_t c = 0; c < 3; ++c) {
            const double a = normal[c * count + i];
            const double b = (2.0 * pixel[c] - 1.0) * (c == 0 ? 1 : -1);
            dot += a * b;
            aa += a * a;
            bb += b * b;
        }
        ZT_CHECK(std::isfinite(aa) && std::isfinite(bb) && bb > 0,
                 "Invalid surface normal");
        if (angle.valid(aa > 0, !black)) {
            const double cosine =
                std::clamp(dot / std::sqrt(aa * bb), -1.0, 1.0);
            degrees.push_back(std::acos(cosine) * (180.0 / std::acos(-1.0)));
            angle.add(degrees.back());
        }
    }
    const bool median_ok = med.report("median_z", 1e-3);
    const bool expected_ok = exp.report("expected_z", 1e-4);
    ZT_CHECK(!degrees.empty(), "No common valid normals");
    auto p99 =
        degrees.end() - 1 - static_cast<std::ptrdiff_t>(degrees.size() / 100);
    std::nth_element(degrees.begin(), p99, degrees.end());
    const bool normal_ok = angle.report("normal_degrees", 0.1, *p99);
    return median_ok && expected_ok && normal_ok && *p99 <= 1.0;
}

void check(const char* model, const char* camera_path, const char* prefix) {
    const auto camera = read_camera(camera_path);
    const auto cloud = load_gaussian_ply(model);
    const RenderOptions options;
    DisplaySettings display;
    display.mode = RenderMode::Normal;
    display.near_plane = 0.1F;
    display.far_plane = 100000.0F;
    display.depth_min = 1;
    display.depth_max = 12;

    GaussianRaster::GeometryFrame frame;
    {
        VulkanContext context;
        GaussianRaster raster(context);
        raster.set_cloud(cloud);
        raster.prepare(camera, options, display);
        frame = raster.read_geometry();
    }

    RenderRequest request;
    request.profile = RasterProfile::ViewerGeometry;
    request.near_plane = display.near_plane;
    request.far_plane = display.far_plane;
    request.alpha = request.expected_depth = true;
    request.median_depth = request.depth_normal = true;
    const auto maps = render_outputs(to_cuda(cloud), camera, options, request);
    const bool ok = compare(frame, maps);
    if (prefix) {
        const std::string base(prefix);
        save_png(visualize_normals(maps.depth_normal), base + "-normal.png");
        DepthDisplayOptions depth;
        depth.depth_min = display.depth_min;
        depth.depth_max = display.depth_max;
        save_png(visualize_depth(maps.median_depth, maps.alpha, depth),
                 base + "-depth.png");
        depth.colormap = DepthPalette::Gray;
        save_png(visualize_depth(maps.median_depth, maps.alpha, depth),
                 base + "-gray.png");
    }
    ZT_CHECK(ok, "CUDA/Vulkan geometry difference exceeds tolerance");
}

}  // namespace
}  // namespace zsplat::viewer

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: zsplat_geometry_check model.ply camera.txt "
                     "[output-prefix]\n";
        return 2;
    }
    try {
        zsplat::viewer::check(argv[1], argv[2], argv[3]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
