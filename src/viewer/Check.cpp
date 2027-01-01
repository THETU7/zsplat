#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "ztensor/zt/TensorFactories.h"

#include "GaussianRaster.h"
#include "zsplat/Colmap.h"
#include "zsplat/Ply.h"

namespace zsplat::viewer {
namespace {

constexpr float kSh0 = 0.28209479177387814F;
constexpr float kSh1 = 0.4886025119029199F;
constexpr float kSh3 = 0.3731763325901154F;
constexpr PinholeIntrinsics kCamera{95, 63, 71, 57, 31.5F, 17.5F};

struct Point {
    std::array<float, 3> mean;
    std::array<float, 3> scale;
    std::array<float, 4> rotation;
    std::array<float, 3> color;
    float opacity_logit;
    std::array<float, 45> rest{};
};

GaussianCloud make_cloud(const std::vector<Point>& points) {
    const auto size = static_cast<int64_t>(points.size());
    auto means = zt::empty({size, 3});
    auto log_scales = zt::empty({size, 3});
    auto rotations = zt::empty({size, 4});
    auto opacity = zt::empty({size, 1});
    auto dc = zt::empty({size, 3});
    auto rest = zt::empty({size, 15, 3});
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& point = points[i];
        std::copy(point.mean.begin(),
                  point.mean.end(),
                  means.data_ptr<float>() + 3 * i);
        std::copy(point.rotation.begin(),
                  point.rotation.end(),
                  rotations.data_ptr<float>() + 4 * i);
        std::copy(point.rest.begin(),
                  point.rest.end(),
                  rest.data_ptr<float>() + 45 * i);
        opacity.data_ptr<float>()[i] = point.opacity_logit;
        for (size_t axis = 0; axis < 3; ++axis) {
            log_scales.data_ptr<float>()[3 * i + axis] =
                std::log(point.scale[axis]);
            dc.data_ptr<float>()[3 * i + axis] =
                (point.color[axis] - 0.5F) / kSh0;
        }
    }
    return GaussianCloud(std::move(means),
                         std::move(log_scales),
                         std::move(rotations),
                         std::move(opacity),
                         std::move(dc),
                         std::move(rest),
                         3);
}

std::vector<Point> sample_points() {
    Point first{
        {0, 0, 2}, {0.16F, 0.24F, 0.12F}, {2, 0, 0, 0}, {0.6F, 0, 0}, 0};
    first.rest[3 * (2 - 1)] = 0.25F;
    first.rest[3 * (12 - 1)] = 0.20F;
    const Point second{
        {0, 0, 2}, {0.19F, 0.10F, 0.20F}, {1, 0, 0, 1}, {0, 1, 0}, 0};
    const Point far{
        {0, 0, 3}, {0.12F, 0.12F, 0.12F}, {1, 0, 0, 0}, {0, 0, 1}, 0};
    const Point culled{{0, 0, 0.1F}, {1, 1, 1}, {1, 0, 0, 0}, {1, 1, 1}, 5};
    // Put the far point first to distinguish depth sorting from source order.
    return {far, first, second, culled};
}

void compare_pixel(const std::vector<float>& rgb,
                   const PinholeIntrinsics& camera,
                   size_t x,
                   size_t y,
                   const std::array<float, 3>& expected) {
    const auto width = static_cast<size_t>(camera.width);
    const auto plane = width * static_cast<size_t>(camera.height);
    for (size_t c = 0; c < 3; ++c) {
        const float actual = rgb[plane * c + width * y + x];
        if (!(std::abs(actual - expected[c]) <= 3e-5F))
            throw std::runtime_error(
                "Unexpected Vulkan RGB at pixel (" + std::to_string(x) + ", " +
                std::to_string(y) + "), channel " + std::to_string(c) +
                ": got " + std::to_string(actual) + ", expected " +
                std::to_string(expected[c]));
    }
}

void check_display_modes(GaussianRaster& raster, const RenderOptions& options) {
    const PinholeCamera camera(kCamera, {});
    DisplaySettings display;
    raster.set_cloud(make_cloud(sample_points()));
    auto render_mode = [&] {
        raster.prepare(camera, options, display);
        auto result = raster.read_rgb();
        if (raster.read_depth(31, 17) != 2 || raster.read_depth(94, 62) != 0)
            throw std::runtime_error("Incorrect median depth readback");
        return result;
    };
    render_mode();
    display.mode = RenderMode::Alpha;
    const auto alpha = render_mode();
    compare_pixel(alpha, kCamera, 31, 17, {0.875F, 0.875F, 0.875F});
    compare_pixel(alpha, kCamera, 94, 62, {0, 0, 0});

    display.mode = RenderMode::Depth;
    display.depth_auto = false;
    display.depth_turbo = false;
    display.depth_min = 1;
    display.depth_max = 3;
    // Weights 1/2, 1/4, 1/8 at depths 2, 2, 3: E[z] = 15/7.
    constexpr float t = 4.F / 7;
    const auto expected = render_mode();
    compare_pixel(expected, kCamera, 31, 17, {t, t, t});
    compare_pixel(expected, kCamera, 94, 62, options.background);
    display.depth_median = true;
    compare_pixel(render_mode(), kCamera, 31, 17, {0.5F, 0.5F, 0.5F});
    display.depth_turbo = true;
    compare_pixel(
        render_mode(), kCamera, 31, 17, {164.F / 255, 252.F / 255, 60.F / 255});

    // Two separate surfaces, both centered on pixel centers. Automatic
    // normalization must ignore the empty background.
    auto far = sample_points().front();
    far.opacity_logit = 4;
    far.mean[0] = 45 * far.mean[2] / kCamera.fx;
    auto near = far;
    near.mean = {0, 0, 2};
    raster.set_cloud(make_cloud({near, far}));
    display.depth_auto = true;
    display.depth_turbo = false;
    const auto automatic = render_mode();
    compare_pixel(automatic, kCamera, 31, 17, {0, 0, 0});
    compare_pixel(automatic, kCamera, 76, 17, {1, 1, 1});
    compare_pixel(automatic, kCamera, 94, 62, options.background);
    if (raster.read_depth(76, 17) != 3)
        throw std::runtime_error("Incorrect far surface depth");

    near.opacity_logit = -1;
    raster.set_cloud(make_cloud({near, far}));
    raster.prepare(camera, options, display);
    const auto flat = raster.read_rgb();
    compare_pixel(flat, kCamera, 31, 17, options.background);
    compare_pixel(flat, kCamera, 76, 17, {0.5F, 0.5F, 0.5F});
    if (raster.read_depth(31, 17) != 0)
        throw std::runtime_error(
            "Picked a translucent surface below threshold");
}

void check_normals(GaussianRaster& raster, const RenderOptions& options) {
    const PinholeCamera camera(kCamera, {});
    DisplaySettings display;
    display.mode = RenderMode::Normal;
    // Project one opaque Gaussian per pixel. With the default footprint
    // variance the center point crosses the median-opacity threshold.
    auto render_patch = [&](bool occluded) {
        std::vector<Point> points;
        for (int y = -5; y <= 5; ++y)
            for (int x = -5; x <= 5; ++x) {
                const float u = static_cast<float>(x) / kCamera.fx;
                const float v = static_cast<float>(y) / kCamera.fy;
                const float z =
                    occluded ? (x <= 0 ? 2.F : 4.F) : 2.F / (1.F - 0.5F * u);
                points.push_back({{u * z, v * z, z},
                                  {0.001F, 0.001F, 0.001F},
                                  {1, 0, 0, 0},
                                  {0, 0, 0},
                                  9});
            }
        raster.set_cloud(make_cloud(points));
        raster.prepare(camera, options, display);
        return raster.read_rgb();
    };

    // Z = 2 + X/2, facing the viewer. Verify the principal point and
    // an off-center pixel to catch incorrect perspective reconstruction.
    const auto tilted = render_patch(false);
    const std::array<float, 3> expected{0.7236068F, 0.5F, 0.9472136F};
    compare_pixel(tilted, kCamera, 31, 17, expected);
    compare_pixel(tilted, kCamera, 34, 19, expected);
    compare_pixel(tilted, kCamera, 94, 62, options.background);

    // The two sides of a depth discontinuity must remain front-facing.
    const auto step = render_patch(true);
    compare_pixel(step, kCamera, 31, 17, {0.5F, 0.5F, 1});
    compare_pixel(step, kCamera, 32, 17, {0.5F, 0.5F, 1});
    if (raster.read_depth(31, 17) != 2 || raster.read_depth(32, 17) != 4)
        throw std::runtime_error("Normal display changed the pick depths");
}

void check_vulkan(GaussianRaster& raster, const RenderOptions& options) {
    check_normals(raster, options);
    check_display_modes(raster, options);
    const PinholeCamera camera(kCamera, {});
    raster.set_cloud(make_cloud({}));
    raster.prepare(camera, options);
    compare_pixel(raster.read_rgb(), kCamera, 31, 17, options.background);

    const auto points = sample_points();
    const std::array<float, 3> center = {
        0.5F * (0.6F + kSh1 * 0.25F + 2 * kSh3 * 0.20F) +
            0.125F * options.background[0],
        0.25F + 0.125F * options.background[1],
        0.125F + 0.125F * options.background[2]};
    raster.set_cloud(make_cloud(points));
    raster.prepare(camera, options);
    const auto rgb = raster.read_rgb();
    compare_pixel(rgb, kCamera, 31, 17, center);
    compare_pixel(rgb, kCamera, 94, 62, options.background);

    // Overlapping splats elsewhere in the image force bin growth and
    // a multi-workgroup sort while preserving the center pixel.
    auto dense = points;
    Point elsewhere = points.front();
    for (int i = 0; i < 8192; ++i) {
        const float depth = 1.5F + static_cast<float>(i % 31) * 0.1F;
        elsewhere.mean = {0.6F * depth, 0.42F * depth, depth};
        dense.push_back(elsewhere);
    }
    raster.set_cloud(make_cloud(dense));
    raster.prepare(camera, options);
    compare_pixel(raster.read_rgb(), kCamera, 31, 17, center);

    const PinholeIntrinsics resized{190, 126, 142, 114, 63, 35};
    raster.set_cloud(make_cloud({}));
    raster.prepare(PinholeCamera(resized, {}), options);
    compare_pixel(raster.read_rgb(), resized, 189, 125, options.background);
    std::cout << "Vulkan pixel checks passed\n";
}

#ifdef ZSPLAT_VIEWER_CHECK_CUDA
void compare_cuda(GaussianRaster& raster,
                  const GaussianCloud& cpu,
                  const PinholeCamera& camera,
                  const RenderOptions& options) {
    const zt::Device device(zt::kCUDA);
    const GaussianCloud cuda(cpu.means().to(device),
                             cpu.log_scales().to(device),
                             cpu.rotations().to(device),
                             cpu.opacity_logits().to(device),
                             cpu.sh_dc().to(device),
                             cpu.sh_rest().to(device),
                             cpu.sh_degree());
    RenderContext context;
    zt::Tensor result;
    render(cuda, camera, options, context, result);
    const auto cpu_result = result.to(zt::Device(zt::kCPU));
    const float* reference = cpu_result.data_ptr<float>();

    raster.set_cloud(cpu);
    raster.prepare(camera, options);
    const auto vulkan = raster.read_rgb();
    double squared_sum = 0;
    float peak = 0;
    for (size_t i = 0; i < vulkan.size(); ++i) {
        const float diff = std::abs(vulkan[i] - reference[i]);
        if (!std::isfinite(diff))
            throw std::runtime_error("Non-finite CUDA/Vulkan difference");
        peak = std::max(peak, diff);
        squared_sum += static_cast<double>(diff) * diff;
    }
    const double rmse =
        std::sqrt(squared_sum / static_cast<double>(vulkan.size()));
    std::cout << "CUDA/Vulkan RGB: max abs = " << peak << ", RMSE = " << rmse
              << '\n';
    // Float32 shader differences can change one-sided branch decisions at
    // tile and alpha thresholds. Limit both the peak and the image error.
    if (peak > 5e-3F || rmse > 2e-4)
        throw std::runtime_error("CUDA/Vulkan RGB exceeds tolerance");
}

void check_cuda(GaussianRaster& raster,
                const RenderOptions& options,
                char** args,
                int argc) {
    if (argc == 2) {
        const auto cloud = make_cloud(sample_points());
        compare_cuda(raster, cloud, PinholeCamera(kCamera, {}), options);
        auto mip = options;
        mip.mip_variance = 0.1F;
        compare_cuda(raster, cloud, PinholeCamera(kCamera, {}), mip);
        const PinholeIntrinsics resized{
            119, 79, 88.94F, 71.48F, 39.46F, 21.94F};
        const CameraPose pose{{0.99F, 0.07F, 0.02F, 0.06F},
                              {0.1F, -0.1F, 0.2F}};
        compare_cuda(raster, cloud, PinholeCamera(resized, pose), options);
        return;
    }

    const auto cloud = load_gaussian_ply(args[2]);
    const auto scene = load_colmap_sparse({args[3], {}});
    size_t parsed = 0;
    const std::string id_text = args[4];
    const auto id = std::stoll(id_text, &parsed);
    const auto* image = scene.image(id);
    if (parsed != id_text.size() || !image)
        throw std::runtime_error("Unknown COLMAP image ID");
    const auto camera = pinhole_camera_for(scene, *image);
    auto k = camera.intrinsics();
    constexpr int64_t max_extent = 1024;
    const int64_t largest = std::max(k.width, k.height);
    const int64_t width =
        largest <= max_extent
            ? k.width
            : std::max<int64_t>(1, k.width * max_extent / largest);
    const int64_t height =
        largest <= max_extent
            ? k.height
            : std::max<int64_t>(1, k.height * max_extent / largest);
    const float sx = static_cast<float>(width) / static_cast<float>(k.width);
    const float sy = static_cast<float>(height) / static_cast<float>(k.height);
    compare_cuda(
        raster,
        cloud,
        PinholeCamera(
            {width, height, k.fx * sx, k.fy * sy, k.cx * sx, k.cy * sy},
            camera.pose()),
        options);
}
#endif

}  // namespace
}  // namespace zsplat::viewer

int main(int argc, char** argv) {
    using namespace zsplat::viewer;
    const bool cuda = argc > 1 && std::string(argv[1]) == "--cuda";
    if (argc != 1 && !(cuda && (argc == 2 || argc == 5))) {
        std::cerr << "Usage: zsplat_viewer_check [--cuda [model.ply sparse-dir "
                     "image-id]]\n";
        return 2;
    }
    try {
        VulkanContext context;
        GaussianRaster raster(context);
        zsplat::RenderOptions options;
        options.background = {0.1F, 0.2F, 0.3F};
        check_vulkan(raster, options);
        if (cuda) {
#ifdef ZSPLAT_VIEWER_CHECK_CUDA
            check_cuda(raster, options, argv, argc);
#else
            throw std::runtime_error(
                "Rebuild with BUILD_CUDA_MODULE=ON for CUDA comparison");
#endif
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
