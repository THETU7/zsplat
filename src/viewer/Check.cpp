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

template<typename Intrinsics>
void compare_pixel(const std::vector<float>& rgb,
                   const Intrinsics& camera,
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
    const Camera camera(kCamera, {});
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
    display.depth_colormap = DepthColormap::Gray;
    display.depth_min = 1;
    display.depth_max = 3;
    display.depth_median = false;
    // Weights 1/2, 1/4, 1/8 at depths 2, 2, 3: E[z] = 15/7.
    // A 3:1 range exercises the mixed logarithmic and linear mapping.
    constexpr float t = 0.39194871F;
    const auto expected = render_mode();
    compare_pixel(expected, kCamera, 31, 17, {t, t, t});
    compare_pixel(expected, kCamera, 94, 62, options.background);
    display.depth_median = true;
    constexpr float gray = 0.49821009F;
    compare_pixel(render_mode(), kCamera, 31, 17, {gray, gray, gray});
    display.depth_min = 1.5F;
    display.depth_max = 2.5F;
    display.depth_colormap = DepthColormap::Turbo;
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
    display.depth_colormap = DepthColormap::Gray;
    const auto automatic = render_mode();
    compare_pixel(automatic, kCamera, 31, 17, {1, 1, 1});
    compare_pixel(automatic, kCamera, 76, 17, {0, 0, 0});
    display.depth_colormap = DepthColormap::Palette;
    auto palette = render_mode();
    compare_pixel(palette, kCamera, 31, 17, {0.985F, 0.43F, 0.125F});
    compare_pixel(palette, kCamera, 76, 17, {0.05F, 0.04F, 0.15F});
    display.depth_colormap = DepthColormap::Gray;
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

    // Exactly halfway through the coverage ramp. A 100:1 range maps
    // depth 2 to logarithmic midpoint, so the foreground gray is 0.5.
    display.depth_auto = false;
    display.depth_median = false;
    display.depth_min = 0.2F;
    display.depth_max = 20;
    near.opacity_logit = std::log(0.37F / 0.63F);
    raster.set_cloud(make_cloud({near}));
    raster.prepare(camera, options, display);
    auto mixed = options.background;
    for (auto& channel : mixed) channel = 0.5F * (channel + 0.5F);
    compare_pixel(raster.read_rgb(), kCamera, 31, 17, mixed);

    // Include the terminating contribution in both expected-depth sums,
    // even though color and coverage terminate before applying it.
    near.opacity_logit = far.opacity_logit = 12;
    far.mean[0] = 0;
    display.depth_min = 1.9F;
    display.depth_max = 2.1F;
    raster.set_cloud(make_cloud({near, far}));
    constexpr float saturated = 0.49250774F;
    compare_pixel(
        render_mode(), kCamera, 31, 17, {saturated, saturated, saturated});

    // The off-axis point has smaller Z but larger radial distance.
    near.mean[0] = 0.8F;
    near.scale[0] = 1.4F;
    far.mean[2] = 2.1F;
    display.depth_median = true;
    raster.set_cloud(make_cloud({near, far}));
    raster.prepare(camera, options, display);
    compare_pixel(raster.read_rgb(), kCamera, 31, 17, {0, 0, 0});
    if (raster.read_depth(31, 17) != 2.1F)
        throw std::runtime_error("Incorrect radial depth ordering");

    // Large projected variances must be bounded before the raw determinant
    // overflows. A thin second axis must retain its blur after the cap.
    for (float y_scale : {1e20F, 1e-4F}) {
        near.mean[0] = 0;
        near.scale = {1e20F, y_scale, 1};
        raster.set_cloud(make_cloud({near}));
        raster.prepare(camera, options, display);
        compare_pixel(raster.read_rgb(), kCamera, 31, 17, {0.5F, 0.5F, 0.5F});
        if (raster.read_depth(31, 17) != 2)
            throw std::runtime_error("Invalid depth after covariance cap");
    }
}

void check_normals(GaussianRaster& raster,
                   const RenderOptions& options,
                   const Camera& camera) {
    const bool ortho = camera.model() == CameraModel::Orthographic;
    DisplaySettings display;
    display.mode = RenderMode::Normal;
    // Keep support below a pixel to isolate the central-difference stencil.
    auto patch = options;
    patch.mip_variance = 1e-6F;
    auto render_patch = [&](bool occluded, float logit) {
        std::vector<Point> points;
        for (int y = -5; y <= 5; ++y)
            for (int x = -5; x <= 5; ++x) {
                const float u = static_cast<float>(x) / kCamera.fx;
                const float v = static_cast<float>(y) / kCamera.fy;
                const float plane_z =
                    ortho ? 2.F + 0.5F * u : 2.F / (1.F - 0.5F * u);
                const float z = occluded ? (x <= 0 ? 2.F : 4.F) : plane_z;
                points.push_back({{ortho ? u : u * z, ortho ? v : v * z, z},
                                  {0.001F, 0.001F, 0.001F},
                                  {1, 0, 0, 0},
                                  {0, 0, 0},
                                  logit});
            }
        raster.set_cloud(make_cloud(points));
        raster.prepare(camera, patch, display);
        return raster.read_rgb();
    };

    // Z = 2 + X/2, facing the viewer. Verify the principal point and
    // an off-center pixel to catch incorrect perspective reconstruction.
    // Opacity below 0.5 has valid expected depth but no median hit.
    const auto tilted = render_patch(false, -1);
    const std::array<float, 3> expected{0.7236068F, 0.5F, 0.9472136F};
    compare_pixel(tilted, kCamera, 31, 17, expected);
    compare_pixel(tilted, kCamera, 34, 19, expected);
    compare_pixel(tilted, kCamera, 94, 62, options.background);

    if (raster.read_depth(31, 17) != 0)
        throw std::runtime_error("Expected depth leaked into picking");
    compare_pixel(render_patch(false, -5), kCamera, 31, 17, options.background);

    // Reject discontinuities and incomplete stencils on either side.
    const auto step = render_patch(true, 9);
    compare_pixel(step, kCamera, 30, 17, {0.5F, 0.5F, 1});
    compare_pixel(step, kCamera, 31, 17, options.background);
    compare_pixel(step, kCamera, 32, 17, options.background);
    compare_pixel(step, kCamera, 33, 17, {0.5F, 0.5F, 1});
    compare_pixel(step, kCamera, 36, 17, options.background);
    if (raster.read_depth(31, 17) != 2 || raster.read_depth(32, 17) != 4)
        throw std::runtime_error("Normal display changed the pick depths");
}

void check_orthographic(GaussianRaster& raster, const RenderOptions& options) {
    constexpr OrthographicIntrinsics k{95, 63, 32, 16, 31.5F, 17.5F};
    const Camera camera(k, {});
    // The two lobes have equal projected size and SH color despite their
    // different depths and off-axis positions. A pixel step of (4,2)
    // spans one standard deviation in each axis before dilation.
    Point a{{1, 0.5F, 2}, {0.125F, 0.125F, 1}, {1, 0, 0, 0}, {0, 0, 0}, 0};
    a.rest[3] = 1;
    auto b = a;
    b.mean = {-0.5F, 0, 9};
    raster.set_cloud(make_cloud({a, b}));
    raster.prepare(camera, options);
    const auto rgb = raster.read_rgb();
    const float alpha = 0.5F * std::exp(-0.5F * (16.F / 16.3F + 4.F / 4.3F));
    auto expected = options.background;
    for (auto& channel : expected) channel *= 1.F - alpha;
    expected[0] += alpha * kSh1;
    compare_pixel(rgb, k, 67, 27, expected);
    compare_pixel(rgb, k, 19, 19, expected);
    if (raster.read_depth(63, 25) != 2 || raster.read_depth(15, 17) != 9)
        throw std::runtime_error("Incorrect orthographic pick depth");

    // A farther off-axis center lies in front along +Z. Surface sorting
    // must honor the parallel rays instead of ranking by radial distance.
    a.scale = {2, 2, 1};
    a.opacity_logit = b.opacity_logit = 9;
    b.mean = {0, 0, 2.1F};
    raster.set_cloud(make_cloud({b, a}));
    DisplaySettings display;
    display.mode = RenderMode::Depth;
    display.depth_colormap = DepthColormap::Gray;
    display.depth_min = 1.9F;
    display.depth_max = 2.1F;
    raster.prepare(camera, options, display);
    compare_pixel(raster.read_rgb(), k, 31, 17, {0.5F, 0.5F, 0.5F});
    if (raster.read_depth(31, 17) != 2)
        throw std::runtime_error("Incorrect orthographic depth ordering");
}

void check_opencv_boundary(GaussianRaster& raster,
                           const RenderOptions& options) {
    const auto check = [&](const OpenCVIntrinsics& k,
                           float x,
                           uint32_t u,
                           uint32_t v,
                           bool complete_stencil = true) {
        const Camera camera(k, {});
        const Point point{
            {x, 0, 1}, {0.02F, 0.02F, 0.02F}, {1, 0, 0, 0}, {1, 0, 0}, 4};
        raster.set_cloud(make_cloud({point}));
        DisplaySettings display;
        display.depth_colormap = DepthColormap::Gray;
        display.depth_min = 0.9F;
        display.depth_max = 1.1F;
        for (auto mode : {RenderMode::Rgb,
                          RenderMode::Alpha,
                          RenderMode::Depth,
                          RenderMode::Normal}) {
            display.mode = mode;
            raster.prepare(camera, options, display);
            const auto pixels = raster.read_rgb();
            const auto index = v * static_cast<size_t>(k.width) + u;
            if (raster.read_depth(u, v) != 1)
                throw std::runtime_error(
                    "OpenCV boundary ray lost visible splat");
            if (mode == RenderMode::Depth) {
                compare_pixel(pixels, k, u, v, {0.5F, 0.5F, 0.5F});
            } else if (mode == RenderMode::Normal) {
                const std::array<float, 3> normal{0.5F, 0.5F, 1.F};
                compare_pixel(pixels,
                              k,
                              u,
                              v,
                              complete_stencil ? normal : options.background);
            } else if (!(pixels[index] > 0.97F)) {
                throw std::runtime_error("Missing OpenCV boundary coverage");
            }
        }
    };
    // A full Newton step overshoots the radial fold even at the center
    // of the splat. Tangential terms also require inversion for projection.
    check({640, 200, 200, 200, 320.2328F, 100.5F, {.5F, -.2F}}, 1.2F, 633, 100);
    check({640, 200, 200, 200, 320.2328F, 100.212F, {.5F, -.2F}, {.001F, 0}},
          1.2F,
          633,
          100);
    // Monotone radial polynomial with a nearly stationary point at r=1.
    const OpenCVIntrinsics radial{
        95, 63, 61.75F, 61.75F, 5, 31.5F, {-0.6666F, 0.2F}};
    check(radial, 1.63F, 69, 31);
    // A tangential lens can have no inverse at the clamped coordinate.
    // At width 100 the right neighbor is also outside the lens domain:
    // normals require a full stencil, whereas picking only needs the center.
    check({100, 100, 40, 200, 50.5F, 5.5F, {}, {0.4F, 0}}, 1, 90, 85, false);
    check({400, 100, 160, 200, 200.5F, 5.5F, {}, {0.4F, 0}}, 1, 360, 85);

    // Falling back to the unbounded off-screen ray would reintroduce
    // the near-plane color wash for the same radial calibration.
    raster.set_cloud(make_cloud(
        {{{2, 0, 0.25F}, {0.02F, 0.03F, 0.4F}, {1, 0, 0, 0}, {1, 0, 0}, 6}}));
    raster.prepare(Camera(radial, {}), options);
    compare_pixel(raster.read_rgb(), radial, 47, 31, options.background);
}

void check_opencv_closeup(GaussianRaster& raster,
                          const RenderOptions& options) {
    // The red Gaussian lies far outside the frame, just beyond the near
    // plane. Its depth variance used to expand it over the green target.
    const Point outside{
        {2, 0, 0.25F}, {0.02F, 0.03F, 0.4F}, {1, 0, 0, 0}, {1, 0, 0}, 6};
    const Point target{
        {0, 0, 2}, {0.05F, 0.05F, 0.05F}, {1, 0, 0, 0}, {0, 1, 0}, 2};
    const OpenCVIntrinsics distorted{
        95, 63, 76, 76, 47.5F, 31.5F, {-0.1F, 0.02F}};
    auto plain = distorted;
    plain.radial = {};
    const float alpha = 1 / (1 + std::exp(-2.F));
    for (const auto& k : {distorted, plain}) {
        const Camera camera(k, {});
        raster.set_cloud(make_cloud({outside, target}));
        raster.prepare(camera, options);
        const auto rgb = raster.read_rgb();
        auto center = options.background;
        for (auto& value : center) value *= 1 - alpha;
        center[1] += alpha;
        compare_pixel(rgb, k, 47, 31, center);
        compare_pixel(rgb, k, 94, 31, options.background);
        if (raster.read_depth(47, 31) != 2)
            throw std::runtime_error("OpenCV foreground obscured target");
        DisplaySettings display;
        display.mode = RenderMode::Alpha;
        raster.prepare(camera, options, display);
        compare_pixel(raster.read_rgb(), k, 47, 31, {alpha, alpha, alpha});

        // A center just outside the right edge must still contribute its
        // tail, without moving the peak onto the edge of the frame.
        Point edge = target;
        edge.mean = camera.unproject_pixel(96.5F, 31.5F, 2);
        raster.set_cloud(make_cloud({edge}));
        raster.prepare(camera, options, display);
        const auto coverage = raster.read_rgb();
        const auto right = coverage[31 * 95 + 94];
        if (!(right > 0.2F && right < 0.8F))
            throw std::runtime_error("Incorrect OpenCV edge coverage");
    }

    // An off-axis lens should approach the pinhole result continuously as
    // the radial coefficient tends to zero, even in the clamped region.
    const PinholeIntrinsics pinhole{95, 63, 76, 76, 5, 31.5F};
    const OpenCVIntrinsics almost{95, 63, 76, 76, 5, 31.5F, {1e-8F}};
    Point elongated = target;
    elongated.mean = {1.1F, 0, 1};
    elongated.scale = {0.01F, 0.02F, 0.1F};
    raster.set_cloud(make_cloud({elongated}));
    raster.prepare(Camera(pinhole, {}), options);
    const auto reference = raster.read_rgb();
    raster.prepare(Camera(almost, {}), options);
    const auto image = raster.read_rgb();
    for (size_t i = 0; i < image.size(); ++i) {
        if (!(std::abs(image[i] - reference[i]) < 1e-4F))
            throw std::runtime_error("Off-axis OpenCV differs from pinhole");
    }
}

void check_lenses(GaussianRaster& raster, const RenderOptions& options) {
    check_opencv_closeup(raster, options);
    check_opencv_boundary(raster, options);
    constexpr std::array<float, 4> radial{0.02F, 0.003F, 0, 0};
    constexpr std::array<float, 2> tangent{0.012F, -0.015F};
    const FisheyeIntrinsics fish{95, 63, 18, 17, 31.5F, 17.5F, radial};
    const ThinPrismFisheyeIntrinsics prism{
        95, 63, 18, 17, 31.5F, 17.5F, radial, tangent, {0.028F, -0.021F}};
    const OpenCVIntrinsics opencv{
        95, 63, 45, 52, 31.5F, 17.5F, radial, tangent};
    const EquirectangularIntrinsics panorama{95, 63};
    DisplaySettings display;
    display.mode = RenderMode::Alpha;
    for (const Camera& camera : {Camera(fish, {}),
                                 Camera(prism, {}),
                                 Camera(opencv, {}),
                                 Camera(panorama, {})}) {
        // This pixel is behind the camera for the two fisheye lenses.
        Point point{camera.unproject_pixel(70.5F, 28.5F, 2),
                    {0.16F, 0.11F, 0.09F},
                    {1, 0, 0, 0},
                    {1, 1, 1},
                    2};
        raster.set_cloud(make_cloud({point}));
        raster.prepare(camera, options, display);
        const auto alpha = raster.read_rgb();
        const float peak = 1 / (1 + std::exp(-2.F));
        compare_pixel(alpha, kCamera, 70, 28, {peak, peak, peak});
        if (!(std::abs(raster.read_depth(70, 28) - 2) <= 1e-5F))
            throw std::runtime_error("Incorrect nonlinear camera depth");

        // Compare the projected ellipse against a finite-difference CPU
        // Jacobian. The sample is offset one pixel along both axes.
        float xx = 0.3F, yy = 0.3F, xy = 0;
        constexpr float h = 0.004F;
        for (size_t i = 0; i < 3; ++i) {
            auto a = point.mean, b = point.mean;
            a[i] += h;
            b[i] -= h;
            const auto u = camera.project_point(a), v = camera.project_point(b);
            const float dx = (u[0] - v[0]) * point.scale[i] / (2 * h);
            const float dy = (u[1] - v[1]) * point.scale[i] / (2 * h);
            xx += dx * dx;
            yy += dy * dy;
            xy += dx * dy;
        }
        const float expected =
            peak * std::exp(-0.5F * (xx + yy - 2 * xy) / (xx * yy - xy * xy));
        if (!(std::abs(alpha[29 * 95 + 71] - expected) < 0.001F))
            throw std::runtime_error("Incorrect projected lens covariance");
    }

    // A folded radial polynomial maps this point back to the principal
    // point unless the renderer rejects the invalid branch.
    const OpenCVIntrinsics folded{95, 63, 45, 52, 31.5F, 17.5F, {-0.25F}};
    raster.set_cloud(make_cloud(
        {{{2, 0, 1}, {0.1F, 0.1F, 0.1F}, {1, 0, 0, 0}, {1, 1, 1}, 2}}));
    raster.prepare(Camera(folded, {}), options, display);
    compare_pixel(raster.read_rgb(), folded, 31, 17, {0, 0, 0});

    const OpenCVIntrinsics mixed{
        95, 63, 45, 52, 31.5F, 17.5F, {1}, {0, -2.F / 3}};
    raster.set_cloud(make_cloud(
        {{{1.1F, 0, 1}, {0.1F, 0.1F, 0.1F}, {1, 0, 0, 0}, {1, 1, 1}, 2}}));
    raster.prepare(Camera(mixed, {}), options, display);
    compare_pixel(raster.read_rgb(), mixed, 31, 17, {0, 0, 0});

    // The final tile is incomplete. The seam must render a single image
    // on each side even when the ellipse covers more than a full turn.
    const Camera camera(panorama, {});
    Point seam{{0, 0, -2}, {0.3F, 0.3F, 0.3F}, {1, 0, 0, 0}, {1, 1, 1}, 2};
    for (float scale : {0.3F, 10.F}) {
        seam.scale[0] = scale;
        raster.set_cloud(make_cloud({seam}));
        raster.prepare(camera, options, display);
        const auto alpha = raster.read_rgb();
        float sigma = scale * 95.F / (4 * 3.14159265F);
        float value =
            std::exp(-0.125F / (sigma * sigma + 0.3F)) / (1 + std::exp(-2.F));
        for (size_t x : {0U, 94U})
            compare_pixel(alpha, panorama, x, 31, {value, value, value});
    }
    display.mode = RenderMode::Normal;
    raster.prepare(camera, options, display);
    const auto normals = raster.read_rgb();
    const auto ray = camera.unproject_pixel(0.5F, 31.5F, 1);
    compare_pixel(normals,
                  panorama,
                  0,
                  31,
                  {0.5F - 0.5F * ray[0], 0.5F, 0.5F + 0.5F * ray[2]});

    // The tilted major axis runs through the opposite meridian four
    // pixels above/below the center. Both sides must retain coverage.
    seam.scale = {6, 0.1F, 0.3F};
    seam.rotation = {1, 0, 0, -0.0315F};
    display.mode = RenderMode::Alpha;
    raster.set_cloud(make_cloud({seam}));
    raster.prepare(camera, options, display);
    const auto tilted = raster.read_rgb();
    for (size_t y : {27U, 35U})
        for (size_t x : {46U, 47U, 48U})
            if (!(tilted[y * 95 + x] > 0.35F && tilted[y * 95 + x] < 0.65F))
                throw std::runtime_error("Tilted panorama ellipse seam");
}

void check_vulkan(GaussianRaster& raster, const RenderOptions& options) {
    check_lenses(raster, options);
    check_orthographic(raster, options);
    check_normals(
        raster,
        options,
        Camera(OrthographicIntrinsics{95, 63, 71, 57, 31.5F, 17.5F}, {}));
    check_normals(raster, options, Camera(kCamera, {}));
    check_display_modes(raster, options);
    const Camera camera(kCamera, {});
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
    raster.prepare(Camera(resized, {}), options);
    compare_pixel(raster.read_rgb(), resized, 189, 125, options.background);
    std::cout << "Vulkan pixel checks passed\n";
}

#ifdef ZSPLAT_VIEWER_CHECK_CUDA
void compare_cuda(GaussianRaster& raster,
                  const GaussianCloud& cpu,
                  const Camera& camera,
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
        compare_cuda(raster, cloud, Camera(kCamera, {}), options);
        auto mip = options;
        mip.mip_variance = 0.1F;
        compare_cuda(raster, cloud, Camera(kCamera, {}), mip);
        const PinholeIntrinsics resized{
            119, 79, 88.94F, 71.48F, 39.46F, 21.94F};
        const CameraPose pose{{0.99F, 0.07F, 0.02F, 0.06F},
                              {0.1F, -0.1F, 0.2F}};
        compare_cuda(raster, cloud, Camera(resized, pose), options);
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
    const auto camera = camera_for(scene, *image);
    constexpr int64_t max_extent = 1024;
    const int64_t largest = std::max(camera.width(), camera.height());
    const int64_t width =
        largest <= max_extent
            ? camera.width()
            : std::max<int64_t>(1, camera.width() * max_extent / largest);
    const int64_t height =
        largest <= max_extent
            ? camera.height()
            : std::max<int64_t>(1, camera.height() * max_extent / largest);
    compare_cuda(raster, cloud, camera.resized(width, height), options);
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
