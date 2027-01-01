#include <iostream>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/Raster.h"

int main() {
    const auto options = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto mean = zt::zeros({1, 3}, options);
    mean[0][2].fill_(2.0F);
    auto rotation = zt::zeros({1, 4}, options);
    rotation[0][0].fill_(1.0F);
    zsplat::GaussianCloud cloud(mean,
                                zt::zeros({1, 3}, options),
                                rotation,
                                zt::zeros({1, 1}, options),
                                zt::zeros({1, 3}, options),
                                zt::zeros({1, 0, 3}, options),
                                0);
    const zsplat::PinholeCamera camera({65, 49, 50, 50, 32.5F, 24.5F}, {});
    zsplat::RenderRequest request;
    request.profile = zsplat::RasterProfile::ViewerGeometry;
    request.near_plane = 0.1F;
    request.far_plane = 100000.0F;
    request.rgb = request.alpha = true;
    request.accumulated_depth = request.expected_depth = true;
    request.median_depth = request.depth_normal = true;
    const auto maps = zsplat::render_outputs(cloud, camera, {}, request);
    zsplat::DepthDisplayOptions display;
    display.auto_range = true;
    const auto depth_rgb =
        zsplat::visualize_depth(maps.median_depth, maps.alpha, display);
    const auto normal_rgb = zsplat::visualize_normals(maps.depth_normal);
    // The zero opacity logit gives alpha 0.5 at the projected center.
    std::cout << "Center red " << maps.rgb[0][24][32].item<float>()
              << ", alpha " << maps.alpha[0][24][32].item<float>()
              << ", accumulated depth "
              << maps.accumulated_depth[0][24][32].item<float>()
              << ", expected depth "
              << maps.expected_depth[0][24][32].item<float>()
              << ", median depth " << maps.median_depth[0][24][32].item<float>()
              << ", normal Z " << maps.depth_normal[2][24][32].item<float>()
              << ", depth red " << depth_rgb[0][24][32].item<float>()
              << ", normal blue " << normal_rgb[2][24][32].item<float>()
              << '\n';
}
