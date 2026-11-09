#include <iostream>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/PinholeCamera.h"

int main() {
    zsplat::PinholeIntrinsics intrinsics;
    intrinsics.width = 640;
    intrinsics.height = 480;
    intrinsics.fx = 400.0F;
    intrinsics.fy = 320.0F;
    intrinsics.cx = 300.0F;
    intrinsics.cy = 200.0F;
    zsplat::CameraPose pose;  // Identity rotation, t = (-1, 0, 0).
    pose.translation = {-1.0F, 0.0F, 0.0F};
    const zsplat::PinholeCamera camera(intrinsics, pose);

    std::vector<float> world_values = {2.0F, 1.0F, 4.0F};
    const zt::Tensor world = zt::from_blob(world_values.data(), {1, 3}).clone();
    const zt::Tensor pixels = camera.project(world);

    std::cout << "world (2, 1, 4) -> pixel (" << pixels.data_ptr<float>()[0]
              << ", " << pixels.data_ptr<float>()[1] << ")\n";
    return 0;
}
