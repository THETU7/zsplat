#include <iostream>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/GaussianCloud.h"

int main() {
    auto means = zt::zeros({1, 3});
    auto log_scales = zt::zeros({1, 3});
    auto rotations = zt::zeros({1, 4});
    rotations[0][0].fill_(1.0F);  // Identity quaternion (w, x, y, z).
    auto opacity_logits = zt::zeros({1, 1});
    auto sh_dc = zt::zeros({1, 3});
    zsplat::GaussianCloud cloud(
        means, log_scales, rotations, opacity_logits, sh_dc);
    std::cout << "Gaussians: " << cloud.size()
              << ", device: " << cloud.means().device().string() << '\n';
}
