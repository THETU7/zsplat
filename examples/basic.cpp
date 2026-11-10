#include <iostream>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/GaussianCloud.h"

int main() {
    const int sh_degree = 3;
    const int64_t rest = zsplat::sh_rest_count(sh_degree);
    auto means = zt::zeros({1, 3});
    auto log_scales = zt::zeros({1, 3});
    auto rotations = zt::zeros({1, 4});
    rotations[0][0].fill_(1.0F);  // Identity quaternion (w, x, y, z).
    auto opacity_logits = zt::zeros({1, 1});
    auto sh_dc = zt::zeros({1, 3});
    auto sh_rest = zt::zeros({1, rest, 3});  // Higher orders start at zero.
    zsplat::GaussianCloud cloud(means,
                                log_scales,
                                rotations,
                                opacity_logits,
                                sh_dc,
                                sh_rest,
                                sh_degree);
    std::cout << "Gaussians: " << cloud.size()
              << ", sh degree: " << cloud.sh_degree()
              << ", device: " << cloud.means().device().string() << '\n';
}
