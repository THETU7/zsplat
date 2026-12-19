#include <algorithm>
#include <cmath>

#include "density/Density.h"

namespace zsplat {
void density::configure_mrnf(TrainingOptions& o, int64_t cap) {
    o.density_policy = DensityPolicy::Mrnf;
    o.training_views = 1;
    o.max_gaussians = cap ? cap : 5000000;
    double ratio = std::max(1., double(o.max_gaussians) / 1e6);
    o.sh_dc_lr = float(.005 / std::sqrt(ratio));
    o.grow_fraction =
        float(.0758 + .0442 * std::log(std::min(5., ratio)) / std::log(5.));
    o.means_lr = .0000217871F;
    o.means_lr_end = .0000002F;
    o.log_scales_lr = .00828016F;
    o.rotations_lr = .0015F;
    o.late_factor = .3F;
    o.min_opacity = 1.F / 255;
    o.dssim_weight = .22F;
    o.sh_interval = 1;
    o.densify_from = 0;
    o.densify_interval = 163;
    o.grow_until = 27500;
    o.densify_until = 28500;
}
}  // namespace zsplat
