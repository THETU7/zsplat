#include <algorithm>

#include "density/Density.h"

namespace zsplat {
int64_t igs_target(const TrainingOptions& o,
                   int64_t initial,
                   uint64_t iteration) {
    initial = std::min(initial, o.max_gaussians);
    const auto interval = o.densify_interval;
    if (!interval || !o.grow_until || !iteration) return initial;
    const auto before = o.densify_from ? (o.densify_from - 1) / interval : 0;
    const auto last = (o.grow_until - 1) / interval;
    const auto current = std::min(iteration / interval, last);
    if (current <= before) return initial;
    // LichtFeld skips the first entry of the concave quadratic. Count
    // actual events here because zsplat's growth deadline is exclusive.
    const auto d = static_cast<int64_t>(last - before + 1);
    const auto k = static_cast<int64_t>(current - before + 1);
    // floor(delta * k * (2d-k) / d²). Split the first product into
    // quotient and remainder to keep all intermediates within int64.
    const auto x = (o.max_gaussians - initial) * k;
    const auto y = 2 * d - k;
    return initial + ((x / d) * y + (x % d) * y / d) / d;
}

void density::configure_igs(TrainingOptions& o) {
    o.density_policy = DensityPolicy::Igs;
    o.igs_budget = true;
    o.reset_opacity = .1F;
    o.max_gaussians = 4000000;
    o.init_opacity = .1F;
    o.sh_dc_lr = .005F;
    o.log_scales_lr = .02F;
    o.means_lr_end = o.means_lr * .1F;
    o.log_scales_lr_end = .002F;
    o.rotations_lr = .0015F;
    o.opacity_reset_interval = 3000;
    o.densify_interval = 500;
}
}  // namespace zsplat
