#include "density/Density.h"

namespace zsplat {
void density::configure_mcmc(TrainingOptions& o) {
    o.density_policy = DensityPolicy::Mcmc;
    o.mcmc_sampling = McmcSampling::Error;
    o.position_noise = true;
    o.densify_until = 25000;
}
}  // namespace zsplat
