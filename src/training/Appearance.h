#pragma once
#include "zsplat/Training.h"
namespace zsplat {
// Stage only the current image's optimizer state. Cold grids stay in host
// memory and are never shared mutably between independent Trainer copies.
struct Trainer::AppearancePass {
    AppearanceAdam frame, camera, grid;
    int64_t image_id, camera_id;
    bool combined;
    zt::Tensor input, target, params;
    AppearancePass(const Trainer&,
                   int64_t,
                   int64_t,
                   zt::Tensor&,
                   const zt::Tensor&,
                   TrainingStep&);
    void backward(const TrainingOptions&, zt::Tensor&, TrainingStep&);
    void commit(Trainer&);
};
}  // namespace zsplat
