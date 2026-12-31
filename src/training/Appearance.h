#pragma once
#include "kernel/Appearance.h"
#include "zsplat/Training.h"
namespace zsplat {
// Stage the update independently until Gaussian training succeeds.
struct Trainer::AppearancePass {
    kernel::AppearanceBuffers params, next;
    std::array<uint64_t, 3> updates{};
    int64_t image_id, camera_id;
    bool combined;
    bool correction;
    int frame = 0, camera = 0, views = 0;
    // Dense PPISP updates include inactive frames. params holds views of
    // only the active rows for the pixel kernels.
    kernel::AppearanceBuffers tables;
    zt::Tensor input, target;
    AppearancePass(const Trainer&,
                   int64_t,
                   int64_t,
                   zt::Tensor&,
                   const zt::Tensor&,
                   TrainingStep&);
    void backward(const TrainingOptions&,
                  zt::Tensor&,
                  const zt::Tensor&,
                  TrainingStep&);
    void commit(Trainer&);
};
}  // namespace zsplat
