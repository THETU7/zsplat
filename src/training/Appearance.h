#pragma once
#include "ztensor/zt/cuda/Guard.h"

#include "kernel/Appearance.h"
#include "zsplat/Training.h"
namespace zsplat {
// Stage the update independently until Gaussian training succeeds.
struct Trainer::AppearancePass {
#ifdef BUILD_CUDA_MODULE
    // Keep the owning device current until an interrupted transfer has
    // drained, even when the caller uses another device's default stream.
    const zt::CUDAScopedDevice device_guard;
#endif
    kernel::AppearanceBuffers params, next;
    std::array<uint64_t, 3> updates{};
    int64_t image_id, camera_id;
    bool combined;
    bool correction;
    int frame = 0, camera = 0, views = 0;
    // Dense PPISP updates include inactive frames. params holds views of
    // only the active rows for the pixel kernels.
    kernel::AppearanceBuffers tables;
    // Keep the readback source alive until staging drains on errors.
    zt::Tensor input, target, stats;
    std::shared_ptr<GridStaging> staging;
    zt::Tensor evicted;
    void stage_grid(Trainer&);
    AppearancePass(Trainer&,
                   int64_t,
                   int64_t,
                   zt::Tensor&,
                   const zt::Tensor&,
                   TrainingStep&);
    void backward(const TrainingOptions&,
                  zt::Tensor&,
                  const zt::Tensor&,
                  TrainingStep&);
    void finish_stats(TrainingStep&);
    void commit(Trainer&);
};
}  // namespace zsplat
