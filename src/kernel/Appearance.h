#pragma once
#include <array>

#include "ztensor/zt/Tensor.h"

#include "common/AdamStep.h"

namespace zsplat::kernel {
// Independent [3,N] frame, camera and optional grid buffers. Row zero holds
// the parameters; the two moment rows are used only by the optimizer.
using AppearanceBuffers = std::array<zt::Tensor, 3>;
#ifdef BUILD_CUDA_MODULE
void appearance_cuda(const zt::Tensor& input,
                     const zt::Tensor& target,
                     const AppearanceBuffers& params,
                     bool combined,
                     zt::Tensor& data,
                     zt::Tensor& adjoint,
                     bool correction = false);

struct CorrectionStep {
    int frame, camera, views;
    common::AdamStep global, grid;
    float decay1, decay2;
};
zt::Tensor correction_adam_cuda(const AppearanceBuffers& params,
                                AppearanceBuffers& next,
                                const CorrectionStep& step,
                                const zt::Tensor& adjoint,
                                const zt::Tensor& loss);

// Returns [photometric loss, regularization, pre-update gain] on device.
zt::Tensor appearance_adam_cuda(const AppearanceBuffers& params,
                                AppearanceBuffers& next,
                                const std::array<common::AdamStep, 3>& steps,
                                bool combined,
                                const zt::Tensor& adjoint,
                                const zt::Tensor& loss);
#endif
}  // namespace zsplat::kernel
