#pragma once

#include "ztensor/zt/cuda/Exception.h"

namespace zsplat::probe {
struct Event {
    cudaEvent_t handle{};
    Event() { ZT_CUDA_CHECK(cudaEventCreate(&handle)); }
    ~Event() { ZT_CUDA_CHECK_SOFT(cudaEventDestroy(handle)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
}  // namespace zsplat::probe
