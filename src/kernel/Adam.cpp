#include "kernel/Adam.h"

namespace zsplat::kernel {

void compact_adam(zt::Tensor& parameter,
                  zt::Tensor& first,
                  zt::Tensor& second,
                  const zt::Tensor& gradient,
                  int active,
                  bool factored,
                  float rate,
                  uint64_t iteration,
                  bool stage,
                  const zt::Tensor* radii) {
#ifdef BUILD_CUDA_MODULE
    if (parameter.device().is_cuda())
        return cuda::compact_adam(parameter,
                                  first,
                                  second,
                                  gradient,
                                  active,
                                  factored,
                                  rate,
                                  iteration,
                                  stage,
                                  radii);
#endif
    ZT_LOG_ERROR("compact_adam: unsupported device {}",
                 parameter.device().string());
}

void adam(zt::Tensor& parameter,
          zt::Tensor& first,
          zt::Tensor& second,
          const zt::Tensor& gradient,
          float rate,
          uint64_t iteration,
          bool stage,
          const zt::Tensor* radii,
          float epsilon) {
#ifdef BUILD_CUDA_MODULE
    if (parameter.device().is_cuda())
        return cuda::adam(parameter,
                          first,
                          second,
                          gradient,
                          rate,
                          iteration,
                          stage,
                          radii,
                          epsilon);
#endif
    ZT_LOG_ERROR("adam: unsupported device {}", parameter.device().string());
}

void adam_sh(zt::Tensor& parameter,
             zt::Tensor& first,
             zt::Tensor& second,
             const zt::Tensor& factors,
             int active,
             float rate,
             uint64_t iteration,
             bool stage,
             const zt::Tensor* radii) {
#ifdef BUILD_CUDA_MODULE
    if (parameter.device().is_cuda())
        return cuda::adam_sh(parameter,
                             first,
                             second,
                             factors,
                             active,
                             rate,
                             iteration,
                             stage,
                             radii);
#endif
    ZT_LOG_ERROR("adam_sh: unsupported device {}", parameter.device().string());
}

}  // namespace zsplat::kernel
