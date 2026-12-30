#pragma once

#include <cstdint>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/TensorFactories.h"

#include <cub/device/device_radix_sort.cuh>

namespace zsplat::kernel::cuda {
template<typename Key>
void stable_radix_sort(const zt::TensorOptions& options,
                       const Key* keys,
                       Key* sorted_keys,
                       const int* points,
                       int* sorted_points,
                       int count,
                       int end_bit,
                       cudaStream_t stream,
                       void* workspace = nullptr,
                       size_t available = 0) {
    size_t bytes = 0;
    ZT_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  bytes,
                                                  keys,
                                                  sorted_keys,
                                                  points,
                                                  sorted_points,
                                                  count,
                                                  0,
                                                  end_bit,
                                                  stream));
    zt::Tensor scratch;
    if (!workspace || bytes > available) {
        scratch =
            zt::empty({static_cast<int64_t>(bytes)}, options.dtype(zt::kByte));
        workspace = scratch.data_ptr();
    }
    ZT_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(workspace,
                                                  bytes,
                                                  keys,
                                                  sorted_keys,
                                                  points,
                                                  sorted_points,
                                                  count,
                                                  0,
                                                  end_bit,
                                                  stream));
}

}  // namespace zsplat::kernel::cuda
