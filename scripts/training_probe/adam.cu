// Fixed input and equal traffic for all ablations. This measures arithmetic
// overlap with memory traffic, not elapsed time in the fused raster kernels.
#include <iostream>

#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "Event.h"
#include "kernel/common/AdamStep.h"
#include "kernel/cuda/CompactSH.cuh"
#include "raster/RasterInternal.h"

namespace {
using zsplat::kernel::cuda::CompactBuffers;
using zsplat::kernel::cuda::sh_noise;
constexpr int kCount = 500000 * 45;
constexpr int kBlocks = (kCount + 255) / 256;
constexpr int kStep = 4000;
constexpr int kHistory = zsplat::kReplayInterval;
struct History {
    zsplat::kernel::common::AdamStep steps[kHistory];
};

__global__ void initialize(CompactBuffers data) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kCount) return;
    const auto bits = sh_noise(i, 0);
    data.sh[i] = __float2half_rn(int16_t(bits) * 0x1p-19F);
    static_cast<uint8_t*>(data.first)[i] = uint8_t(bits >> 16);
    static_cast<uint8_t*>(data.second)[i] = 64 + (bits >> 26);
}

enum class Stage { Copy, Adam, Round, Pack, Replay };

// Zero-gradient updates as in a deferred replay. Partial stages forward the
// unmodified moment bytes to keep the same 4 B read and 4 B write per cell.
template<Stage Mode>
__global__ void measure(CompactBuffers in,
                        CompactBuffers out,
                        History history) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kCount) return;
    __half value = in.sh[i];
    unsigned a = static_cast<uint8_t*>(in.first)[i];
    unsigned b = static_cast<uint8_t*>(in.second)[i];
    constexpr int count = Mode == Stage::Replay ? kHistory : 1;
    if constexpr (Mode != Stage::Copy) {
#pragma unroll 1
        for (int age = count - 1; age >= 0; --age) {
            float v = CompactBuffers::variance(b);
            float m = CompactBuffers::momentum(a, v);
            const float next = zsplat::kernel::common::adam_update(
                __half2float(value), m, v, 0.F, history.steps[age]);
            const auto noise = sh_noise(i, kStep - age);
            value = Mode == Stage::Adam
                        ? __float2half_rn(next)
                        : CompactBuffers::round_parameter(next, noise);
            if constexpr (Mode == Stage::Pack || Mode == Stage::Replay) {
                b = CompactBuffers::encode_variance(v, noise);
                a = b ? CompactBuffers::encode_momentum(m, v, noise) : 0U;
            }
        }
    }
    out.sh[i] = value;
    static_cast<uint8_t*>(out.first)[i] = uint8_t(a);
    static_cast<uint8_t*>(out.second)[i] = uint8_t(b);
}

void run() {
    const zt::CUDAScopedDevice guard{zt::Device(zt::kCUDA)};
    const auto stream = zt::cuda::GetStream();
    const auto options = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto p = zt::empty({kCount}, options.dtype(zt::kHalf));
    auto m = zt::empty({kCount}, options.dtype(zt::kByte));
    auto v = zt::empty_like(m);
    auto q = zt::empty_like(p), a = zt::empty_like(m), b = zt::empty_like(v);
    const auto in = zsplat::kernel::cuda::compact_buffers(p, m, v);
    const auto out = zsplat::kernel::cuda::compact_buffers(q, a, b);
    initialize<<<kBlocks, 256, 0, stream>>>(in);
    ZT_CUDA_GET_LAST_ERROR("initialize Adam probe");
    History history{};
    for (int age = 0; age < kHistory; ++age)
        history.steps[age] =
            zsplat::kernel::common::adam_step(.00025F, kStep - age);

    const char* names[] = {"copy", "adam", "round", "pack", "replay"};
    const auto kernels = {measure<Stage::Copy>,
                          measure<Stage::Adam>,
                          measure<Stage::Round>,
                          measure<Stage::Pack>,
                          measure<Stage::Replay>};
    for (auto kernel : kernels)
        kernel<<<kBlocks, 256, 0, stream>>>(in, out, history);
    ZT_CUDA_GET_LAST_ERROR("warm up Adam probe");
    zsplat::probe::Event start, end;
    constexpr int calls = 16;
    std::cout << "batch,stage,coefficients,calls,ms_per_call,effective_gb_s\n";
    for (int batch = 0; batch < 4; ++batch) {
        for (int n = 0; n < int(kernels.size()); ++n) {
            const int i = batch % 2 ? int(kernels.size()) - n - 1 : n;
            auto kernel = kernels.begin()[i];
            ZT_CUDA_CHECK(cudaEventRecord(start.handle, stream));
            for (int call = 0; call < calls; ++call)
                kernel<<<kBlocks, 256, 0, stream>>>(in, out, history);
            ZT_CUDA_GET_LAST_ERROR("Adam probe");
            ZT_CUDA_CHECK(cudaEventRecord(end.handle, stream));
            ZT_CUDA_CHECK(cudaEventSynchronize(end.handle));
            float ms = 0.F;
            ZT_CUDA_CHECK(cudaEventElapsedTime(&ms, start.handle, end.handle));
            ms /= calls;
            std::cout << batch + 1 << ',' << names[i] << ',' << kCount << ','
                      << calls << ',' << ms << ',' << 8.0 * kCount / (ms * 1e6)
                      << '\n';
        }
    }
}
}  // namespace

int main() {
    try {
        run();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
