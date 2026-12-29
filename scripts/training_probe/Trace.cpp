#include "Trace.h"

#include <algorithm>
#include <fstream>
#include <unordered_map>

#include "ztensor/zt/cuda/Exception.h"

#include "training/TrainingTrace.h"

#include <nvtx3/nvToolsExt.h>

namespace {
using Bytes = uint64_t;
struct Block {
    Bytes requested, bucket;
};

struct Trace {
    cudaMemPool_t pool{};
    std::ofstream phases, events;
    std::unordered_map<void*, Block> active;
    std::unordered_map<void*, Bytes> buckets;
    Bytes live = 0, capacity = 0, cached = 0;
    Bytes high = 0, capacity_high = 0;
    int hits = 0, misses = 0, evictions = 0, step = 0;
    const char* phase = nullptr;
    bool nvtx_only = false;

    void event(const char* op, void* ptr, Block block) {
        events << step << ',' << phase << ',' << op << ',' << ptr << ','
               << block.requested << ',' << block.bucket << ',' << live << ','
               << capacity << ',' << cached << '\n';
    }

    void allocate(void* ptr, Bytes bytes) {
        const auto it = buckets.find(ptr);
        const bool bucket = it != buckets.end();
        const auto size = bucket ? it->second : 0;
        // Slabs are not part of CUDA's async pool. Include their requests in
        // live, but count only observed async blocks in bucket capacity.
        auto block = Block{bytes, size};
        ZT_CHECK(active.emplace(ptr, block).second, "duplicate allocation");
        live += bytes;
        capacity += size;
        high = std::max(high, live);
        capacity_high = std::max(capacity_high, capacity);
        if (bucket) {
            cached -= size;
            ++hits;
        }
        event("alloc", ptr, block);
    }

    void release(void* ptr) {
        const auto block = active.at(ptr);
        active.erase(ptr);
        live -= block.requested;
        capacity -= block.bucket;
        cached += block.bucket;
        event("free", ptr, block);
    }

    Bytes read(cudaMemPoolAttr a) const {
        Bytes value = 0;
        ZT_CUDA_CHECK(cudaMemPoolGetAttribute(pool, a, &value));
        return value;
    }

    void change(const char* next, int64_t visible, int64_t elements) {
        if (phase) {
            nvtxRangePop();
            if (!nvtx_only) {
                ZT_CUDA_CHECK(cudaDeviceSynchronize());
                phases << step << ',' << phase << ',' << live << ',' << high
                       << ',' << capacity << ',' << capacity_high << ','
                       << cached << ',' << hits - misses << ',' << misses << ','
                       << evictions << ',' << visible << ',' << elements << ','
                       << read(cudaMemPoolAttrUsedMemCurrent) << ','
                       << read(cudaMemPoolAttrUsedMemHigh) << ','
                       << read(cudaMemPoolAttrReservedMemCurrent) << ','
                       << read(cudaMemPoolAttrReservedMemHigh) << '\n';
            }
        }
        phase = next;
        if (!phase) return;
        if (!nvtx_only) {
            Bytes zero = 0;
            for (auto attr :
                 {cudaMemPoolAttrUsedMemHigh, cudaMemPoolAttrReservedMemHigh})
                ZT_CUDA_CHECK(cudaMemPoolSetAttribute(pool, attr, &zero));
            high = live;
            capacity_high = capacity;
            hits = misses = evictions = 0;
        }
        nvtxRangePushA(phase);
    }
};

Trace trace;
bool recording() { return trace.phase && !trace.nvtx_only; }
}  // namespace

// GNU ld --wrap. These two names are ztensor's LP64 CUDA allocation ABI.
// A cached hit returns an observed block without a new cudaMallocAsync.
extern "C" {
void* __real__ZN2zt11CUDA_MallocEmi(size_t, int);
void __real__ZN2zt9CUDA_FreeEPvi(void*, int);
cudaError_t __real_cudaMallocAsync(void**, size_t, cudaStream_t);
cudaError_t __real_cudaFreeAsync(void*, cudaStream_t);

void* __wrap__ZN2zt11CUDA_MallocEmi(size_t bytes, int device) {
    auto* ptr = __real__ZN2zt11CUDA_MallocEmi(bytes, device);
    if (recording() && ptr) trace.allocate(ptr, bytes);
    return ptr;
}
void __wrap__ZN2zt9CUDA_FreeEPvi(void* ptr, int device) {
    if (recording() && ptr) trace.release(ptr);
    __real__ZN2zt9CUDA_FreeEPvi(ptr, device);
}
cudaError_t __wrap_cudaMallocAsync(void** ptr, size_t bytes, cudaStream_t s) {
    auto status = __real_cudaMallocAsync(ptr, bytes, s);
    if (recording() && status == cudaSuccess) {
        trace.buckets.emplace(*ptr, bytes);
        trace.cached += bytes;
        ++trace.misses;
        trace.event("acquire", *ptr, {0, bytes});
    }
    return status;
}
cudaError_t __wrap_cudaFreeAsync(void* ptr, cudaStream_t s) {
    auto status = __real_cudaFreeAsync(ptr, s);
    if (recording() && status == cudaSuccess && ptr) {
        const auto bytes = trace.buckets.at(ptr);
        trace.buckets.erase(ptr);
        trace.cached -= bytes;
        ++trace.evictions;
        trace.event("evict", ptr, {0, bytes});
    }
    return status;
}
}

namespace probe {
void start(const std::filesystem::path& output, bool nvtx_only) {
    trace.nvtx_only = nvtx_only;
    if (!nvtx_only) {
        int device = 0;
        ZT_CUDA_CHECK(cudaGetDevice(&device));
        ZT_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&trace.pool, device));
        size_t free_bytes = 0, total = 0;
        ZT_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total));
        std::ofstream(output / "total_bytes") << total << '\n';
        trace.events.open(output / "events.csv");
        trace.phases.open(output / "phases.csv");
        ZT_CHECK(trace.events && trace.phases, "cannot open probe output");
        trace.events << "step,phase,op,ptr,bytes,bucket,live,capacity,cached\n";
        trace.phases << "step,phase,live,live_high,capacity,capacity_high,"
                        "cached,hits,misses,evictions,visible,scratch_floats,"
                        "used,used_high,reserved,reserved_high\n";
    }
    zsplat::detail::training_observer =
        [](const char* phase, int64_t visible, int64_t elements) {
            trace.change(phase, visible, elements);
        };
    begin(0, "load");
}
void begin(int step, const char* phase) {
    trace.change(phase, 0, 0);
    trace.step = step;
}
void finish() {
    trace.change(nullptr, 0, 0);
    zsplat::detail::training_observer = nullptr;
    if (!trace.nvtx_only) {
        trace.events.close();
        trace.phases.close();
        ZT_CHECK(trace.events && trace.phases, "probe write failed");
    }
}
}  // namespace probe
