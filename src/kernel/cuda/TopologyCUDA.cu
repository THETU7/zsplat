#include "Topology.cuh"

namespace zsplat::kernel::cuda {
int64_t free_bytes(const zt::Device& device) {
    const zt::CUDAScopedDevice guard(device);
    size_t available, total;
    ZT_CUDA_CHECK(cudaMemGetInfo(&available, &total));
    return static_cast<int64_t>(available);
}
void synchronize_refine(const zt::Device& device) {
    const zt::CUDAScopedDevice guard(device);
    ZT_CUDA_CHECK(cudaStreamSynchronize(zt::cuda::GetStream()));
}

// Gather a parameter or Adam buffer directly into its reserved active prefix.
// Each lane writes one scalar. Scale deltas can be isotropic or per axis.
// Copy compressed coefficients and moments without decoding.
template<typename Word>
__global__ void gather_sh(int64_t count,
                          int width,
                          const int64_t* index,
                          const bool* keep,
                          const Word* source,
                          Word* dest) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto row = i / width;
    if (source == dest) {
        // Refill only. A donor never reads a reset moment: both sides
        // of a split reset. Parameter writers only read unchanged rows.
        if (keep) {
            if (!keep[row]) dest[i] = 0;
        } else if (index[row] != row) {
            dest[i] = source[index[row] * width + i % width];
        }
        return;
    }
    dest[i] = keep && !keep[row] ? 0 : source[index[row] * width + i % width];
}
__global__ void gather_density(int64_t count,
                               int width,
                               const int64_t* index,
                               const bool* keep,
                               const float* delta,
                               bool isotropic,
                               const float* source,
                               float* dest) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto row = i / width;
    float value =
        keep && !keep[row] ? 0.F : source[index[row] * width + i % width];
    if (delta) value += delta[isotropic ? row : i];
    dest[i] = value;
}

void write_density_rows(const DensityPlan& plan,
                        size_t group,
                        const zt::Tensor& source,
                        zt::Tensor& destination,
                        bool moment) {
    if (!destination.numel()) return;
    if (!moment && group == 3 && plan.logits.defined()) {
        destination.copy_(plan.logits);
        return;
    }
    const zt::CUDAScopedDevice guard(source.device());
    const auto& delta = group == 0 ? plan.offsets : plan.shrink;
    bool adjust = !moment && group < 2 && delta.defined();
    auto count = destination.numel();
    if (source.element_size() <= 2) {
        ZT_CHECK((group == 5 || moment) &&
                     source.scalar_type() == destination.scalar_type(),
                 "invalid compact SH gather");
        auto launch = [&](auto tag) {
            using Word = decltype(tag);
            const auto* src = static_cast<const Word*>(source.data_ptr());
            auto* dst = static_cast<Word*>(destination.data_ptr());
            const auto* index = plan.index.data_ptr<int64_t>();
            const int64_t rows = plan.index.numel();
            const int width = int(count / rows);
            ZT_CHECK(width > 0 && width <= 45 && rows * width == count,
                     "invalid compact row width");
            const auto stream = zt::cuda::GetStream();
            if (src == dst && plan.mapping == DensityPlan::Mapping::Compact) {
                // Later chunks can only read at or above their own start.
                // Stage one chunk before writing it back on the same stream.
                constexpr int64_t bytes = 4 << 20;
                const int64_t batch =
                    std::min<int64_t>(rows, bytes / (sizeof(Word) * width));
                auto buffer = zt::empty({batch * width}, source.options());
                for (int64_t start = 0; start < rows; start += batch) {
                    const auto n = std::min(rows - start, batch) * width;
                    gather_sh<Word>
                        <<<(n + kBlockSize - 1) / kBlockSize,
                           kBlockSize,
                           0,
                           stream>>>(n,
                                     width,
                                     index + start,
                                     nullptr,
                                     src,
                                     static_cast<Word*>(buffer.data_ptr()));
                    ZT_CUDA_GET_LAST_ERROR("compact SH chunk");
                    ZT_CUDA_CHECK(cudaMemcpyAsync(dst + start * width,
                                                  buffer.data_ptr(),
                                                  n * sizeof(Word),
                                                  cudaMemcpyDeviceToDevice,
                                                  stream));
                }
                return;
            }
            ZT_CHECK(src != dst || plan.mapping == DensityPlan::Mapping::Refill,
                     "unsafe in-place SH gather");
            gather_sh<Word>
                <<<(count + kBlockSize - 1) / kBlockSize,
                   kBlockSize,
                   0,
                   stream>>>(count,
                             width,
                             index,
                             moment ? plan.keep.data_ptr<bool>() : nullptr,
                             src,
                             dst);
        };
        if (source.element_size() == 1)
            launch(uint8_t{});
        else
            launch(uint16_t{});
        ZT_CUDA_GET_LAST_ERROR("write compact SH rows");
        return;
    }
    gather_density<<<(count + kBlockSize - 1) / kBlockSize,
                     kBlockSize,
                     0,
                     zt::cuda::GetStream()>>>(
        count,
        int(count / plan.index.numel()),
        plan.index.data_ptr<int64_t>(),
        moment ? plan.keep.data_ptr<bool>() : nullptr,
        adjust ? delta.data_ptr<float>() : nullptr,
        adjust && delta.size(1) == 1,
        source.data_ptr<float>(),
        destination.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("write density rows");
}

namespace {
// For partial refill compact only the unfilled holes. With a full refill
// every surviving source keeps its original slot.
__global__ void mark_slots(int n,
                           const int* victims,
                           int holes,
                           int births,
                           int64_t* mapping,
                           int* donor,
                           const int* order,
                           int* dead) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    mapping[victims[r]] = r >= holes || r < births;
    if (r < holes) dead[victims[r]] = 1;
    donor[order[r]] = r < births ? r : -1;
}

__global__ void hole_keys(int n, const int* dead, double* keys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) keys[i] = dead[i] ? -1 : CUDART_INF;
}

}  // namespace
Workspace::Workspace(const zt::Tensor& logits)
    : n(int(logits.numel())), opt(logits.options()) {
    auto ints = opt.dtype(zt::kInt);
    ids = zt::empty({n}, ints);
    order = zt::empty_like(ids);
    dead = zt::empty_like(ids);
    victims = zt::empty_like(ids);
    donor = zt::empty_like(ids);
    keys = zt::empty({n}, opt.dtype(zt::kDouble));
    sorted = zt::empty_like(keys);
    counts = zt::zeros({3}, ints);
}
void Workspace::sort(zt::Tensor& dest) {
    stable_radix_sort(opt,
                      keys.data_ptr<double>(),
                      sorted.data_ptr<double>(),
                      ids.data_ptr<int>(),
                      dest.data_ptr<int>(),
                      n,
                      64,
                      zt::cuda::GetStream());
}
void Workspace::ordinary_holes() {
    hole_keys<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n, dead.data_ptr<int>(), keys.data_ptr<double>());
    ZT_CUDA_GET_LAST_ERROR("ordinary holes");
    sort(victims);
}
zt::Tensor Workspace::slots(int holes, int births) {
    // Ranking is complete. Reuse its two double buffers for the int64
    // slots and scan before materializing the rest of the density plan.
    ids = {};
    keys = {};
    sorted = {};
    counts = {};
    auto slots = zt::empty({n}, opt.dtype(zt::kLong));
    mark_slots<<<blocks_for(n), kBlockSize, 0, zt::cuda::GetStream()>>>(
        n,
        victims.data_ptr<int>(),
        holes,
        births,
        slots.data_ptr<int64_t>(),
        donor.data_ptr<int>(),
        order.data_ptr<int>(),
        dead.data_ptr<int>());
    ZT_CUDA_GET_LAST_ERROR("mark slots");
    order = {};
    return slots.cumsum(0);
}

}  // namespace zsplat::kernel::cuda
