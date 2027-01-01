#include "Topology.cuh"

#include <cub/block/block_reduce.cuh>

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

namespace {
// An atomic mean can move a point across a Morton cell boundary on
// resume. Use a fixed reduction order for the three spatial coordinates.
__global__ void spatial_center(const float* means,
                               int64_t rows,
                               float* center) {
    using Reduce = cub::BlockReduce<double, kBlockSize>;
    __shared__ typename Reduce::TempStorage storage;
    double sum = 0;
    for (int64_t i = threadIdx.x; i < rows; i += kBlockSize)
        sum += means[3 * i + blockIdx.x];
    const double total = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) center[blockIdx.x] = static_cast<float>(total / rows);
}

// Interleave ten bits per axis. The radial contraction keeps distant
// outliers from consuming most of the available spatial resolution.
__device__ uint32_t morton_axis(float x) {
    const auto q = unsigned(fminf(1023.F, fmaxf(0.F, 512.F + 256.F * x)));
    uint32_t bits = 0;
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) bits |= ((q >> bit) & 1U) << (3 * bit);
    return bits;
}

__global__ void spatial_keys(int n,
                             const float* means,
                             const int64_t* source,
                             const float* offsets,
                             const float* center,
                             float extent,
                             uint32_t* keys,
                             int* rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xyz[3];
    for (int c = 0; c < 3; ++c)
        xyz[c] = (means[3 * source[i] + c] + offsets[3LL * i + c] - center[c]) /
                 extent;
    const float r = sqrtf(xyz[0] * xyz[0] + xyz[1] * xyz[1] + xyz[2] * xyz[2]);
    const float scale = r > 1.F ? (2.F - 1.F / r) / r : 1.F;
    keys[i] = morton_axis(xyz[0] * scale) | (morton_axis(xyz[1] * scale) << 1) |
              (morton_axis(xyz[2] * scale) << 2);
    rows[i] = i;
}
}  // namespace

void order_mrnf(DensityPlan& plan, const zt::Tensor& means, float extent) {
    const zt::CUDAScopedDevice guard(means.device());
    const auto n = static_cast<int>(plan.index.numel());
    if (n <= 1) return;
    const auto opt = means.options().dtype(zt::kInt);
    const auto stream = zt::cuda::GetStream();
    auto order = zt::empty({n}, opt);
    {
        auto center = zt::empty({3}, means.options());
        spatial_center<<<3, kBlockSize, 0, stream>>>(
            means.data_ptr<float>(), means.size(0), center.data_ptr<float>());
        ZT_CUDA_GET_LAST_ERROR("MRNF spatial center");
        auto ids = zt::empty({n}, opt);
        auto keys = zt::empty({n}, opt);
        auto sorted = zt::empty({n}, opt);
        auto* codes = static_cast<uint32_t*>(keys.data_ptr());
        spatial_keys<<<blocks_for(n), kBlockSize, 0, stream>>>(
            n,
            means.data_ptr<float>(),
            plan.index.data_ptr<int64_t>(),
            plan.offsets.data_ptr<float>(),
            center.data_ptr<float>(),
            extent,
            codes,
            ids.data_ptr<int>());
        ZT_CUDA_GET_LAST_ERROR("MRNF spatial keys");
        stable_radix_sort(opt,
                          codes,
                          static_cast<uint32_t*>(sorted.data_ptr()),
                          ids.data_ptr<int>(),
                          order.data_ptr<int>(),
                          n,
                          30,
                          stream);
    }
    // Compose with the density gather so parameters and their moments
    // move just once. This is no longer a monotone compaction or refill.
    const auto permutation = order.to(zt::kLong);
    for (auto* field : {&plan.index,
                        &plan.keep,
                        &plan.offsets,
                        &plan.shrink,
                        &plan.logits,
                        &plan.window})
        *field = (*field)[permutation];
    plan.mapping = DensityPlan::Mapping::General;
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
                          Word* dest,
                          int stride = 0) {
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
    dest[i] = keep && !keep[row]
                  ? 0
                  : source[index[row] * (stride ? stride : width) + i % width];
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
            constexpr int64_t bytes = 4 << 20;
            if (src == dst && plan.mapping == DensityPlan::Mapping::General) {
                // A permutation can read any row, but columns are independent.
                // Stage all rows of a few columns before overwriting them.
                const int64_t batch = std::clamp<int64_t>(
                    bytes / (rows * sizeof(Word)), 1, width);
                auto buffer = zt::empty({rows * batch}, source.options());
                auto output = destination.view({rows, width});
                for (int start = 0; start < width; start += int(batch)) {
                    const int cols = std::min(width - start, int(batch));
                    const auto n = rows * cols;
                    gather_sh<Word><<<(n + kBlockSize - 1) / kBlockSize,
                                      kBlockSize,
                                      0,
                                      stream>>>(
                        n,
                        cols,
                        index,
                        moment ? plan.keep.data_ptr<bool>() : nullptr,
                        src + start,
                        static_cast<Word*>(buffer.data_ptr()),
                        width);
                    ZT_CUDA_GET_LAST_ERROR("reorder SH columns");
                    output.narrow(1, start, cols)
                        .copy_(buffer.narrow(0, 0, n).view({rows, cols}));
                }
                return;
            }
            if (src == dst && plan.mapping == DensityPlan::Mapping::Compact) {
                // Later chunks can only read at or above their own start.
                // Stage one chunk before writing it back on the same stream.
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
