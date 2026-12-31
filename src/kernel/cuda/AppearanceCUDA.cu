#include <math_constants.h>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "kernel/Appearance.h"
#include "kernel/common/Appearance.h"

namespace zsplat::kernel {
namespace {
constexpr int tile_w = 16, tile_h = 8, threads = tile_w * tile_h;
// Each warp shades one scanline. Transpose pixel derivatives to lanes
// owning (coefficient, depth corner) pairs. Consecutive pixels in one
// grid cell share y weights, so only two sums per lane are needed.
// No two lanes scatter to the same address at a given instruction.
__device__ void accumulate_row(const isp::SliceGradient* row,
                               int length,
                               int origin,
                               float* local) {
    constexpr int side = isp::side;
    constexpr int pitch = 4, plane = pitch * 3;
    int lane = threadIdx.x % 32;
    if (lane >= 18) return;
    int channel = lane % 9;
    int depth = lane / 9;
    float fy = row[0].fy;
    float left = 0, right = 0;
    for (int t = 0; t < length; ++t) {
        const auto& item = row[t];
        float d = item.grad[channel] * (depth ? item.fz : 1 - item.fz);
        left += d * (1 - item.fx);
        right += d * item.fx;
        if (t + 1 == length || item.cell != row[t + 1].cell) {
            int cell = item.cell - origin;
            int index = (cell / (side * side) + depth) * plane +
                        (cell / side % side) * pitch + cell % side;
            auto dest = local + index * 9 + channel;
            atomicAdd(dest, left * (1 - fy));
            atomicAdd(dest + 9, right * (1 - fy));
            atomicAdd(dest + 9 * pitch, left * fy);
            atomicAdd(dest + 9 * (pitch + 1), right * fy);
            left = right = 0;
        }
    }
}

__device__ void correction_tile(isp::Pixel pixel,
                                float* data,
                                float* partial,
                                float* adjoint) {
    constexpr int side = isp::side, rows = threads / 32;
    // For width >= 256 a 32-pixel row spans <2 cell intervals.
    // The four rows together span less than one vertical interval.
    constexpr int bins = 4 * 3 * isp::levels * 9;
    __shared__ float local[bins];
    __shared__ isp::SliceGradient samples[threads];
    int tid = threadIdx.x;
    for (int j = tid; j < bins; j += threads) local[j] = 0;
    __syncthreads();
    int x0 = blockIdx.x * 32, y0 = blockIdx.y * rows;
    int x = x0 + tid % 32, y = y0 + tid / 32;
    int ox = min(side - 2, int(float(x0) / (pixel.width - 1) * (side - 1)));
    int oy = min(side - 2, int(float(y0) / (pixel.height - 1) * (side - 1)));
    int origin = oy * side + ox;
    if (y < pixel.height) {
        if (x < pixel.width)
            pixel.run<true, true, true>(
                y * pixel.width + x, data, partial, nullptr, 0, &samples[tid]);
        __syncwarp();
        accumulate_row(samples + (tid / 32) * 32,
                       min(32, pixel.width - x0),
                       origin,
                       local);
    }
    __syncthreads();
    for (int j = tid; j < bins; j += threads) {
        float g = local[j];
        if (g == 0) continue;
        int cell = j / 9;
        int node = origin + (cell / 12) * side * side + (cell / 4 % 3) * side +
                   cell % 4;
        atomicAdd(adjoint + isp::base + node * 9 + j % 9, g);
    }
}
template<bool backward, bool tiled, bool correction>
__global__ void apply_isp(isp::Pixel pixel, float* data, float* adjoint) {
    int tid = threadIdx.x;
    float partial[isp::base]{};
    if constexpr (correction && tiled) {
        correction_tile(pixel, data, partial, adjoint);
    } else if constexpr (tiled) {
        // The dispatch limits each tile's span to less than one grid
        // interval per axis. Include both endpoints for interpolation.
        constexpr int side = isp::side;
        constexpr int bins = 3 * 3 * isp::levels * 9;
        __shared__ float local[bins];
        for (int j = tid; j < bins; j += threads) local[j] = 0;
        __syncthreads();
        int x0 = blockIdx.x * tile_w, y0 = blockIdx.y * tile_h;
        int x = x0 + tid % tile_w, y = y0 + tid / tile_w;
        int ox = int(float(x0) / pixel.width * (side - 1));
        int oy = int(float(y0) / pixel.height * (side - 1));
        int origin = oy * side + ox;
        if (x < pixel.width && y < pixel.height)
            pixel.run<true, true, correction>(
                y * pixel.width + x, data, partial, local, origin);
        __syncthreads();
        for (int j = tid; j < bins; j += threads) {
            float g = local[j];
            if (g == 0) continue;
            int cell = j / 9;
            int node = origin + (cell / 9) * side * side +
                       (cell / 3 % 3) * side + cell % 3;
            atomicAdd(adjoint + isp::base + node * 9 + j % 9, g);
        }
    } else {
        int i = blockIdx.x * blockDim.x + tid;
        if (i < pixel.width * pixel.height)
            pixel.run<backward, false, correction>(
                i, data, partial, backward ? adjoint + isp::base : nullptr);
    }
    if constexpr (backward) {
        constexpr int count = correction ? isp::frame_size + 15 : isp::base;
        constexpr int warps = threads / 32;
        __shared__ float sums[warps][count];
        for (int j = 0; j < count; j++) {
            float g = partial[j];
            for (int k = 16; k; k /= 2) g += __shfl_down_sync(0xffffffff, g, k);
            if (tid % 32 == 0) sums[tid / 32][j] = g;
        }
        __syncthreads();
        if (tid < count) {
            float g = 0;
            for (int w = 0; w < warps; ++w) g += sums[w][tid];
            atomicAdd(adjoint + tid, g);
        }
    }
}
// Read the previous grid only. Each thread gathers the six adjacent
// differences for its gradient, counting each edge once in the loss.
__device__ float grid_prior(const float* values,
                            int i,
                            float& g,
                            int views = 0) {
    float energy = 0;
    const float x = values[i];
    auto axis = [&](int stride, int extent) {
        int edges = (isp::grid_size / extent) * (extent - 1);
        float weight =
            views ? 10.F / (float(views) * edges) : 10.F / isp::grid_size;
        int k = (i / stride) % extent;
        if (k > 0) {
            float d = x - values[i - stride];
            energy += weight * d * d;
            g += 2 * weight * d;
        }
        if (k + 1 < extent) g += 2 * weight * (x - values[i + stride]);
    };
    axis(9, isp::side);
    axis(9 * isp::side, isp::side);
    axis(9 * isp::side * isp::side, isp::levels);
    return energy;
}

__device__ float camera_prior(const float* values,
                              int i,
                              bool combined,
                              float& g) {
    float x = values[i];
    if (i >= 15 && combined) return 0;
    float w = i >= 15 ? .05F : (i % 5 < 2 ? .02F : .03F);
    g += 2 * w * x;
    float reg = w * x * x;
    if (i < 5) {
        // The other channels account for the pair's energy.
        g += .02F * ((x - values[i + 5]) + (x - values[i + 10]));
    } else if (i < 15) {
        float diff = x - values[i % 5];
        reg += .01F * diff * diff;
        g += .02F * diff;
    }
    return reg;
}
struct Group {
    const float* src;
    float* dst;
    common::AdamStep step;
};

__global__ void update_appearance(Group frame,
                                  Group camera,
                                  Group grid,
                                  bool combined,
                                  const float* adjoint,
                                  const float* loss,
                                  float* stats) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    float energy = 0;
    if (index == 0) {
        stats[0] = *loss;
        stats[2] = exp2f(frame.src[0]);
    }
    if (index < isp::base + (grid.src ? isp::grid_size : 0)) {
        bool lens = index >= isp::frame_size && index < isp::base;
        bool local = index >= isp::base;
        auto group = local ? grid : lens ? camera : frame;
        int i = index - (local ? isp::base : lens ? isp::frame_size : 0);
        int n = local  ? isp::grid_size
                : lens ? isp::camera_size
                       : isp::frame_size;
        float x = group.src[i], g = adjoint[index];
        if (local)
            energy = grid_prior(group.src, i, g);
        else if (lens)
            energy = camera_prior(group.src, i, combined, g);
        else {
            energy = .001F * x * x;
            g += .002F * x;
        }
        float m = group.src[n + i], v = group.src[2 * n + i];
        float value = common::adam_update(x, m, v, g, group.step);
        if (!isfinite(value) || !isfinite(v)) energy = CUDART_NAN_F;
        float limit = isp::limit(lens, i);
        group.dst[i] = isp::bound(value, -limit, limit);
        group.dst[n + i] = m;
        group.dst[2 * n + i] = v;
    }
    for (int k = 16; k; k /= 2)
        energy += __shfl_down_sync(0xffffffff, energy, k);
    if (threadIdx.x % 32 == 0) atomicAdd(stats + 1, energy);
}

// Compare like lens parameters across channels. Positive radial
// coefficients would brighten the corners, hence the one-sided prior.
__device__ float lens_prior(const float* lens, int i, int count, float& g) {
    if (i >= 15) return 0;
    float x = lens[i];
    int c = i % 5;
    float mean = (lens[c] + lens[5 + c] + lens[10 + c]) / 3;
    float d = x - mean;
    float energy = (.1F / 15) * d * d;
    float derivative = (.2F / 15) * d;
    if (c < 2) {
        energy += (.02F / 3) * x * x;
        derivative += (.04F / 3) * x;
    } else if (x > 0) {
        energy += (.01F / 9) * x;
        derivative += .01F / 9;
    }
    g += derivative / count;
    return energy / count;
}

// All frame and camera moments advance each iteration. For the active
// grid only, fold the skipped steps' decay into this update.
__global__ void update_correction(Group frames,
                                  Group cameras,
                                  Group grid,
                                  int num_frames,
                                  int num_cameras,
                                  CorrectionStep step,
                                  const float* adjoint,
                                  const float* loss,
                                  float* stats) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int camera_begin = num_frames * isp::frame_size;
    int grid_begin = camera_begin + num_cameras * isp::camera_size;
    if (index == 0) {
        stats[0] = *loss;
        stats[2] = exp2f(frames.src[3 * step.frame * isp::frame_size]);
    }
    float energy = 0;
    bool local = index >= grid_begin;
    if (!local || (grid.src && index - grid_begin < isp::grid_size)) {
        bool lens = !local && index >= camera_begin;
        int size = local ? isp::grid_size
                         : (lens ? isp::camera_size : isp::frame_size);
        int offset =
            local ? index - grid_begin : (lens ? index - camera_begin : index);
        int row = offset / size, i = offset % size;
        auto group = local ? grid : (lens ? cameras : frames);
        const float* src = group.src + row * 3 * size;
        float* dst = group.dst + row * 3 * size;
        float g = 0;
        if (local) {
            g = adjoint[isp::base + i];
            energy = grid_prior(src, i, g, step.views);
        } else if (lens) {
            if (row == step.camera) g = adjoint[isp::frame_size + i];
            energy = lens_prior(src, i, num_cameras, g);
        } else if (row == step.frame)
            g = adjoint[i];
        float m = (local ? step.decay1 : .9F) * src[size + i] + .1F * g;
        float v =
            (local ? step.decay2 : .999F) * src[2 * size + i] + .001F * g * g;
        float x = src[i] - group.step.step_size * m /
                               (sqrtf(v / group.step.correction2) + 1e-15F);
        if (!isfinite(x) || !isfinite(v)) energy = CUDART_NAN_F;
        float limit = isp::correction_limit(lens, i);
        dst[i] = isp::bound(x, -limit, limit);
        dst[size + i] = m;
        dst[2 * size + i] = v;
    }
    for (int k = 16; k; k /= 2)
        energy += __shfl_down_sync(0xffffffff, energy, k);
    if (threadIdx.x % 32 == 0 && energy != 0) atomicAdd(stats + 1, energy);
}

// One block per channel and population. Keep both moments unchanged.
__global__ void center_correction(float* frames, int num_frames, float* grid) {
    bool local = blockIdx.x >= isp::frame_size;
    int channel = blockIdx.x % isp::frame_size, tid = threadIdx.x;
    int stride = local ? 9 : 3 * isp::frame_size;
    int count = local ? isp::grid_size / 9 : num_frames;
    float* data = (local ? grid : frames) + channel;
    float sum = 0;
    for (int i = tid; i < count; i += blockDim.x) sum += data[stride * i];
    __shared__ float sums[8];
    for (int k = 16; k; k /= 2) sum += __shfl_down_sync(0xffffffff, sum, k);
    if (tid % 32 == 0) sums[tid / 32] = sum;
    __syncthreads();
    float total = 0;
    for (float part : sums) total += part;
    float mean = total / count, limit = isp::correction_limit(false, channel);
    for (int i = tid; i < count; i += blockDim.x)
        data[stride * i] = isp::bound(data[stride * i] - mean, -limit, limit);
}

template<bool correction>
void launch_isp(isp::Pixel pixel, zt::Tensor& data, zt::Tensor& adjoint) {
    int blocks = (pixel.width * pixel.height + 127) / 128;
    constexpr int w = correction ? 32 : tile_w, h = threads / w;
    if (adjoint.defined() && pixel.grid && pixel.width >= tile_w * isp::side &&
        pixel.height >= h * isp::side && (pixel.height + h - 1) / h <= 65535) {
        dim3 tiles((pixel.width + w - 1) / w, (pixel.height + h - 1) / h);
        apply_isp<true, true, correction>
            <<<tiles, threads, 0, zt::cuda::GetStream()>>>(
                pixel, data.data_ptr<float>(), adjoint.data_ptr<float>());
    } else if (adjoint.defined())
        apply_isp<true, false, correction>
            <<<blocks, threads, 0, zt::cuda::GetStream()>>>(
                pixel, data.data_ptr<float>(), adjoint.data_ptr<float>());
    else
        apply_isp<false, false, correction>
            <<<blocks, threads, 0, zt::cuda::GetStream()>>>(
                pixel, data.data_ptr<float>(), nullptr);
}
}  // namespace
void appearance_cuda(const zt::Tensor& input,
                     const zt::Tensor& target,
                     const AppearanceBuffers& params,
                     bool combined,
                     zt::Tensor& data,
                     zt::Tensor& adjoint,
                     bool correction) {
    const zt::CUDAScopedDevice guard(input.device());
    isp::Pixel pixel{
        static_cast<int>(input.size(2)),
        static_cast<int>(input.size(1)),
        input.data_ptr<float>(),
        target.defined() ? target.data_ptr<float>() : nullptr,
        params[0].data_ptr<float>(),
        params[1].data_ptr<float>(),
        params[2].defined() ? params[2].data_ptr<float>() : nullptr,
        combined};
    if (correction)
        launch_isp<true>(pixel, data, adjoint);
    else
        launch_isp<false>(pixel, data, adjoint);
    ZT_CUDA_GET_LAST_ERROR("training appearance");
}

zt::Tensor correction_adam_cuda(const AppearanceBuffers& params,
                                AppearanceBuffers& next,
                                const CorrectionStep& step,
                                const zt::Tensor& adjoint,
                                const zt::Tensor& loss) {
    const zt::CUDAScopedDevice guard(adjoint.device());
    auto stats = zt::zeros({3}, adjoint.options());
    auto group = [&](int i) {
        if (!params[i].defined()) return Group{};
        return Group{params[i].data_ptr<float>(),
                     next[i].data_ptr<float>(),
                     i == 2 ? step.grid : step.global};
    };
    int nf = params[0].size(0), nc = params[1].size(0);
    Group frame = group(0), camera = group(1), grid = group(2);
    int n = nf * isp::frame_size + nc * isp::camera_size +
            (grid.src ? isp::grid_size : 0);
    update_correction<<<(n + 255) / 256, 256, 0, zt::cuda::GetStream()>>>(
        frame,
        camera,
        grid,
        nf,
        nc,
        step,
        adjoint.data_ptr<float>(),
        loss.data_ptr<float>(),
        stats.data_ptr<float>());
    center_correction<<<grid.src ? 18 : 9, 256, 0, zt::cuda::GetStream()>>>(
        frame.dst, nf, grid.dst);
    ZT_CUDA_GET_LAST_ERROR("exposure correction Adam");
    return stats;
}

zt::Tensor appearance_adam_cuda(const AppearanceBuffers& params,
                                AppearanceBuffers& next,
                                const std::array<common::AdamStep, 3>& steps,
                                bool combined,
                                const zt::Tensor& adjoint,
                                const zt::Tensor& loss) {
    const zt::CUDAScopedDevice guard(adjoint.device());
    auto stats = zt::zeros({3}, adjoint.options());
    auto group = [&](int i) {
        if (!params[i].defined()) return Group{};
        return Group{
            params[i].data_ptr<float>(), next[i].data_ptr<float>(), steps[i]};
    };
    update_appearance<<<(adjoint.numel() + 255) / 256,
                        256,
                        0,
                        zt::cuda::GetStream()>>>(group(0),
                                                 group(1),
                                                 group(2),
                                                 combined,
                                                 adjoint.data_ptr<float>(),
                                                 loss.data_ptr<float>(),
                                                 stats.data_ptr<float>());
    ZT_CUDA_GET_LAST_ERROR("appearance Adam");
    return stats;
}
}  // namespace zsplat::kernel
