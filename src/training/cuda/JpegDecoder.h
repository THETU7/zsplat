#pragma once

#include <nvjpeg.h>

#include <array>
#include <exception>
#include <memory>
#include <string>
#include <string_view>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "training/JpegCache.h"
#include "zsplat/PinholeCamera.h"

namespace zsplat::detail {

inline bool jpeg_prefetch_enabled(const char* value) {
    if (value == nullptr || std::string_view(value) == "1") {
        return true;
    }
    ZT_CHECK(std::string_view(value) == "0",
             "invalid ZSPLAT_JPEG_PREFETCH: {}",
             value);
    return false;
}

inline void check_jpeg(nvjpegStatus_t status, const std::string& context) {
    ZT_CHECK(status == NVJPEG_STATUS_SUCCESS,
             "nvJPEG failed for {} (status {})",
             context,
             static_cast<int>(status));
}

// Convert nvJPEG planar bytes directly into the training target on the
// caller stream. The slot can be reused after this kernel completes.
zt::Tensor jpeg_target(const zt::Tensor& pixels);

// One planar nvJPEG output slot. Alternating camera sizes can use the
// same prefix. Limit excess retention to four uses of this slot and never
// retain a larger-than-64 MiB buffer for a smaller request.
struct JpegPixels {
    zt::Tensor storage, pixels;
    int smaller = 0;

    // True when the decode stream must wait for newly allocated storage.
    bool resize(int64_t height, int64_t width, const zt::Device& device) {
        const auto bytes = 3 * height * width;
        const auto capacity = storage.defined() ? storage.numel() : 0;
        smaller = bytes < capacity ? smaller + 1 : 0;
        const bool replace = bytes > capacity || smaller >= 4 ||
                             (smaller && capacity > (64LL << 20));
        if (replace) {
            pixels = {};
            storage = {};
            storage = zt::empty(
                {bytes}, zt::TensorOptions().dtype(zt::kByte).device(device));
            smaller = 0;
        }
        if (!pixels.defined() || pixels.size(1) != height ||
            pixels.size(2) != width)
            pixels = storage.narrow(0, 0, bytes).view({3, height, width});
        return replace;
    }
};

class JpegDecoder {
public:
    JpegDecoder(JpegCache& cache, const zt::Device& device, bool prefetch)
        : cache_(cache), device_(device) {
        nvjpegHandle_t handle = nullptr;
#ifdef NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION
        // Reconstruct subsampled chroma at RGB pixel centers, as in the
        // libjpeg decoder used by LichtFeld for compact 8-bit datasets.
        check_jpeg(nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT,
                                  nullptr,
                                  nullptr,
                                  NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION,
                                  &handle),
                   "decoder initialization");
#else
        check_jpeg(nvjpegCreateSimple(&handle), "decoder initialization");
#endif
        handle_.reset(handle);
        nvjpegJpegState_t state = nullptr;
        check_jpeg(nvjpegJpegStateCreate(handle, &state), "decoder state");
        state_.reset(state);
        if (prefetch) {
            try {
                ZT_CUDA_CHECK(
                    cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
                for (auto& slot : slots_) {
                    ZT_CUDA_CHECK(cudaEventCreateWithFlags(
                        &slot.free, cudaEventDisableTiming));
                }
            } catch (const std::exception& e) {
                fallback(e.what());
            }
        }
    }

    ~JpegDecoder() { drain(); }

    bool enabled() const { return stream_ != nullptr; }

    // One outstanding decode. Hold the compressed payload until completion
    // even when the LRU is disabled or the entry is too large to cache.
    void prefetch(const std::string& path, const PinholeIntrinsics& d) {
        ZT_CHECK(enabled() && !pending_, "invalid JPEG prefetch state");
        try {
            pending_ = cache_.load(path);
            path_ = path;
            auto& slot = slots_[index_];
            prepare(path, pending_, d, slot);
            ZT_CUDA_CHECK(cudaStreamWaitEvent(stream_, slot.free, 0));
            decode(path, pending_, slot.pixels, stream_);
        } catch (const std::exception& e) {
            // A speculative read must not fail the current training step.
            // Retry synchronously only if the caller consumes this view.
            fallback(e.what());
        }
    }

    zt::Tensor load(const std::string& path, const PinholeIntrinsics& d) {
        const cudaStream_t current = zt::cuda::GetStream();
        if (pending_) {
            auto& slot = slots_[index_];
            ZT_CHECK(path == path_ && matches(slot.pixels, d),
                     "unexpected prefetched JPEG for {}",
                     path);
            const auto status = cudaStreamSynchronize(stream_);
            if (status == cudaSuccess) {
                pending_.reset();
                auto target = jpeg_target(slot.pixels);
                ZT_CUDA_CHECK(cudaEventRecord(slot.free, current));
                // A later resize may retire the allocation on its home
                // stream before the next decode waits on this event.
                if (slot.home != current)
                    ZT_CUDA_CHECK(cudaStreamWaitEvent(slot.home, slot.free, 0));
                index_ ^= 1U;
                return target;
            }
            fallback(cudaGetErrorString(status));
        }
        const auto bytes = cache_.load(path);
        Slot slot;
        prepare(path, bytes, d, slot);
        decode(path, bytes, slot.pixels, current);
        const auto status = cudaStreamSynchronize(current);
        ZT_CHECK(status == cudaSuccess,
                 "could not decode {}: {}",
                 path,
                 cudaGetErrorString(status));
        return jpeg_target(slot.pixels);
    }

private:
    struct Slot : JpegPixels {
        cudaEvent_t free{};
        cudaStream_t home{};
    };

    void drain() noexcept {
        if (stream_ != nullptr) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        for (auto& slot : slots_) {
            if (slot.free != nullptr) {
                cudaEventSynchronize(slot.free);
                cudaEventDestroy(slot.free);
                slot.free = nullptr;
            }
            slot = {};
        }
        pending_.reset();
    }

    void fallback(const char* reason) {
        ZT_LOG_WARNING("JPEG prefetch disabled, using synchronous decode: {}",
                       reason);
        drain();
        // Clear a recoverable CUDA setup error before the next launch.
        (void)cudaGetLastError();
    }

    static bool matches(const zt::Tensor& pixels, const PinholeIntrinsics& d) {
        return pixels.defined() && pixels.size(1) == d.height &&
               pixels.size(2) == d.width;
    }

    void prepare(const std::string& path,
                 const JpegCache::Bytes& bytes,
                 const PinholeIntrinsics& intrinsics,
                 Slot& slot) const {
        int components = 0;
        nvjpegChromaSubsampling_t subsampling{};
        std::array<int, NVJPEG_MAX_COMPONENT> widths{};
        std::array<int, NVJPEG_MAX_COMPONENT> heights{};
        check_jpeg(nvjpegGetImageInfo(handle_.get(),
                                      bytes->data(),
                                      bytes->size(),
                                      &components,
                                      &subsampling,
                                      widths.data(),
                                      heights.data()),
                   path);
        const int64_t width = widths[0];
        const int64_t height = heights[0];
        ZT_CHECK(width == intrinsics.width && height == intrinsics.height,
                 "JPEG dimensions do not match the camera for {}",
                 path);

        // Reused prefixes are already ordered after the previous conversion.
        if (slot.resize(height, width, device_) && slot.free != nullptr) {
            slot.home = zt::cuda::GetStream();
            ZT_CUDA_CHECK(cudaEventRecord(slot.free, slot.home));
        }
    }

    void decode(const std::string& path,
                const JpegCache::Bytes& bytes,
                zt::Tensor& pixels,
                cudaStream_t stream) const {
        const auto width = pixels.size(2);
        const auto height = pixels.size(1);
        nvjpegImage_t output{};
        for (std::size_t channel = 0; channel < 3; ++channel) {
            output.channel[channel] =
                pixels.data_ptr<uint8_t>() +
                (channel * static_cast<std::size_t>(height * width));
            output.pitch[channel] = static_cast<std::size_t>(width);
        }
        check_jpeg(nvjpegDecode(handle_.get(),
                                state_.get(),
                                bytes->data(),
                                bytes->size(),
                                NVJPEG_OUTPUT_RGB,
                                &output,
                                stream),
                   path);
    }

    JpegCache& cache_;
    zt::Device device_;
    cudaStream_t stream_{};
    std::array<Slot, 2> slots_;
    std::size_t index_ = 0;
    JpegCache::Bytes pending_;
    std::string path_;
    std::unique_ptr<nvjpegHandle, decltype(&nvjpegDestroy)> handle_{
        nullptr, nvjpegDestroy};
    std::unique_ptr<nvjpegJpegState, decltype(&nvjpegJpegStateDestroy)> state_{
        nullptr, nvjpegJpegStateDestroy};
};

}  // namespace zsplat::detail
