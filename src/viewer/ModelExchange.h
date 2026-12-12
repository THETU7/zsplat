#pragma once

#include <cuda_runtime_api.h>

#include <chrono>
#include <memory>
#include <optional>

#include "GaussianRaster.h"

namespace zsplat::viewer {

DeviceUuid cuda_device_uuid(int ordinal);

struct ModelVersion {
    uint64_t iteration;
    uint32_t count;
    int sh_degree;
    std::chrono::steady_clock::time_point published_at;
};

// The raster and its Vulkan context outlive the exchange. Stop the producer
// before destroying it. Only the viewport thread may use the raster or poll().
class ModelExchange {
public:
    ModelExchange(GaussianRaster& raster, int cuda_ordinal);
    ~ModelExchange();
    ModelExchange(const ModelExchange&) = delete;
    ModelExchange& operator=(const ModelExchange&) = delete;

    // Call on the producer thread after committing an iteration. Use the same
    // stream for training and publication, including subsequent source writes.
    // Keeps source storage alive through the asynchronous copy. Returns false
    // if no slot is available. Successful iterations must increase strictly.
    bool try_publish(const GaussianCloud& cloud,
                     uint64_t iteration,
                     cudaStream_t training_stream);

    // Switches to the newest complete version, if the viewport is idle. Keep
    // rendering the current model when this returns an empty optional.
    std::optional<ModelVersion> poll();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace zsplat::viewer
