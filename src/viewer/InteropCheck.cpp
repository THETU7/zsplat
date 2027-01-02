#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#include "ztensor/zt/TensorFactories.h"

#include "ModelExchange.h"

namespace zsplat::viewer {
namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_cuda(cudaError_t result, const char* message) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " +
                                 cudaGetErrorString(result));
}

struct ProducerStream {
    ProducerStream() {
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "Create producer stream");
    }

    ~ProducerStream() { cudaStreamDestroy(stream); }

    cudaStream_t stream = nullptr;
};

GaussianCloud scene(int64_t count, int degree, float color) {
    auto means = zt::zeros({count, 3});
    auto scales = zt::full({count, 3}, -2.5F);
    auto rotations = zt::zeros({count, 4});
    auto opacity = zt::zeros({count, 1});
    auto dc = zt::full({count, 3}, color);
    // Slice full SH storage the same way as Trainer::active_cloud().
    auto rest = zt::full({count, 15, 3}, color * 0.5F);
    for (int64_t i = 0; i < count; ++i) {
        // Keep extra rows outside the frustum while exercising GPU packing.
        means.data_ptr<float>()[3 * i] =
            i < 2 ? 0.06F * static_cast<float>(i) : 6;
        means.data_ptr<float>()[3 * i + 2] = 2;
        rotations.data_ptr<float>()[4 * i] = 1;
    }
    return {means,
            scales,
            rotations,
            opacity,
            dc,
            rest.slice(1, 0, sh_rest_count(degree)),
            degree};
}

GaussianCloud to_cuda(const GaussianCloud& cpu, const zt::Device& device) {
    // Transfer full-sized SH rows first, then take the active strided view.
    auto rest =
        zt::zeros({cpu.size(), 15, 3}, zt::TensorOptions().device(device));
    auto active_rest = rest.slice(1, 0, sh_rest_count(cpu.sh_degree()));
    if (cpu.size() && cpu.sh_degree())
        active_rest.copy_(cpu.sh_rest().to(device));
    return {cpu.means().to(device),
            cpu.log_scales().to(device),
            cpu.rotations().to(device),
            cpu.opacity_logits().to(device),
            cpu.sh_dc().to(device),
            active_rest,
            cpu.sh_degree()};
}

void compare(const std::vector<float>& shared, const std::vector<float>& cpu) {
    require(shared.size() == cpu.size(), "Unexpected shared model image size");
    for (size_t i = 0; i < cpu.size(); ++i)
        require(std::abs(shared[i] - cpu[i]) <= 3e-5F,
                "Shared model image differs from Vulkan CPU upload");
}

void check_exchange(int ordinal) {
    const auto uuid = cuda_device_uuid(ordinal);
    check_cuda(cudaSetDevice(ordinal), "Select producer device");
    VulkanContext context(
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_API_VERSION_1_2, uuid);
    GaussianRaster reference(context);
    GaussianRaster viewport(context);
    ProducerStream producer;
    const zt::Device cuda(zt::kCUDA, ordinal);
    const Camera camera(PinholeIntrinsics{89, 55, 70, 63, 32.5F, 16.5F}, {});
    RenderOptions options;
    options.background = {0.1F, 0.2F, 0.3F};
    const auto a = scene(2, 0, 0.4F);
    const auto b = scene(2, 0, -0.9F);
    const auto grown = scene(1025, 1, 0.95F);
    const auto d = scene(2, 0, 0.1F);
    const auto empty = scene(0, 0, 0);
    auto gpu_a = to_cuda(a, cuda);
    auto gpu_b = to_cuda(b, cuda);
    auto gpu_grown = to_cuda(grown, cuda);
    auto gpu_d = to_cuda(d, cuda);
    auto gpu_empty = to_cuda(empty, cuda);
    check_cuda(cudaStreamSynchronize(nullptr), "Finish building CUDA fixtures");

    {
        ModelExchange exchange(viewport, ordinal);
        const auto publish = [&](const GaussianCloud& source,
                                 uint64_t iteration,
                                 bool mutate = false) {
            return std::async(
                       std::launch::async,
                       [&] {
                           check_cuda(cudaSetDevice(ordinal),
                                      "Select device in producer");
                           const bool accepted = exchange.try_publish(
                               source, iteration, producer.stream);
                           if (accepted && mutate) {
                               check_cuda(
                                   cudaMemsetAsync(
                                       const_cast<float*>(
                                           source.sh_dc().data_ptr<float>()),
                                       0,
                                       static_cast<size_t>(source.size()) * 3 *
                                           sizeof(float),
                                       producer.stream),
                                   "Mutate producer model after publication");
                           }
                           return accepted;
                       })
                .get();
        };
        const auto render = [&] {
            viewport.prepare(camera, options);
            return viewport.read_rgb();
        };
        const auto show = [&](uint64_t iteration,
                              const GaussianCloud& expected) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(10);
            std::optional<ModelVersion> version;
            while (!(version = exchange.poll())) {
                require(std::chrono::steady_clock::now() < deadline,
                        "Timed out waiting for shared model");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            require(
                version->iteration == iteration &&
                    version->count == static_cast<uint32_t>(expected.size()) &&
                    version->sh_degree == expected.sh_degree(),
                "Incorrect shared model metadata");
            reference.set_cloud(expected);
            reference.prepare(camera, options);
            compare(render(), reference.read_rgb());
        };

        require(publish(gpu_a, 1, true), "Could not publish initial model");
        check_cuda(cudaStreamSynchronize(producer.stream),
                   "Finish changing the producer's initial model");
        show(1, a);
        require(publish(gpu_b, 2), "Could not publish second model");
        require(!publish(gpu_grown, 3),
                "Expected busy publication to be skipped");
        compare(render(), reference.read_rgb());
        show(2, b);
        require(!exchange.poll(),
                "Unexpected model after a skipped publication");
        require(publish(gpu_grown, 3),
                "Could not grow the returned model slot");
        show(3, grown);
        require(!exchange.poll(), "Unexpected model before reusing a slot");
        require(publish(gpu_d, 4), "Could not reuse the returned model slot");
        show(4, d);
        require(!exchange.poll(), "Unexpected model before empty publication");
        require(publish(gpu_empty, 5), "Could not publish an empty model");
        show(5, empty);
        require(!exchange.poll(), "Unexpected model before shutdown");
        require(publish(gpu_b, 6),
                "Could not publish pending model at shutdown");
    }
    check_cuda(cudaStreamQuery(producer.stream),
               "Drain pending copy on shutdown");
    viewport.prepare(camera, options);
    reference.set_cloud(empty);
    reference.prepare(camera, options);
    compare(viewport.read_rgb(), reference.read_rgb());
    std::cout << "CUDA/Vulkan model exchange checks passed on CUDA device "
              << ordinal << '\n';
}

}  // namespace
}  // namespace zsplat::viewer

int main(int argc, char** argv) {
    try {
        if (argc > 2)
            throw std::runtime_error(
                "Usage: zsplat_viewer_interop_check [CUDA ordinal]");
        size_t parsed = 0;
        const std::string argument = argc == 2 ? argv[1] : "0";
        const int ordinal = std::stoi(argument, &parsed);
        if (parsed != argument.size() || ordinal < 0)
            throw std::runtime_error("Expected a nonnegative CUDA ordinal");
        zsplat::viewer::check_exchange(ordinal);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
