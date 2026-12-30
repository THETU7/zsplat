#include "ModelExchange.h"

#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "cuda/PackModel.h"

namespace zsplat::viewer {
namespace {

void check_cuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(result));
}

class CudaDeviceGuard {
public:
    explicit CudaDeviceGuard(int ordinal) {
        check_cuda(cudaGetDevice(&previous_), "Query current CUDA device");
        changed_ = previous_ != ordinal;
        if (changed_)
            check_cuda(cudaSetDevice(ordinal), "Select CUDA interop device");
    }

    ~CudaDeviceGuard() {
        if (changed_) cudaSetDevice(previous_);
    }

private:
    int previous_ = 0;
    bool changed_ = false;
};

struct ExportFd {
    ~ExportFd() {
        if (value >= 0) close(value);
    }

    int value = -1;
};

template<typename Proc>
Proc device_proc(VkDevice device, const char* name) {
    auto proc = reinterpret_cast<Proc>(vkGetDeviceProcAddr(device, name));
    if (!proc) throw std::runtime_error(std::string("Missing Vulkan ") + name);
    return proc;
}

enum class SlotUse { Available, Pending, Active, Returning };

struct Slot {
    ~Slot() {
        if (copy_recorded) cudaEventSynchronize(copy_finished);
        if (copy_finished) cudaEventDestroy(copy_finished);
        if (mapped) cudaFree(mapped);
        if (cuda_memory) cudaDestroyExternalMemory(cuda_memory);
        if (cuda_timeline) cudaDestroyExternalSemaphore(cuda_timeline);
    }

    void initialize(const VulkanContext& context, VkDeviceSize capacity);
    uint64_t counter(VkDevice device) const {
        uint64_t counter = 0;
        check_vk(vkGetSemaphoreCounterValue(device, timeline.get(), &counter),
                 "Query model timeline");
        return counter;
    }

    DeviceObject<VkDeviceMemory, vkFreeMemory> memory;
    DeviceObject<VkBuffer, vkDestroyBuffer> buffer;
    DeviceObject<VkSemaphore, vkDestroySemaphore> timeline;
    cudaExternalMemory_t cuda_memory = nullptr;
    cudaExternalSemaphore_t cuda_timeline = nullptr;
    cudaEvent_t copy_finished = nullptr;
    float* mapped = nullptr;
    std::optional<GaussianCloud> retained_source;
    ModelVersion version{};
    VkDeviceSize capacity = 0;
    uint64_t value = 0;
    SlotUse use = SlotUse::Available;
    bool copy_recorded = false;
};

void Slot::initialize(const VulkanContext& context, VkDeviceSize bytes) {
    capacity = bytes;
    const auto device = context.device();

    VkExternalMemoryBufferCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkBufferCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    create.pNext = &external;
    create.size = bytes;
    create.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer handle = VK_NULL_HANDLE;
    check_vk(vkCreateBuffer(device, &create, nullptr, &handle),
             "Create shared model buffer");
    buffer = {device, handle};

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, handle, &requirements);
    VkMemoryDedicatedAllocateInfo dedicated{};
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated.buffer = handle;
    VkExportMemoryAllocateInfo export_memory{};
    export_memory.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    export_memory.pNext = &dedicated;
    export_memory.handleTypes = external.handleTypes;
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.pNext = &export_memory;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = context.memory_type(
        requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory allocation = VK_NULL_HANDLE;
    check_vk(vkAllocateMemory(device, &allocate, nullptr, &allocation),
             "Allocate shared model memory");
    memory = {device, allocation};
    check_vk(vkBindBufferMemory(device, handle, allocation, 0),
             "Bind shared model memory");

    VkMemoryGetFdInfoKHR memory_fd_info{};
    memory_fd_info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    memory_fd_info.memory = allocation;
    memory_fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    ExportFd memory_fd;
    const auto get_memory_fd =
        device_proc<PFN_vkGetMemoryFdKHR>(device, "vkGetMemoryFdKHR");
    check_vk(get_memory_fd(device, &memory_fd_info, &memory_fd.value),
             "Export shared model memory FD");
    cudaExternalMemoryHandleDesc import_memory{};
    import_memory.type = cudaExternalMemoryHandleTypeOpaqueFd;
    import_memory.handle.fd = memory_fd.value;
    import_memory.size = requirements.size;
    import_memory.flags = cudaExternalMemoryDedicated;
    check_cuda(cudaImportExternalMemory(&cuda_memory, &import_memory),
               "Import shared model memory");
    memory_fd.value = -1;  // CUDA owns the FD after a successful import.
    cudaExternalMemoryBufferDesc mapping{};
    mapping.size = bytes;
    void* pointer = nullptr;
    check_cuda(
        cudaExternalMemoryGetMappedBuffer(&pointer, cuda_memory, &mapping),
        "Map shared model in CUDA");
    mapped = static_cast<float*>(pointer);

    VkExportSemaphoreCreateInfo export_semaphore{};
    export_semaphore.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    export_semaphore.handleTypes =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkSemaphoreTypeCreateInfo type{};
    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.pNext = &export_semaphore;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo semaphore{};
    semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphore.pNext = &type;
    VkSemaphore semaphore_handle = VK_NULL_HANDLE;
    check_vk(vkCreateSemaphore(device, &semaphore, nullptr, &semaphore_handle),
             "Create shared model timeline");
    timeline = {device, semaphore_handle};

    VkSemaphoreGetFdInfoKHR semaphore_fd_info{};
    semaphore_fd_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    semaphore_fd_info.semaphore = semaphore_handle;
    semaphore_fd_info.handleType =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    ExportFd semaphore_fd;
    const auto get_semaphore_fd =
        device_proc<PFN_vkGetSemaphoreFdKHR>(device, "vkGetSemaphoreFdKHR");
    check_vk(get_semaphore_fd(device, &semaphore_fd_info, &semaphore_fd.value),
             "Export shared model timeline FD");
    cudaExternalSemaphoreHandleDesc import_semaphore{};
    import_semaphore.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    import_semaphore.handle.fd = semaphore_fd.value;
    check_cuda(cudaImportExternalSemaphore(&cuda_timeline, &import_semaphore),
               "Import shared model timeline");
    semaphore_fd.value = -1;
    check_cuda(cudaEventCreateWithFlags(&copy_finished, cudaEventDisableTiming),
               "Create model copy completion event");
}

ModelField model_field(const zt::Tensor& tensor) {
    return {tensor.data_ptr<float>(), tensor.strides()[0], tensor.strides()[1]};
}

void transfer_ownership(VkCommandBuffer cmd,
                        uint32_t family,
                        VkBuffer buffer,
                        bool acquire) {
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = acquire ? 0 : VK_ACCESS_SHADER_READ_BIT;
    barrier.dstAccessMask = acquire ? VK_ACCESS_SHADER_READ_BIT : 0;
    barrier.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : family;
    barrier.dstQueueFamilyIndex = acquire ? family : VK_QUEUE_FAMILY_EXTERNAL;
    barrier.buffer = buffer;
    barrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,
                         0,
                         nullptr,
                         1,
                         &barrier,
                         0,
                         nullptr);
}

}  // namespace

struct ModelExchange::State {
    GaussianRaster& raster;
    VulkanContext& context;
    int ordinal;
    std::mutex mutex;
    std::array<std::unique_ptr<Slot>, 2> slots;
    Slot* active = nullptr;
    std::optional<uint64_t> last_iteration;
    bool failed = false;

    State(GaussianRaster& raster, VulkanContext& context, int ordinal)
        : raster(raster), context(context), ordinal(ordinal) {}
};

DeviceUuid cuda_device_uuid(int ordinal) {
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, ordinal),
               "Query CUDA device UUID");
    DeviceUuid uuid{};
    static_assert(sizeof(properties.uuid.bytes) == uuid.size());
    std::memcpy(uuid.data(), properties.uuid.bytes, uuid.size());
    return uuid;
}

ModelExchange::ModelExchange(GaussianRaster& raster, int cuda_ordinal) {
    auto& context = raster.context_;
    ZT_CHECK(context.interop_device() == cuda_device_uuid(cuda_ordinal),
             "Vulkan context must enable interop for the producer CUDA UUID");
    int supported = 0;
    check_cuda(
        cudaDeviceGetAttribute(&supported,
                               cudaDevAttrTimelineSemaphoreInteropSupported,
                               cuda_ordinal),
        "Query CUDA timeline support");
    ZT_CHECK(supported, "CUDA device does not support external timelines");
    state_ = std::make_unique<State>(raster, context, cuda_ordinal);
}

ModelExchange::~ModelExchange() {
    auto& state = *state_;
    // No Vulkan submission waits on a future CUDA signal, and CUDA waits only
    // on values already reached. Waiting here cannot form a queue cycle.
    vkDeviceWaitIdle(state.context.device());
    state.raster.clear_shared_cloud();

    int previous = state.ordinal;
    cudaGetDevice(&previous);
    cudaSetDevice(state.ordinal);
    for (auto& slot : state.slots) slot.reset();
    cudaSetDevice(previous);
}

bool ModelExchange::try_publish(const GaussianCloud& cloud,
                                uint64_t iteration,
                                cudaStream_t training_stream) {
    auto& state = *state_;
    const auto device = cloud.means().device();
    ZT_CHECK(device.is_cuda() && device.index() == state.ordinal,
             "Model source must reside on the matched CUDA device");
    const auto coefficients =
        static_cast<uint32_t>(1 + sh_rest_count(cloud.sh_degree()));
    const auto rows = static_cast<uint64_t>(cloud.size());
    const auto row_bytes = (11 + 3 * coefficients) * sizeof(float);
    const auto allocated_rows = std::max<uint64_t>(1, rows);
    const auto limit = state.context.limits().maxStorageBufferRange;
    ZT_CHECK(allocated_rows <= limit / row_bytes,
             "Shared model exceeds Vulkan storage buffer limit");
    const VkDeviceSize bytes = allocated_rows * row_bytes;

    std::unique_lock<std::mutex> lock(state.mutex, std::try_to_lock);
    if (!lock) return false;
    ZT_CHECK(!state.failed, "CUDA model exchange has failed");
    ZT_CHECK(!state.last_iteration || iteration > *state.last_iteration,
             "Published model iterations must increase");
    CudaDeviceGuard guard(state.ordinal);

    std::unique_ptr<Slot>* selected = nullptr;
    for (auto& slot : state.slots) {
        if (!slot) {
            if (!selected) selected = &slot;
            continue;
        }
        if (slot->copy_recorded) {
            const auto status = cudaEventQuery(slot->copy_finished);
            if (status == cudaErrorNotReady) continue;
            check_cuda(status, "Check completed model copy");
            slot->retained_source.reset();
            slot->copy_recorded = false;
        }
        const bool obsolete =
            slot->use == SlotUse::Pending && state.active &&
            slot->version.iteration < state.active->version.iteration;
        if (slot->use != SlotUse::Available && !obsolete) continue;
        if (slot->capacity >= bytes) {
            selected = &slot;
            continue;
        }
        if (!selected || !*selected) selected = &slot;
    }
    if (!selected) return false;

    auto& entry = *selected;
    if (!entry || entry->capacity < bytes) {
        const auto capacity =
            entry ? std::max(bytes,
                             std::min<VkDeviceSize>(limit, 2 * entry->capacity))
                  : bytes;
        auto replacement = std::make_unique<Slot>();
        replacement->initialize(state.context, capacity);
        entry = std::move(replacement);
    }
    auto& slot = *entry;
    slot.retained_source = cloud;
    const ModelFields fields{model_field(cloud.means()),
                             model_field(cloud.log_scales()),
                             model_field(cloud.rotations()),
                             model_field(cloud.opacity_logits()),
                             model_field(cloud.sh_dc()),
                             model_field(cloud.sh_rest()),
                             cloud.sh_rest().strides()[2]};
    const auto count = static_cast<uint32_t>(rows);
    try {
        if (slot.value) {
            cudaExternalSemaphoreWaitParams wait{};
            wait.params.fence.value = slot.value;
            check_cuda(cudaWaitExternalSemaphoresAsync(
                           &slot.cuda_timeline, &wait, 1, training_stream),
                       "Wait for returned model slot in CUDA");
        }
        check_cuda(
            pack_model(
                slot.mapped, fields, count, coefficients, training_stream),
            "Pack CUDA model into shared Vulkan buffer");
        cudaExternalSemaphoreSignalParams signal{};
        signal.params.fence.value = slot.value + 1;
        check_cuda(cudaSignalExternalSemaphoresAsync(
                       &slot.cuda_timeline, &signal, 1, training_stream),
                   "Signal published model from CUDA");
        check_cuda(cudaEventRecord(slot.copy_finished, training_stream),
                   "Record model copy completion");
    } catch (...) {
        state.failed = true;
        cudaStreamSynchronize(training_stream);
        throw;
    }
    slot.copy_recorded = true;
    ++slot.value;
    slot.version = {
        iteration, count, cloud.sh_degree(), std::chrono::steady_clock::now()};
    slot.use = SlotUse::Pending;
    state.last_iteration = iteration;
    return true;
}

std::optional<ModelVersion> ModelExchange::poll() {
    auto& state = *state_;
    std::unique_lock<std::mutex> lock(state.mutex, std::try_to_lock);
    if (!lock || !state.context.ready()) return {};
    ZT_CHECK(!state.failed, "CUDA model exchange has failed");

    Slot* newest = nullptr;
    for (auto& slot : state.slots) {
        if (!slot) continue;
        // The exchange submission's fence also covers the return signal, so
        // the producer may now destroy this slot when replacing it.
        if (slot->use == SlotUse::Returning) slot->use = SlotUse::Available;
        if (slot->use != SlotUse::Pending ||
            (state.active &&
             slot->version.iteration <= state.active->version.iteration) ||
            (newest && slot->version.iteration <= newest->version.iteration) ||
            slot->counter(state.context.device()) < slot->value)
            continue;
        newest = slot.get();
    }
    if (!newest) return {};

    state.raster.reserve_projection(newest->version.count);
    const auto cmd = state.context.begin();
    const auto family = state.context.queue_family();
    TimelinePoint returned{};
    if (state.active) {
        transfer_ownership(cmd, family, state.active->buffer.get(), false);
        returned = {state.active->timeline.get(), state.active->value + 1};
    }
    transfer_ownership(cmd, family, newest->buffer.get(), true);
    state.context.submit_external({newest->timeline.get(), newest->value},
                                  returned);
    if (state.active) {
        state.active->value = returned.value;
        state.active->use = SlotUse::Returning;
    }
    newest->use = SlotUse::Active;
    state.active = newest;
    const auto coefficients =
        static_cast<uint32_t>(1 + sh_rest_count(newest->version.sh_degree));
    state.raster.bind_shared_cloud(newest->buffer.get(),
                                   newest->capacity,
                                   newest->version.count,
                                   coefficients);
    return newest->version;
}

}  // namespace zsplat::viewer
