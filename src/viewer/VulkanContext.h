#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <utility>

#include <vulkan/vulkan.h>

namespace zsplat::viewer {

void check_vk(VkResult result, const char* operation);

using DeviceUuid = std::array<uint8_t, VK_UUID_SIZE>;

struct TimelinePoint {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    uint64_t value = 0;
};

template<typename Handle, auto Destroy>
class DeviceObject {
public:
    DeviceObject() = default;
    DeviceObject(VkDevice device, Handle handle)
        : device_(device), handle_(handle) {}
    ~DeviceObject() { reset(); }
    DeviceObject(const DeviceObject&) = delete;
    DeviceObject& operator=(const DeviceObject&) = delete;
    DeviceObject(DeviceObject&& other) noexcept { swap(other); }
    DeviceObject& operator=(DeviceObject&& other) noexcept {
        swap(other);
        return *this;
    }

    void reset() {
        if (handle_) Destroy(device_, handle_, nullptr);
        handle_ = VK_NULL_HANDLE;
    }
    Handle get() const { return handle_; }

private:
    void swap(DeviceObject& other) noexcept {
        std::swap(device_, other.device_);
        std::swap(handle_, other.handle_);
    }

    VkDevice device_ = VK_NULL_HANDLE;
    Handle handle_ = VK_NULL_HANDLE;
};

class VulkanContext {
public:
    // A null instance creates a standalone context for the offscreen check.
    explicit VulkanContext(VkInstance instance = VK_NULL_HANDLE,
                           VkSurfaceKHR surface = VK_NULL_HANDLE,
                           uint32_t instance_version = VK_API_VERSION_1_0,
                           std::optional<DeviceUuid> interop_device = {});
    ~VulkanContext();
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    VkPhysicalDevice physical() const { return physical_; }
    VkDevice device() const { return device_; }
    VkQueue queue() const { return queue_; }
    uint32_t queue_family() const { return family_; }
    const std::optional<DeviceUuid>& interop_device() const {
        return interop_device_;
    }
    const VkPhysicalDeviceLimits& limits() const { return limits_; }
    struct MemoryBudget {
        uint64_t used = 0, budget = 0;
    };
    MemoryBudget memory_budget() const;
    bool supports_radix_sort() const { return radix_sort_; }
    uint32_t memory_type(uint32_t allowed, VkMemoryPropertyFlags flags) const;

    VkCommandBuffer begin();
    bool ready() const;
    void submit_async(VkSemaphore wait, VkSemaphore signal);
    void submit(VkSemaphore wait = VK_NULL_HANDLE,
                VkSemaphore signal = VK_NULL_HANDLE);
    void submit_external(TimelinePoint wait, TimelinePoint signal);
    void wait_idle() const;

private:
    void wait_for_submission() const;
    void submit_commands(VkSubmitInfo info);
    void initialize(VkSurfaceKHR surface);
    void release();

    VkInstance instance_;
    bool owns_instance_;
    uint32_t instance_version_;
    std::optional<DeviceUuid> interop_device_;
    bool has_budget_ = false;
    bool radix_sort_ = false;
    uint32_t family_ = 0;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceLimits limits_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer commands_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
};

class Buffer {
public:
    Buffer() = default;
    Buffer(const VulkanContext& context,
           VkDeviceSize size,
           VkBufferUsageFlags usage,
           bool host_visible = false);

    VkBuffer get() const { return buffer_.get(); }
    VkDeviceSize size() const { return size_; }
    void write(const void* source, VkDeviceSize bytes) const;
    void read(void* destination, VkDeviceSize bytes) const;

private:
    // Destroy the buffer before freeing its bound memory.
    DeviceObject<VkDeviceMemory, vkFreeMemory> memory_;
    DeviceObject<VkBuffer, vkDestroyBuffer> buffer_;
    VkDevice device_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
};

void memory_barrier(VkCommandBuffer cmd,
                    VkPipelineStageFlags from,
                    VkAccessFlags writes,
                    VkPipelineStageFlags to,
                    VkAccessFlags access);

}  // namespace zsplat::viewer
