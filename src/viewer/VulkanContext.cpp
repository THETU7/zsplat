#include "VulkanContext.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace zsplat::viewer {

void check_vk(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " (VkResult " +
                                 std::to_string(result) + ")");
    }
}

VulkanContext::VulkanContext(VkInstance instance,
                             VkSurfaceKHR surface,
                             uint32_t instance_version)
    : instance_(instance),
      owns_instance_(!instance),
      instance_version_(instance_version) {
    try {
        if (owns_instance_) {
            VkApplicationInfo app{};
            app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
            app.pApplicationName = "zsplat_viewer";
            const auto enumerate_version =
                reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
                    vkGetInstanceProcAddr(VK_NULL_HANDLE,
                                          "vkEnumerateInstanceVersion"));
            if (enumerate_version) {
                uint32_t supported = VK_API_VERSION_1_0;
                check_vk(enumerate_version(&supported), "Query Vulkan version");
                if (supported >= VK_API_VERSION_1_1)
                    instance_version_ = VK_API_VERSION_1_1;
            }
            app.apiVersion = instance_version_;
            VkInstanceCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            info.pApplicationInfo = &app;
            check_vk(vkCreateInstance(&info, nullptr, &instance_),
                     "Create Vulkan instance");
        }
        initialize(surface);
    } catch (...) {
        release();
        throw;
    }
}

void VulkanContext::initialize(VkSurfaceKHR surface) {
    uint32_t count = 0;
    check_vk(vkEnumeratePhysicalDevices(instance_, &count, nullptr),
             "Count Vulkan devices");
    std::vector<VkPhysicalDevice> devices(count);
    check_vk(vkEnumeratePhysicalDevices(instance_, &count, devices.data()),
             "List Vulkan devices");
    int best_score = -1;
    uint32_t family = 0;
    for (VkPhysicalDevice physical : devices) {
        if (surface) {
            uint32_t extensions_count = 0;
            check_vk(vkEnumerateDeviceExtensionProperties(
                         physical, nullptr, &extensions_count, nullptr),
                     "Count Vulkan device extensions");
            std::vector<VkExtensionProperties> extensions(extensions_count);
            check_vk(
                vkEnumerateDeviceExtensionProperties(
                    physical, nullptr, &extensions_count, extensions.data()),
                "List Vulkan device extensions");
            bool swapchain = false;
            for (const auto& extension : extensions) {
                if (std::strcmp(extension.extensionName,
                                VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0)
                    swapchain = true;
            }
            if (!swapchain) continue;
        }

        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical, &properties);
        if (properties.limits.maxComputeWorkGroupInvocations < 256 ||
            properties.limits.maxPerStageDescriptorStorageBuffers < 6)
            continue;
        int score =
            properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2
            : properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
                ? 1
                : 0;
        if (score <= best_score) continue;
        uint32_t families_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(
            physical, &families_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(families_count);
        vkGetPhysicalDeviceQueueFamilyProperties(
            physical, &families_count, families.data());
        constexpr VkQueueFlags flags =
            VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT;
        for (uint32_t i = 0; i < families_count; ++i) {
            if ((families[i].queueFlags & flags) != flags ||
                !families[i].queueCount)
                continue;
            if (surface) {
                VkBool32 present = VK_FALSE;
                check_vk(vkGetPhysicalDeviceSurfaceSupportKHR(
                             physical, i, surface, &present),
                         "Query Vulkan presentation support");
                if (!present) continue;
            }
            best_score = score;
            physical_ = physical;
            limits_ = properties.limits;
            family = i;
            break;
        }
    }
    if (!physical_)
        throw std::runtime_error("No suitable Vulkan graphics/compute device");

    if (instance_version_ >= VK_API_VERSION_1_1 &&
        limits_.maxPerStageDescriptorStorageBuffers >= 7 &&
        limits_.maxComputeWorkGroupSize[0] >= 256 &&
        limits_.maxComputeSharedMemorySize >= 42 * 1024) {
        VkPhysicalDeviceSubgroupProperties subgroup{};
        subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &subgroup;
        vkGetPhysicalDeviceProperties2(physical_, &properties);
        constexpr VkSubgroupFeatureFlags features =
            VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_BALLOT_BIT;
        radix_sort_ =
            properties.properties.apiVersion >= VK_API_VERSION_1_1 &&
            subgroup.subgroupSize == 32 &&
            (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
            (subgroup.supportedOperations & features) == features;
    }

    const float priority = 1.0F;
    VkDeviceQueueCreateInfo queue{};
    queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue.queueFamilyIndex = family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    VkDeviceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queue;
    const char* extension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    if (surface) {
        info.enabledExtensionCount = 1;
        info.ppEnabledExtensionNames = &extension;
    }
    check_vk(vkCreateDevice(physical_, &info, nullptr, &device_),
             "Create Vulkan device");
    vkGetDeviceQueue(device_, family, 0, &queue_);

    VkCommandPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = family;
    check_vk(vkCreateCommandPool(device_, &pool, nullptr, &pool_),
             "Create Vulkan command pool");

    VkCommandBufferAllocateInfo commands{};
    commands.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commands.commandPool = pool_;
    commands.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commands.commandBufferCount = 1;
    check_vk(vkAllocateCommandBuffers(device_, &commands, &commands_),
             "Allocate Vulkan command buffer");

    VkFenceCreateInfo fence{};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    check_vk(vkCreateFence(device_, &fence, nullptr, &fence_),
             "Create Vulkan submission fence");
}

VulkanContext::~VulkanContext() { release(); }

void VulkanContext::release() {
    if (device_) {
        vkDeviceWaitIdle(device_);
        if (fence_) vkDestroyFence(device_, fence_, nullptr);
        if (pool_) vkDestroyCommandPool(device_, pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (owns_instance_ && instance_) vkDestroyInstance(instance_, nullptr);
}

uint32_t VulkanContext::memory_type(uint32_t allowed,
                                    VkMemoryPropertyFlags flags) const {
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(physical_, &properties);
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
        if ((allowed & (1U << i)) &&
            (properties.memoryTypes[i].propertyFlags & flags) == flags)
            return i;
    }
    throw std::runtime_error("No compatible Vulkan buffer memory type");
}

VkCommandBuffer VulkanContext::begin() {
    wait_for_submission();
    check_vk(vkResetCommandBuffer(commands_, 0), "Reset Vulkan command buffer");
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check_vk(vkBeginCommandBuffer(commands_, &info),
             "Begin Vulkan command buffer");
    return commands_;
}

bool VulkanContext::ready() const {
    const auto status = vkGetFenceStatus(device_, fence_);
    if (status == VK_NOT_READY) return false;
    check_vk(status, "Check Vulkan submission fence");
    return true;
}

void VulkanContext::submit_async(VkSemaphore wait, VkSemaphore signal) {
    check_vk(vkEndCommandBuffer(commands_), "End Vulkan command buffer");
    check_vk(vkResetFences(device_, 1, &fence_),
             "Reset Vulkan submission fence");
    VkSubmitInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    info.commandBufferCount = 1;
    info.pCommandBuffers = &commands_;
    constexpr VkPipelineStageFlags stage =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (wait) {
        info.waitSemaphoreCount = 1;
        info.pWaitSemaphores = &wait;
        info.pWaitDstStageMask = &stage;
    }
    if (signal) {
        info.signalSemaphoreCount = 1;
        info.pSignalSemaphores = &signal;
    }
    check_vk(vkQueueSubmit(queue_, 1, &info, fence_), "Submit Vulkan frame");
}

void VulkanContext::wait_for_submission() const {
    check_vk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX),
             "Wait for Vulkan frame");
}

void VulkanContext::submit(VkSemaphore wait, VkSemaphore signal) {
    submit_async(wait, signal);
    wait_for_submission();
}

void VulkanContext::wait_idle() const {
    check_vk(vkDeviceWaitIdle(device_), "Wait for Vulkan device");
}

Buffer::Buffer(const VulkanContext& context,
               VkDeviceSize size,
               VkBufferUsageFlags usage,
               bool host_visible)
    : device_(context.device()), size_(size) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size_;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    check_vk(vkCreateBuffer(device_, &info, nullptr, &buffer),
             "Create Vulkan buffer");
    buffer_ = {device_, buffer};

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device_, buffer, &requirements);
    const VkMemoryPropertyFlags flags =
        host_visible ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                     : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex =
        context.memory_type(requirements.memoryTypeBits, flags);
    VkDeviceMemory memory = VK_NULL_HANDLE;
    check_vk(vkAllocateMemory(device_, &allocate, nullptr, &memory),
             "Allocate Vulkan buffer memory");
    memory_ = {device_, memory};
    check_vk(vkBindBufferMemory(device_, buffer, memory, 0),
             "Bind Vulkan buffer memory");
}

void Buffer::write(const void* source, VkDeviceSize bytes) const {
    void* mapped = nullptr;
    check_vk(vkMapMemory(device_, memory_.get(), 0, bytes, 0, &mapped),
             "Map Vulkan upload");
    std::memcpy(mapped, source, static_cast<size_t>(bytes));
    vkUnmapMemory(device_, memory_.get());
}

void Buffer::read(void* destination, VkDeviceSize bytes) const {
    void* mapped = nullptr;
    check_vk(vkMapMemory(device_, memory_.get(), 0, bytes, 0, &mapped),
             "Map Vulkan readback");
    std::memcpy(destination, mapped, static_cast<size_t>(bytes));
    vkUnmapMemory(device_, memory_.get());
}

void memory_barrier(VkCommandBuffer cmd,
                    VkPipelineStageFlags from,
                    VkAccessFlags writes,
                    VkPipelineStageFlags to,
                    VkAccessFlags access) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = writes;
    barrier.dstAccessMask = access;
    vkCmdPipelineBarrier(cmd, from, to, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

}  // namespace zsplat::viewer
