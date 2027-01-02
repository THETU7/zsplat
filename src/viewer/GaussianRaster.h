#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "DisplaySettings.h"
#include "VulkanContext.h"
#include "zsplat/Raster.h"

namespace zsplat::viewer {

struct GuideVertex {
    // World coordinates, or normalized screen XY for nonlinear lenses.
    std::array<float, 3> position;
    std::array<float, 3> color;
    // World-space center and bounding radius. A zero radius leaves axes fixed.
    std::array<float, 4> marker{};
};

class GaussianRaster {
public:
    explicit GaussianRaster(VulkanContext& context);

    // Copies raw CPU tensors into viewer-owned device memory.
    void set_cloud(const GaussianCloud& cloud);
    void set_guides(const std::vector<GuideVertex>& vertices);
    void prepare(const Camera& camera,
                 const RenderOptions& options,
                 const DisplaySettings& display = {});
    void record_composite(VkCommandBuffer cmd) const;
    std::vector<float> read_rgb();
    // Render one Normal frame and copy both float buffers to the host.
    struct GeometryFrame {
        std::vector<float> pixels;  // Interleaved normal RGB and median depth.
        std::vector<float> expected_depth;
    };
    GeometryFrame read_geometry();
    // Read median depth (radial for fisheye/panorama, otherwise Z) from the
    // last completed composite. Coordinates are render pixels. Zero means no
    // surface at 50% opacity.
    float read_depth(uint32_t x, uint32_t y);

    // Three VkRect2D headers followed by tightly packed RGBA8 pixels.
    void set_overlay(const void* data, VkDeviceSize bytes);
    void create_display(VkRenderPass pass, bool srgb);
    void release_display();
    void record_display(VkCommandBuffer cmd, VkExtent2D output) const;

private:
    friend class ModelExchange;

    struct Work {
        uint32_t size;
        uint32_t width;
        uint32_t step;
        uint32_t capacity;
    };

    Buffer upload(const void* source,
                  VkDeviceSize bytes,
                  VkBufferUsageFlags usage);
    Buffer storage(VkDeviceSize bytes, VkBufferUsageFlags extra_usage = 0);
    void descriptor(uint32_t binding, const Buffer& buffer);
    void descriptor(uint32_t binding, VkBuffer buffer, VkDeviceSize bytes);
    void reserve_projection(uint32_t count);
    void bind_shared_cloud(VkBuffer buffer,
                           VkDeviceSize bytes,
                           uint32_t count,
                           uint32_t coefficients);
    void clear_shared_cloud();
    void reserve_bins(uint32_t capacity);
    void compute(VkCommandBuffer cmd,
                 VkPipeline pipeline,
                 const Work& work) const;
    void copy_pixels(VkCommandBuffer cmd,
                     Buffer& host,
                     VkDeviceSize offset,
                     Buffer* expected = nullptr);
    void dispatch_linear(VkCommandBuffer cmd, uint32_t groups) const;
    uint32_t record_radix_sort(VkCommandBuffer cmd) const;

    VulkanContext& context_;
    Buffer camera_, model_, projected_, bins_, merge_bins_, counter_,
        counter_readback_;
    Buffer image_, guides_, radix_scratch_, overlay_pixels_;
    std::array<VkRect2D, 3> overlay_rects_{};
    DeviceObject<VkDescriptorSetLayout, vkDestroyDescriptorSetLayout>
        descriptors_;
    DeviceObject<VkDescriptorPool, vkDestroyDescriptorPool> pool_;
    DeviceObject<VkPipelineLayout, vkDestroyPipelineLayout> layout_;
    DeviceObject<VkPipeline, vkDestroyPipeline> project_, nonlinear_project_,
        panorama_composite_, sort_, merge_, composite_, depth_, normal_,
        screen_, lines_, overlay_;
    DeviceObject<VkPipeline, vkDestroyPipeline> radix_count_, radix_scan_,
        radix_scatter_;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    uint32_t count_ = 0, coefficients_ = 1, guide_count_ = 0;
    CameraModel model_type_ = CameraModel::Pinhole;
    RenderMode mode_ = RenderMode::Rgb;
    bool shared_cloud_ = false;
    uint32_t capacity_ = 0, instances_ = 0;
    VkExtent2D extent_{}, grid_{};
};

}  // namespace zsplat::viewer
