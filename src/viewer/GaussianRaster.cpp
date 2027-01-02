#include "GaussianRaster.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace zsplat::viewer {
namespace {

#include "composite_comp.h"
#include "depth_comp.h"
#include "lines_frag.h"
#include "lines_vert.h"
#include "merge_comp.h"
#include "normal_comp.h"
#include "overlay_frag.h"
#include "project_comp.h"
#include "radix_count_comp.h"
#include "radix_scan_comp.h"
#include "radix_scatter_comp.h"
#include "screen_frag.h"
#include "screen_vert.h"
#include "sort_comp.h"

constexpr uint32_t kTileSize = 16, kSortBlock = 256, kLinearBlock = 128;
constexpr uint32_t kRadixDigits = 256, kRadixPartition = 2048;
constexpr uint32_t kRadixMinInstances = 16384;
constexpr VkDeviceSize kSplatBytes = 48, kEntryBytes = 16, kPixelBytes = 16;
constexpr VkDeviceSize kCounterBytes = 3 * sizeof(uint32_t);
constexpr VkPipelineStageFlags kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

struct alignas(16) CameraData {
    std::array<std::array<float, 4>, 3> rows;
    std::array<float, 4> eye;
    std::array<float, 4> intrinsics;
    std::array<uint32_t, 4> dimensions;
    std::array<float, 4> background;
    std::array<float, 2> clipping;
    uint32_t sh_limit;
    CameraModel model;
    std::array<float, 2> depth_range;
    uint32_t mode;
    uint32_t depth_flags;
    std::array<float, 4> radial;
    std::array<float, 4> extra;
    float distortion_limit_squared;
};
static_assert(sizeof(CameraData) == 192);
static_assert(offsetof(CameraData, distortion_limit_squared) == 176);
static_assert(offsetof(CameraData, radial) == 144);
static_assert(offsetof(CameraData, model) == 124);
static_assert(static_cast<uint32_t>(CameraModel::Orthographic) == 1);

static_assert(static_cast<uint32_t>(CameraModel::Fisheye) == 2);
static_assert(static_cast<uint32_t>(CameraModel::Equirectangular) == 3);
static_assert(static_cast<uint32_t>(CameraModel::OpenCV) == 4);
static_assert(static_cast<uint32_t>(CameraModel::ThinPrismFisheye) == 5);

CameraData camera_data(const Camera& camera,
                       const RenderOptions& options,
                       VkExtent2D extent,
                       VkExtent2D grid) {
    CameraData data{};
    const auto rotation = pose_rotation_matrix(camera.pose());
    for (size_t row = 0; row < 3; ++row) {
        const float t = camera.pose().translation[row];
        data.rows[row] = {
            rotation[3 * row], rotation[3 * row + 1], rotation[3 * row + 2], t};
        for (size_t axis = 0; axis < 3; ++axis)
            data.eye[axis] -= rotation[3 * row + axis] * t;
    }
    data.model = camera.model();
    data.distortion_limit_squared = camera.distortion_limit_squared();
    if (data.model == CameraModel::Orthographic) {
        const auto& k = camera.intrinsics_as<OrthographicIntrinsics>();
        data.intrinsics = {k.sx, k.sy, k.cx, k.cy};
    } else if (data.model == CameraModel::Fisheye) {
        const auto& k = camera.intrinsics_as<FisheyeIntrinsics>();
        data.intrinsics = {k.fx, k.fy, k.cx, k.cy};
        data.radial = k.radial;
    } else if (data.model == CameraModel::Equirectangular) {
        constexpr float pi = 3.14159265358979323846F;
        const float x = 0.5F * static_cast<float>(extent.width);
        const float y = 0.5F * static_cast<float>(extent.height);
        data.intrinsics = {x / pi, 2 * y / pi, x, y};
    } else if (data.model == CameraModel::OpenCV) {
        const auto& k = camera.intrinsics_as<OpenCVIntrinsics>();
        data.intrinsics = {k.fx, k.fy, k.cx, k.cy};
        data.radial = k.radial;
        data.radial[3] = 0;
        data.extra = {k.tangential[0], k.tangential[1], 0, 0};
    } else if (data.model == CameraModel::ThinPrismFisheye) {
        const auto& k = camera.intrinsics_as<ThinPrismFisheyeIntrinsics>();
        data.intrinsics = {k.fx, k.fy, k.cx, k.cy};
        data.radial = k.radial;
        data.extra = {k.tangential[0], k.tangential[1], k.prism[0], k.prism[1]};
    } else {
        const auto& k = camera.intrinsics_as<PinholeIntrinsics>();
        data.intrinsics = {k.fx, k.fy, k.cx, k.cy};
    }
    const auto finite = [](const auto& values) {
        return std::all_of(values.begin(), values.end(), [](float v) {
            return std::isfinite(v);
        });
    };
    ZT_CHECK(data.intrinsics[0] > 0 && data.intrinsics[1] > 0 &&
                 finite(data.intrinsics) && finite(data.radial) &&
                 finite(data.extra),
             "Invalid viewer camera intrinsics");
    data.dimensions = {extent.width, extent.height, grid.width, grid.height};
    std::copy(options.background.begin(),
              options.background.end(),
              data.background.begin());
    data.eye[3] = options.mip_variance;
    data.background[3] = options.scale_modifier;
    return data;
}

uint32_t groups_for(uint32_t size, uint32_t group) {
    return size / group + (size % group != 0);
}

template<size_t N>
auto shader(VkDevice device, const uint32_t (&words)[N]) {
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = sizeof(words);
    info.pCode = words;
    VkShaderModule result = VK_NULL_HANDLE;
    check_vk(vkCreateShaderModule(device, &info, nullptr, &result),
             "Create viewer shader");
    return DeviceObject<VkShaderModule, vkDestroyShaderModule>(device, result);
}

VkPipelineShaderStageCreateInfo stage(VkShaderStageFlagBits flags,
                                      VkShaderModule shader) {
    VkPipelineShaderStageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage = flags;
    info.module = shader;
    info.pName = "main";
    return info;
}

template<size_t N>
auto compute_pipeline(VkDevice device,
                      VkPipelineLayout layout,
                      const uint32_t (&words)[N],
                      bool specialize = false) {
    const auto module = shader(device, words);
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage = stage(VK_SHADER_STAGE_COMPUTE_BIT, module.get());
    const VkBool32 enabled = VK_TRUE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(enabled)};
    const VkSpecializationInfo info_enabled{
        1, &entry, sizeof(enabled), &enabled};
    if (specialize) info.stage.pSpecializationInfo = &info_enabled;
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    check_vk(vkCreateComputePipelines(
                 device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
             "Create viewer compute pipeline");
    return DeviceObject<VkPipeline, vkDestroyPipeline>(device, pipeline);
}

auto display_pipeline(VkDevice device,
                      VkPipelineLayout layout,
                      VkRenderPass pass,
                      VkShaderModule vertex,
                      VkShaderModule fragment,
                      bool guides,
                      bool srgb,
                      bool overlay = false) {
    VkPipelineShaderStageCreateInfo stages[] = {
        stage(VK_SHADER_STAGE_VERTEX_BIT, vertex),
        stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment)};
    const VkBool32 encode = srgb ? VK_TRUE : VK_FALSE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(encode)};
    const VkSpecializationInfo specialization{
        1, &entry, sizeof(encode), &encode};
    if (!guides) stages[1].pSpecializationInfo = &specialization;

    VkPipelineVertexInputStateCreateInfo input{};
    input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    const VkVertexInputBindingDescription binding{
        0, sizeof(GuideVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attributes[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GuideVertex, position)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GuideVertex, color)},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(GuideVertex, marker)}};
    if (guides) {
        input.vertexBindingDescriptionCount = 1;
        input.pVertexBindingDescriptions = &binding;
        input.vertexAttributeDescriptionCount = 3;
        input.pVertexAttributeDescriptions = attributes;
    }
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = guides ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                               : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.lineWidth = 1;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    VkPipelineMultisampleStateCreateInfo samples{};
    samples.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (overlay) {
        attachment.blendEnable = VK_TRUE;
        attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    }
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;

    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                     VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &samples;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    info.renderPass = pass;
    VkPipeline pipeline = VK_NULL_HANDLE;
    check_vk(vkCreateGraphicsPipelines(
                 device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
             "Create viewer display pipeline");
    return DeviceObject<VkPipeline, vkDestroyPipeline>(device, pipeline);
}

}  // namespace

GaussianRaster::GaussianRaster(VulkanContext& context) : context_(context) {
    const auto device = context_.device();
    std::array<VkDescriptorSetLayoutBinding, 9> bindings{};
    const uint32_t binding_count = context.supports_radix_sort() ? 8 : 7;
    for (uint32_t i = 0; i < binding_count; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                            : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[0].stageFlags |=
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[5].stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo descriptors{};
    descriptors.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    auto& hud = bindings[binding_count];
    hud.binding = 8;
    hud.descriptorCount = 1;
    hud.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    hud.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    descriptors.bindingCount = binding_count + 1;
    descriptors.pBindings = bindings.data();
    VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
    check_vk(vkCreateDescriptorSetLayout(
                 device, &descriptors, nullptr, &descriptor_layout),
             "Create viewer descriptor layout");
    descriptors_ = {device, descriptor_layout};

    const VkPushConstantRange push{
        VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Work)};
    VkPipelineLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &descriptor_layout;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &push;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    check_vk(vkCreatePipelineLayout(device, &layout, nullptr, &pipeline_layout),
             "Create viewer pipeline layout");
    layout_ = {device, pipeline_layout};

    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, binding_count}};
    VkDescriptorPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = 1;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    check_vk(vkCreateDescriptorPool(device, &pool, nullptr, &descriptor_pool),
             "Create viewer descriptor pool");
    pool_ = {device, descriptor_pool};
    VkDescriptorSetAllocateInfo set{};
    set.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set.descriptorPool = descriptor_pool;
    set.descriptorSetCount = 1;
    set.pSetLayouts = &descriptor_layout;
    check_vk(vkAllocateDescriptorSets(device, &set, &set_),
             "Allocate viewer descriptors");

    camera_ = Buffer(
        context_, sizeof(CameraData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    counter_readback_ = Buffer(
        context_, sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    descriptor(0, camera_);
    project_ = compute_pipeline(device, layout_.get(), project_comp);
    nonlinear_project_ =
        compute_pipeline(device, layout_.get(), project_comp, true);
    panorama_composite_ =
        compute_pipeline(device, layout_.get(), composite_comp, true);
    sort_ = compute_pipeline(device, layout_.get(), sort_comp);
    merge_ = compute_pipeline(device, layout_.get(), merge_comp);
    if (context.supports_radix_sort()) {
        radix_count_ =
            compute_pipeline(device, layout_.get(), radix_count_comp);
        radix_scan_ = compute_pipeline(device, layout_.get(), radix_scan_comp);
        radix_scatter_ =
            compute_pipeline(device, layout_.get(), radix_scatter_comp);
    }
    composite_ = compute_pipeline(device, layout_.get(), composite_comp);
    depth_ = compute_pipeline(device, layout_.get(), depth_comp);
    normal_ = compute_pipeline(device, layout_.get(), normal_comp);
}

Buffer GaussianRaster::upload(const void* source,
                              VkDeviceSize bytes,
                              VkBufferUsageFlags usage) {
    Buffer destination(
        context_, bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buffer staging(context_, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    staging.write(source, bytes);
    VkCommandBuffer cmd = context_.begin();
    const VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, staging.get(), destination.get(), 1, &region);
    memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        kCompute | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT);
    context_.submit();
    return destination;
}

Buffer GaussianRaster::storage(VkDeviceSize bytes,
                               VkBufferUsageFlags extra_usage) {
    ZT_CHECK(bytes <= context_.limits().maxStorageBufferRange,
             "Viewer storage buffer needs {} bytes, device limit is {}",
             bytes,
             context_.limits().maxStorageBufferRange);
    return Buffer(
        context_, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra_usage);
}

void GaussianRaster::descriptor(uint32_t binding, const Buffer& buffer) {
    descriptor(binding, buffer.get(), buffer.size());
}

void GaussianRaster::descriptor(uint32_t binding,
                                VkBuffer buffer,
                                VkDeviceSize bytes) {
    const VkDescriptorBufferInfo info{buffer, 0, bytes};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set_;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = binding == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                        : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(context_.device(), 1, &write, 0, nullptr);
}

void GaussianRaster::reserve_projection(uint32_t count) {
    const auto bytes = VkDeviceSize{std::max(1U, count)} * kSplatBytes;
    if (bytes <= projected_.size()) return;
    projected_ = storage(bytes);
    descriptor(2, projected_);
}

void GaussianRaster::bind_shared_cloud(VkBuffer buffer,
                                       VkDeviceSize bytes,
                                       uint32_t count,
                                       uint32_t coefficients) {
    descriptor(1, buffer, bytes);
    count_ = count;
    coefficients_ = coefficients;
    instances_ = 0;
    shared_cloud_ = true;
}

void GaussianRaster::clear_shared_cloud() {
    if (!shared_cloud_) return;
    if (model_.get()) descriptor(1, model_);
    count_ = instances_ = 0;
    shared_cloud_ = false;
}

void GaussianRaster::set_cloud(const GaussianCloud& cloud) {
    ZT_CHECK(cloud.means().device().is_cpu(),
             "Viewer model upload requires CPU tensors");
    const auto coefficient_count =
        static_cast<uint32_t>(1 + sh_rest_count(cloud.sh_degree()));
    const uint32_t stride = 11 + 3 * coefficient_count;
    const auto size = static_cast<uint64_t>(cloud.size());
    const VkDeviceSize floats = std::max<uint64_t>(1, size) * stride;
    ZT_CHECK(floats <= context_.limits().maxStorageBufferRange / sizeof(float),
             "Viewer model is too large for this Vulkan device ({} Gaussians)",
             size);

    auto projected = storage(std::max<uint64_t>(1, size) * kSplatBytes);
    std::vector<float> raw(floats);
    if (size) {
        const auto means = cloud.means().contiguous();
        const auto scales = cloud.log_scales().contiguous();
        const auto rotations = cloud.rotations().contiguous();
        const auto opacity = cloud.opacity_logits().contiguous();
        const auto dc = cloud.sh_dc().contiguous();
        const auto rest = cloud.sh_rest().contiguous();
        const auto rest_stride = 3 * (coefficient_count - 1);
        const float* xyz = means.data_ptr<float>();
        const float* log_scales = scales.data_ptr<float>();
        const float* quaternions = rotations.data_ptr<float>();
        const float* logits = opacity.data_ptr<float>();
        const float* sh_dc = dc.data_ptr<float>();
        const float* sh_rest = rest_stride ? rest.data_ptr<float>() : nullptr;
        for (uint64_t i = 0; i < size; ++i) {
            float* row = raw.data() + stride * i;
            std::copy_n(xyz + 3 * i, 3, row);
            std::copy_n(log_scales + 3 * i, 3, row + 3);
            std::copy_n(quaternions + 4 * i, 4, row + 6);
            row[10] = logits[i];
            std::copy_n(sh_dc + 3 * i, 3, row + 11);
            if (rest_stride)
                std::copy_n(sh_rest + rest_stride * i, rest_stride, row + 14);
        }
    }
    model_ = upload(
        raw.data(), floats * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    projected_ = std::move(projected);
    descriptor(1, model_);
    descriptor(2, projected_);
    count_ = static_cast<uint32_t>(size);
    coefficients_ = coefficient_count;
    shared_cloud_ = false;
}

void GaussianRaster::set_guides(const std::vector<GuideVertex>& vertices) {
    if (!vertices.empty()) {
        guides_ = upload(vertices.data(),
                         vertices.size() * sizeof(GuideVertex),
                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    }
    guide_count_ = static_cast<uint32_t>(vertices.size());
}

void GaussianRaster::reserve_bins(uint32_t capacity) {
    auto bins = storage(kEntryBytes * capacity);
    auto merge_bins = storage(kEntryBytes * capacity);
    if (context_.supports_radix_sort()) {
        const VkDeviceSize words =
            kRadixDigits * (1 + groups_for(capacity, kRadixPartition));
        radix_scratch_ =
            storage(words * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        descriptor(7, radix_scratch_);
    }
    bins_ = std::move(bins);
    merge_bins_ = std::move(merge_bins);
    descriptor(3, bins_);
    descriptor(6, merge_bins_);
    capacity_ = capacity;
}

void GaussianRaster::compute(VkCommandBuffer cmd,
                             VkPipeline pipeline,
                             const Work& work) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            layout_.get(),
                            0,
                            1,
                            &set_,
                            0,
                            nullptr);
    vkCmdPushConstants(cmd,
                       layout_.get(),
                       VK_SHADER_STAGE_COMPUTE_BIT,
                       0,
                       sizeof(work),
                       &work);
}

void GaussianRaster::dispatch_linear(VkCommandBuffer cmd,
                                     uint32_t groups) const {
    const uint32_t x =
        std::min(groups, context_.limits().maxComputeWorkGroupCount[0]);
    const uint32_t y = groups_for(groups, x);
    ZT_CHECK(y <= context_.limits().maxComputeWorkGroupCount[1],
             "Viewer compute dispatch exceeds device limits");
    vkCmdDispatch(cmd, x, y, 1);
}

void GaussianRaster::prepare(const Camera& camera,
                             const RenderOptions& options,
                             const DisplaySettings& display) {
    ZT_CHECK(camera.width() > 0 && camera.height() > 0 &&
                 camera.width() <= std::numeric_limits<int32_t>::max() &&
                 camera.height() <= std::numeric_limits<int32_t>::max() &&
                 std::isfinite(options.scale_modifier) &&
                 std::isfinite(options.mip_variance) &&
                 options.mip_variance >= 0,
             "Invalid viewer camera, scale modifier or Mip variance");
    const VkExtent2D next{static_cast<uint32_t>(camera.width()),
                          static_cast<uint32_t>(camera.height())};
    const VkExtent2D grid{groups_for(next.width, kTileSize),
                          groups_for(next.height, kTileSize)};
    auto data = camera_data(camera, options, next, grid);
    if (next.width != extent_.width || next.height != extent_.height) {
        ZT_CHECK(
            grid.width <= context_.limits().maxComputeWorkGroupCount[0] &&
                grid.height <= context_.limits().maxComputeWorkGroupCount[1],
            "Viewer image exceeds Vulkan dispatch limits");
        const VkDeviceSize pixels = VkDeviceSize{next.width} * next.height;
        ZT_CHECK(
            pixels <= context_.limits().maxStorageBufferRange / kPixelBytes,
            "Viewer image exceeds Vulkan storage limit");
        image_ =
            storage(kPixelBytes * pixels, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        descriptor(5, image_);
        extent_ = next;
        grid_ = grid;
    }

    const auto degree = display.sh_degree < 0 ? 3 : display.sh_degree;
    data.clipping = {display.near_plane, display.far_plane};
    data.sh_limit = static_cast<uint32_t>((degree + 1) * (degree + 1));
    ZT_CHECK(display.depth_min >= 0 && display.depth_max > display.depth_min &&
                 std::isfinite(display.depth_max),
             "Invalid depth range");
    model_type_ = data.model;
    mode_ = display.mode;
    data.mode = static_cast<uint32_t>(mode_);
    data.depth_range = {display.depth_min, display.depth_max};
    data.depth_flags =
        (display.depth_auto ? 1U : 0U) | (display.depth_median ? 2U : 0U) |
        (display.depth_colormap == DepthColormap::Turbo ? 4U : 0U) |
        (display.depth_colormap == DepthColormap::Gray ? 8U : 0U);
    // Keep the median pick depth in image_.w. For normal reconstruction
    // allocate a separate, immutable expected-depth plane after the counters.
    const auto normal_bytes =
        mode_ == RenderMode::Normal
            ? VkDeviceSize{next.width} * next.height * sizeof(float)
            : 0;
    if (counter_.size() < kCounterBytes + normal_bytes) {
        counter_ = storage(kCounterBytes + normal_bytes,
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        descriptor(4, counter_);
    }
    camera_.write(&data, sizeof(data));
    if (!shared_cloud_ && !model_.get()) {
        model_ = storage(sizeof(float));
        projected_ = storage(kSplatBytes);
        descriptor(1, model_);
        descriptor(2, projected_);
    }
    if (capacity_ == 0) {
        uint32_t initial = kSortBlock;
        const auto limit =
            context_.limits().maxStorageBufferRange / kEntryBytes;
        while (initial < count_ && initial <= limit / 2) initial *= 2;
        reserve_bins(initial);
    }

    instances_ = 0;
    if (!display.model || count_ == 0) return;
    for (;;) {
        VkCommandBuffer cmd = context_.begin();
        vkCmdFillBuffer(cmd, counter_.get(), 0, kCounterBytes, 0);
        memory_barrier(cmd,
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT,
                       kCompute,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        compute(cmd,
                model_type_ >= CameraModel::Fisheye ? nonlinear_project_.get()
                                                    : project_.get(),
                {count_, coefficients_, 0, capacity_});
        dispatch_linear(cmd, groups_for(count_, kLinearBlock));
        memory_barrier(cmd,
                       kCompute,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT);
        const VkBufferCopy copy{0, 0, sizeof(uint32_t)};
        vkCmdCopyBuffer(cmd, counter_.get(), counter_readback_.get(), 1, &copy);
        memory_barrier(cmd,
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_HOST_READ_BIT);
        context_.submit();
        counter_readback_.read(&instances_, sizeof(instances_));
        if (instances_ <= capacity_) break;
        reserve_bins(capacity_ * 2);
    }
}

uint32_t GaussianRaster::record_radix_sort(VkCommandBuffer cmd) const {
    const uint32_t groups = groups_for(instances_, kRadixPartition);
    const std::array<uint32_t, 3> maxima{
        count_ - 1, UINT32_MAX, grid_.width * grid_.height - 1};
    constexpr VkAccessFlags read_write =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    uint32_t source = 0;
    for (uint32_t word = 0; word < maxima.size(); ++word) {
        for (uint32_t byte = 0, top = maxima[word]; top != 0;
             ++byte, top >>= 8) {
            const Work work{instances_, 4 * word + byte, source, groups};
            memory_barrier(cmd,
                           kCompute,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdFillBuffer(cmd,
                            radix_scratch_.get(),
                            0,
                            kRadixDigits * sizeof(uint32_t),
                            0);
            memory_barrier(
                cmd,
                kCompute | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                kCompute,
                read_write);
            compute(cmd, radix_count_.get(), work);
            dispatch_linear(cmd, groups);
            memory_barrier(cmd,
                           kCompute,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           kCompute,
                           read_write);
            compute(cmd, radix_scan_.get(), work);
            vkCmdDispatch(cmd, kRadixDigits, 1, 1);
            memory_barrier(cmd,
                           kCompute,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           kCompute,
                           read_write);
            compute(cmd, radix_scatter_.get(), work);
            dispatch_linear(cmd, groups);
            source ^= 1;
        }
    }
    return source;
}

void GaussianRaster::record_composite(VkCommandBuffer cmd) const {
    uint32_t source = 0;
    if (radix_count_.get() && instances_ >= kRadixMinInstances) {
        source = record_radix_sort(cmd);
    } else if (instances_ > 1) {
        const uint32_t groups = groups_for(instances_, kSortBlock);
        constexpr VkAccessFlags next_pass =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        memory_barrier(
            cmd, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, next_pass);
        compute(cmd, sort_.get(), {instances_, 0, 0, 0});
        dispatch_linear(cmd, groups);
        for (uint32_t width = kSortBlock; width < instances_; width *= 2) {
            memory_barrier(
                cmd, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, next_pass);
            compute(cmd, merge_.get(), {instances_, width, source, 0});
            dispatch_linear(cmd, groups);
            source ^= 1;
        }
    }
    memory_barrier(cmd,
                   kCompute,
                   VK_ACCESS_SHADER_WRITE_BIT,
                   kCompute,
                   VK_ACCESS_SHADER_READ_BIT);
    compute(cmd,
            model_type_ == CameraModel::Equirectangular
                ? panorama_composite_.get()
                : composite_.get(),
            {instances_, 0, source, 0});
    vkCmdDispatch(cmd, grid_.width, grid_.height, 1);
    if (mode_ == RenderMode::Depth || mode_ == RenderMode::Normal) {
        memory_barrier(cmd,
                       kCompute,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       kCompute,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const auto pipeline =
            mode_ == RenderMode::Depth ? depth_.get() : normal_.get();
        compute(cmd, pipeline, {});
        vkCmdDispatch(cmd, grid_.width, grid_.height, 1);
    }
}

void GaussianRaster::copy_pixels(VkCommandBuffer cmd,
                                 Buffer& host,
                                 VkDeviceSize offset,
                                 Buffer* expected) {
    memory_barrier(cmd,
                   kCompute,
                   VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy copy{offset, 0, host.size()};
    vkCmdCopyBuffer(cmd, image_.get(), host.get(), 1, &copy);
    if (expected) {
        const VkBufferCopy plane{kCounterBytes, 0, expected->size()};
        vkCmdCopyBuffer(cmd, counter_.get(), expected->get(), 1, &plane);
    }
    memory_barrier(cmd,
                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT,
                   VK_ACCESS_HOST_READ_BIT);
    context_.submit();
}

float GaussianRaster::read_depth(uint32_t x, uint32_t y) {
    ZT_CHECK(x < extent_.width && y < extent_.height,
             "Depth pixel outside viewport");
    const VkDeviceSize pixel = VkDeviceSize{y} * extent_.width + x;
    // Reuse the one-word projection readback. No full-frame copy or re-render.
    copy_pixels(context_.begin(),
                counter_readback_,
                pixel * kPixelBytes + 3 * sizeof(float));
    float depth = 0;
    counter_readback_.read(&depth, sizeof(depth));
    return depth;
}

GaussianRaster::GeometryFrame GaussianRaster::read_geometry() {
    ZT_CHECK(mode_ == RenderMode::Normal, "Prepare Normal mode first");
    Buffer host(
        context_, image_.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    Buffer expected(
        context_, image_.size() / 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    auto cmd = context_.begin();
    record_composite(cmd);
    copy_pixels(cmd, host, 0, &expected);
    GeometryFrame frame;
    frame.pixels.resize(host.size() / sizeof(float));
    frame.expected_depth.resize(expected.size() / sizeof(float));
    host.read(frame.pixels.data(), host.size());
    expected.read(frame.expected_depth.data(), expected.size());
    return frame;
}

std::vector<float> GaussianRaster::read_rgb() {
    Buffer host(
        context_, image_.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    VkCommandBuffer cmd = context_.begin();
    record_composite(cmd);
    copy_pixels(cmd, host, 0);
    std::vector<float> rgba(image_.size() / sizeof(float));
    host.read(rgba.data(), image_.size());
    const size_t size = static_cast<size_t>(extent_.width) * extent_.height;
    std::vector<float> rgb(3 * size);
    for (size_t channel = 0; channel < 3; ++channel)
        for (size_t i = 0; i < size; ++i)
            rgb[channel * size + i] = rgba[4 * i + channel];
    return rgb;
}

void GaussianRaster::set_overlay(const void* data, VkDeviceSize bytes) {
    overlay_rects_ = {};
    if (!bytes) return;
    static_assert(sizeof(overlay_rects_) == 48);
    ZT_CHECK(bytes >= sizeof(overlay_rects_), "Missing overlay rectangles");
    std::memcpy(overlay_rects_.data(), data, sizeof(overlay_rects_));
    if (bytes > overlay_pixels_.size()) {
        overlay_pixels_ =
            Buffer(context_, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
        descriptor(8, overlay_pixels_);
    }
    overlay_pixels_.write(data, bytes);
}

void GaussianRaster::create_display(VkRenderPass pass, bool srgb) {
    const auto device = context_.device();
    const auto vertex = shader(device, screen_vert);
    const auto fragment = shader(device, screen_frag);
    const auto overlay_fragment = shader(device, overlay_frag);
    overlay_ = display_pipeline(device,
                                layout_.get(),
                                pass,
                                vertex.get(),
                                overlay_fragment.get(),
                                false,
                                srgb,
                                true);
    const auto line_vertex = shader(device, lines_vert);
    const auto line_fragment = shader(device, lines_frag);
    screen_ = display_pipeline(
        device, layout_.get(), pass, vertex.get(), fragment.get(), false, srgb);
    lines_ = display_pipeline(device,
                              layout_.get(),
                              pass,
                              line_vertex.get(),
                              line_fragment.get(),
                              true,
                              srgb);
}

void GaussianRaster::release_display() {
    overlay_.reset();
    lines_.reset();
    screen_.reset();
}

void GaussianRaster::record_display(VkCommandBuffer cmd,
                                    VkExtent2D output) const {
    const VkViewport viewport{0,
                              0,
                              static_cast<float>(output.width),
                              static_cast<float>(output.height),
                              0,
                              1};
    const VkRect2D scissor{{0, 0}, output};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindDescriptorSets(cmd,
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            layout_.get(),
                            0,
                            1,
                            &set_,
                            0,
                            nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, screen_.get());
    vkCmdDraw(cmd, 3, 1, 0, 0);
    if (guide_count_) {
        const VkBuffer vertices = guides_.get();
        const VkDeviceSize offset = 0;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lines_.get());
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertices, &offset);
        vkCmdDraw(cmd, guide_count_, 1, 0, 0);
    }
    if (overlay_rects_[0].extent.width) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, overlay_.get());
        for (const auto& rect : overlay_rects_) {
            if (!rect.extent.width) continue;
            vkCmdSetScissor(cmd, 0, 1, &rect);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }
    }
}

}  // namespace zsplat::viewer
