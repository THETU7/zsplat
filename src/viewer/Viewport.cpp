#include "Viewport.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <QEvent>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QPlatformSurfaceEvent>
#include <QTimer>
#include <QtMath>
#include <QToolTip>
#include <stdexcept>
#include <type_traits>

#ifdef ZSPLAT_VIEWER_NVML
#include <nvml.h>

#include <QLibrary>
#include <QUuid>
#endif

#include "GaussianRaster.h"
#include "VulkanContext.h"
#ifdef ZSPLAT_VIEWER_TRAINING
#include "ModelExchange.h"
#endif

// Include Qt's Vulkan wrapper after VulkanContext has loaded the prototypes.
#include <QVulkanInstance>

#include "Language.h"

namespace zsplat::viewer {
namespace {

using Semaphore = DeviceObject<VkSemaphore, vkDestroySemaphore>;

Semaphore make_semaphore(VkDevice device) {
    VkSemaphoreCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore result = VK_NULL_HANDLE;
    check_vk(vkCreateSemaphore(device, &info, nullptr, &result),
             "Create viewport semaphore");
    return {device, result};
}

auto make_render_pass(VkDevice device, VkFormat format) {
    VkAttachmentDescription attachment{};
    attachment.format = format;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    const VkAttachmentReference reference{
        0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &reference;
    VkSubpassDependency acquire{};
    acquire.srcSubpass = VK_SUBPASS_EXTERNAL;
    acquire.dstSubpass = 0;
    acquire.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    acquire.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    acquire.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    info.attachmentCount = 1;
    info.pAttachments = &attachment;
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    info.dependencyCount = 1;
    info.pDependencies = &acquire;
    VkRenderPass pass = VK_NULL_HANDLE;
    check_vk(vkCreateRenderPass(device, &info, nullptr, &pass),
             "Create viewport render pass");
    return DeviceObject<VkRenderPass, vkDestroyRenderPass>(device, pass);
}

struct SwapImage {
    VkImage handle;
    DeviceObject<VkImageView, vkDestroyImageView> view;
    DeviceObject<VkFramebuffer, vkDestroyFramebuffer> framebuffer;
    Semaphore rendered;
};

SwapImage make_swap_image(VkDevice device,
                          VkImage image,
                          VkFormat format,
                          VkRenderPass pass,
                          VkExtent2D extent) {
    SwapImage result;
    result.handle = image;
    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    check_vk(vkCreateImageView(device, &view_info, nullptr, &view),
             "Create viewport image view");
    result.view = {device, view};

    VkFramebufferCreateInfo frame{};
    frame.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    frame.renderPass = pass;
    frame.attachmentCount = 1;
    frame.pAttachments = &view;
    frame.width = extent.width;
    frame.height = extent.height;
    frame.layers = 1;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    check_vk(vkCreateFramebuffer(device, &frame, nullptr, &framebuffer),
             "Create viewport framebuffer");
    result.framebuffer = {device, framebuffer};
    result.rendered = make_semaphore(device);
    return result;
}

void copy_frame(VkCommandBuffer cmd,
                VkImage image,
                VkExtent2D extent,
                VkBuffer buffer) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,
                         0,
                         nullptr,
                         0,
                         nullptr,
                         1,
                         &barrier);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {extent.width, extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, image, barrier.newLayout, buffer, 1, &copy);
    std::swap(barrier.oldLayout, barrier.newLayout);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.dstAccessMask = 0;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0,
                         0,
                         nullptr,
                         0,
                         nullptr,
                         1,
                         &barrier);
    memory_barrier(cmd,
                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT,
                   VK_ACCESS_HOST_READ_BIT);
}

VkSurfaceFormatKHR surface_format(const VulkanContext& context,
                                  VkSurfaceKHR surface) {
    uint32_t count = 0;
    check_vk(vkGetPhysicalDeviceSurfaceFormatsKHR(
                 context.physical(), surface, &count, nullptr),
             "Count viewport surface formats");
    std::vector<VkSurfaceFormatKHR> formats(count);
    check_vk(vkGetPhysicalDeviceSurfaceFormatsKHR(
                 context.physical(), surface, &count, formats.data()),
             "List viewport surface formats");
    if (count == 1 && formats.front().format == VK_FORMAT_UNDEFINED)
        return {VK_FORMAT_B8G8R8A8_UNORM, formats.front().colorSpace};

    for (VkFormat desired : {VK_FORMAT_B8G8R8A8_UNORM,
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_FORMAT_B8G8R8A8_SRGB,
                             VK_FORMAT_R8G8B8A8_SRGB}) {
        for (const auto& format : formats) {
            if (format.format == desired &&
                format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
                return format;
        }
    }
    throw std::runtime_error("No compatible Vulkan viewport color format");
}

QQuaternion camera_orientation(const CameraPose& pose) {
    const auto& q = pose.rotation_wxyz;
    return QQuaternion(q[0], q[1], q[2], q[3]).normalized().conjugated();
}

QVector3D camera_center(const CameraPose& pose,
                        const QQuaternion& orientation) {
    const auto& t = pose.translation;
    return orientation.rotatedVector(QVector3D(-t[0], -t[1], -t[2]));
}

void add_line(std::vector<GuideVertex>& vertices,
              const QVector3D& a,
              const QVector3D& b,
              const std::array<float, 3>& color,
              const std::array<float, 4>& marker = {}) {
    vertices.push_back({{a.x(), a.y(), a.z()}, color, marker});
    vertices.push_back({{b.x(), b.y(), b.z()}, color, marker});
}

CameraIntrinsics lens_intrinsics(CameraModel model, int64_t w, int64_t h) {
    constexpr float pi = 3.14159265358979323846F;
    const float f = std::min(w, h) / pi;
    const float cx = 0.5F * w, cy = 0.5F * h;
    switch (model) {
        case CameraModel::Fisheye:
            return FisheyeIntrinsics{w, h, f, f, cx, cy};
        case CameraModel::Equirectangular:
            return EquirectangularIntrinsics{w, h};
        case CameraModel::OpenCV: {
            const float focal = 0.8F * std::max(w, h);
            return OpenCVIntrinsics{w, h, focal, focal, cx, cy, {-0.1F, 0.02F}};
        }
        case CameraModel::ThinPrismFisheye:
            return ThinPrismFisheyeIntrinsics{
                w, h, f, f, cx, cy, {}, {}, {0.002F, -0.002F}};
        default:
            throw std::invalid_argument("Unsupported viewport projection");
    }
}

// Limit the source calibration before rescaling, leaving headroom for
// subsequent viewport resizes and intermediate shader calculations.
template<typename T>
void validate_calibration(const T& k) {
    if (k.width <= 0 || k.height <= 0 || k.width > 1000000000000LL ||
        k.height > 1000000000000LL)
        throw std::invalid_argument("Calibration dimensions out of range");
    if constexpr (std::is_same_v<T, OrthographicIntrinsics>) {
        throw std::invalid_argument("Calibration model mismatch");
    } else if constexpr (!std::is_same_v<T, EquirectangularIntrinsics>) {
        if (!(k.fx >= 1e-9F && k.fx <= 1e12F && k.fy >= 1e-9F && k.fy <= 1e12F))
            throw std::invalid_argument(
                "Calibration focal lengths must be in [1e-9, 1e12]");
        auto check = [](float value) {
            if (!(std::abs(value) <= 1e12F))
                throw std::invalid_argument(
                    "Calibration parameter exceeds magnitude 1e12");
        };
        check(k.cx);
        check(k.cy);
        if constexpr (!std::is_same_v<T, PinholeIntrinsics>)
            for (float value : k.radial) check(value);
        if constexpr (std::is_same_v<T, OpenCVIntrinsics> ||
                      std::is_same_v<T, ThinPrismFisheyeIntrinsics>)
            for (float value : k.tangential) check(value);
        if constexpr (std::is_same_v<T, ThinPrismFisheyeIntrinsics>)
            for (float value : k.prism) check(value);
    }
}

// World height at the pivot matching the active lens's local vertical
// pixel scale. On axis use the exact slope, avoiding pixel cancellation.
double lens_extent(const Camera& view, QVector3D pivot) {
    if (pivot.x() == 0 && pivot.y() == 0) {
        if (view.model() == CameraModel::Equirectangular)
            return qDegreesToRadians(180.0) * pivot.z();
        const auto fy = std::visit(
            [](const auto& k) -> double {
                using T = std::decay_t<decltype(k)>;
                if constexpr (std::is_same_v<T, OrthographicIntrinsics> ||
                              std::is_same_v<T, EquirectangularIntrinsics>)
                    return 0;
                else
                    return k.fy;
            },
            view.intrinsics());
        return double(view.height()) * pivot.z() / fy;
    }
    const float h = 0.001F * pivot.length();
    auto row = [&](float dy) {
        return view.project_point({pivot.x(), pivot.y() + dy, pivot.z()})[1];
    };
    return double(view.height()) * (2 * h) / std::abs(row(h) - row(-h));
}

// Nonlinear projections bend world lines. Subdivide in camera space until
// midpoint error is subpixel, and split panoramic seams before rasterization.
std::vector<GuideVertex> project_guides(
    const Camera& view, const std::vector<GuideVertex>& vertices) {
    const bool panorama = view.model() == CameraModel::Equirectangular;
    const bool perspective = view.model() == CameraModel::OpenCV;
    const auto orientation = camera_orientation(view.pose());
    const auto eye = camera_center(view.pose(), orientation);
    const auto rotate = orientation.conjugated();
    const float w = view.width(), h = view.height();
    auto transform = [&](const GuideVertex& vertex) {
        const auto& p = vertex.position;
        QVector3D v(p[0], p[1], p[2]);
        const auto& m = vertex.marker;
        if (m[3] > 0) {
            const QVector3D center(m[0], m[1], m[2]);
            const float radius = 0.012F * (center - eye).length();
            v = center + (v - center) * std::min(1.F, radius / m[3]);
        }
        return rotate.rotatedVector(v - eye);
    };
    auto pixel = [&](QVector3D p) -> std::optional<QPointF> {
        if ((perspective ? p.z() : p.length()) < 0.05F) return {};
        const auto uv = view.project_point({p.x(), p.y(), p.z()});
        if (!std::isfinite(uv[0]) || !std::isfinite(uv[1])) return {};
        return QPointF(uv[0] / w, uv[1] / h);
    };
    std::vector<GuideVertex> result;
    result.reserve(vertices.size());
    for (size_t i = 0; i < vertices.size(); i += 2) {
        auto line = [&](QPointF a, QPointF b) {
            if (std::max(a.x(), b.x()) < 0 || std::min(a.x(), b.x()) > 1 ||
                std::max(a.y(), b.y()) < 0 || std::min(a.y(), b.y()) > 1)
                return;
            add_line(result,
                     {float(a.x()), float(a.y()), 0},
                     {float(b.x()), float(b.y()), 0},
                     vertices[i].color);
        };
        auto split = [&](auto&& self,
                         QVector3D a,
                         QVector3D b,
                         std::optional<QPointF> u,
                         std::optional<QPointF> v,
                         int remaining) -> void {
            const auto mid = (a + b) * 0.5F;
            const auto middle = pixel(mid);
            if (!u && !v && !middle) return;
            if (u && v && middle) {
                auto m = *middle;
                auto end = *v;
                if (panorama) {
                    end.rx() -= std::round(end.x() - u->x());
                    m.rx() -= std::round(m.x() - u->x());
                }
                auto error = m - (*u + end) * 0.5;
                const auto deviation =
                    std::max(std::abs(error.x() * w), std::abs(error.y() * h));
                if (deviation <= 0.5 || (!remaining && deviation < 4)) {
                    line(*u, end);
                    if (panorama && (end.x() < 0 || end.x() > 1)) {
                        const QPointF wrap(end.x() < 0 ? 1 : -1, 0);
                        line(*u + wrap, end + wrap);
                    }
                    return;
                }
            }
            if (!remaining) return;
            self(self, a, mid, u, middle, remaining - 1);
            self(self, mid, b, middle, v, remaining - 1);
        };
        auto a = transform(vertices[i]), b = transform(vertices[i + 1]);
        split(split,
              a,
              b,
              pixel(a),
              pixel(b),
              vertices[i].marker[3] > 0 ? 3 : 10);
    }
    return result;
}

uint32_t vulkan_version(const QWindow& window) {
    const auto version = window.vulkanInstance()->apiVersion();
    if (version >= QVersionNumber(1, 2)) return VK_API_VERSION_1_2;
    if (version >= QVersionNumber(1, 1)) return VK_API_VERSION_1_1;
    return VK_API_VERSION_1_0;
}

#if defined(ZSPLAT_VIEWER_NVML) && defined(nvmlMemory_v2)
// Bind to the presenter, so switching to a CUDA interop device also
// switches the counters. NVML indices need not match CUDA ordinals.
class GpuMemory {
public:
    GpuMemory(VkPhysicalDevice physical, uint32_t version) {
        if (version < VK_API_VERSION_1_1) return;
        VkPhysicalDeviceIDProperties id{};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &id;
        vkGetPhysicalDeviceProperties2(physical, &props);
        if (props.properties.vendorID != 0x10de) return;
        const auto uuid = QUuid::fromRfc4122(QByteArray(
            reinterpret_cast<const char*>(id.deviceUUID), VK_UUID_SIZE));
        if (uuid.isNull()) return;
        auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(
            library_.resolve("nvmlInit_v2"));
        auto lookup = reinterpret_cast<decltype(&nvmlDeviceGetHandleByUUID)>(
            library_.resolve("nvmlDeviceGetHandleByUUID"));
        auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(
            library_.resolve("nvmlShutdown"));
        query_ = reinterpret_cast<decltype(query_)>(
            library_.resolve("nvmlDeviceGetMemoryInfo_v2"));
        if (!init || !lookup || !shutdown || !query_ || init() != NVML_SUCCESS)
            return;
        shutdown_ = shutdown;
        const auto name = "GPU-" + uuid.toByteArray(QUuid::WithoutBraces);
        if (lookup(name.constData(), &device_) != NVML_SUCCESS)
            device_ = nullptr;
    }

    ~GpuMemory() {
        if (shutdown_) shutdown_();
    }

    void sample(Viewport::Performance& result) const {
        if (!device_) return;
        nvmlMemory_v2_t info{};
        info.version = nvmlMemory_v2;
        if (query_(device_, &info) == NVML_SUCCESS && info.total &&
            info.used <= info.total) {
            result.vram_used = info.used;
            result.vram_total = info.total;
        }
    }

private:
    QLibrary library_{"libnvidia-ml.so.1"};
    nvmlDevice_t device_ = nullptr;
    decltype(&nvmlShutdown) shutdown_ = nullptr;
    decltype(&nvmlDeviceGetMemoryInfo_v2) query_ = nullptr;
};
#endif

VkSurfaceKHR window_surface(QWindow& window) {
    const auto surface = QVulkanInstance::surfaceForWindow(&window);
    if (!surface)
        throw std::runtime_error("Qt could not create a Vulkan window surface");
    return surface;
}

}  // namespace

class FramePresenter {
public:
    explicit FramePresenter(QWindow& window,
                            std::optional<DeviceUuid> interop_device = {})
        : window_(window),
          surface_(window_surface(window)),
          context_(window.vulkanInstance()->vkInstance(),
                   surface_,
                   vulkan_version(window),
                   interop_device),
          raster_(context_),
          acquired_(make_semaphore(context_.device())) {}

    ~FramePresenter() { vkDeviceWaitIdle(context_.device()); }

    Viewport::Performance memory() const {
        const auto budget = context_.memory_budget();
        Viewport::Performance result;
        result.used = budget.used;
        result.budget = budget.budget;
#if defined(ZSPLAT_VIEWER_NVML) && defined(nvmlMemory_v2)
        gpu_memory_.sample(result);
#endif
        return result;
    }
    GaussianRaster& raster() { return raster_; }
    const std::optional<DeviceUuid>& interop_device() const {
        return context_.interop_device();
    }
    bool ready() const { return context_.ready(); }
    bool can_capture() const { return can_capture_; }
    QSize frame_size() const {
        return {static_cast<int>(extent_.width),
                static_cast<int>(extent_.height)};
    }

    VkExtent2D resize(QSize size) {
        if (swapchain_.get() && size == size_) return extent_;
        VkSurfaceCapabilitiesKHR caps{};
        check_vk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
                     context_.physical(), surface_, &caps),
                 "Query Vulkan viewport capabilities");
        VkExtent2D extent = caps.currentExtent;
        if (extent.width == UINT32_MAX) {
            extent.width = std::clamp(static_cast<uint32_t>(size.width()),
                                      caps.minImageExtent.width,
                                      caps.maxImageExtent.width);
            extent.height = std::clamp(static_cast<uint32_t>(size.height()),
                                       caps.minImageExtent.height,
                                       caps.maxImageExtent.height);
        }
        if (!extent.width || !extent.height) return {};
        const auto format = surface_format(context_, surface_);

        context_.wait_idle();
        raster_.release_display();
        images_.clear();
        pass_.reset();
        swapchain_.reset();

        uint32_t image_count = caps.minImageCount + 1;
        if (caps.maxImageCount)
            image_count = std::min(image_count, caps.maxImageCount);
        VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        for (auto candidate : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
                               VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                               VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
                               VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR}) {
            if (caps.supportedCompositeAlpha & candidate) {
                alpha = candidate;
                break;
            }
        }
        VkSwapchainCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        info.surface = surface_;
        info.minImageCount = image_count;
        info.imageFormat = format.format;
        info.imageColorSpace = format.colorSpace;
        info.imageExtent = extent;
        info.imageArrayLayers = 1;
        info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        can_capture_ =
            caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (can_capture_) info.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.preTransform = caps.currentTransform;
        info.compositeAlpha = alpha;
        info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        info.clipped = VK_TRUE;
        const auto device = context_.device();
        VkSwapchainKHR handle = VK_NULL_HANDLE;
        check_vk(vkCreateSwapchainKHR(device, &info, nullptr, &handle),
                 "Create viewport swapchain");
        DeviceObject<VkSwapchainKHR, vkDestroySwapchainKHR> swapchain(device,
                                                                      handle);

        check_vk(vkGetSwapchainImagesKHR(device, handle, &image_count, nullptr),
                 "Count swapchain images");
        std::vector<VkImage> handles(image_count);
        check_vk(vkGetSwapchainImagesKHR(
                     device, handle, &image_count, handles.data()),
                 "List swapchain images");
        auto pass = make_render_pass(device, format.format);
        std::vector<SwapImage> images;
        images.reserve(image_count);
        for (VkImage image : handles)
            images.push_back(make_swap_image(
                device, image, format.format, pass.get(), extent));
        raster_.create_display(pass.get(),
                               format.format == VK_FORMAT_B8G8R8A8_SRGB ||
                                   format.format == VK_FORMAT_R8G8B8A8_SRGB);
        swapchain_ = std::move(swapchain);
        pass_ = std::move(pass);
        images_ = std::move(images);
        extent_ = extent;
        bgra_ = format.format == VK_FORMAT_B8G8R8A8_UNORM ||
                format.format == VK_FORMAT_B8G8R8A8_SRGB;
        size_ = size;
        return extent_;
    }

    void invalidate_pick() { presented_.reset(); }

    std::optional<Viewport::Pick> pick(QPointF normalized) {
        if (!presented_) return std::nullopt;
        const auto x =
            static_cast<uint32_t>(normalized.x() * presented_->width());
        const auto y =
            static_cast<uint32_t>(normalized.y() * presented_->height());
        const float z = raster_.read_depth(x, y);
        if (!(z > 0) || !std::isfinite(z)) return std::nullopt;
        const auto& pose = presented_->pose();
        const auto rotation = camera_orientation(pose);
        const auto p = presented_->unproject_pixel(x + 0.5F, y + 0.5F, z);
        const QVector3D point(p[0], p[1], p[2]);
        if (!std::isfinite(point.lengthSquared())) return std::nullopt;
        return Viewport::Pick{
            camera_center(pose, rotation) + rotation.rotatedVector(point), z};
    }

    bool draw(const Camera& camera,
              const RenderOptions& options,
              const DisplaySettings& display,
              QImage* capture) {
        const auto width =
            std::max(1LL, std::llround(camera.width() * display.render_scale));
        const auto height =
            std::max(1LL, std::llround(camera.height() * display.render_scale));
        // Preparation can replace the pixel buffer even on failed acquire.
        invalidate_pick();
        const auto render_camera = camera.resized(width, height);
        raster_.prepare(render_camera, options, display);
        Buffer readback;
        if (capture) {
            *capture = QImage(frame_size(), QImage::Format_RGBA8888);
            if (capture->isNull())
                throw std::runtime_error("Could not allocate viewport image");
            readback = Buffer(context_,
                              static_cast<VkDeviceSize>(capture->sizeInBytes()),
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              true);
        }

        uint32_t index = 0;
        const auto acquire = vkAcquireNextImageKHR(context_.device(),
                                                   swapchain_.get(),
                                                   100000000,
                                                   acquired_.get(),
                                                   VK_NULL_HANDLE,
                                                   &index);
        if (acquire == VK_ERROR_OUT_OF_DATE_KHR || acquire == VK_TIMEOUT ||
            acquire == VK_NOT_READY) {
            if (acquire == VK_ERROR_OUT_OF_DATE_KHR) size_ = {};
            window_.requestUpdate();
            return false;
        }
        if (acquire != VK_SUBOPTIMAL_KHR)
            check_vk(acquire, "Acquire viewport image");

        const SwapImage& image = images_[index];
        VkCommandBuffer cmd = context_.begin();
        raster_.record_composite(cmd);
        memory_barrier(cmd,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_SHADER_READ_BIT);
        VkRenderPassBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        begin.renderPass = pass_.get();
        begin.framebuffer = image.framebuffer.get();
        begin.renderArea = {{0, 0}, extent_};
        vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
        raster_.record_display(cmd, extent_);
        vkCmdEndRenderPass(cmd);
        if (capture) {
            copy_frame(cmd, image.handle, extent_, readback.get());
            context_.submit(acquired_.get(), image.rendered.get());
        } else {
            context_.submit_async(acquired_.get(), image.rendered.get());
        }

        const VkSwapchainKHR swapchain = swapchain_.get();
        const VkSemaphore rendered = image.rendered.get();
        VkPresentInfoKHR present{};
        present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        present.waitSemaphoreCount = 1;
        present.pWaitSemaphores = &rendered;
        present.swapchainCount = 1;
        present.pSwapchains = &swapchain;
        present.pImageIndices = &index;
        window_.vulkanInstance()->presentAboutToBeQueued(&window_);
        const auto result = vkQueuePresentKHR(context_.queue(), &present);
        window_.vulkanInstance()->presentQueued(&window_);
        if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
            size_ = {};
            window_.requestUpdate();
        } else {
            check_vk(result, "Present Vulkan viewport");
        }
        if (result == VK_ERROR_OUT_OF_DATE_KHR) return false;
        if (display.model) presented_ = render_camera;
        if (capture) {
            readback.read(capture->bits(), readback.size());
            if (bgra_) capture->rgbSwap();
        }
        return true;
    }

private:
    QWindow& window_;
    VkSurfaceKHR surface_;
    VulkanContext context_;
#if defined(ZSPLAT_VIEWER_NVML) && defined(nvmlMemory_v2)
    GpuMemory gpu_memory_{context_.physical(), vulkan_version(window_)};
#endif
    DeviceObject<VkSwapchainKHR, vkDestroySwapchainKHR> swapchain_;
    DeviceObject<VkRenderPass, vkDestroyRenderPass> pass_;
    std::vector<SwapImage> images_;
    GaussianRaster raster_;
    std::optional<Camera> presented_;
    Semaphore acquired_;
    QSize size_;
    VkExtent2D extent_{};
    bool can_capture_ = false;
    bool bgra_ = false;
};

Viewport::Viewport(QVulkanInstance& instance) {
    setSurfaceType(QSurface::VulkanSurface);
    setVulkanInstance(&instance);
}

Viewport::~Viewport() = default;

Viewport::Performance Viewport::memory() const {
    return presenter_ ? presenter_->memory() : Performance{};
}

void Viewport::set_navigation(const QString& tool, bool compass, bool visible) {
    if (tool != "orbit" && tool != "pan" && tool != "zoom")
        throw std::invalid_argument("Unknown navigation tool");
    overlay_.tool = tool;
    overlay_.compass = compass;
    overlay_.visible = visible;
    overlay_.dirty = true;
    requestUpdate();
}

void Viewport::set_mip_variance(float value) {
    if (!std::isfinite(value) || value < 0)
        throw std::invalid_argument(
            "Mip variance must be finite and nonnegative");
    if (presenter_) presenter_->invalidate_pick();
    render_options_.mip_variance = value;
    requestUpdate();
}

void Viewport::set_model(GaussianCloud cloud) {
    if (presenter_) presenter_->raster().set_cloud(cloud);
#ifdef ZSPLAT_VIEWER_TRAINING
    exchange_.reset();
    preview_iteration_.reset();
    displayed_iteration_.reset();
#endif
    update_bounds(cloud.means());
    model_count_ = cloud.size();
    model_degree_ = cloud.sh_degree();
    model_ = std::move(cloud);
    render_options_ = {1.0F, {0.06F, 0.07F, 0.08F}};
    frame_model();
}

namespace {

// Match the reference viewer's trimmed scene radius without changing how
// frame_model() fits the full cloud. Never sort the shared tensor in place.
float depth_radius(const float* points, int64_t count) {
    if (count < 2) return 0;
    const auto step = count > 524288 ? count / 262144 : 1;
    std::vector<float> values;
    values.reserve(static_cast<size_t>((count + step - 1) / step));
    QVector3D span;
    for (int axis = 0; axis < 3; ++axis) {
        values.clear();
        for (int64_t i = 0; i < count; i += step) {
            const float value = points[3 * i + axis];
            if (std::isfinite(value)) values.push_back(value);
        }
        if (values.size() < 2) return 0;
        const auto trim = static_cast<std::ptrdiff_t>(values.size() / 100);
        const auto low = values.begin() + trim;
        const auto high = values.end() - trim - 1;
        std::nth_element(values.begin(), low, values.end());
        std::nth_element(low + 1, high, values.end());
        span[axis] = *high - *low;
    }
    return 0.5F * span.length();
}

}  // namespace

void Viewport::update_bounds(const zt::Tensor& positions) {
    const auto means = positions.contiguous();
    display_.depth_min = DisplaySettings{}.depth_min;
    display_.depth_max = DisplaySettings{}.depth_max;
    QVector3D lo, hi;
    bool found = false;
    if (means.size(0)) {
        const float* points = means.data_ptr<float>();
        const float radius = depth_radius(points, means.size(0));
        if (radius > 0 && std::isfinite(radius)) {
            display_.depth_min = 1;
            display_.depth_max = std::clamp(radius, 1.0001F, 10000.F);
        }
        for (int64_t i = 0; i < means.size(0); ++i) {
            const QVector3D point(
                points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            if (!std::isfinite(point.x()) || !std::isfinite(point.y()) ||
                !std::isfinite(point.z()))
                continue;
            if (!found) {
                lo = hi = point;
                found = true;
            } else {
                lo = {std::min(lo.x(), point.x()),
                      std::min(lo.y(), point.y()),
                      std::min(lo.z(), point.z())};
                hi = {std::max(hi.x(), point.x()),
                      std::max(hi.y(), point.y()),
                      std::max(hi.z(), point.z())};
            }
        }
    }
    model_center_ = (lo + hi) * 0.5F;
    model_radius_ = std::max(0.1F, (hi - model_center_).length());
}

#ifdef ZSPLAT_VIEWER_TRAINING
ModelExchange& Viewport::begin_training(int cuda_ordinal) {
    const auto uuid = cuda_device_uuid(cuda_ordinal);
    if (!presenter_ || presenter_->interop_device() != uuid) {
        auto next = std::make_unique<FramePresenter>(*this, uuid);
        auto exchange =
            std::make_unique<ModelExchange>(next->raster(), cuda_ordinal);
        if (model_) next->raster().set_cloud(*model_);
        exchange_.reset();
        presenter_ = std::move(next);
        overlay_.dirty = true;
        exchange_ = std::move(exchange);
        guides_dirty_ = true;
    } else {
        exchange_ =
            std::make_unique<ModelExchange>(presenter_->raster(), cuda_ordinal);
    }
    preview_iteration_.reset();
    displayed_iteration_.reset();
    preview_frames_ = displayed_models_ = 0;
    publication_latency_ = {};
    requestUpdate();
    return *exchange_;
}

void Viewport::poll_training() {
    if (exchange_) {
        if (const auto model = exchange_->poll()) {
            preview_iteration_ = model->iteration;
            published_at_ = model->published_at;
            model_.reset();
            model_count_ = model->count;
            model_degree_ = model->sh_degree;
            if (model_changed) model_changed();
            requestUpdate();
        }
    }
}

PreviewTiming Viewport::preview_timing() const {
    const std::chrono::duration<double> elapsed = last_frame_ - first_frame_;
    const std::chrono::duration<double, std::milli> latency =
        publication_latency_;
    return {preview_frames_ > 1 && elapsed.count() > 0
                ? static_cast<double>(preview_frames_ - 1) / elapsed.count()
                : 0,
            displayed_models_
                ? latency.count() / static_cast<double>(displayed_models_)
                : 0};
}

void Viewport::set_training_scene(const zt::Tensor& points,
                                  std::vector<Camera> cameras,
                                  const RenderOptions& options) {
    update_bounds(points);
    render_options_ = options;
    set_cameras(std::move(cameras));
}
#endif

void Viewport::set_cameras(std::vector<Camera> cameras) {
    cameras_ = std::move(cameras);
    frame_model();
}

void Viewport::jump_to(size_t index) {
    const auto& target = cameras_.at(index);
    vertical_fov_.reset();
    vertical_extent_.reset();
    lens_.reset();
    calibration_.reset();
    pinhole_calibration_.reset();
    dataset_intrinsics_ = target.intrinsics_as<PinholeIntrinsics>();
    dataset_pose_ = target.pose();
    selected_ = index;
    orientation_ = camera_orientation(target.pose());
    const auto forward = orientation_.rotatedVector(QVector3D(0, 0, 1));
    const auto center = camera_center(target.pose(), orientation_);
    float distance = QVector3D::dotProduct(model_center_ - center, forward);
    if (distance < 0.25F) distance = std::max(0.25F, model_radius_ * 2);
    pivot_ = center + forward * distance;
    offset_ = {0, 0, distance};
    centering_ = false;
    center_start_.reset();
    if (presenter_) presenter_->invalidate_pick();
    guides_dirty_ = true;
    requestUpdate();
    if (camera_changed) camera_changed();
}

void Viewport::frame_model() {
    orientation_ = {};
    pivot_ = model_center_;
    offset_ = {0, 0, 3.5F * model_radius_ + 0.25F};
    centering_ = false;
    center_start_.reset();
    if (presenter_) presenter_->invalidate_pick();
    dataset_pose_.reset();
    dataset_intrinsics_.reset();
    pinhole_calibration_.reset();
    vertical_fov_.reset();
    if (vertical_extent_) {
        const float aspect =
            static_cast<float>(std::max(height(), 1)) / std::max(width(), 1);
        vertical_extent_ = 2.2F * model_radius_ * std::max(1.F, aspect);
    }
    selected_.reset();
    guides_dirty_ = true;
    requestUpdate();
    if (camera_changed) camera_changed();
}

double Viewport::fov() const {
    const auto size_px = size() * devicePixelRatio();
    const auto k = perspective(std::max(1, size_px.width()),
                               std::max(1, size_px.height()));
    return 2 * qRadiansToDegrees(std::atan(0.5 * k.height / k.fy));
}

void Viewport::set_fov(double degrees) {
    if (!std::isfinite(degrees) || degrees < 1 || degrees > 179)
        throw std::invalid_argument("Vertical FOV must be 1–179 degrees");
    centering_ = false;
    offset_ = {0, 0, offset_.length()};
    if (lens_) guides_dirty_ = true;
    lens_.reset();
    calibration_.reset();
    vertical_extent_.reset();
    pinhole_calibration_.reset();
    vertical_fov_ = static_cast<float>(degrees);
    dataset_intrinsics_.reset();
    free_camera();
}

void Viewport::set_projection(
    CameraModel model,
    std::optional<double> vertical_extent,
    const std::optional<CameraIntrinsics>& calibration) {
    const bool lens =
        model != CameraModel::Pinhole && model != CameraModel::Orthographic;
    if (calibration && (model == CameraModel::Orthographic ||
                        model == CameraModel::Equirectangular))
        throw std::invalid_argument(
            "This projection does not accept lens parameters");
    if (calibration)
        std::visit([](const auto& k) { validate_calibration(k); },
                   *calibration);
    if (vertical_extent &&
        (model != CameraModel::Orthographic ||
         !(*vertical_extent >= 1e-7 && *vertical_extent <= 1e12)))
        throw std::invalid_argument(
            "Expected orthographic vertical_extent in [1e-7, 1e12]");
    const auto view = current_camera();
    if (model == view.model() && !vertical_extent && !calibration &&
        !calibration_)
        return;
    if (lens || calibration) {
        const auto k =
            calibration ? *calibration
                        : lens_intrinsics(model, view.width(), view.height());
        const Camera candidate(k, view.pose());
        if (candidate.model() != model)
            throw std::invalid_argument("Calibration model mismatch");
        const auto resized = candidate.resized(view.width(), view.height());
        const auto center = resized.unproject_pixel(
            0.5F * view.width(), 0.5F * view.height(), 1);
        if (!std::isfinite(center[0]) || !std::isfinite(center[1]) ||
            !std::isfinite(center[2]) || !(center[2] > 1e-5F))
            throw std::invalid_argument(
                "Calibration cannot unproject viewport center");
    }

    // Match the image scale in the plane containing the orbit pivot.
    // Preserve off-axis principal point and pixel aspect on both sides.
    if (model == CameraModel::Orthographic) {
        const auto k = perspective(view.width(), view.height());
        const double previous =
            vertical_extent_
                ? *vertical_extent_
                : static_cast<double>(offset_.z()) * k.height / k.fy;
        const auto extent =
            vertical_extent ? *vertical_extent
                            : (lens_ ? lens_extent(view, offset_) : previous);
        if (!(extent >= 1e-7 && extent <= 1e12))
            throw std::invalid_argument("Projection exceeds the camera range");
        const float ratio =
            vertical_extent ? static_cast<float>(extent / previous) : 1.F;
        offset_.setX(offset_.x() * ratio);
        offset_.setY(offset_.y() * ratio);
        vertical_extent_ = static_cast<float>(extent);
    } else if (vertical_extent_) {
        const auto k = perspective(view.width(), view.height());
        offset_.setZ(*vertical_extent_ * k.fy / k.height);
        vertical_extent_.reset();
    }
    if (lens || lens_) guides_dirty_ = true;
    lens_ = lens ? std::optional<CameraModel>(model) : std::nullopt;
    if (model == CameraModel::Pinhole && calibration) {
        dataset_intrinsics_.reset();
        pinhole_calibration_ = std::get<PinholeIntrinsics>(*calibration);
        vertical_fov_.reset();
    }
    calibration_ = lens ? calibration : std::nullopt;
    centering_ = false;
    center_start_.reset();
    free_camera();
}

void Viewport::set_standard_view(const QString& view) {
    // COLMAP coordinates: +X right, +Y down, +Z forward.
    QQuaternion rotation;
    if (view == "back")
        rotation = QQuaternion::fromAxisAndAngle(0, 1, 0, 180);
    else if (view == "left" || view == "right")
        rotation =
            QQuaternion::fromAxisAndAngle(0, 1, 0, view == "left" ? 90 : -90);
    else if (view == "top" || view == "bottom")
        rotation =
            QQuaternion::fromAxisAndAngle(1, 0, 0, view == "top" ? -90 : 90);
    else if (view == "isometric")
        rotation = QQuaternion::fromDirection({-1, 1, 1}, {0, 1, 0});
    else if (view != "front")
        throw std::invalid_argument("Unknown standard view");
    orientation_ = rotation;
    offset_ = {0, 0, offset_.z()};
    dataset_intrinsics_.reset();
    centering_ = false;
    center_start_.reset();
    free_camera();
}

void Viewport::set_display(const DisplaySettings& display,
                           const RenderOptions& options) {
    if (!(display.depth_min >= 0 && display.depth_min < display.depth_max &&
          display.depth_max <= 1e7F))
        throw std::invalid_argument(
            "Depth range requires 0 <= min < max <= 10000000");
    if (!(display.near_plane >= 0.001F && display.near_plane <= 1e6F) ||
        !(display.far_plane == 0 || (display.far_plane > display.near_plane &&
                                     display.far_plane <= 1e7F)) ||
        !(display.render_scale >= 0.25F && display.render_scale <= 1) ||
        display.sh_degree < -1 || display.sh_degree > 3)
        throw std::invalid_argument(
            "Invalid clipping planes, render scale or SH degree");
    if (presenter_ && (display.model != display_.model ||
                       display.render_scale != display_.render_scale ||
                       display.near_plane != display_.near_plane ||
                       display.far_plane != display_.far_plane ||
                       options.mip_variance != render_options_.mip_variance))
        presenter_->invalidate_pick();
    display_ = display;
    render_options_ = options;
    guides_dirty_ = true;
    requestUpdate();
}

bool Viewport::has_model() const {
#ifdef ZSPLAT_VIEWER_TRAINING
    if (preview_iteration_) return true;
#endif
    return model_.has_value();
}

Camera Viewport::current_camera() const {
    const auto size_px = size() * devicePixelRatio();
    return camera(static_cast<uint32_t>(std::max(1, size_px.width())),
                  static_cast<uint32_t>(std::max(1, size_px.height())));
}

void Viewport::capture(Capture reply) {
    if (capture_) throw std::runtime_error("A viewport capture is pending");
    if (!isExposed()) throw std::runtime_error("The viewport is not exposed");
    capture_ = std::move(reply);
    QTimer::singleShot(5000, this, [this, request = ++capture_request_] {
        if (request == capture_request_)
            cancel_capture("Timed out waiting for a presented viewport frame");
    });
    requestUpdate();
}

void Viewport::cancel_capture(const QString& reason) {
    if (auto reply = std::exchange(capture_, {})) reply({}, reason);
}

void Viewport::update_guides(const Camera& viewport) {
    if (!presenter_) return;
    std::vector<GuideVertex> vertices;
    if (display_.grid) {
        const float step = model_radius_ / 10;
        for (int i = -10; i <= 10; ++i) {
            const float p = i * step;
            const float r = model_radius_;
            const std::array<float, 3> color{0.28F, 0.32F, 0.38F};
            add_line(vertices, {-r, 0, p}, {r, 0, p}, color);
            add_line(vertices, {p, 0, -r}, {p, 0, r}, color);
        }
    }
    if (display_.axes) {
        const float axis = model_radius_ * 0.2F;
        add_line(vertices, {}, {axis, 0, 0}, {1, 0.25F, 0.25F});
        add_line(vertices, {}, {0, axis, 0}, {0.25F, 1, 0.25F});
        add_line(vertices, {}, {0, 0, axis}, {0.3F, 0.55F, 1});
    }
    if (display_.frustums) {
        const float marker_radius = model_radius_ * 0.025F;
        for (size_t i = 0; i < cameras_.size(); ++i) {
            if (selected_ == i) continue;
            const auto& view = cameras_[i];
            const auto orientation = camera_orientation(view.pose());
            const auto eye = camera_center(view.pose(), orientation);
            const auto& k = view.intrinsics_as<PinholeIntrinsics>();
            const float left = -k.cx / k.fx,
                        right = (static_cast<float>(k.width) - k.cx) / k.fx;
            const float top = -k.cy / k.fy,
                        bottom = (static_cast<float>(k.height) - k.cy) / k.fy;
            // Bound the farthest corner even for wide-angle and off-center
            // cameras.
            const float depth =
                marker_radius /
                std::hypot(std::max(std::abs(left), std::abs(right)),
                           std::max(std::abs(top), std::abs(bottom)),
                           1.0F);
            const QVector3D rays[] = {{left, top, 1},
                                      {right, top, 1},
                                      {right, bottom, 1},
                                      {left, bottom, 1}};
            QVector3D corners[4];
            for (size_t j = 0; j < 4; ++j)
                corners[j] = eye + depth * orientation.rotatedVector(rays[j]);
            const std::array<float, 3> color{0.22F, 0.75F, 0.85F};
            const std::array<float, 4> marker{
                eye.x(), eye.y(), eye.z(), marker_radius};
            for (size_t j = 0; j < 4; ++j) {
                add_line(vertices, eye, corners[j], color, marker);
                add_line(
                    vertices, corners[j], corners[(j + 1) % 4], color, marker);
            }
        }
    }
    if (lens_) vertices = project_guides(viewport, vertices);
    presenter_->raster().set_guides(vertices);
}

PinholeIntrinsics Viewport::perspective(uint32_t width, uint32_t height) const {
    const float w = static_cast<float>(width), h = static_cast<float>(height);
    const float focal =
        vertical_fov_
            ? 0.5F * h / std::tan(qDegreesToRadians(*vertical_fov_) * 0.5F)
            : std::min(w, h) * 0.9F;
    PinholeIntrinsics k{width, height, focal, focal, w * 0.5F, h * 0.5F};
    if (pinhole_calibration_ || dataset_intrinsics_) {
        const auto& source =
            pinhole_calibration_ ? *pinhole_calibration_ : *dataset_intrinsics_;
        const float sx = w / static_cast<float>(source.width),
                    sy = h / static_cast<float>(source.height);
        k = {width,
             height,
             source.fx * sx,
             source.fy * sy,
             source.cx * sx,
             source.cy * sy};
    }
    return k;
}

Camera Viewport::camera(uint32_t width, uint32_t height) const {
    const auto k = perspective(width, height);
    if (dataset_pose_) return Camera(k, *dataset_pose_);
    CameraIntrinsics intrinsics = k;
    if (lens_) {
        if (calibration_)
            intrinsics =
                Camera(*calibration_, {}).resized(width, height).intrinsics();
        else
            intrinsics = lens_intrinsics(*lens_, width, height);
    }
    if (vertical_extent_) {
        const float sy = static_cast<float>(height) / *vertical_extent_;
        intrinsics = OrthographicIntrinsics{
            width, height, sy * (k.fx / k.fy), sy, k.cx, k.cy};
    }
    const auto world_to_view = orientation_.conjugated();
    const auto translation = world_to_view.rotatedVector(-pivot_) + offset_;
    return Camera(intrinsics,
                  {{world_to_view.scalar(),
                    world_to_view.x(),
                    world_to_view.y(),
                    world_to_view.z()},
                   {translation.x(), translation.y(), translation.z()}});
}

void Viewport::draw() {
    if (!isExposed() || width() <= 0 || height() <= 0) return;
    try {
        if (!presenter_) {
            presenter_ = std::make_unique<FramePresenter>(*this);
            overlay_.dirty = true;
            if (model_) presenter_->raster().set_cloud(*model_);
            guides_dirty_ = true;
        }
        if (!presenter_->ready()) {
            requestUpdate();
            return;
        }
        const auto pixels = size() * devicePixelRatio();
        if (camera_size_ != pixels) {
            camera_size_ = pixels;
            if (camera_changed) camera_changed();
        }
        const auto extent = presenter_->resize(pixels);
        if (extent.width && extent.height) {
            if (capture_ && !presenter_->can_capture())
                cancel_capture("The Vulkan surface does not support readback");
            if (lens_ && centering_) guides_dirty_ = true;
            update_centering();
            const auto view = camera(extent.width, extent.height);
            if (guides_dirty_) {
                update_guides(view);
                guides_dirty_ = false;
            }
            overlay_.update(
                presenter_->raster(), size(), devicePixelRatio(), orientation_);
            QImage captured;
            const bool drawn = presenter_->draw(view,
                                                render_options_,
                                                display_,
                                                capture_ ? &captured : nullptr);
            if (!drawn) return;
            ++frame_id_;
#ifdef ZSPLAT_VIEWER_TRAINING
            if (preview_iteration_) {
                last_frame_ = PreviewClock::now();
                if (preview_frames_++ == 0) first_frame_ = last_frame_;
                if (displayed_iteration_ != preview_iteration_) {
                    displayed_iteration_ = preview_iteration_;
                    ++displayed_models_;
                    publication_latency_ += last_frame_ - published_at_;
                }
            }
#endif
            if (auto reply = std::exchange(capture_, {}))
                reply(std::move(captured), {});
        }
    } catch (const std::exception& error) {
        cancel_capture(QString::fromUtf8(error.what()));
        release_presenter();
        if (report_error) report_error(QString::fromUtf8(error.what()));
    }
}

void Viewport::release_presenter() {
    cancel_capture("The viewport surface closed");
#ifdef ZSPLAT_VIEWER_TRAINING
    if (exchange_) {
        if (training_surface_lost) training_surface_lost();
        exchange_.reset();
        preview_iteration_.reset();
        displayed_iteration_.reset();
    }
#endif
    presenter_.reset();
}

bool Viewport::event(QEvent* event) {
    if (event->type() == QEvent::PlatformSurface) {
        const auto* surface = static_cast<QPlatformSurfaceEvent*>(event);
        if (surface->surfaceEventType() ==
            QPlatformSurfaceEvent::SurfaceAboutToBeDestroyed)
            release_presenter();
    }
    if (event->type() == QEvent::UpdateRequest) {
        draw();
        return true;
    }
#if QT_VERSION >= QT_VERSION_CHECK(6, 6, 0)
    if (event->type() == QEvent::DevicePixelRatioChange) requestUpdate();
#endif
    return QWindow::event(event);
}

void Viewport::exposeEvent(QExposeEvent*) {
    if (isExposed()) {
        requestUpdate();
    } else {
        // Hidden surfaces receive no animation frames.
        if (centering_) offset_ = end_offset_;
        centering_ = false;
        center_start_.reset();
        if (presenter_) presenter_->invalidate_pick();
    }
}

void Viewport::resizeEvent(QResizeEvent*) {
    if (lens_) guides_dirty_ = true;
    if (presenter_) presenter_->invalidate_pick();
    requestUpdate();
}

void Viewport::keyPressEvent(QKeyEvent* event) {
    // Native window containers can receive key presses directly, bypassing
    // the parent widget's action shortcuts.
    const auto modifiers = event->modifiers();
    if ((modifiers == Qt::KeypadModifier ||
         modifiers == (Qt::KeypadModifier | Qt::ControlModifier)) &&
        camera_key &&
        camera_key(event->key(), modifiers.testFlag(Qt::ControlModifier))) {
        event->accept();
        return;
    }
    if (event->modifiers() == Qt::NoModifier) {
        if (mode_key && mode_key(event->key())) {
            event->accept();
            return;
        }
        if (event->key() == Qt::Key_F11 ||
            (event->key() == Qt::Key_Escape && !overlay_.visible)) {
            if (!event->isAutoRepeat() && toggle_focus) toggle_focus();
            event->accept();
            return;
        }
        if (event->key() == Qt::Key_F) {
            frame_model();
            event->accept();
            return;
        }
    }
    QWindow::keyPressEvent(event);
}

void Viewport::mousePressEvent(QMouseEvent* event) {
    pointer_ = event->position();
    const int hit = overlay_.hit(pointer_.toPoint());
    if (event->button() != Qt::LeftButton || hit < 0) return;
    tool_pressed_ = true;
    if (hit == 3)
        frame_model();
    else if (hit == 4 && toggle_focus)
        toggle_focus();
    else if (hit < 3)
        set_navigation(hit == 0   ? "orbit"
                       : hit == 1 ? "pan"
                                  : "zoom",
                       overlay_.compass,
                       true);
}

void Viewport::mouseDoubleClickEvent(QMouseEvent* event) {
    pointer_ = event->position();
    if (event->button() != Qt::LeftButton || tool_pressed_ ||
        overlay_.hit(pointer_.toPoint()) >= 0 || width() <= 0 || height() <= 0)
        return;
    try {
        if (const auto hit =
                pick({pointer_.x() / width(), pointer_.y() / height()}))
            set_pivot(hit->position);
    } catch (const std::exception& error) {
        if (report_error) report_error(QString::fromUtf8(error.what()));
    }
}

void Viewport::mouseReleaseEvent(QMouseEvent*) { tool_pressed_ = false; }

void Viewport::mouseMoveEvent(QMouseEvent* event) {
    const QPointF delta = event->position() - pointer_;
    pointer_ = event->position();
    if (tool_pressed_) return;
    if (!event->buttons()) {
        const int index = overlay_.hit(pointer_.toPoint());
        if (index != overlay_.hover) {
            overlay_.hover = index;
            overlay_.dirty = true;
            requestUpdate();
            if (index < 0)
                QToolTip::hideText();
            else {
                const QString labels[] = {ui_text("Orbit"),
                                          ui_text("Pan"),
                                          ui_text("Zoom"),
                                          ui_text("Frame model (F)"),
                                          ui_text("Focus view (F11 to exit)")};
                QToolTip::showText(event->globalPosition().toPoint(),
                                   labels[index]);
            }
        }
        return;
    }
    if (delta.isNull()) return;
    if (event->buttons().testFlag(Qt::RightButton) ||
        event->buttons().testFlag(Qt::MiddleButton) ||
        (event->buttons().testFlag(Qt::LeftButton) &&
         (overlay_.tool == "pan" ||
          event->modifiers().testFlag(Qt::ShiftModifier)))) {
        try {
            pan(delta.x(), delta.y());
        } catch (const std::invalid_argument& error) {
            if (report_error) report_error(QString::fromUtf8(error.what()));
        }
    } else if (event->buttons().testFlag(Qt::LeftButton)) {
        if (overlay_.tool == "zoom")
            zoom(std::exp(std::clamp(delta.y() * 0.01, -10., 10.)));
        else
            orbit(-0.35 * delta.x(), 0.35 * delta.y());
    }
}

void Viewport::wheelEvent(QWheelEvent* event) {
    const int scroll = event->angleDelta().y() != 0 ? event->angleDelta().y()
                                                    : event->pixelDelta().y();
    if (scroll) zoom(std::exp(-0.0015 * std::clamp(scroll, -100000, 100000)));
}

std::optional<Viewport::Pick> Viewport::pick(QPointF normalized) {
    if (!(normalized.x() >= 0 && normalized.x() < 1 && normalized.y() >= 0 &&
          normalized.y() < 1))
        throw std::invalid_argument(
            "Expected normalized coordinates in [0, 1)");
    if (!presenter_ || !isExposed() || !display_.model || !has_model())
        return std::nullopt;
    return presenter_->pick(normalized);
}

void Viewport::set_pivot(QVector3D position, bool animate) {
    if (!std::isfinite(position.lengthSquared()))
        throw std::invalid_argument("Invalid pivot position");
    const auto view = current_camera();
    const auto start = orientation_.conjugated().rotatedVector(
        position - camera_center(view.pose(), orientation_));
    const auto p = view.unproject_pixel(0.5F * view.width(),
                                        0.5F * view.height(),
                                        vertical_extent_ ? offset_.z() : 1.F);
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
        throw std::invalid_argument("Cannot unproject viewport center");
    start_offset_ = start;
    const QVector3D center(p[0], p[1], p[2]);
    end_offset_ =
        vertical_extent_ ? center : center.normalized() * offset_.length();
    pivot_ = position;
    centering_ = animate && isExposed() && start.z() > 1e-5F;
    offset_ = centering_ ? start_offset_ : end_offset_;
    center_start_ = Clock::now();
    // The marker stays still between the end of the glide and the fade.
    QTimer::singleShot(750, Qt::PreciseTimer, this, [this] {
        if (center_start_) requestUpdate();
    });
    free_camera();
}

void Viewport::update_centering() {
    float opacity = 0;
    QPointF point;
    if (center_start_) {
        const std::chrono::duration<float> elapsed =
            Clock::now() - *center_start_;
        const float seconds = elapsed.count();
        if (centering_) {
            const float t = std::min(seconds / 0.25F, 1.F);
            const float u = t * t * (3 - 2 * t);
            offset_ = (1 - u) * start_offset_ + u * end_offset_;
            centering_ = t < 1;
        }
        if (seconds >= 1)
            center_start_.reset();
        else {
            const auto pixel =
                camera(width(), height())
                    .project_point({offset_.x(), offset_.y(), offset_.z()});
            if (!std::isfinite(pixel[0]) || !std::isfinite(pixel[1])) {
                overlay_.set_marker({}, 0);
                return;
            }
            point = {pixel[0], pixel[1]};
            opacity = std::min(1.F, (1 - seconds) * 4);
            if (centering_ || seconds >= 0.75F) requestUpdate();
        }
    }
    overlay_.set_marker(point, opacity);
}

void Viewport::orbit(double yaw_degrees, double pitch_degrees) {
    if (!std::isfinite(yaw_degrees) || !std::isfinite(pitch_degrees))
        throw std::invalid_argument("Orbit angles must be finite");
    if (!yaw_degrees && !pitch_degrees) return;
    const auto yaw = QQuaternion::fromAxisAndAngle(
        0, 1, 0, static_cast<float>(std::remainder(yaw_degrees, 360)));
    const auto pitch = QQuaternion::fromAxisAndAngle(
        1, 0, 0, static_cast<float>(std::remainder(pitch_degrees, 360)));
    centering_ = false;
    orientation_ = (yaw * orientation_ * pitch).normalized();
    free_camera();
}

void Viewport::pan(double dx_pixels, double dy_pixels) {
    if (!std::isfinite(dx_pixels) || !std::isfinite(dy_pixels))
        throw std::invalid_argument("Pan offsets must be finite");
    if (!dx_pixels && !dy_pixels) return;
    const auto view = camera(std::max(1, width()), std::max(1, height()));
    double dx, dy;
    if (lens_) {
        // Linearize the lens at the pivot, in logical pixels.
        auto point = [&](float x, float y) {
            return view.project_point(
                {offset_.x() + x, offset_.y() + y, offset_.z()});
        };
        const float h = 0.001F * offset_.length();
        const auto a = point(h, 0), b = point(-h, 0), c = point(0, h),
                   d = point(0, -h);
        const double xx = a[0] - b[0], yx = a[1] - b[1], xy = c[0] - d[0],
                     yy = c[1] - d[1];
        const double det = xx * yy - xy * yx;
        if (!std::isfinite(det) || std::abs(det) < 1e-15)
            throw std::invalid_argument("Cannot pan at a singular projection");
        dx = (xy * dy_pixels - yy * dx_pixels) * 2 * h / det;
        dy = (yx * dx_pixels - xx * dy_pixels) * 2 * h / det;
    } else if (vertical_extent_) {
        const auto& k = view.intrinsics_as<OrthographicIntrinsics>();
        dx = -dx_pixels / k.sx;
        dy = -dy_pixels / k.sy;
    } else {
        const auto& k = view.intrinsics_as<PinholeIntrinsics>();
        dx = -dx_pixels * offset_.z() / k.fx;
        dy = -dy_pixels * offset_.z() / k.fy;
    }
    if (std::hypot(dx, dy) > std::numeric_limits<float>::max() / 4.0)
        throw std::invalid_argument("Pan offsets exceed the camera range");
    const auto pivot =
        pivot_ + orientation_.rotatedVector(
                     {static_cast<float>(dx), static_cast<float>(dy), 0});
    if (!std::isfinite(pivot.x()) || !std::isfinite(pivot.y()) ||
        !std::isfinite(pivot.z()))
        throw std::invalid_argument("Pan offsets exceed the camera range");
    centering_ = false;
    center_start_.reset();
    pivot_ = pivot;
    free_camera();
}

void Viewport::zoom(double factor) {
    if (!std::isfinite(factor) || factor <= 0)
        throw std::invalid_argument("Zoom factor must be finite and positive");
    if (factor == 1) return;
    centering_ = false;
    if (vertical_extent_) {
        set_projection(CameraModel::Orthographic,
                       std::clamp(*vertical_extent_ * factor, 1e-7, 1e12));
        return;
    }
    const auto distance = std::clamp(offset_.length() * factor,
                                     0.02,
                                     std::max(100.0, 10000.0 * model_radius_));
    // Qt treats small but valid vectors as zero after a projection switch.
    const float length = offset_.length();
    offset_ = length > 0 ? (offset_ / length) * static_cast<float>(distance)
                         : QVector3D(0, 0, static_cast<float>(distance));
    free_camera();
}

void Viewport::free_camera() {
    if (lens_) guides_dirty_ = true;
    if (presenter_) presenter_->invalidate_pick();
    dataset_pose_.reset();
    if (selected_) {
        selected_.reset();
        guides_dirty_ = true;
    }
    if (camera_changed) camera_changed();
    requestUpdate();
}

}  // namespace zsplat::viewer
