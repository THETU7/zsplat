#include "Viewport.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <QEvent>
#include <QMouseEvent>
#include <QPlatformSurfaceEvent>
#include <stdexcept>

#include "GaussianRaster.h"
#include "VulkanContext.h"

// Include Qt's Vulkan wrapper after VulkanContext has loaded the prototypes.
#include <QVulkanInstance>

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
              const std::array<float, 3>& color) {
    vertices.push_back({{a.x(), a.y(), a.z()}, color});
    vertices.push_back({{b.x(), b.y(), b.z()}, color});
}

}  // namespace

class FramePresenter {
public:
    FramePresenter(QWindow& window, VkSurfaceKHR surface)
        : window_(window),
          surface_(surface),
          context_(window.vulkanInstance()->vkInstance(),
                   surface,
                   window.vulkanInstance()->apiVersion() >= QVersionNumber(1, 1)
                       ? VK_API_VERSION_1_1
                       : VK_API_VERSION_1_0),
          raster_(context_),
          acquired_(make_semaphore(context_.device())) {}

    ~FramePresenter() { vkDeviceWaitIdle(context_.device()); }

    GaussianRaster& raster() { return raster_; }
    bool ready() const { return context_.ready(); }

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
        size_ = size;
        return extent_;
    }

    void draw(const PinholeCamera& camera) {
        RenderOptions options;
        options.background = {0.06F, 0.07F, 0.08F};
        raster_.prepare(camera, options);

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
            return;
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
        raster_.record_display(cmd);
        vkCmdEndRenderPass(cmd);
        context_.submit_async(acquired_.get(), image.rendered.get());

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
    }

private:
    QWindow& window_;
    VkSurfaceKHR surface_;
    VulkanContext context_;
    DeviceObject<VkSwapchainKHR, vkDestroySwapchainKHR> swapchain_;
    DeviceObject<VkRenderPass, vkDestroyRenderPass> pass_;
    std::vector<SwapImage> images_;
    GaussianRaster raster_;
    Semaphore acquired_;
    QSize size_;
    VkExtent2D extent_{};
};

Viewport::Viewport(QVulkanInstance& instance) {
    setSurfaceType(QSurface::VulkanSurface);
    setVulkanInstance(&instance);
}

Viewport::~Viewport() = default;

void Viewport::set_model(GaussianCloud cloud) {
    if (presenter_) presenter_->raster().set_cloud(cloud);
    const auto means = cloud.means().contiguous();
    QVector3D lo, hi;
    bool found = false;
    if (cloud.size()) {
        const float* points = means.data_ptr<float>();
        for (int64_t i = 0; i < cloud.size(); ++i) {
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
    model_ = std::move(cloud);
    frame_model();
}

void Viewport::set_cameras(std::vector<PinholeCamera> cameras) {
    cameras_ = std::move(cameras);
    frame_model();
}

void Viewport::jump_to(size_t index) {
    const auto& target = cameras_.at(index);
    dataset_intrinsics_ = target.intrinsics();
    dataset_pose_ = target.pose();
    selected_ = index;
    orientation_ = camera_orientation(target.pose());
    const auto forward = orientation_.rotatedVector(QVector3D(0, 0, 1));
    const auto center = camera_center(target.pose(), orientation_);
    distance_ = QVector3D::dotProduct(model_center_ - center, forward);
    if (distance_ < 0.25F) distance_ = std::max(0.25F, model_radius_ * 2);
    pivot_ = center + forward * distance_;
    update_guides();
    requestUpdate();
}

void Viewport::frame_model() {
    orientation_ = {};
    pivot_ = model_center_;
    distance_ = 3.5F * model_radius_ + 0.25F;
    dataset_pose_.reset();
    dataset_intrinsics_.reset();
    selected_.reset();
    update_guides();
    requestUpdate();
}

void Viewport::show_guides(bool visible) {
    guides_visible_ = visible;
    update_guides();
    requestUpdate();
}

void Viewport::update_guides() {
    if (!presenter_) return;
    std::vector<GuideVertex> vertices;
    if (guides_visible_) {
        const float axis = model_radius_ * 0.2F;
        add_line(vertices, {}, {axis, 0, 0}, {1, 0.25F, 0.25F});
        add_line(vertices, {}, {0, axis, 0}, {0.25F, 1, 0.25F});
        add_line(vertices, {}, {0, 0, axis}, {0.3F, 0.55F, 1});
        for (size_t i = 0; i < cameras_.size(); ++i) {
            if (selected_ == i) continue;
            const auto& view = cameras_[i];
            const auto orientation = camera_orientation(view.pose());
            const auto eye = camera_center(view.pose(), orientation);
            const auto& k = view.intrinsics();
            const float depth = model_radius_ * 0.10F;
            const float left = -k.cx / k.fx,
                        right = (static_cast<float>(k.width) - k.cx) / k.fx;
            const float top = -k.cy / k.fy,
                        bottom = (static_cast<float>(k.height) - k.cy) / k.fy;
            const QVector3D rays[] = {{left, top, 1},
                                      {right, top, 1},
                                      {right, bottom, 1},
                                      {left, bottom, 1}};
            QVector3D corners[4];
            for (size_t j = 0; j < 4; ++j)
                corners[j] = eye + depth * orientation.rotatedVector(rays[j]);
            const std::array<float, 3> color{0.22F, 0.75F, 0.85F};
            for (size_t j = 0; j < 4; ++j) {
                add_line(vertices, eye, corners[j], color);
                add_line(vertices, corners[j], corners[(j + 1) % 4], color);
            }
        }
    }
    presenter_->raster().set_guides(vertices);
}

PinholeCamera Viewport::camera(uint32_t width, uint32_t height) const {
    const float w = static_cast<float>(width), h = static_cast<float>(height);
    const float focal = std::min(w, h) * 0.9F;
    PinholeIntrinsics k{width, height, focal, focal, w * 0.5F, h * 0.5F};
    if (dataset_intrinsics_) {
        const auto& source = *dataset_intrinsics_;
        const float sx = w / static_cast<float>(source.width),
                    sy = h / static_cast<float>(source.height);
        k = {width,
             height,
             source.fx * sx,
             source.fy * sy,
             source.cx * sx,
             source.cy * sy};
    }
    if (dataset_pose_) return PinholeCamera(k, *dataset_pose_);
    const auto world_to_view = orientation_.conjugated();
    const auto translation =
        world_to_view.rotatedVector(-pivot_) + QVector3D(0, 0, distance_);
    return PinholeCamera(k,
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
            const auto surface = QVulkanInstance::surfaceForWindow(this);
            if (!surface)
                throw std::runtime_error(
                    "Qt could not create a Vulkan window surface");
            presenter_ = std::make_unique<FramePresenter>(*this, surface);
            if (model_) presenter_->raster().set_cloud(*model_);
            update_guides();
        }
        if (!presenter_->ready()) {
            requestUpdate();
            return;
        }
        const auto extent = presenter_->resize(size() * devicePixelRatio());
        if (extent.width && extent.height)
            presenter_->draw(camera(extent.width, extent.height));
    } catch (const std::exception& error) {
        presenter_.reset();
        if (report_error) report_error(QString::fromUtf8(error.what()));
    }
}

bool Viewport::event(QEvent* event) {
    if (event->type() == QEvent::PlatformSurface) {
        const auto* surface = static_cast<QPlatformSurfaceEvent*>(event);
        if (surface->surfaceEventType() ==
            QPlatformSurfaceEvent::SurfaceAboutToBeDestroyed)
            presenter_.reset();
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
    if (isExposed()) requestUpdate();
}

void Viewport::resizeEvent(QResizeEvent*) { requestUpdate(); }

void Viewport::mousePressEvent(QMouseEvent* event) {
    pointer_ = event->position();
}

void Viewport::mouseMoveEvent(QMouseEvent* event) {
    const QPointF delta = event->position() - pointer_;
    pointer_ = event->position();
    if (delta.isNull()) return;
    if (event->buttons().testFlag(Qt::RightButton) ||
        event->buttons().testFlag(Qt::MiddleButton) ||
        (event->buttons().testFlag(Qt::LeftButton) &&
         event->modifiers().testFlag(Qt::ShiftModifier))) {
        const auto k = camera(static_cast<uint32_t>(std::max(1, width())),
                              static_cast<uint32_t>(std::max(1, height())))
                           .intrinsics();
        pivot_ += orientation_.rotatedVector(
            {-static_cast<float>(delta.x()) * distance_ / k.fx,
             -static_cast<float>(delta.y()) * distance_ / k.fy,
             0});
    } else if (event->buttons().testFlag(Qt::LeftButton)) {
        const auto yaw = QQuaternion::fromAxisAndAngle(
            0, 1, 0, -0.35F * static_cast<float>(delta.x()));
        const auto pitch = QQuaternion::fromAxisAndAngle(
            1, 0, 0, 0.35F * static_cast<float>(delta.y()));
        orientation_ = (yaw * orientation_ * pitch).normalized();
    } else {
        return;
    }
    dataset_pose_.reset();
    requestUpdate();
}

void Viewport::wheelEvent(QWheelEvent* event) {
    const int scroll = event->angleDelta().y() != 0 ? event->angleDelta().y()
                                                    : event->pixelDelta().y();
    if (!scroll) return;
    const float factor = std::exp(-0.0015F * static_cast<float>(scroll));
    distance_ = std::clamp(
        distance_ * factor, 0.02F, std::max(100.0F, 10000.0F * model_radius_));
    dataset_pose_.reset();
    requestUpdate();
}

}  // namespace zsplat::viewer
