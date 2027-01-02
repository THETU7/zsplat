#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <QImage>
#include <QPointF>
#include <QQuaternion>
#include <QVector3D>
#include <QWindow>
#include <vector>

#include "DisplaySettings.h"
#include "ViewportOverlay.h"
#include "zsplat/Raster.h"

namespace zsplat::viewer {

class FramePresenter;
#ifdef ZSPLAT_VIEWER_TRAINING
class ModelExchange;
struct PreviewTiming {
    double frames_per_second;
    double mean_publication_ms;
};
#endif

class Viewport final : public QWindow {
public:
    explicit Viewport(QVulkanInstance& instance);
    ~Viewport() override;

    float mip_variance() const { return render_options_.mip_variance; }
    void set_mip_variance(float value);
    void set_model(GaussianCloud cloud);
    void set_cameras(std::vector<Camera> cameras);
    void jump_to(size_t index);
    void frame_model();
    const DisplaySettings& display() const { return display_; }
    const RenderOptions& render_options() const { return render_options_; }
    void set_display(const DisplaySettings& display,
                     const RenderOptions& options);
    void set_navigation(const QString& tool, bool compass, bool visible);
    const ViewportOverlay& navigation() const { return overlay_; }
    std::function<void()> toggle_focus;
    std::function<bool(int)> mode_key;
    std::function<bool(int, bool)> camera_key;
    struct Performance {
        uint64_t used = 0, budget = 0;
        std::optional<uint64_t> vram_used, vram_total;
    };
    Performance memory() const;
    void set_fov(double degrees);
    double fov() const;
    void set_projection(
        CameraModel model,
        std::optional<double> vertical_extent = {},
        const std::optional<CameraIntrinsics>& calibration = {});
    void set_standard_view(const QString& view);
    int64_t model_count() const { return model_count_; }
    int model_degree() const { return model_degree_; }
    std::function<void()> model_changed;
    struct Pick {
        QVector3D position;
        float depth;
    };
    // Top-left origin, [0, 1) on both axes. Only samples a presented frame.
    std::optional<Pick> pick(QPointF normalized);
    void set_pivot(QVector3D position, bool animate = true);
    QVector3D pivot() const { return pivot_; }
    bool centering() const { return centering_; }
    void orbit(double yaw_degrees, double pitch_degrees);
    void pan(double dx_pixels, double dy_pixels);
    void zoom(double factor);
    std::optional<size_t> selected_camera() const { return selected_; }
    bool guides_visible() const {
        return display_.axes || display_.frustums || display_.grid;
    }
    bool has_model() const;
    Camera current_camera() const;
    uint64_t frame_id() const { return frame_id_; }
    using Capture = std::function<void(QImage, QString)>;
    void capture(Capture reply);
    void cancel_capture(const QString& reason);
    std::function<void(const QString&)> report_error;
    std::function<void()> camera_changed;
#ifdef ZSPLAT_VIEWER_TRAINING
    ModelExchange& begin_training(int cuda_ordinal);
    void poll_training();
    void set_training_scene(const zt::Tensor& points,
                            std::vector<Camera> cameras,
                            const RenderOptions& options);
    std::optional<uint64_t> displayed_iteration() const {
        return displayed_iteration_;
    }
    PreviewTiming preview_timing() const;
    // The worker must stop borrowing the exchange before its renderer dies.
    std::function<void()> training_surface_lost;
#endif

protected:
    bool event(QEvent* event) override;
    void exposeEvent(QExposeEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent*) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    void draw();
    void release_presenter();
    void update_bounds(const zt::Tensor& points);
    void update_guides(const Camera& view);
    void free_camera();
    void update_centering();
    PinholeIntrinsics perspective(uint32_t width, uint32_t height) const;
    Camera camera(uint32_t width, uint32_t height) const;

    std::unique_ptr<FramePresenter> presenter_;
#ifdef ZSPLAT_VIEWER_TRAINING
    std::unique_ptr<ModelExchange> exchange_;
    std::optional<uint64_t> preview_iteration_;
    std::optional<uint64_t> displayed_iteration_;
    using PreviewClock = std::chrono::steady_clock;
    PreviewClock::time_point published_at_{}, first_frame_{}, last_frame_{};
    PreviewClock::duration publication_latency_{};
    uint64_t preview_frames_ = 0, displayed_models_ = 0;
#endif
    std::optional<GaussianCloud> model_;
    RenderOptions render_options_{1.0F, {0.06F, 0.07F, 0.08F}};
    std::vector<Camera> cameras_;
    std::optional<PinholeIntrinsics> dataset_intrinsics_;
    std::optional<PinholeIntrinsics> pinhole_calibration_;
    QSize camera_size_;
    std::optional<CameraPose> dataset_pose_;
    std::optional<size_t> selected_;
    QQuaternion orientation_;
    QVector3D model_center_;
    QVector3D pivot_;
    // Position of pivot_ in camera space. For off-axis COLMAP intrinsics
    // the ray through the middle of the viewport differs from the Z axis.
    QVector3D offset_{0, 0, 3};
    QVector3D start_offset_, end_offset_;
    bool centering_ = false;
    using Clock = std::chrono::steady_clock;
    std::optional<Clock::time_point> center_start_;
    QPointF pointer_;
    float model_radius_ = 1;
    DisplaySettings display_;
    ViewportOverlay overlay_;
    bool tool_pressed_ = false;
    int64_t model_count_ = 0;
    int model_degree_ = 0;
    std::optional<float> vertical_fov_;
    std::optional<float> vertical_extent_;
    std::optional<CameraModel> lens_;
    std::optional<CameraIntrinsics> calibration_;
    bool guides_dirty_ = true;
    uint64_t frame_id_ = 0;
    uint64_t capture_request_ = 0;
    Capture capture_;
};

}  // namespace zsplat::viewer
