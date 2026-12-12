#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <QPointF>
#include <QQuaternion>
#include <QVector3D>
#include <QWindow>
#include <vector>

#include "zsplat/GaussianCloud.h"
#include "zsplat/PinholeCamera.h"

namespace zsplat::viewer {

class FramePresenter;

class Viewport final : public QWindow {
public:
    explicit Viewport(QVulkanInstance& instance);
    ~Viewport() override;

    void set_model(GaussianCloud cloud);
    void set_cameras(std::vector<PinholeCamera> cameras);
    void jump_to(size_t index);
    void frame_model();
    void show_guides(bool visible);
    std::function<void(const QString&)> report_error;

protected:
    bool event(QEvent* event) override;
    void exposeEvent(QExposeEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    void draw();
    void update_guides();
    PinholeCamera camera(uint32_t width, uint32_t height) const;

    std::unique_ptr<FramePresenter> presenter_;
    std::optional<GaussianCloud> model_;
    std::vector<PinholeCamera> cameras_;
    std::optional<PinholeIntrinsics> dataset_intrinsics_;
    std::optional<CameraPose> dataset_pose_;
    std::optional<size_t> selected_;
    QQuaternion orientation_;
    QVector3D model_center_;
    QVector3D pivot_;
    QPointF pointer_;
    float model_radius_ = 1;
    float distance_ = 3;
    bool guides_visible_ = true;
};

}  // namespace zsplat::viewer
