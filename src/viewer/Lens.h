#pragma once

#include <functional>
#include <optional>
#include <QJsonObject>
#include <QWidget>
#include <vector>

#include "zsplat/Camera.h"

class QDoubleSpinBox;
class QLabel;

namespace zsplat::viewer {

struct ProjectionChoice {
    CameraModel model;
    const char* id;
    const char* label;
};
inline constexpr ProjectionChoice projections[] = {
    {CameraModel::Pinhole, "pinhole", "Perspective"},
    {CameraModel::Orthographic, "orthographic", "Orthographic"},
    {CameraModel::Fisheye, "fisheye", "Fisheye"},
    {CameraModel::Equirectangular, "equirectangular", "360° panorama"},
    {CameraModel::OpenCV, "opencv", "OpenCV"},
    {CameraModel::ThinPrismFisheye,
     "thin_prism_fisheye",
     "Thin prism fisheye"}};

// Shared by the live inspector and the modal calibration editor.
class LensEditor final : public QWidget {
public:
    LensEditor();
    void set_camera(const Camera& camera);
    const CameraIntrinsics& calibration() const { return intrinsics_; }
    std::function<void()> changed;

private:
    CameraIntrinsics intrinsics_;
    std::vector<std::pair<QLabel*, QDoubleSpinBox*>> fields_;
};

QJsonObject camera_intrinsics(const Camera& camera);

// Calibrations use pixel units at the current viewport resolution.
std::optional<CameraIntrinsics> lens_calibration(CameraModel model,
                                                 const Camera& viewport,
                                                 const QJsonObject& args);
std::optional<CameraIntrinsics> edit_lens(QWidget* parent,
                                          const Camera& camera);

}  // namespace zsplat::viewer
