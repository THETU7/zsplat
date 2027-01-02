#pragma once

#include <optional>
#include <QJsonObject>

#include "zsplat/Camera.h"

class QWidget;

namespace zsplat::viewer {

QJsonObject camera_intrinsics(const Camera& camera);

// Calibrations use pixel units at the current viewport resolution.
std::optional<CameraIntrinsics> lens_calibration(CameraModel model,
                                                 const Camera& viewport,
                                                 const QJsonObject& args);
std::optional<CameraIntrinsics> edit_lens(QWidget* parent,
                                          const Camera& camera);

}  // namespace zsplat::viewer
