#include "Lens.h"

#include <cmath>
#include <limits>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QJsonArray>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "Language.h"

namespace zsplat::viewer {
namespace {

template<size_t N>
QJsonArray values(const std::array<float, N>& coefficients) {
    QJsonArray result;
    for (float value : coefficients) result.append(value);
    return result;
}

template<size_t N>
std::array<float, N> read_array(const QJsonObject& args, const char* name) {
    std::array<float, N> result{};
    if (!args.contains(name)) return result;
    const auto array = args.value(name).toArray();
    if (array.size() != static_cast<qsizetype>(N))
        throw std::invalid_argument("Wrong lens parameter count");
    for (size_t i = 0; i < N; ++i) {
        const double value = array.at(static_cast<qsizetype>(i)).toDouble();
        if (!std::isfinite(value) ||
            std::abs(value) > std::numeric_limits<float>::max())
            throw std::invalid_argument("Invalid lens parameter");
        result[i] = static_cast<float>(value);
    }
    return result;
}

}  // namespace

QJsonObject camera_intrinsics(const Camera& camera) {
    QJsonObject result{{"width", static_cast<qint64>(camera.width())},
                       {"height", static_cast<qint64>(camera.height())}};
    std::visit(
        [&](const auto& k) {
            constexpr auto model = std::decay_t<decltype(k)>::model;
            if constexpr (model != CameraModel::Equirectangular) {
                result["cx"] = k.cx;
                result["cy"] = k.cy;
                if constexpr (model == CameraModel::Orthographic) {
                    result["sx"] = k.sx;
                    result["sy"] = k.sy;
                    result["vertical_extent"] =
                        static_cast<double>(k.height) / k.sy;
                } else {
                    result["fx"] = k.fx;
                    result["fy"] = k.fy;
                    if constexpr (model != CameraModel::Pinhole)
                        result["radial"] = values(k.radial);
                    if constexpr (model == CameraModel::OpenCV ||
                                  model == CameraModel::ThinPrismFisheye)
                        result["tangential"] = values(k.tangential);
                    if constexpr (model == CameraModel::ThinPrismFisheye)
                        result["prism"] = values(k.prism);
                }
            }
        },
        camera.intrinsics());
    return result;
}

std::optional<CameraIntrinsics> lens_calibration(CameraModel model,
                                                 const Camera& viewport,
                                                 const QJsonObject& args) {
    if (!args.contains("lens")) {
        if (args.contains("radial") || args.contains("tangential") ||
            args.contains("prism"))
            throw std::invalid_argument("Distortion coefficients require lens");
        return {};
    }
    const auto lens = read_array<4>(args, "lens");
    const auto radial = read_array<4>(args, "radial");
    const auto tangential = read_array<2>(args, "tangential");
    const auto prism = read_array<2>(args, "prism");
    if (!(lens[0] > 0 && lens[1] > 0))
        throw std::invalid_argument("Focal lengths must be positive");
    if (model != CameraModel::ThinPrismFisheye && args.contains("prism"))
        throw std::invalid_argument("Only thin prism fisheye accepts prism");
    const auto w = viewport.width(), h = viewport.height();
    const auto [fx, fy, cx, cy] = lens;
    if (model == CameraModel::OpenCV) {
        if (radial[3] != 0)
            throw std::invalid_argument("OpenCV requires k4 = 0");
        return OpenCVIntrinsics{w, h, fx, fy, cx, cy, radial, tangential};
    }
    if (model == CameraModel::ThinPrismFisheye)
        return ThinPrismFisheyeIntrinsics{
            w, h, fx, fy, cx, cy, radial, tangential, prism};
    if (model == CameraModel::Fisheye && !args.contains("tangential"))
        return FisheyeIntrinsics{w, h, fx, fy, cx, cy, radial};
    throw std::invalid_argument(
        "Lens parameters do not match the camera model");
}

std::optional<CameraIntrinsics> edit_lens(QWidget* parent,
                                          const Camera& camera) {
    QDialog dialog(parent);
    dialog.setWindowTitle(ui_text("Lens calibration"));
    QFormLayout form(&dialog);
    auto result = camera.intrinsics();
    std::vector<std::pair<float*, QDoubleSpinBox*>> fields;
    const auto field = [&](QString name, float& value, bool focal = false) {
        auto* box = new QDoubleSpinBox(&dialog);
        box->setDecimals(9);
        box->setRange(focal ? 1e-9 : -1e12, 1e12);
        box->setValue(value);
        form.addRow(name, box);
        fields.emplace_back(&value, box);
    };
    std::visit(
        [&](auto& k) {
            constexpr auto model = std::decay_t<decltype(k)>::model;
            if constexpr (model == CameraModel::Fisheye ||
                          model == CameraModel::OpenCV ||
                          model == CameraModel::ThinPrismFisheye) {
                field("fx", k.fx, true);
                field("fy", k.fy, true);
                field("cx", k.cx);
                field("cy", k.cy);
                field("k1", k.radial[0]);
                field("k2", k.radial[1]);
                field("k3", k.radial[2]);
                if constexpr (model != CameraModel::OpenCV)
                    field("k4", k.radial[3]);
                if constexpr (model != CameraModel::Fisheye) {
                    field("p1", k.tangential[0]);
                    field("p2", k.tangential[1]);
                }
                if constexpr (model == CameraModel::ThinPrismFisheye) {
                    field("sx1", k.prism[0]);
                    field("sy1", k.prism[1]);
                }
            }
        },
        result);
    if (fields.empty()) return {};
    QDialogButtonBox buttons(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    form.addRow(&buttons);
    QObject::connect(
        &buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(
        &buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    if (dialog.exec() != QDialog::Accepted) return {};
    for (auto [value, box] : fields) *value = static_cast<float>(box->value());
    return result;
}

}  // namespace zsplat::viewer
