#include "Lens.h"

#include <cmath>
#include <limits>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QGridLayout>
#include <QJsonArray>
#include <QSignalBlocker>
#include <QVBoxLayout>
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
    if (model == CameraModel::Pinhole && !args.contains("radial") &&
        !args.contains("tangential"))
        return PinholeIntrinsics{w, h, fx, fy, cx, cy};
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

namespace {
// A null entry hides that parameter for the selected model. The references
// are used only while reading or changing the current calibration.
std::array<float*, 12> parameters(CameraIntrinsics& intrinsics) {
    std::array<float*, 12> fields{};
    std::visit(
        [&](auto& k) {
            constexpr auto model = std::decay_t<decltype(k)>::model;
            if constexpr (model != CameraModel::Orthographic &&
                          model != CameraModel::Equirectangular) {
                fields[0] = &k.fx;
                fields[1] = &k.fy;
                fields[2] = &k.cx;
                fields[3] = &k.cy;
                if constexpr (model != CameraModel::Pinhole) {
                    for (size_t i = 0; i < k.radial.size(); ++i)
                        fields[i + 4] = &k.radial[i];
                    if constexpr (model == CameraModel::OpenCV)
                        fields[7] = nullptr;
                    if constexpr (model != CameraModel::Fisheye) {
                        fields[8] = &k.tangential[0];
                        fields[9] = &k.tangential[1];
                    }
                    if constexpr (model == CameraModel::ThinPrismFisheye) {
                        fields[10] = &k.prism[0];
                        fields[11] = &k.prism[1];
                    }
                }
            }
        },
        intrinsics);
    return fields;
}

// Keep fine coefficients editable without padding every value to nine decimals.
class LensNumber final : public QDoubleSpinBox {
public:
    QString textFromValue(double value) const override {
        auto text = std::abs(value) >= 1 ? locale().toString(value, 'f', 4)
                                         : QDoubleSpinBox::textFromValue(value);
        if (text.contains(locale().decimalPoint())) {
            while (text.endsWith(locale().zeroDigit())) text.chop(1);
            if (text.endsWith(locale().decimalPoint())) text.chop(1);
        }
        return text;
    }
};
}  // namespace

LensEditor::LensEditor() {
    auto* grid = new QGridLayout(this);
    grid->setContentsMargins(0, 0, 0, 0);
    grid->setHorizontalSpacing(6);
    grid->setVerticalSpacing(5);
    grid->setColumnStretch(1, 1);
    grid->setColumnStretch(3, 1);
    for (const auto* name : {"fx",
                             "fy",
                             "cx",
                             "cy",
                             "k1",
                             "k2",
                             "k3",
                             "k4",
                             "p1",
                             "p2",
                             "sx1",
                             "sy1"}) {
        const auto index = fields_.size();
        auto* label = new QLabel(name);
        auto* box = new LensNumber;
        box->setObjectName(QString("lens_%1").arg(name));
        box->setDecimals(9);
        box->setRange(index < 2 ? 1e-9 : -1e12, 1e12);
        box->setSingleStep(index < 4 ? 1 : 0.001);
        box->setKeyboardTracking(false);
        box->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
        box->setMinimumWidth(96);
        label->setBuddy(box);
        const int row = static_cast<int>(index / 2);
        const int column = static_cast<int>(index % 2) * 2;
        grid->addWidget(label, row, column);
        grid->addWidget(box, row, column + 1);
        fields_.emplace_back(label, box);
        connect(box,
                &QDoubleSpinBox::valueChanged,
                this,
                [this, index](double value) {
                    if (auto* field = parameters(intrinsics_)[index]) {
                        *field = static_cast<float>(value);
                        if (changed) changed();
                    }
                });
    }
}

void LensEditor::set_camera(const Camera& camera) {
    intrinsics_ = camera.intrinsics();
    const auto entries = parameters(intrinsics_);
    for (size_t i = 0; i < entries.size(); ++i) {
        auto [label, box] = fields_[i];
        label->setVisible(entries[i] != nullptr);
        box->setVisible(entries[i] != nullptr);
        if (entries[i]) {
            const QSignalBlocker block(box);
            box->setValue(*entries[i]);
        }
    }
    setVisible(entries[0] != nullptr);
}

std::optional<CameraIntrinsics> edit_lens(QWidget* parent,
                                          const Camera& camera) {
    QDialog dialog(parent);
    dialog.setWindowTitle(ui_text("Lens calibration"));
    QVBoxLayout layout(&dialog);
    LensEditor editor;
    layout.addWidget(&editor);
    editor.set_camera(camera);
    QDialogButtonBox buttons(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    layout.addWidget(&buttons);
    QObject::connect(
        &buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(
        &buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    if (dialog.exec() != QDialog::Accepted) return {};
    return editor.calibration();
}

}  // namespace zsplat::viewer
