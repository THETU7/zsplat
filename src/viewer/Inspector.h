#pragma once

#include <functional>
#include <optional>
#include <QDockWidget>
#include <QJsonObject>
#include <vector>

#include "DisplaySettings.h"
#include "zsplat/Camera.h"

class QComboBox;
class QDoubleSpinBox;
class QTreeWidget;
class QTreeWidgetItem;
class QLineEdit;
class QTabWidget;
class QLabel;

namespace zsplat::viewer {
class Viewport;

class Inspector final : public QDockWidget {
public:
    Inspector(Viewport& viewport, QWidget* parent);
    int scene_height() const;
    void set_scene_height(int height);
    QByteArray split_state() const;
    void restore_split(const QByteArray& state);
    void add_training(QWidget* training);
    void set_page(const QString& page);
    QJsonObject state() const;
    void set_scene(const QString& filter, bool expanded);
    void clear_cameras();
    void add_camera(int64_t id, const QString& name);
    void update_model(const QString& name, bool training = false);
    void update_camera();
    QComboBox* mode_box();
    bool mode_key(int key);
    static QString mode_id(RenderMode mode);
    static RenderMode parse_mode(const QString& id);
    static QString colormap_id(DepthColormap map);
    static DepthColormap parse_colormap(const QString& id);
    void refresh();
    void set_busy(bool busy);
    static QString camera_label(int64_t id, const QString& name);
    std::function<void(const QJsonObject&)> change;
    std::function<void(int64_t)> jump;
    std::function<void(float)> mip;
    std::function<void()> frame;
    std::function<void(double)> fov;
    std::function<void(CameraModel,
                       std::optional<double>,
                       const std::optional<CameraIntrinsics>&)>
        projection;

private:
    QWidget* rendering();
    void filter_cameras();
    Viewport& viewport_;
    QTreeWidget* tree_;
    QTreeWidgetItem* model_;
    QTreeWidgetItem* cameras_;
    QLineEdit* search_;
    QTabWidget* tabs_;
    QWidget* rendering_;
    QLabel* summary_;
    QDoubleSpinBox* mip_control_ = nullptr;
    QString model_name_;
    bool training_ = false;
    bool busy_ = false;
    bool updating_ = false;
    std::vector<std::function<void()>> sync_;
};
}  // namespace zsplat::viewer
