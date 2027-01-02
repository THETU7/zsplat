#include "Inspector.h"

#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGridLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QPushButton>
#include <QScrollArea>
#include <QSplitter>
#include <QTabWidget>
#include <QTreeWidget>
#include <QVBoxLayout>

#include "Language.h"
#include "Lens.h"
#include "Viewport.h"

namespace zsplat::viewer {

Inspector::Inspector(Viewport& viewport, QWidget* parent)
    : QDockWidget(parent),
      viewport_(viewport),
      tree_(new QTreeWidget),
      model_(new QTreeWidgetItem(tree_)),
      cameras_(new QTreeWidgetItem(tree_)),
      search_(new QLineEdit),
      tabs_(new QTabWidget),
      summary_(new QLabel) {
    setFeatures(QDockWidget::DockWidgetClosable);
    setMinimumWidth(368);
    auto* title = ui_label("Scene");
    title->setObjectName("title");
    setTitleBarWidget(title);
    auto* splitter = new QSplitter(Qt::Vertical);
    auto* scene = new QWidget;
    auto* layout = new QVBoxLayout(scene);
    layout->setContentsMargins(10, 8, 10, 4);
    bind_ui(search_, [this] {
        search_->setPlaceholderText(ui_text("Search cameras by name or ID"));
    });
    search_->setClearButtonEnabled(true);
    layout->addWidget(search_);
    layout->addWidget(tree_);
    tree_->setHeaderHidden(true);
    tree_->setIndentation(16);
    tree_->setUniformRowHeights(true);
    tree_->setFrameShape(QFrame::NoFrame);
    tree_->setColumnCount(2);
    tree_->header()->setSectionResizeMode(0, QHeaderView::Stretch);
    tree_->header()->setStretchLastSection(false);
    tree_->header()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
    tree_->setMinimumHeight(65);
    tree_->setExpandsOnDoubleClick(false);
    model_->setIcon(0, QIcon(":/icons/frame.svg"));
    cameras_->setIcon(0, QIcon(":/icons/camera.svg"));
    cameras_->setExpanded(true);
    clear_cameras();
    update_model({});
    connect(search_, &QLineEdit::textChanged, this, [this] {
        if (!search_->text().isEmpty()) cameras_->setExpanded(true);
        filter_cameras();
        tree_->scrollToTop();
    });
    connect(tree_,
            &QTreeWidget::itemActivated,
            this,
            [this](QTreeWidgetItem* item, int) {
                if (item == model_)
                    frame();
                else if (item == cameras_)
                    cameras_->setExpanded(!cameras_->isExpanded());
                else
                    jump(item->data(0, Qt::UserRole).toLongLong());
            });
    tree_->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(
        tree_,
        &QTreeWidget::customContextMenuRequested,
        this,
        [this](QPoint pos) {
            auto* item = tree_->itemAt(pos);
            if (!item) return;
            QMenu menu(this);
            if (item == model_) {
                menu.addAction(
                    ui_text("Frame model"), this, [this] { frame(); });
                menu.addAction(ui_text("Rendering properties"), this, [this] {
                    set_page("rendering");
                });
            } else if (item == cameras_) {
                menu.addAction(ui_text("Toggle camera frustums"), this, [this] {
                    change({{"frustums", !viewport_.display().frustums}});
                });
            } else {
                const auto id = item->data(0, Qt::UserRole).toLongLong();
                menu.addAction(
                    ui_text("Jump to camera"), this, [this, id] { jump(id); });
            }
            menu.exec(tree_->viewport()->mapToGlobal(pos));
        });
    connect(tree_,
            &QTreeWidget::itemChanged,
            this,
            [this](QTreeWidgetItem* item, int column) {
                if (!updating_ && column == 1 &&
                    (item == model_ || item == cameras_))
                    change({{item == model_ ? "model_visible" : "frustums",
                             item->checkState(1) == Qt::Checked}});
            });
    splitter->addWidget(scene);
    rendering_ = rendering();
    tabs_->addTab(rendering_, QString());
    bind_ui(this, [this] {
        setWindowTitle(ui_text("Scene and properties"));
        tabs_->setTabText(tabs_->indexOf(rendering_), ui_text("Rendering"));
        filter_cameras();
        update_model(model_name_, training_);
    });
    splitter->addWidget(tabs_);
    splitter->setChildrenCollapsible(false);
    splitter->setSizes({205, 560});
    splitter->setStretchFactor(0, 0);
    splitter->setStretchFactor(1, 1);
    setWidget(splitter);
    refresh();
}

int Inspector::scene_height() const {
    return static_cast<QSplitter*>(widget())->sizes().first();
}

void Inspector::set_scene_height(int height) {
    auto* split = static_cast<QSplitter*>(widget());
    split->setSizes(
        {height, std::max(1, split->height() - height - split->handleWidth())});
}

QByteArray Inspector::split_state() const {
    return static_cast<QSplitter*>(widget())->saveState();
}

void Inspector::restore_split(const QByteArray& state) {
    auto* split = static_cast<QSplitter*>(widget());
    if (state.isEmpty() || !split->restoreState(state))
        split->setSizes({205, 560});
}

void Inspector::add_training(QWidget* training) {
    tabs_->insertTab(0, training, QString());
    bind_ui(training, [this] { tabs_->setTabText(0, ui_text("Training")); });
    tabs_->setCurrentWidget(training);
}

void Inspector::set_page(const QString& page) {
    if (page == "hidden") {
        hide();
        return;
    }
    if (page == "rendering")
        tabs_->setCurrentWidget(rendering_);
    else if (page == "training" && tabs_->count() > 1)
        tabs_->setCurrentIndex(0);
    else
        throw std::invalid_argument("Unavailable inspector page");
    show();
}

QJsonObject Inspector::state() const {
    return {{"page",
             !isVisible()                           ? "hidden"
             : tabs_->currentWidget() == rendering_ ? "rendering"
                                                    : "training"},
            {"filter", search_->text()},
            {"expanded", cameras_->isExpanded()}};
}

void Inspector::clear_cameras() {
    qDeleteAll(cameras_->takeChildren());
    search_->clear();
    cameras_->setExpanded(true);
    filter_cameras();
}

QString Inspector::camera_label(int64_t id, const QString& name) {
    return ui_text("%1   ·   %2").arg(id).arg(name);
}

void Inspector::set_busy(bool busy) {
    busy_ = busy;
    mip_control_->setEnabled(!busy_ && viewport_.has_model());
}

void Inspector::add_camera(int64_t id, const QString& name) {
    auto* item = new QTreeWidgetItem(cameras_);
    item->setData(0, Qt::UserRole, static_cast<qint64>(id));
    item->setText(0, camera_label(id, name));
    item->setToolTip(0, name);
}

void Inspector::set_scene(const QString& filter, bool expanded) {
    search_->setText(filter);
    cameras_->setExpanded(expanded);
    filter_cameras();
}

void Inspector::filter_cameras() {
    const int count = cameras_->childCount();
    int matches = 0;
    for (int i = 0; i < count; ++i) {
        auto* item = cameras_->child(i);
        bool match = item->text(0).contains(search_->text().trimmed(),
                                            Qt::CaseInsensitive);
        item->setHidden(!match);
        matches += match;
    }
    cameras_->setText(
        0,
        matches == count
            ? ui_text("Cameras   ·   %1").arg(count)
            : ui_text("Cameras   ·   %1 / %2").arg(matches).arg(count));
}

void Inspector::update_model(const QString& model_name, bool training) {
    training_ = training;
    model_name_ = model_name;
    const auto name = training ? ui_text("Training") : model_name_;
    const auto info = viewport_.has_model()
                          ? ui_text("%L1 Gaussians   ·   SH %2")
                                .arg(viewport_.model_count())
                                .arg(viewport_.model_degree())
                          : ui_text("No model loaded");
    model_->setText(0,
                    name.isEmpty() ? info
                                   : ui_text("%1   ·   %2 Gaussians")
                                         .arg(name)
                                         .arg(viewport_.model_count()));
    model_->setToolTip(0, info);
    summary_->setText(info);
    if (mip_control_) mip_control_->setEnabled(!busy_ && viewport_.has_model());
}

void Inspector::update_camera() {
    const auto index = viewport_.selected_camera();
    auto* item = index ? cameras_->child(static_cast<int>(*index)) : nullptr;
    if (item && item->isHidden()) search_->clear();
    tree_->setCurrentItem(item);
    if (item) {
        cameras_->setExpanded(true);
        tree_->scrollToItem(item);
    }
    refresh();
}

namespace {
struct PreviewMode {
    RenderMode mode;
    const char* id;
    const char* label;
    int key;
};
constexpr PreviewMode modes[] = {
    {RenderMode::Rgb, "rgb", "RGB   (1)", Qt::Key_1},
    {RenderMode::Depth, "depth", "Depth   (2)", Qt::Key_2},
    {RenderMode::Normal, "normal", "Normal   (3)", Qt::Key_3},
    {RenderMode::Alpha, "alpha", "Alpha   (4)", Qt::Key_4}};
struct ColormapChoice {
    DepthColormap map;
    const char* id;
    const char* label;
};
constexpr ColormapChoice colormaps[] = {
    {DepthColormap::Palette, "palette", "LichtFeld palette"},
    {DepthColormap::Gray, "gray", "Grayscale"},
    {DepthColormap::Turbo, "turbo", "Turbo"}};
}  // namespace

QString Inspector::colormap_id(DepthColormap map) {
    for (auto item : colormaps) {
        if (map == item.map) return item.id;
    }
    throw std::invalid_argument("Unknown depth color map");
}

DepthColormap Inspector::parse_colormap(const QString& id) {
    for (auto item : colormaps) {
        if (id == item.id) return item.map;
    }
    throw std::invalid_argument("Unknown depth color map");
}

QString Inspector::mode_id(RenderMode mode) {
    for (auto item : modes)
        if (item.mode == mode) return item.id;
    throw std::invalid_argument("Unknown render mode");
}

RenderMode Inspector::parse_mode(const QString& id) {
    for (auto item : modes)
        if (id == item.id) return item.mode;
    throw std::invalid_argument("Unknown render mode");
}

bool Inspector::mode_key(int key) {
    for (auto item : modes) {
        if (item.key == key) {
            change({{"mode", item.id}});
            return true;
        }
    }
    return false;
}

QComboBox* Inspector::mode_box() {
    auto* box = new QComboBox;
    ui_tip(box, "Render mode");
    for (auto item : modes) ui_item(box, item.label, item.id);
    connect(box, &QComboBox::activated, this, [this, box] {
        change({{"mode", box->currentData().toString()}});
    });
    sync_.push_back([this, box] {
        box->setCurrentIndex(box->findData(mode_id(viewport_.display().mode)));
    });
    return box;
}

QWidget* Inspector::rendering() {
    auto* scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    auto* body = new QWidget;
    scroll->setWidget(body);
    auto* layout = new QVBoxLayout(body);
    layout->setSpacing(4);
    layout->setContentsMargins(10, 8, 10, 10);
    auto group = [layout](const char* text) {
        auto* title = ui_label(text);
        title->setObjectName("group");
        layout->addWidget(title);
        auto* form = new QFormLayout;
        form->setContentsMargins(6, 1, 6, 3);
        form->setVerticalSpacing(5);
        form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        layout->addLayout(form);
        return form;
    };
    auto number = [this](QFormLayout* form,
                         const char* label,
                         double min,
                         double max,
                         double step,
                         int precision,
                         auto read,
                         auto write) {
        auto* box = new QDoubleSpinBox;
        box->setDecimals(precision);
        box->setRange(min, max);
        box->setSingleStep(step);
        box->setKeyboardTracking(false);
        form->addRow(ui_label(label), box);
        connect(box,
                &QDoubleSpinBox::valueChanged,
                this,
                [this, write](double value) {
                    if (!updating_) write(value);
                });
        sync_.push_back([box, read] { box->setValue(read()); });
        return box;
    };
    auto* display = group("Display");
    display->addRow(ui_label("Render mode"), mode_box());
    auto* depth_panel = new QWidget;
    auto* depth = new QFormLayout(depth_panel);
    depth->setContentsMargins(0, 0, 0, 0);
    depth->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    display->addRow(depth_panel);
    auto* statistic = new QComboBox;
    ui_item(statistic, "Expected", "expected");
    ui_item(statistic, "Median", "median");
    depth->addRow(ui_label("Depth statistic"), statistic);
    connect(statistic, &QComboBox::activated, this, [this, statistic] {
        change({{"depth_statistic", statistic->currentData().toString()}});
    });
    auto* colormap = new QComboBox;
    for (auto item : colormaps) ui_item(colormap, item.label, item.id);
    depth->addRow(ui_label("Color map"), colormap);
    connect(colormap, &QComboBox::activated, this, [this, colormap] {
        change({{"depth_colormap", colormap->currentData().toString()}});
    });
    auto* auto_range = ui_caption(new QCheckBox, "Automatic depth range");
    depth->addRow(auto_range);
    connect(auto_range, &QCheckBox::clicked, this, [this](bool on) {
        change({{"depth_auto", on}});
    });
    auto* low = number(
        depth,
        "Minimum depth",
        0,
        1e7,
        0.1,
        5,
        [this] { return viewport_.display().depth_min; },
        [this](double v) { change({{"depth_min", v}}); });
    auto* high = number(
        depth,
        "Maximum depth",
        0,
        1e7,
        0.1,
        5,
        [this] { return viewport_.display().depth_max; },
        [this](double v) { change({{"depth_max", v}}); });
    sync_.push_back(
        [this, depth_panel, statistic, colormap, auto_range, low, high] {
            const auto& d = viewport_.display();
            depth_panel->setVisible(d.mode == RenderMode::Depth);
            statistic->setCurrentIndex(d.depth_median ? 1 : 0);
            colormap->setCurrentIndex(
                colormap->findData(colormap_id(d.depth_colormap)));
            auto_range->setChecked(d.depth_auto);
            low->setEnabled(!d.depth_auto);
            high->setEnabled(!d.depth_auto);
        });
    auto* toggles = new QGridLayout;
    toggles->setVerticalSpacing(4);
    display->addRow(toggles);
    auto check = [this, toggles](const char* label,
                                 const QString& key,
                                 bool DisplaySettings::* field) {
        auto* box = ui_caption(new QCheckBox, label);
        const int index = toggles->count();
        toggles->addWidget(box, index / 2, index % 2);
        connect(box, &QCheckBox::toggled, this, [this, key](bool on) {
            if (!updating_) change({{key, on}});
        });
        sync_.push_back([this, box, field] {
            box->setChecked(viewport_.display().*field);
        });
    };
    check("Gaussian model", "model_visible", &DisplaySettings::model);
    check("Coordinate axes", "axes", &DisplaySettings::axes);
    check("Camera frustums", "frustums", &DisplaySettings::frustums);
    check("Ground grid", "grid", &DisplaySettings::grid);
    auto* background = new QPushButton;
    display->addRow(ui_label("Background"), background);
    sync_.push_back([this, background] {
        const auto& rgb = viewport_.render_options().background;
        const auto color = QColor::fromRgbF(rgb[0], rgb[1], rgb[2]);
        background->setText(color.name());
        QPixmap swatch(32, 14);
        swatch.fill(color);
        background->setIcon(swatch);
        background->setIconSize(swatch.size());
    });
    connect(background, &QPushButton::clicked, this, [this, background] {
        const auto color = QColorDialog::getColor(
            QColor(background->text()), this, ui_text("Preview background"));
        if (color.isValid()) change({{"background", color.name()}});
    });
    auto* splats = group("Gaussians");
    splats->addRow(summary_);
    auto* sh = new QComboBox;
    ui_item(sh, "Model default");
    sh->addItems({"0", "1", "2", "3"});
    ui_tip(sh, "Maximum SH degree, limited by the current model");
    splats->addRow(ui_label("SH degree"), sh);
    connect(sh, &QComboBox::activated, this, [this](int index) {
        change({{"sh_degree", index - 1}});
    });
    sync_.push_back(
        [this, sh] { sh->setCurrentIndex(viewport_.display().sh_degree + 1); });
    mip_control_ = number(
        splats,
        "Mip variance (px²)",
        0,
        1e6,
        0.1,
        6,
        [this] { return viewport_.mip_variance(); },
        [this](double v) { mip(static_cast<float>(v)); });
    set_busy(false);
    number(
        splats,
        "Render scale",
        0.25,
        1,
        0.05,
        2,
        [this] { return viewport_.display().render_scale; },
        [this](double v) { change({{"render_scale", v}}); });
    auto* camera = group("Camera");
    auto* model = new QComboBox;
    model->setObjectName("camera_model");
    for (auto item : projections) ui_item(model, item.label, item.id);
    camera->addRow(ui_label("Camera model"), model);
    connect(model, &QComboBox::activated, this, [this](int index) {
        const auto selected = projections[index].model;
        if (selected != viewport_.current_camera().model())
            projection(selected, {}, {});
    });
    auto* angle = new QDoubleSpinBox;
    angle->setKeyboardTracking(false);
    angle->setSuffix("°");
    camera->addRow(ui_label("Vertical FOV"), angle);
    connect(angle, &QDoubleSpinBox::valueChanged, this, [this](double value) {
        if (!updating_) fov(value);
    });
    ui_tip(angle,
           "Changing the field of view resets the focal lengths and principal "
           "point.");
    auto* extent = new QDoubleSpinBox;
    extent->setObjectName("vertical_extent");
    extent->setDecimals(7);
    extent->setRange(1e-7, 1e12);
    extent->setStepType(QAbstractSpinBox::AdaptiveDecimalStepType);
    extent->setKeyboardTracking(false);
    camera->addRow(ui_label("Vertical extent"), extent);
    connect(extent, &QDoubleSpinBox::valueChanged, this, [this](double value) {
        if (!updating_) projection(CameraModel::Orthographic, value, {});
    });
    auto* editor = new LensEditor;
    camera->addRow(editor);
    editor->changed = [this, editor] {
        const auto calibration = editor->calibration();
        projection(viewport_.current_camera().model(), {}, calibration);
    };
    sync_.push_back([this, camera, model, angle, extent, editor] {
        const auto view = viewport_.current_camera();
        for (auto item : projections)
            if (item.model == view.model())
                model->setCurrentIndex(model->findData(item.id));
        const bool pinhole = view.model() == CameraModel::Pinhole;
        const bool ortho = view.model() == CameraModel::Orthographic;
        if (pinhole) {
            const double degrees = viewport_.fov();
            angle->setDecimals(degrees < 1 || degrees > 179 ? 9 : 2);
            angle->setRange(std::min(1., degrees), std::max(179., degrees));
            angle->setValue(degrees);
        }
        camera->labelForField(angle)->setVisible(pinhole);
        angle->setVisible(pinhole);
        camera->labelForField(extent)->setVisible(ortho);
        extent->setVisible(ortho);
        if (ortho)
            extent->setValue(static_cast<double>(view.height()) /
                             view.intrinsics_as<OrthographicIntrinsics>().sy);
        editor->set_camera(view);
    });

    number(
        camera,
        "Near plane",
        0.001,
        1e6,
        0.05,
        3,
        [this] { return viewport_.display().near_plane; },
        [this](double v) { change({{"near_plane", v}}); });
    auto* far_plane = number(
        camera,
        "Far plane",
        0,
        1e7,
        1,
        3,
        [this] { return viewport_.display().far_plane; },
        [this](double v) { change({{"far_plane", v}}); });
    bind_ui(far_plane, [far_plane] {
        far_plane->setSpecialValueText(ui_text("Infinite"));
    });
    auto* reset = ui_caption(new QPushButton, "Frame model");
    connect(reset, &QPushButton::clicked, this, [this] { frame(); });
    layout->addWidget(reset);
    layout->addStretch();
    return scroll;
}

void Inspector::refresh() {
    updating_ = true;
    model_->setCheckState(
        1, viewport_.display().model ? Qt::Checked : Qt::Unchecked);
    cameras_->setCheckState(
        1, viewport_.display().frustums ? Qt::Checked : Qt::Unchecked);
    for (const auto& sync : sync_) sync();
    updating_ = false;
}
}  // namespace zsplat::viewer
