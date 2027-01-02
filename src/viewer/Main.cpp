#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QBuffer>
#include <QCloseEvent>
#include <QComboBox>
#include <QCommandLineParser>
#include <QDebug>
#include <QDir>
#include <QDropEvent>
#include <QElapsedTimer>
#include <QFileDialog>
#include <QFileInfo>
#include <QKeyEvent>
#include <QKeySequence>
#include <QLabel>
#include <QMainWindow>
#include <QMenuBar>
#include <QMessageBox>
#include <QMimeData>
#include <QRegularExpression>
#include <QSettings>
#include <QShortcut>
#include <QStackedWidget>
#include <QStatusBar>
#include <QTimer>
#include <QToolBar>
#include <QVulkanInstance>
#include <stdexcept>
#include <vector>

#include "Inspector.h"
#include "Lens.h"
#include "McpServer.h"
#include "Theme.h"
#include "Viewport.h"
#include "Welcome.h"
#include "zsplat/Colmap.h"
#include "zsplat/Ply.h"
#ifdef ZSPLAT_VIEWER_TRAINING
#include "TrainingPanel.h"
#endif

#include "Language.h"

namespace zsplat::viewer {
namespace {

struct ProjectionChoice {
    CameraModel model;
    const char* id;
    const char* label;
};
constexpr ProjectionChoice projections[] = {
    {CameraModel::Pinhole, "pinhole", "Perspective"},
    {CameraModel::Orthographic, "orthographic", "Orthographic"},
    {CameraModel::Fisheye, "fisheye", "Fisheye"},
    {CameraModel::Equirectangular, "equirectangular", "360° panorama"},
    {CameraModel::OpenCV, "opencv", "OpenCV"},
    {CameraModel::ThinPrismFisheye,
     "thin_prism_fisheye",
     "Thin prism fisheye"}};

struct StandardView {
    const char* id;
    const char* label;
    Qt::Key key;
    bool reverse;
};
constexpr StandardView standard_views[] = {
    {"front", "Front", Qt::Key_1, false},
    {"back", "Back", Qt::Key_1, true},
    {"right", "Right", Qt::Key_3, false},
    {"left", "Left", Qt::Key_3, true},
    {"top", "Top", Qt::Key_7, false},
    {"bottom", "Bottom", Qt::Key_7, true},
    {"isometric", "Isometric", Qt::Key_unknown, false}};

QJsonArray coordinates(QVector3D point) {
    return {point.x(), point.y(), point.z()};
}

QVector3D world_point(const QJsonArray& xyz) {
    // The MCP array schema enforces three finite numbers before dispatch.
    QVector3D point;
    for (int i = 0; i < 3; ++i) {
        auto value = xyz.at(i).toDouble();
        if (std::abs(value) > std::numeric_limits<float>::max())
            throw std::invalid_argument("Position exceeds the camera range");
        point[i] = static_cast<float>(value);
    }
    return point;
}

QJsonValue iteration_value(std::optional<uint64_t> iteration) {
    if (!iteration) return QJsonValue::Null;
    if (*iteration > static_cast<uint64_t>(std::numeric_limits<qint64>::max()))
        return QString::number(*iteration);
    return static_cast<qint64>(*iteration);
}

#ifdef ZSPLAT_VIEWER_TRAINING
QJsonObject training_status(const TrainingTask& task) {
    if (task.id.isEmpty())
        return {{"phase", "idle"}, {"evaluation", QJsonValue::Null}};
    const auto& progress = task.progress;
    QString phase;
    switch (progress.phase) {
        case TrainingPhase::Loading:
            phase = "loading";
            break;
        case TrainingPhase::Running:
            phase = "running";
            break;
        case TrainingPhase::PublishingFinal:
            phase = "publishing_final";
            break;
        case TrainingPhase::Saving:
            phase = "saving";
            break;
        case TrainingPhase::Complete:
            phase =
                task.waiting_for_preview ? "waiting_for_preview" : "complete";
            break;
        case TrainingPhase::Stopped:
            phase = "stopped";
            break;
        case TrainingPhase::Failed:
            phase = "failed";
            break;
    }
    QJsonObject result{
        {"task_id", task.id},
        {"phase", phase},
        {"steps_per_second", progress.steps_per_second},
        {"eta_seconds",
         progress.phase == TrainingPhase::Running &&
                 progress.steps_per_second > 0
             ? QJsonValue((progress.target - progress.iteration) /
                          progress.steps_per_second)
             : QJsonValue(QJsonValue::Null)},
        {"seed", iteration_value(progress.seed)},
        {"benchmark", progress.benchmark},
        {"held_out", iteration_value(progress.held_out)},
        {"mip_variance", progress.mip_variance},
        {"compact_sh", progress.compact_sh},
        {"compact_adam", progress.compact_adam},
        {"sparse_sh", progress.sparse_sh},
        {"smooth_3d", progress.smooth_3d},
        {"preset", QString::fromStdString(progress.preset)},
        {"total_steps", iteration_value(progress.total_steps)},
        {"grow_until", iteration_value(progress.grow_until)},
        {"refine_until", iteration_value(progress.refine_until)},
        {"active_sh_degree", progress.degree},
        {"learning_rates",
         QJsonObject{{"means", progress.rates[0]},
                     {"log_scales", progress.rates[1]},
                     {"rotations", progress.rates[2]},
                     {"opacity", progress.rates[3]},
                     {"sh_dc", progress.rates[4]},
                     {"sh_rest", progress.rates[5]}}},
        {"density_policy", QString::fromStdString(progress.density_policy)},
        {"abs_gradient", progress.abs_gradient},
        {"mcmc_sampling", QString::fromStdString(progress.mcmc_sampling)},
        {"position_noise", progress.position_noise},
        {"candidates", static_cast<qint64>(progress.candidates)},
        {"igs_budget", progress.igs_budget},
        {"igs_target", static_cast<qint64>(progress.igs_target)},
        {"igs_recovery", progress.igs_recovery},
        {"edge_fallback", static_cast<qint64>(progress.edge_fallback)},
        {"uniform_fallback", static_cast<qint64>(progress.uniform_fallback)},
        {"retired", static_cast<qint64>(progress.retired)},
        {"training_views", static_cast<qint64>(progress.training_views)},
        {"exchanged", static_cast<qint64>(progress.exchanged)},
        {"refilled", static_cast<qint64>(progress.refilled)},
        {"appended", static_cast<qint64>(progress.appended)},
        {"relocated", static_cast<qint64>(progress.relocated)},
        {"refine_mib", static_cast<qint64>(progress.refine_mib)},
        {"last_refine",
         QJsonObject{
             {"requested_append",
              static_cast<qint64>(progress.memory.requested)},
             {"appended", static_cast<qint64>(progress.last_appended)},
             {"append_limit", QString::fromLatin1(progress.memory.limit)},
             {"capacity", static_cast<qint64>(progress.memory.capacity)},
             {"allocations", iteration_value(progress.memory.allocations)},
             {"row_bytes", static_cast<qint64>(progress.memory.row_bytes)},
             {"temporary_bytes",
              static_cast<qint64>(progress.memory.temporary_bytes)},
             {"available_bytes",
              static_cast<qint64>(progress.memory.available_bytes)},
             {"refine_ms", progress.memory.milliseconds}}},
        {"max_gaussians", static_cast<qint64>(progress.max_gaussians)},
        {"stop_the_pop_binning", progress.stop_the_pop_binning},
        {"stop_requested", task.stopping},
        {"can_stop", task.can_stop},
        {"training_iteration", iteration_value(progress.iteration)},
        {"target_iteration", iteration_value(progress.target)},
        {"displayed_model_iteration",
         iteration_value(task.displayed_iteration)},
        {"gaussians", static_cast<qint64>(progress.gaussians)},
        {"cloned", static_cast<qint64>(progress.cloned)},
        {"split", static_cast<qint64>(progress.split)},
        {"pruned", static_cast<qint64>(progress.pruned)},
        {"loss",
         progress.loss ? QJsonValue(*progress.loss)
                       : QJsonValue(QJsonValue::Null)}};
    result["evaluation"] = QJsonValue::Null;
    if (progress.evaluation) {
        const auto& e = *progress.evaluation;
        result["evaluation"] =
            QJsonObject{{"iteration", iteration_value(e.iteration)},
                        {"views", static_cast<qint64>(e.views)},
                        {"corrected", e.corrected},
                        {"psnr", e.psnr},
                        {"ssim", e.ssim},
                        {"raw_psnr", e.raw_psnr},
                        {"raw_ssim", e.raw_ssim}};
    }
    if (progress.target) {
        QJsonObject parameters;
        for (size_t i = 0; i < progress.parameters.size(); ++i)
            parameters[training_parameters[i].name] = progress.parameters[i];
        result["parameters"] = parameters;
    }
    QJsonObject weights, terms;
    for (auto field : loss_fields) {
        weights[field.name] = progress.weights.*field.value;
        if (field.value != &LossWeights::scale_decay)
            terms[field.name] = progress.terms.*field.value;
    }
    terms["photometric"] = progress.photometric;
    result["exposure_mode"] = QString::fromStdString(progress.exposure_mode);
    result["grid_start"] = iteration_value(progress.grid_start);
    result["grid_active"] = progress.exposure_mode == "exposure_correction" &&
                            progress.iteration >= progress.grid_start;
    result["loss_weights"] = weights;
    result["loss_terms"] = terms;
    result["exposure_gain"] = progress.gain;
    result["image_id"] = static_cast<qint64>(progress.image_id);
    result["scale_weight"] = progress.scale_weight;
    if (!task.model_path.isEmpty()) {
        QJsonObject artifacts{{"model_ply", task.model_path},
                              {"training_checkpoint", task.checkpoint_path}};
        if (progress.benchmark) {
            auto dir = QFileInfo(task.model_path).dir();
            artifacts["split"] = dir.filePath("split.tsv");
            artifacts["curve"] = dir.filePath("curve.csv");
            artifacts["views"] = dir.filePath("views.csv");
            artifacts["refine"] = dir.filePath("refine.csv");
        }
        result["artifacts"] = artifacts;
    }
    if (!progress.error.empty())
        result["failure_reason"] = QString::fromStdString(progress.error);
    return result;
}
#endif

class ViewerWindow : public QMainWindow {
public:
    explicit ViewerWindow(QVulkanInstance& instance, int cuda_ordinal)
        : viewport_(new Viewport(instance)), cameras_(new QComboBox(this)) {
        bind_ui(this, [this] {
            setWindowTitle(model_path_.isEmpty()
                               ? ui_text("zsplat Viewer")
                               : ui_text("%1 — zsplat Viewer")
                                     .arg(QFileInfo(model_path_).fileName()));
            if (status_message_) statusBar()->showMessage(status_message_());
        });
        resize(1380, 880);
        setAcceptDrops(true);
        pages_ = new QStackedWidget;
        pages_->addWidget(QWidget::createWindowContainer(viewport_));
        setCentralWidget(pages_);
        viewport_->report_error = [this](const QString& error) {
            show_error(error);
        };
        inspector_ = new Inspector(*viewport_, this);
        inspector_->setObjectName("properties");
        addDockWidget(Qt::RightDockWidgetArea, inspector_);
        inspector_->jump = [this](int64_t id) { run([&] { jump_to(id); }); };
        inspector_->frame = [this] {
            run([this] { viewport_->frame_model(); });
        };
        inspector_->change = [this](const QJsonObject& args) {
            run([&] { set_rendering(args); });
            inspector_->refresh();
        };
        inspector_->mip = [this](float value) {
            run([&] { set_mip_variance(value); });
            inspector_->refresh();
        };
        inspector_->fov = [this](double degrees) {
            run([&] { viewport_->set_fov(degrees); });
            inspector_->refresh();
        };
        viewport_->model_changed = [this] {
            inspector_->update_model({}, true);
        };
        viewport_->camera_changed = [this] {
            inspector_->update_camera();
            const auto index = viewport_->selected_camera();
            cameras_->setCurrentIndex(index ? static_cast<int>(*index) : -1);
        };

        auto menu = [this](const char* title) {
            auto* item = menuBar()->addMenu(QString());
            bind_ui(item, [item, title] { item->setTitle(ui_text(title)); });
            return item;
        };
        auto* file = menu("&File");
        auto* view = menu("&View");
        view->addAction(inspector_->toggleViewAction());
        ui_caption(
            view->addAction(
                QString(), this, [this] { inspector_->set_page("rendering"); }),
            "Rendering");
        auto* projection = menu("Projection");
        auto* models = new QActionGroup(projection);
        for (auto item : projections) {
            auto* action =
                ui_caption(projection->addAction(QString()), item.label);
            models->addAction(action);
            action->setCheckable(true);
            connect(
                projection, &QMenu::aboutToShow, this, [this, action, item] {
                    action->setChecked(viewport_->current_camera().model() ==
                                       item.model);
                });
            connect(action, &QAction::triggered, this, [this, item] {
                run([&] { viewport_->set_projection(item.model); });
            });
        }
        auto* lens =
            ui_caption(projection->addAction(QString()), "Lens calibration…");
        connect(projection, &QMenu::aboutToShow, this, [this, lens] {
            const auto model = viewport_->current_camera().model();
            lens->setEnabled(model == CameraModel::Fisheye ||
                             model == CameraModel::OpenCV ||
                             model == CameraModel::ThinPrismFisheye);
        });
        connect(lens, &QAction::triggered, this, [this] {
            run([this] {
                const auto camera = viewport_->current_camera();
                if (auto k = edit_lens(this, camera))
                    viewport_->set_projection(camera.model(), {}, k);
            });
        });
        auto* toggle = ui_caption(projection->addAction(QString()),
                                  "Toggle perspective / orthographic");
        toggle->setShortcut(QKeySequence(Qt::KeypadModifier | Qt::Key_5));
        connect(toggle, &QAction::triggered, this, [this] {
            run([this] {
                viewport_->set_projection(viewport_->current_camera().model() ==
                                                  CameraModel::Orthographic
                                              ? CameraModel::Pinhole
                                              : CameraModel::Orthographic);
            });
        });
        projection->addSeparator();
        for (auto item : standard_views) {
            auto* action =
                ui_caption(projection->addAction(QString()), item.label);
            if (item.key != Qt::Key_unknown) {
                Qt::KeyboardModifiers mods = Qt::KeypadModifier;
                if (item.reverse) mods |= Qt::ControlModifier;
                action->setShortcut(QKeySequence(mods | item.key));
            }
            connect(action, &QAction::triggered, this, [this, item] {
                run([&] { viewport_->set_standard_view(item.id); });
            });
        }
        viewport_->camera_key = [projection](int key, bool reverse) {
            Qt::KeyboardModifiers mods = Qt::KeypadModifier;
            if (reverse) mods |= Qt::ControlModifier;
            const QKeySequence shortcut(mods | static_cast<Qt::Key>(key));
            for (auto* action : projection->actions()) {
                if (action->shortcut() == shortcut) {
                    action->trigger();
                    return true;
                }
            }
            return false;
        };
        toolbar_ = addToolBar(QString());
        bind_ui(toolbar_,
                [this] { toolbar_->setWindowTitle(ui_text("Viewer")); });
        auto* toolbar = toolbar_;
        toolbar->setObjectName("viewerTools");
        toolbar->setMovable(false);
        auto* open = ui_caption(
            file->addAction(QString(),
                            this,
                            [this] {
                                const auto path = QFileDialog::getOpenFileName(
                                    this,
                                    ui_text("Open Gaussian model"),
                                    {},
                                    ui_text("Gaussian models (*.ply)"));
                                if (!path.isEmpty())
                                    run([&] { load_model(path); });
                            }),
            "Open PLY…");
        open->setShortcut(QKeySequence::Open);
        auto* open_cameras = ui_caption(
            file->addAction(
                QString(),
                this,
                [this] {
                    const auto path = QFileDialog::getExistingDirectory(
                        this, ui_text("Open COLMAP sparse directory"));
                    if (!path.isEmpty()) run([&] { open_path(path); });
                }),
            "Open COLMAP…");
#ifdef ZSPLAT_VIEWER_TRAINING
        training_ =
            std::make_unique<TrainingPanel>(*viewport_, cuda_ordinal, this);
        inspector_->add_training(training_.get());
        training_->show_viewport = [this] { show_viewport(); };
        training_->show_panel = [this](bool visible) {
            if (visible) set_focus(false);
            if (visible)
                inspector_->set_page("training");
            else if (training_->isVisible())
                inspector_->set_page("rendering");
        };
        ui_caption(
            view->addAction(
                QString(), this, [this] { inspector_->set_page("training"); }),
            "Training panel");
        auto* train = menu("&Training");
        training_->populate_menu(train);
        training_->status_changed = [this] {
            show_status([this] { return training_->status_text(); });
        };
        training_->busy_changed = [this, open, open_cameras](bool busy) {
            inspector_->set_busy(busy);
            open->setEnabled(!busy);
            open_cameras->setEnabled(!busy);
        };
        training_->scene_ready = [this](TrainingScene scene) {
            std::vector<Camera> views;
            std::vector<CameraEntry> entries;
            views.reserve(scene.views.size());
            for (const auto& view : scene.views) {
                views.push_back(view.camera);
                entries.push_back({view.id, QString::fromStdString(view.name)});
            }
            viewport_->set_training_scene(
                scene.points, std::move(views), scene.options);
            set_camera_entries(std::move(entries));
            colmap_path_ = QString::fromStdString(
                (training_->scene_path() / "sparse/0").string());
            model_path_.clear();
            setWindowTitle(ui_text("zsplat Viewer"));
            show_status([this] {
                return ui_text("%1 registered cameras")
                    .arg(camera_entries_.size());
            });
        };
#else
        (void)cuda_ordinal;
#endif
        auto* languages = menu("Language");
        auto* group = new QActionGroup(languages);
        for (const QString& id :
             {QString("system"), QString("zh_CN"), QString("en")}) {
            auto* choice = languages->addAction(QString());
            group->addAction(choice);
            choice->setCheckable(true);
            bind_ui(choice, [choice, id] {
                choice->setText(id == "system"  ? ui_text("System default")
                                : id == "zh_CN" ? "简体中文"
                                                : "English");
                choice->setChecked(
                    Language::instance().state().value("language") == id);
            });
            connect(choice, &QAction::triggered, this, [id] {
                Language::instance().set(id);
            });
        }
        toolbar->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
        toolbar->setIconSize(QSize(17, 17));
        open->setIcon(QIcon(":/icons/folder.svg"));
        open_cameras->setIcon(QIcon(":/icons/camera.svg"));
        auto* welcome = new Welcome(open, open_cameras);
        welcome->load = [this](const QString& path) {
            run([&] { open_path(path); });
        };
        welcome->browse = [this] { show_viewport(); };
        welcome->set_recent(recent_);
        pages_->addWidget(welcome);
        pages_->setCurrentWidget(welcome);
        toolbar->addAction(open);
        toolbar->addAction(open_cameras);
        toolbar->addSeparator();
        auto* frame = ui_caption(
            toolbar->addAction(
                QString(),
                this,
                [this] { run([this] { viewport_->frame_model(); }); }),
            "Frame model");
        frame->setIcon(QIcon(":/icons/frame.svg"));
        frame->setShortcut(Qt::Key_F);
        guides_ = ui_caption(toolbar->addAction(QString()), "Guides");
        guides_->setIcon(QIcon(":/icons/guides.svg"));
        guides_->setCheckable(true);
        guides_->setChecked(true);
        connect(guides_, &QAction::triggered, this, [this](bool on) {
            run([this, on] { set_guides(on); });
        });
        toolbar->addSeparator();
        toolbar->addWidget(inspector_->mode_box());
        viewport_->mode_key = [this](int key) {
            return inspector_->mode_key(key);
        };
        toolbar->addSeparator();
        toolbar->addWidget(ui_label("Camera  "));
        cameras_->setSizeAdjustPolicy(
            QComboBox::AdjustToMinimumContentsLengthWithIcon);
        cameras_->setMinimumContentsLength(20);
        bind_ui(cameras_, [this] {
            cameras_->setPlaceholderText(ui_text("Select COLMAP camera"));
        });
        cameras_->setEnabled(false);
        toolbar->addWidget(cameras_);
        view->addAction(frame);
        view->addAction(guides_);
        connect(cameras_, &QComboBox::activated, this, [this](int index) {
            run([this, index] {
                jump_to(camera_entries_.at(static_cast<size_t>(index)).id);
            });
        });

        focus_action_ = ui_caption(view->addAction(QString()), "Focus view");
        focus_action_->setCheckable(true);
        focus_action_->setAutoRepeat(false);
        focus_action_->setShortcut(Qt::Key_F11);
        addAction(focus_action_);
        auto* escape = new QShortcut(QKeySequence(Qt::Key_Escape), this);
        connect(escape, &QShortcut::activated, this, [this] {
            if (focused_) set_focus(false);
        });
        connect(focus_action_, &QAction::triggered, this, [this](bool active) {
            set_focus(active);
        });
        viewport_->toggle_focus = [this] { set_focus(!focused_); };
        compass_action_ =
            ui_caption(view->addAction(QString()), "Orientation indicator");
        compass_action_->setCheckable(true);
        connect(
            compass_action_, &QAction::triggered, this, [this](bool checked) {
                set_navigation(viewport_->navigation().tool, checked);
            });
        ui_caption(view->addAction(QString(), this, [this] { reset_layout(); }),
                   "Reset layout");
        auto* size = new QLabel(this);
        const auto dimensions = [this, size] {
            const auto pixels =
                viewport_->size() * viewport_->devicePixelRatio();
            size->setText(
                ui_text("%1 × %2").arg(pixels.width()).arg(pixels.height()));
        };
        connect(viewport_, &QWindow::widthChanged, this, dimensions);
        connect(viewport_, &QWindow::heightChanged, this, dimensions);
        connect(viewport_, &QWindow::screenChanged, this, dimensions);
        connect(viewport_, &QWindow::widthChanged, this, [this] {
            inspector_->refresh();
        });
        connect(viewport_, &QWindow::heightChanged, this, [this] {
            inspector_->refresh();
        });
        stats_ = new QLabel(this);
        stats_->setObjectName("stats");
        ui_tip(stats_,
               "GPU-wide VRAM used and total on the active device, including "
               "CUDA training, rendering and other processes. Updated every "
               "second.");
        statusBar()->addPermanentWidget(stats_);
        auto* timer = new QTimer(this);
        frame_clock_.start();
        connect(timer, &QTimer::timeout, this, [this] { update_stats(); });
        timer->start(1000);
        statusBar()->addPermanentWidget(size);
        size->hide();
        connect(
            pages_, &QStackedWidget::currentChanged, this, [size](int index) {
                size->setVisible(index == 0);
            });
        show_status([] { return ui_text("Ready"); });
        restore_layout();
    }

#ifdef ZSPLAT_VIEWER_TRAINING
    QString start_training(ColmapTrainingConfig config,
                           uint64_t publish_every) {
        return training_->launch(std::move(config), publish_every);
    }
#endif

    QJsonObject set_mip_variance(float value) {
        require_scene_idle();
        if (!viewport_->has_model())
            throw std::runtime_error("Open a model first");
        viewport_->set_mip_variance(value);
        inspector_->refresh();
        return {{"mip_variance", viewport_->mip_variance()}};
    }

    QJsonObject load_model(const QString& path) {
        require_scene_idle();
        auto model = load_gaussian_ply(path.toStdString());
        const auto count = model.size();
        viewport_->set_model(std::move(model));
        model_path_ = QFileInfo(path).absoluteFilePath();
        remember(model_path_);
        inspector_->update_model(QFileInfo(path).fileName());
        if (!focused_) inspector_->set_page("rendering");
#ifdef ZSPLAT_VIEWER_TRAINING
        training_->show_static_model(model_path_);
#endif
        show_status([count] { return ui_text("%1 Gaussians").arg(count); });
        setWindowTitle(
            ui_text("%1 — zsplat Viewer").arg(QFileInfo(path).fileName()));
        return {{"path", model_path_},
                {"gaussians", static_cast<qint64>(count)}};
    }

    QJsonObject load_cameras(const QString& path) {
        require_scene_idle();
        auto scene = load_colmap_sparse({path.toStdString(), {}});
        std::sort(scene.images.begin(),
                  scene.images.end(),
                  [](const Image& a, const Image& b) { return a.id < b.id; });
        std::vector<Camera> views;
        std::vector<CameraEntry> entries;
        views.reserve(scene.images.size());
        for (const auto& image : scene.images) {
            views.push_back(camera_for(scene, image));
            entries.push_back({image.id, QString::fromStdString(image.name)});
        }
        viewport_->set_cameras(std::move(views));
        set_camera_entries(std::move(entries));
        colmap_path_ = QFileInfo(path).absoluteFilePath();
#ifdef ZSPLAT_VIEWER_TRAINING
        training_->show_dataset(colmap_path_);
#endif
        remember(colmap_path_);
        show_status([this] {
            return ui_text("%1 registered cameras").arg(camera_entries_.size());
        });
        return {{"path", colmap_path_},
                {"camera_count", static_cast<qint64>(camera_entries_.size())}};
    }

    void register_tools(McpServer& server);
    void run(const std::function<void()>& action) {
        try {
            action();
        } catch (const std::exception& error) {
            show_error(QString::fromUtf8(error.what()));
        }
    }

protected:
    void keyPressEvent(QKeyEvent* event) override {
        // Handle only keys that editors did not already consume.
        if (event->modifiers() == Qt::NoModifier && viewport_->isVisible() &&
            inspector_->mode_key(event->key())) {
            event->accept();
            return;
        }
        QMainWindow::keyPressEvent(event);
    }

    void dragEnterEvent(QDragEnterEvent* event) override {
        const auto urls = event->mimeData()->urls();
        if (urls.size() == 1 && urls.front().isLocalFile())
            event->acceptProposedAction();
    }
    void dropEvent(QDropEvent* event) override {
        const auto urls = event->mimeData()->urls();
        if (urls.size() != 1 || !urls.front().isLocalFile()) return;
        run([&] {
            open_path(urls.front().toLocalFile());
            event->acceptProposedAction();
        });
    }
    void closeEvent(QCloseEvent* event) override {
        save_layout();
        closing_ = true;
        viewport_->cancel_capture("The viewer window closed");
#ifdef ZSPLAT_VIEWER_TRAINING
        training_->shutdown();
#endif
        QMainWindow::closeEvent(event);
    }

private:
    void show_viewport() { pages_->setCurrentIndex(0); }

    void remember(const QString& path) {
        show_viewport();
        recent_.removeAll(path);
        recent_.prepend(path);
        recent_ = recent_.mid(0, 5);
        settings_.setValue("recent", recent_);
    }

    QJsonObject open_path(const QString& path) {
        const QFileInfo info(path);
        if (info.isDir()) {
            const auto sparse = QDir(path).filePath("sparse/0");
            const auto model = QDir(path).filePath("model.ply");
            if (!QFileInfo(sparse).isDir() && QFileInfo(model).isFile())
                return load_model(model);
            return load_cameras(QFileInfo(sparse).isDir() ? sparse : path);
        }
        if (info.suffix().compare("ply", Qt::CaseInsensitive) == 0)
            return load_model(path);
        throw std::invalid_argument("Choose a PLY or COLMAP directory");
    }

    QJsonObject workspace() const {
        const auto& nav = viewport_->navigation();
        return {{"tool", nav.tool},
                {"compass", nav.compass},
                {"focus", focused_},
                {"panel_width", inspector_->width()},
                {"scene_height", inspector_->scene_height()},
                {"welcome", pages_->currentIndex() == 1},
                {"recent", QJsonArray::fromStringList(recent_)}};
    }

    void set_navigation(const QString& tool, bool compass) {
        viewport_->set_navigation(tool, compass, !focused_);
        compass_action_->setChecked(compass);
    }

    void set_focus(bool active) {
        if (focused_ == active) return;
        if (active) {
            show_viewport();
            inspector_hidden_ = inspector_->isHidden();
            toolbar_hidden_ = toolbar_->isHidden();
        }
        focused_ = active;
        focus_action_->setChecked(active);
        inspector_->setVisible(!active && !inspector_hidden_);
        toolbar_->setVisible(!active && !toolbar_hidden_);
        menuBar()->setVisible(!active);
        statusBar()->setVisible(!active);
        const auto& nav = viewport_->navigation();
        set_navigation(nav.tool, nav.compass);
    }

    void save_layout() {
        set_focus(false);
        settings_.setValue("geometry", saveGeometry());
        settings_.setValue("layout", saveState());
        settings_.setValue("split", inspector_->split_state());
        settings_.setValue("page",
                           inspector_->state().value("page").toString());
        settings_.setValue("compass", viewport_->navigation().compass);
#ifdef ZSPLAT_VIEWER_TRAINING
        settings_.setValue("sections",
                           training_->panel_state()
                               .value("sections")
                               .toObject()
                               .toVariantMap());
#endif
    }

    void restore_layout() {
        restoreGeometry(settings_.value("geometry").toByteArray());
        restoreState(settings_.value("layout").toByteArray());
        inspector_->restore_split(settings_.value("split").toByteArray());
        const auto page = settings_.value("page").toString();
        if (page == "rendering" || page == "hidden") inspector_->set_page(page);
        set_navigation("orbit", settings_.value("compass", true).toBool());
#ifdef ZSPLAT_VIEWER_TRAINING
        const auto sections = settings_.value("sections").toMap();
        const auto defaults =
            training_->panel_state().value("sections").toObject();
        for (const auto& id : defaults.keys())
            if (sections.contains(id))
                training_->set_panel(id, sections.value(id).toBool());
#endif
    }

    void reset_layout() {
        set_focus(false);
        showNormal();
        resize(1380, 880);
        toolbar_->show();
        inspector_->show();
        resizeDocks({inspector_}, {368}, Qt::Horizontal);
        inspector_->restore_split({});
        set_navigation("orbit", true);
#ifdef ZSPLAT_VIEWER_TRAINING
        inspector_->set_page("training");
        for (const auto& id :
             training_->panel_state().value("sections").toObject().keys())
            training_->set_panel(id, id == "dataset" || id == "training");
#else
        inspector_->set_page("rendering");
#endif
    }

    void update_stats() {
        const auto frame = viewport_->frame_id();
        const auto elapsed = frame_clock_.restart();
        fps_ = 1000. * (frame - last_frame_) / std::max<qint64>(1, elapsed);
        last_frame_ = frame;
        memory_ = viewport_->memory();
        QStringList parts;
        if (pages_->currentIndex() == 0) {
            parts << (fps_ > 0 ? ui_text("%1 FPS").arg(fps_, 0, 'f', 1)
                               : ui_text("Idle"));
            if (memory_.vram_total && memory_.vram_used) {
                constexpr double gib = 1073741824.;
                parts << ui_text("VRAM %1 / %2 GiB")
                             .arg(*memory_.vram_used / gib, 0, 'f', 2)
                             .arg(*memory_.vram_total / gib, 0, 'f', 2);
            } else {
                parts << ui_text("VRAM unavailable");
            }
        }
#ifdef ZSPLAT_VIEWER_TRAINING
        if (training_->active()) {
            const auto progress = training_->task().progress;
            if (progress.phase == TrainingPhase::Running &&
                progress.steps_per_second > 0) {
                const auto remaining =
                    static_cast<qint64>((progress.target - progress.iteration) /
                                        progress.steps_per_second);
                parts.prepend(ui_text("%1 it/s    ETA %2:%3")
                                  .arg(progress.steps_per_second, 0, 'f', 1)
                                  .arg(remaining / 60)
                                  .arg(remaining % 60, 2, 10, QChar('0')));
            }
        }
#endif
        stats_->setText(parts.join("    ·    "));
    }

    struct CameraEntry {
        int64_t id;
        QString name;
    };

    void set_camera_entries(std::vector<CameraEntry> entries) {
        camera_entries_ = std::move(entries);
        inspector_->clear_cameras();
        for (const auto& entry : camera_entries_)
            inspector_->add_camera(entry.id, entry.name);
        inspector_->set_scene({}, true);
        cameras_->clear();
        for (const auto& entry : camera_entries_)
            cameras_->addItem(ui_text("%1 · %2").arg(entry.id).arg(entry.name));
        cameras_->setCurrentIndex(-1);
        cameras_->setEnabled(!camera_entries_.empty());
    }

    void jump_to(int64_t id) {
        const auto entry = std::find_if(
            camera_entries_.begin(),
            camera_entries_.end(),
            [id](const CameraEntry& camera) { return camera.id == id; });
        if (entry == camera_entries_.end())
            throw std::invalid_argument("Unknown COLMAP image ID");
        viewport_->jump_to(
            static_cast<size_t>(entry - camera_entries_.begin()));
    }

    void set_guides(bool visible) {
        set_rendering({{"axes", visible},
                       {"frustums", visible},
                       {"grid", visible && viewport_->display().grid}});
    }

    QJsonObject rendering() const {
        const auto& d = viewport_->display();
        const auto& rgb = viewport_->render_options().background;
        return {{"mode", Inspector::mode_id(d.mode)},
                {"depth_auto", d.depth_auto},
                {"depth_min", d.depth_min},
                {"depth_max", d.depth_max},
                {"depth_colormap", Inspector::colormap_id(d.depth_colormap)},
                {"depth_statistic", d.depth_median ? "median" : "expected"},
                {"model_visible", d.model},
                {"axes", d.axes},
                {"frustums", d.frustums},
                {"grid", d.grid},
                {"near_plane", d.near_plane},
                {"far_plane", d.far_plane},
                {"render_scale", d.render_scale},
                {"sh_degree", d.sh_degree},
                {"background", QColor::fromRgbF(rgb[0], rgb[1], rgb[2]).name()},
                {"vertical_fov", viewport_->fov()}};
    }

    QJsonObject set_rendering(const QJsonObject& args) {
        auto d = viewport_->display();
        auto options = viewport_->render_options();
        if (args.contains("mode"))
            d.mode = Inspector::parse_mode(args.value("mode").toString());
        if (args.contains("depth_colormap"))
            d.depth_colormap = Inspector::parse_colormap(
                args.value("depth_colormap").toString());
        if (args.contains("depth_statistic")) {
            const auto statistic = args.value("depth_statistic").toString();
            if (statistic != "expected" && statistic != "median")
                throw std::invalid_argument("Unknown depth statistic");
            d.depth_median = statistic == "median";
        }
        d.depth_auto = args.value("depth_auto").toBool(d.depth_auto);
        d.depth_min =
            static_cast<float>(args.value("depth_min").toDouble(d.depth_min));
        d.depth_max =
            static_cast<float>(args.value("depth_max").toDouble(d.depth_max));
        d.model = args.value("model_visible").toBool(d.model);
        d.axes = args.value("axes").toBool(d.axes);
        d.frustums = args.value("frustums").toBool(d.frustums);
        d.grid = args.value("grid").toBool(d.grid);
        d.near_plane =
            static_cast<float>(args.value("near_plane").toDouble(d.near_plane));
        d.far_plane =
            static_cast<float>(args.value("far_plane").toDouble(d.far_plane));
        d.render_scale = static_cast<float>(
            args.value("render_scale").toDouble(d.render_scale));
        d.sh_degree = args.contains("sh_degree")
                          ? args.value("sh_degree").toInt(-2)
                          : d.sh_degree;
        if (args.contains("background")) {
            const auto name = args.value("background").toString();
            if (!QRegularExpression("^#[a-fA-F0-9]{6}$").match(name).hasMatch())
                throw std::invalid_argument("Expected #RRGGBB");
            const QColor color(name);
            options.background = {color.redF(), color.greenF(), color.blueF()};
        }
        viewport_->set_display(d, options);
        guides_->setChecked(viewport_->guides_visible());
        inspector_->refresh();
        return rendering();
    }

    void require_scene_idle() const {
#ifdef ZSPLAT_VIEWER_TRAINING
        if (training_->active())
            throw std::runtime_error(
                "Scene loading is unavailable during training");
#endif
    }

    QJsonValue selected_camera_id() const {
        const auto selected = viewport_->selected_camera();
        return selected ? QJsonValue(static_cast<qint64>(
                              camera_entries_.at(*selected).id))
                        : QJsonValue(QJsonValue::Null);
    }

    QJsonValue displayed_iteration() const {
#ifdef ZSPLAT_VIEWER_TRAINING
        return iteration_value(viewport_->displayed_iteration());
#else
        return iteration_value(std::nullopt);
#endif
    }

    QJsonObject state() const;

    std::function<QString()> status_message_;
    void show_status(std::function<QString()> message) {
        status_message_ = std::move(message);
        statusBar()->showMessage(status_message_());
    }
    void show_error(const QString& error) {
        show_status([error] { return ui_error(error); });
        qWarning().noquote() << error;
    }

    QSettings settings_{"zsplat", "viewer"};
    QStringList recent_ = settings_.value("recent").toStringList().mid(0, 5);
    QStackedWidget* pages_;
    QToolBar* toolbar_;
    QAction* focus_action_;
    QAction* compass_action_;
    bool focused_ = false;
    bool inspector_hidden_ = false, toolbar_hidden_ = false;
    QLabel* stats_;
    QElapsedTimer frame_clock_;
    uint64_t last_frame_ = 0;
    double fps_ = 0;
    Viewport::Performance memory_;
    Inspector* inspector_;
    Viewport* viewport_;
    QComboBox* cameras_;
    QAction* guides_;
    std::vector<CameraEntry> camera_entries_;
    QString model_path_;
    QString colmap_path_;
    bool closing_ = false;
#ifdef ZSPLAT_VIEWER_TRAINING
    std::unique_ptr<TrainingPanel> training_;
#endif
};

QJsonObject ViewerWindow::state() const {
    const auto camera = viewport_->current_camera();
    QString model;
    for (auto item : projections) {
        if (camera.model() == item.model) model = item.id;
    }
    const auto& pose = camera.pose();
    const QJsonObject camera_state{
        {"camera_id", selected_camera_id()},
        {"pivot", coordinates(viewport_->pivot())},
        {"centering", viewport_->centering()},
        {"rotation_wxyz",
         QJsonArray{pose.rotation_wxyz[0],
                    pose.rotation_wxyz[1],
                    pose.rotation_wxyz[2],
                    pose.rotation_wxyz[3]}},
        {"translation",
         QJsonArray{
             pose.translation[0], pose.translation[1], pose.translation[2]}},
        {"model", model},
        {"depth_metric",
         camera.model() == CameraModel::Equirectangular ||
                 camera.model() == CameraModel::Fisheye ||
                 camera.model() == CameraModel::ThinPrismFisheye
             ? "ray_distance"
             : "camera_z"},
        {"intrinsics", camera_intrinsics(camera)}};
    QJsonObject result{
        {"frame_id", iteration_value(viewport_->frame_id())},
        {"model_iteration", displayed_iteration()},
        {"has_model", viewport_->has_model()},
        {"model_count", static_cast<qint64>(viewport_->model_count())},
        {"model_sh_degree", viewport_->model_degree()},
        {"inspector", inspector_->state()},
        {"workspace", workspace()},
        {"performance",
         QJsonObject{{"fps", fps_},
                     {"vram_used_bytes", iteration_value(memory_.vram_used)},
                     {"vram_total_bytes", iteration_value(memory_.vram_total)},
                     {"device_local_bytes", iteration_value(memory_.used)},
                     {"budget_bytes", iteration_value(memory_.budget)}}},
        {"rendering", rendering()},
        {"model_path", model_path_},
        {"colmap_path", colmap_path_},
        {"camera_count", static_cast<qint64>(camera_entries_.size())},
        {"camera", camera_state},
        {"guides_visible", viewport_->guides_visible()},
        {"mip_variance", viewport_->mip_variance()},
        {"viewport_exposed", viewport_->isExposed()},
        {"waiting_for_user", QApplication::activeModalWidget() != nullptr},
        {"closing", closing_}};
#ifdef ZSPLAT_VIEWER_TRAINING
    result["training_available"] = true;
    result["training_panel"] = training_->panel_state();
    result["training"] = training_status(training_->task());
#else
    result["training_available"] = false;
#endif
    const auto language = Language::instance().state();
    result["language"] = language.value("language");
    result["effective_language"] = language.value("effective_language");
    return result;
}

void ViewerWindow::register_tools(McpServer& server) {
    const auto add = [this, &server](
                         QString name,
                         QString description,
                         std::vector<ToolParameter> parameters,
                         std::function<QJsonObject(const QJsonObject&)> command,
                         bool mutates = true) {
        server.add_tool(
            std::move(name),
            std::move(description),
            std::move(parameters),
            [this, command = std::move(command), mutates](
                const QJsonObject& args, const ToolReply& reply) {
                if (closing_) {
                    McpServer::tool_error(
                        reply, "closing", "The viewer is closing");
                } else if (mutates && QApplication::activeModalWidget()) {
                    McpServer::tool_error(
                        reply,
                        "waiting_for_user",
                        "Finish the open viewer dialog first");
                } else {
                    reply(command(args), {});
                }
            });
    };
    add("viewer.set_language",
        "Change the user interface language and save this preference.",
        {{"language", "string", "system (follow OS), en or zh_CN", true}},
        [](const auto& args) {
            return Language::instance().set(args.value("language").toString());
        });
    add("viewer.set_workspace",
        "Set viewport interaction and workspace appearance.",
        {{"tool", "string", "Left drag: orbit, pan or zoom", false},
         {"compass", "boolean", "Show orientation indicator", false},
         {"focus", "boolean", "Hide panels and viewport controls", false},
         {"panel_width",
          "integer",
          "Sidebar width in logical pixels, constrained by window",
          false},
         {"scene_height",
          "integer",
          "Scene area height in logical pixels, constrained by splitter",
          false},
         {"reset_layout", "boolean", "Restore default workspace layout", false},
         {"show_viewport",
          "boolean",
          "Leave the welcome screen when true",
          false}},
        [this](const auto& args) {
            const auto tool = args.value("tool").toString();
            if (!tool.isEmpty() && tool != "orbit" && tool != "zoom" &&
                tool != "pan")
                throw std::invalid_argument("Unknown navigation tool");
            for (const auto* key : {"panel_width", "scene_height"})
                if (args.value(key).toInteger() > 65535)
                    throw std::invalid_argument("Layout size exceeds 65535");
            if (args.value("reset_layout").toBool()) reset_layout();
            if (args.value("show_viewport").toBool()) show_viewport();
            set_focus(args.value("focus").toBool(focused_));
            if (args.contains("panel_width"))
                resizeDocks({inspector_},
                            {args.value("panel_width").toInt()},
                            Qt::Horizontal);
            if (args.contains("scene_height"))
                inspector_->set_scene_height(
                    args.value("scene_height").toInt());
            set_navigation(
                tool.isEmpty() ? viewport_->navigation().tool : tool,
                args.value("compass").toBool(viewport_->navigation().compass));
            return workspace();
        });
    add("scene.open_path",
        "Open a PLY, training output folder, COLMAP sparse directory or "
        "dataset root.",
        {{"path", "string", "Local path, including paths in workspace.recent"}},
        [this](const auto& args) {
            return open_path(args.value("path").toString());
        });
    add("viewer.set_inspector",
        "Select a sidebar page or filter the camera tree.",
        {{"page",
          "string",
          "rendering, training (CUDA only), or hidden",
          false},
         {"filter",
          "string",
          "Case-insensitive camera name or ID substring, empty clears",
          false,
          0},
         {"expanded", "boolean", "Expand camera tree", false}},
        [this](const auto& args) {
            if (args.contains("page")) {
                set_focus(false);
                inspector_->set_page(args.value("page").toString());
            }
            auto current = inspector_->state();
            inspector_->set_scene(
                args.value("filter").toString(
                    current.value("filter").toString()),
                args.value("expanded")
                    .toBool(args.contains("filter") ||
                            current.value("expanded").toBool()));
            return inspector_->state();
        });
    add("viewport.set_rendering",
        "Update preview settings without changing training.",
        {{"mode", "string", "Preview mode: rgb, depth, normal or alpha", false},
         {"depth_auto",
          "boolean",
          "Map the visible depth range every frame (default false)",
          false},
         {"depth_min",
          "number",
          "Manual depth minimum, nonnegative and below depth_max",
          false},
         {"depth_max",
          "number",
          "Manual depth maximum above depth_min, up to 10000000",
          false},
         {"depth_colormap",
          "string",
          "Depth color map: palette (default), gray or turbo",
          false},
         {"depth_statistic",
          "string",
          "Depth statistic: median (default) or expected",
          false},
         {"model_visible", "boolean", "Show Gaussians", false},
         {"axes", "boolean", "Show XYZ axes", false},
         {"frustums", "boolean", "Show registered cameras", false},
         {"grid", "boolean", "Show XZ grid", false},
         {"background", "string", "RGB color #RRGGBB", false},
         {"sh_degree",
          "integer",
          "Maximum degree 0–3, -1 for model default",
          false,
          -1},
         {"render_scale", "number", "Resolution factor 0.25–1", false},
         {"near_plane",
          "number",
          "Minimum Gaussian depth 0.001–1000000",
          false},
         {"far_plane",
          "number",
          "Maximum depth above near, up to 10000000, 0 disables",
          false}},
        [this](const auto& args) { return set_rendering(args); });
    add("camera.set_projection",
        "Change the viewport projection while preserving the orbit pivot.",
        {{"model",
          "string",
          "pinhole, orthographic, fisheye, equirectangular, opencv or "
          "thin_prism_fisheye"},
         {"lens",
          "array",
          "Optional [fx, fy, cx, cy] in viewport pixels for fisheye, opencv or "
          "thin_prism_fisheye",
          false,
          0,
          4},
         {"radial",
          "array",
          "With lens, [k1,k2,k3,k4] (OpenCV k4 must be 0)",
          false,
          0,
          4},
         {"tangential",
          "array",
          "With opencv or thin_prism_fisheye lens, [p1,p2]",
          false,
          0,
          2},
         {"prism",
          "array",
          "With thin_prism_fisheye lens, [sx1,sy1]",
          false,
          0,
          2},
         {"vertical_extent",
          "number",
          "Orthographic height in world units [1e-7, 1e12]",
          false}},
        [this](const auto& args) {
            std::optional<double> extent;
            if (args.contains("vertical_extent"))
                extent = args.value("vertical_extent").toDouble();
            for (auto item : projections) {
                if (args.value("model").toString() == item.id) {
                    const auto calibration = lens_calibration(
                        item.model, viewport_->current_camera(), args);
                    viewport_->set_projection(item.model, extent, calibration);
                    return state();
                }
            }
            throw std::invalid_argument("Unknown camera projection");
        });
    add("camera.set_standard_view",
        "Orient the camera around the current orbit pivot.",
        {{"view",
          "string",
          "front, back, left, right, top, bottom or isometric"}},
        [this](const auto& args) {
            viewport_->set_standard_view(args.value("view").toString());
            return state();
        });
    add("camera.set_fov",
        "Set vertical FOV and switch to a free camera.",
        {{"degrees", "number", "Vertical angle 1–179"}},
        [this](const auto& args) {
            viewport_->set_fov(args.value("degrees").toDouble());
            inspector_->refresh();
            return state();
        });
    add("viewport.set_mip_variance",
        "Change the loaded model's 2D Mip filter while training is idle.",
        {{"mip_variance",
          "number",
          "Nonnegative variance in pixels squared, 0 disables compensation"}},
        [this](const auto& args) {
            return set_mip_variance(
                static_cast<float>(args.value("mip_variance").toDouble()));
        });
    add("scene.open_ply",
        "Open a Graphdeco PLY and frame the model. "
        "Available when training is idle.",
        {{"path", "string", "Path to the Graphdeco PLY"}},
        [this](const auto& args) {
            return load_model(args.value("path").toString());
        });
    add("scene.open_colmap",
        "Load COLMAP cameras and frame the view. "
        "Available when training is idle.",
        {{"path",
          "string",
          "Path to the COLMAP sparse reconstruction directory"}},
        [this](const auto& args) {
            return load_cameras(args.value("path").toString());
        });
    add(
        "camera.list",
        "List registered cameras and the selected COLMAP image ID.",
        {{"filter",
          "string",
          "Optional camera name or ID substring",
          false,
          0}},
        [this](const auto& args) {
            const auto filter = args.value("filter").toString().trimmed();
            QJsonArray cameras;
            for (const auto& entry : camera_entries_) {
                if (!Inspector::camera_label(entry.id, entry.name)
                         .contains(filter, Qt::CaseInsensitive))
                    continue;
                cameras.append(
                    QJsonObject{{"camera_id", static_cast<qint64>(entry.id)},
                                {"name", entry.name}});
            }
            return QJsonObject{{"cameras", cameras},
                               {"selected_camera_id", selected_camera_id()}};
        },
        false);
    add("camera.jump_to",
        "Set the live camera to a registered COLMAP image pose.",
        {{"camera_id", "integer", "COLMAP image ID from camera.list"}},
        [this](const auto& args) {
            jump_to(args.value("camera_id").toInteger());
            return state();
        });
    add("camera.frame_model",
        "Reset the live camera to frame the model.",
        {},
        [this](const auto&) {
            viewport_->frame_model();
            return state();
        });
    const auto pick = [this](const QJsonObject& args) {
        return viewport_->pick(
            {args.value("x").toDouble(), args.value("y").toDouble()});
    };
    add(
        "viewport.pick",
        "Read median depth and world position from the presented viewport. "
        "After changing the view, await viewport.capture first.",
        {{"x", "number", "Normalized viewport X from left, 0 <= x < 1"},
         {"y", "number", "Normalized viewport Y from top, 0 <= y < 1"}},
        [this, pick](const auto& args) {
            const auto sample = pick(args);
            QJsonObject result{
                {"hit", sample.has_value()},
                {"frame_id", iteration_value(viewport_->frame_id())}};
            if (sample) {
                result["position"] = coordinates(sample->position);
                result["depth"] = sample->depth;
            }
            return result;
        },
        false);
    add("camera.set_pivot",
        "Center the orbit on either a viewport point (x and y) or a world "
        "position. Background leaves the camera unchanged. Poll "
        "camera.centering in viewer.get_state until false.",
        {{"x", "number", "Normalized viewport X from left, 0 <= x < 1", false},
         {"y", "number", "Normalized viewport Y from top, 0 <= y < 1", false},
         {"position", "array", "World coordinates [x, y, z]", false, 0, 3},
         {"animate", "boolean", "Glide to the target (default true)", false}},
        [this, pick](const auto& args) {
            const bool world = args.contains("position");
            if (args.contains("x") == world || args.contains("y") == world)
                throw std::invalid_argument(
                    "Specify either x and y or position");
            std::optional<QVector3D> target;
            if (world)
                target = world_point(args.value("position").toArray());
            else if (auto sample = pick(args))
                target = sample->position;
            if (target)
                viewport_->set_pivot(*target,
                                     args.value("animate").toBool(true));
            auto result = state();
            result["applied"] = target.has_value();
            return result;
        });
    add("camera.orbit",
        "Orbit the live camera around its pivot.",
        {{"yaw_degrees", "number", "Yaw angle about the world Y axis"},
         {"pitch_degrees", "number", "Pitch angle about the camera X axis"}},
        [this](const auto& args) {
            viewport_->orbit(args.value("yaw_degrees").toDouble(),
                             args.value("pitch_degrees").toDouble());
            return state();
        });
    add("camera.pan",
        "Pan the live camera as a viewport drag.",
        {{"dx_pixels",
          "number",
          "Horizontal drag in logical pixels, right is positive"},
         {"dy_pixels",
          "number",
          "Vertical drag in logical pixels, down is positive"}},
        [this](const auto& args) {
            viewport_->pan(args.value("dx_pixels").toDouble(),
                           args.value("dy_pixels").toDouble());
            return state();
        });
    add("camera.zoom",
        "Scale orbit distance or orthographic height.",
        {{"factor", "number", "Positive scale factor, below 1 zooms in"}},
        [this](const auto& args) {
            viewport_->zoom(args.value("factor").toDouble());
            return state();
        });
    add("viewport.set_guides",
        "Set the visibility of axes and camera frustums.",
        {{"visible", "boolean", "Show viewport guides"}},
        [this](const auto& args) {
            set_guides(args.value("visible").toBool());
            return state();
        });
    add(
        "viewer.get_state",
        "Read the live camera, scene, latest presented "
        "frame ID, and training status.",
        {},
        [this](const auto&) { return state(); },
        false);
    server.add_tool(
        "viewport.capture",
        "Return a PNG of the next presented Vulkan frame with the "
        "current guides, frame ID, camera ID and model iteration. "
        "Requires an exposed viewport and an available capture slot.",
        {},
        [this](const QJsonObject&, const ToolReply& reply) {
            if (closing_) {
                McpServer::tool_error(
                    reply, "closing", "The viewer is closing");
                return;
            }
            viewport_->capture([this, reply](QImage image,
                                             const QString& error) {
                if (!error.isEmpty()) {
                    McpServer::tool_error(reply, "capture_failed", error);
                    return;
                }
                QBuffer png;
                if (!png.open(QIODevice::WriteOnly) ||
                    !image.save(&png, "PNG")) {
                    McpServer::tool_error(reply,
                                          "capture_failed",
                                          "Could not encode the viewport PNG");
                    return;
                }
                reply(
                    {{"frame_id", iteration_value(viewport_->frame_id())},
                     {"model_iteration", displayed_iteration()},
                     {"camera_id", selected_camera_id()},
                     {"width", image.width()},
                     {"height", image.height()}},
                    {QJsonObject{
                        {"type", "image"},
                        {"mimeType", "image/png"},
                        {"data", QString::fromLatin1(png.data().toBase64())}}});
            });
        });
#ifdef ZSPLAT_VIEWER_TRAINING
    add("training.link_dataset",
        "Remember the source dataset for an existing model.ply output "
        "directory locally and fill the training panel.",
        {{"output_path", "string", "Folder containing model.ply"},
         {"scene_path", "string", "COLMAP dataset root"},
         {"images_path", "string", "Training images directory"}},
        [this](const auto& args) {
            return training_->link_dataset(
                args.value("output_path").toString(),
                args.value("scene_path").toString(),
                args.value("images_path").toString());
        });
    add("viewer.set_training_panel",
        "Show or hide the training panel, or expand/collapse a section.",
        {{"visible", "boolean", "Panel visibility or section expanded state"},
         {"section",
          "string",
          "Optional: dataset, training, schedule, density, rates, "
          "initialization, loss, rendering, advanced",
          false}},
        [this](const auto& args) {
            return training_->set_panel(args.value("section").toString(),
                                        args.value("visible").toBool());
        });
    add(
        "training.get_loss_history",
        "Read sampled iteration and loss pairs for the latest run.",
        {},
        [this](const auto&) { return training_->loss_history(); },
        false);
    add("training.open_output",
        "Ask the desktop to open the saved output folder for a completed "
        "training task.",
        {{"task_id", "string", "Task ID (defaults to the latest task)", false}},
        [this](const auto& args) {
            return training_->open_output(args.value("task_id").toString());
        });
    std::vector<ToolParameter> start_parameters = {
        {"scene_path", "string", "Scene directory containing sparse/0"},
        {"images_path", "string", "Training JPEG directory"},
        {"output_path", "string", "Directory for model.ply and training.ckpt"},
        {"mip_variance",
         "number",
         "New training only. 2D variance in pixels squared (0 = off)",
         false},
        {"stop_the_pop_binning",
         "boolean",
         "New training only. Cull against pixel centers and share large tile "
         "ranges across a warp (default true)",
         false},
        {"preset",
         "string",
         "New training: legacy (default), vanilla, mrnf, mcmc or igs+",
         false},
        {"total_steps",
         "integer",
         "Full non-legacy plan length (default 30000), steps is the "
         "additional run length",
         false},
        {"density_policy",
         "string",
         "New training: legacy (default), topk, weighted, error, edge, igs+, "
         "mcmc, mrnf",
         false},
        {"exposure_mode",
         "string",
         "New runs: off, simple (per-image gain), ppisp or "
         "exposure_correction. Overrides the legacy exposure loss selector. "
         "Omit to infer from losses.",
         false},
        {"grid_start",
         "integer",
         "First residual grid step for exposure_correction (default 1000).",
         false},
        {"losses",
         "string",
         "New runs: optional preset then comma-separated name=weight "
         "overrides (0 disables). exposure, scale, scale_decay (fraction "
         "0..1, finite plan), gradient, fine, rank, depth, sh, dc, entropy, "
         "opacity, log_scale (per axis), log_radius (RMS radius). Only one "
         "log weight may be positive. MRNF chooses log_radius (0..0.0001) "
         "unless preset, scale or either log weight is set.",
         false},
        {"mcmc_sampling",
         "string",
         "MCMC preset and policy only: error (default) or opacity",
         false},
        {"position_noise",
         "boolean",
         "Continuous covariance noise (MCMC preset, default on) or jitter new "
         "map-policy pairs (default off)",
         false},
        {"seed",
         "integer",
         "New training random seed (0 to 2147483647)",
         false},
        {"benchmark",
         "boolean",
         "Fresh scheduled training only. Hold out every eighth filename and "
         "write split.tsv, curve.csv, views.csv and refine.csv to output_path",
         false},
        {"refine_mib",
         "integer",
         "Additional Refine memory budget in MiB, including on resume (0 uses "
         "available GPU memory)",
         false},
        {"max_gaussians",
         "integer",
         "Growth ceiling, 1 to 2147483647. Does not remove initial points.",
         false},
        {"abs_gradient",
         "boolean",
         "New training: absolute pixel gradients",
         false},
        {"compact_sh",
         "boolean",
         "New training only. FP16 SH and BF16 moments (on by default for "
         "MRNF)",
         false},
        {"compact_adam",
         "boolean",
         "Use byte-pair higher SH moments and BF16 elsewhere. Requires "
         "compact_sh (default false)",
         false},
        {"sparse_sh",
         "boolean",
         "Defer culled degree-three SH updates. Requires compact_sh "
         "(on by default for MRNF with compact_sh)",
         false},
        {"smooth_3d",
         "boolean",
         "New training only. Smooth using training cameras (default false)",
         false},
        {"checkpoint_path", "string", "Checkpoint to resume from", false},
        {"steps",
         "integer",
         "Additional iterations (default full plan or 30000, resume 1000)",
         false},
        {"publish_every", "integer", "Preview interval (default 10)", false}};
    std::vector<ToolParameter> tuning;
    for (auto field : start_parameters) {
        if (field.name == "losses" || field.name == "checkpoint_path")
            field.minimum = 0;
        if (field.name == "preset" || field.name == "max_gaussians" ||
            field.name == "exposure_mode" || field.name == "grid_start" ||
            field.name == "total_steps" || field.name == "steps" ||
            field.name == "losses" || field.name == "checkpoint_path")
            tuning.push_back(field);
    }
    for (const auto& field : training_parameters) {
        start_parameters.push_back(
            {field.name,
             field.integer() ? "integer" : "number",
             QString::fromUtf8(field.help) +
                 (field.scheduled_only
                      ? QStringLiteral(" Non-legacy presets only.")
                      : QString()),
             false,
             0});
        tuning.push_back(start_parameters.back());
    }
    tuning.push_back({"reset",
                      "string",
                      "Reset a numeric override by name, or all. Explicit "
                      "values take priority.",
                      false});
    add("training.set_parameters",
        "Edit idle new-run settings. Pass checkpoint_path alone to select a "
        "checkpoint, or an empty string to clear it. "
        "training.start takes its own explicit arguments.",
        std::move(tuning),
        [this](const auto& args) { return training_->set_parameters(args); });
    add("training.start",
        "Start or resume COLMAP training in this viewer. "
        "Returns the new task ID. Requires CUDA/Vulkan interop and an idle "
        "viewer.",
        std::move(start_parameters),
        [this](const auto& args) {
            const auto path = [&args](const char* name) {
                return args.value(name).toString().toStdString();
            };
            ColmapTrainingConfig config{
                path("scene_path"),
                path("images_path"),
                path("output_path"),
                path("checkpoint_path"),
                static_cast<uint64_t>(args.value("steps").toInteger(
                    path("checkpoint_path").empty()
                        ? args.value("total_steps").toInteger(30000)
                        : 1000))};
            config.mip_variance =
                static_cast<float>(args.value("mip_variance").toDouble());
            if (args.contains("stop_the_pop_binning"))
                config.stop_the_pop_binning =
                    args.value("stop_the_pop_binning").toBool();
            if (args.contains("density_policy"))
                config.density_policy = path("density_policy");
            if (args.contains("preset")) config.preset = path("preset");
            if (args.contains("total_steps")) {
                auto total = args.value("total_steps").toInteger();
                if (total < 1)
                    throw std::invalid_argument("total_steps must be positive");
                config.total_steps = static_cast<uint64_t>(total);
            }
            config.benchmark = args.value("benchmark").toBool();
            config.seed = args.value("seed").toInteger(0);
            config.refine_mib = args.value("refine_mib").toInteger(0);
            if (args.contains("max_gaussians"))
                config.max_gaussians = args.value("max_gaussians").toInteger();
            for (const auto& field : training_parameters)
                if (args.contains(field.name))
                    config.parameters.emplace(
                        field.name, args.value(field.name).toDouble());
            config.losses = path("losses");
            config.exposure_mode = path("exposure_mode");
            if (args.contains("grid_start"))
                config.grid_start = args.value("grid_start").toInteger();
            if (args.contains("mcmc_sampling"))
                config.mcmc_sampling = path("mcmc_sampling");
            if (args.contains("position_noise"))
                config.position_noise = args.value("position_noise").toBool();
            config.abs_gradient = args.value("abs_gradient").toBool();
            config.compact_adam = args.value("compact_adam").toBool();
            if (args.contains("compact_sh"))
                config.compact_sh = args.value("compact_sh").toBool();
            if (args.contains("sparse_sh"))
                config.sparse_sh = args.value("sparse_sh").toBool();
            config.smooth_3d = args.value("smooth_3d").toBool();
            const auto id =
                start_training(std::move(config),
                               static_cast<uint64_t>(
                                   args.value("publish_every").toInteger(10)));
            return training_status(training_->task(id));
        });
    const ToolParameter task_id{
        "task_id", "string", "Task ID (defaults to the latest task)", false};
    add("training.stop",
        "Request cancellation before final saving and return "
        "the task status. Check can_stop to see whether cancellation is "
        "available.",
        {task_id},
        [this](const auto& args) {
            return training_status(
                training_->stop(args.value("task_id").toString()));
        });
    add(
        "training.get_status",
        "Read a training task's phase, iterations, metrics and saved artifact "
        "paths. The latest evaluation includes primary and raw PSNR and SSIM, "
        "or null before evaluation.",
        {task_id},
        [this](const auto& args) {
            return training_status(
                training_->task(args.value("task_id").toString()));
        },
        false);
#endif
}

}  // namespace
}  // namespace zsplat::viewer

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    zsplat::viewer::Language::instance();
    zsplat::viewer::apply_theme(app);
    QCoreApplication::setApplicationName("zsplat_viewer");
    QCommandLineParser parser;
    parser.setApplicationDescription("Graphdeco Gaussian model viewer");
    parser.addHelpOption();
    parser.addPositionalArgument(
        "model.ply", "Graphdeco Gaussian model to open", "[model.ply]");
    const QCommandLineOption colmap(
        "colmap", "COLMAP sparse reconstruction directory", "sparse-dir");
    parser.addOption(colmap);
    const QCommandLineOption mcp_port(
        "mcp-port", "Serve native MCP tools on 127.0.0.1", "port");
    parser.addOption(mcp_port);
#ifdef ZSPLAT_VIEWER_TRAINING
    const QCommandLineOption train(
        "train", "Train a COLMAP scene", "scene-dir");
    const QCommandLineOption images(
        "images", "Training JPEG directory", "image-dir");
    const QCommandLineOption output(
        "output", "Training output directory", "output-dir");
    const QCommandLineOption steps(
        "steps",
        "Additional training iterations (default 30000, resume 1000)",
        "count",
        "30000");
    const QCommandLineOption resume(
        "resume", "Resume training from a checkpoint", "training.ckpt");
    const QCommandLineOption publish(
        "publish-every",
        "Preview publication interval in iterations",
        "count",
        "10");
    const QCommandLineOption cuda_device(
        "cuda-device", "CUDA device ordinal for training", "ordinal", "0");
    parser.addOptions(
        {train, images, output, steps, resume, publish, cuda_device});
#endif
    parser.process(app);
    quint16 port = 0;
    if (parser.isSet(mcp_port)) {
        bool valid = false;
        port = parser.value(mcp_port).toUShort(&valid);
        if (!valid || !port) parser.showHelp(2);
    }
    const auto args = parser.positionalArguments();
    if (args.size() > 1) parser.showHelp(2);
    int cuda_ordinal = 0;
#ifdef ZSPLAT_VIEWER_TRAINING
    bool valid_ordinal = false;
    cuda_ordinal = parser.value(cuda_device).toInt(&valid_ordinal);
    if (!valid_ordinal || cuda_ordinal < 0) parser.showHelp(2);
    std::optional<zsplat::ColmapTrainingConfig> training;
    uint64_t publish_every = 0;
    if (parser.isSet(train)) {
        bool valid_steps = false;
        bool valid_interval = false;
        auto count = parser.value(steps).toULongLong(&valid_steps);
        if (parser.isSet(resume) && !parser.isSet(steps)) count = 1000;
        publish_every = parser.value(publish).toULongLong(&valid_interval);
        if (!valid_steps || !count || !valid_interval || !publish_every ||
            parser.value(train).isEmpty() || parser.value(images).isEmpty() ||
            parser.value(output).isEmpty() || !args.empty() ||
            parser.isSet(colmap))
            parser.showHelp(2);
        training.emplace(
            zsplat::ColmapTrainingConfig{parser.value(train).toStdString(),
                                         parser.value(images).toStdString(),
                                         parser.value(output).toStdString(),
                                         parser.value(resume).toStdString(),
                                         count});
    } else if (parser.isSet(images) || parser.isSet(output) ||
               parser.isSet(steps) || parser.isSet(resume) ||
               parser.isSet(publish)) {
        parser.showHelp(2);
    }
#endif

    QVulkanInstance instance;
#ifdef ZSPLAT_VIEWER_TRAINING
    if (instance.supportedApiVersion() >= QVersionNumber(1, 2))
        instance.setApiVersion(QVersionNumber(1, 2));
    else
#endif
        if (instance.supportedApiVersion() >= QVersionNumber(1, 1))
        instance.setApiVersion(QVersionNumber(1, 1));
    if (!instance.create()) {
        QMessageBox::critical(
            nullptr,
            zsplat::viewer::ui_text("zsplat Viewer"),
            zsplat::viewer::ui_text("Could not create a Vulkan instance."));
        return 1;
    }
    zsplat::viewer::ViewerWindow window(instance, cuda_ordinal);
    zsplat::viewer::McpServer mcp;
    if (port) {
        window.register_tools(mcp);
        if (!mcp.start(port)) {
            qCritical().noquote()
                << "Could not start MCP listener:" << mcp.errorString();
            return 1;
        }
        qInfo().noquote()
            << QString("MCP listening on http://127.0.0.1:%1/mcp").arg(port);
    }
    if (!args.empty()) window.run([&] { window.load_model(args.front()); });
    if (parser.isSet(colmap))
        window.run([&] { window.load_cameras(parser.value(colmap)); });
    window.show();
#ifdef ZSPLAT_VIEWER_TRAINING
    if (training)
        QTimer::singleShot(0, &window, [&window, &training, publish_every] {
            window.run([&] {
                window.start_training(std::move(*training), publish_every);
            });
        });
#endif
    return app.exec();
}
