#include <algorithm>
#include <functional>
#include <QAction>
#include <QApplication>
#include <QComboBox>
#include <QCommandLineParser>
#include <QDebug>
#include <QFileDialog>
#include <QFileInfo>
#include <QKeySequence>
#include <QLabel>
#include <QMainWindow>
#include <QMessageBox>
#include <QStatusBar>
#include <QTimer>
#include <QToolBar>
#include <QVulkanInstance>
#include <stdexcept>
#include <vector>

#include "Viewport.h"
#include "zsplat/Colmap.h"
#include "zsplat/Ply.h"
#ifdef ZSPLAT_VIEWER_TRAINING
#include "TrainingPanel.h"
#endif

namespace zsplat::viewer {
namespace {

class ViewerWindow : public QMainWindow {
public:
    explicit ViewerWindow(QVulkanInstance& instance, int cuda_ordinal)
        : viewport_(new Viewport(instance)), cameras_(new QComboBox(this)) {
        setWindowTitle("zsplat Viewer");
        resize(1100, 760);
        setCentralWidget(QWidget::createWindowContainer(viewport_));
        viewport_->report_error = [this](const QString& error) {
            show_error(error);
        };

        auto* toolbar = addToolBar(tr("Viewer"));
        toolbar->setMovable(false);
        auto* open = toolbar->addAction(tr("Open PLY…"), this, [this] {
            const auto path =
                QFileDialog::getOpenFileName(this,
                                             tr("Open Gaussian model"),
                                             {},
                                             tr("Gaussian models (*.ply)"));
            if (!path.isEmpty()) load_model(path);
        });
        open->setShortcut(QKeySequence::Open);
        auto* open_cameras =
            toolbar->addAction(tr("Open COLMAP…"), this, [this] {
                const auto path = QFileDialog::getExistingDirectory(
                    this, tr("Open COLMAP sparse directory"));
                if (!path.isEmpty()) load_cameras(path);
            });
#ifdef ZSPLAT_VIEWER_TRAINING
        training_ =
            std::make_unique<TrainingPanel>(*viewport_, cuda_ordinal, this);
        addDockWidget(Qt::RightDockWidgetArea, training_.get());
        training_->hide();
        toolbar->addAction(
            tr("Train…"), this, [this] { training_->configure(); });
        training_->busy_changed = [open, open_cameras](bool busy) {
            open->setEnabled(!busy);
            open_cameras->setEnabled(!busy);
        };
        training_->scene_ready = [this](TrainingScene scene) {
            std::vector<PinholeCamera> views;
            QStringList labels;
            views.reserve(scene.views.size());
            for (const auto& view : scene.views) {
                views.push_back(view.camera);
                labels.push_back(camera_label(view.id, view.name));
            }
            viewport_->set_training_scene(
                scene.points, std::move(views), scene.options);
            set_camera_labels(labels);
            statusBar()->showMessage(
                tr("%1 registered cameras").arg(labels.size()));
        };
#else
        (void)cuda_ordinal;
        (void)open_cameras;
#endif
        toolbar->addSeparator();
        auto* frame = toolbar->addAction(tr("Frame model"), this, [this] {
            run([this] { viewport_->frame_model(); });
        });
        frame->setShortcut(Qt::Key_F);
        auto* guides = toolbar->addAction(tr("Guides"));
        guides->setCheckable(true);
        guides->setChecked(true);
        connect(guides, &QAction::toggled, this, [this](bool on) {
            run([this, on] { viewport_->show_guides(on); });
        });
        toolbar->addSeparator();
        toolbar->addWidget(new QLabel(tr("Camera  "), toolbar));
        cameras_->setSizeAdjustPolicy(
            QComboBox::AdjustToMinimumContentsLengthWithIcon);
        cameras_->setMinimumContentsLength(20);
        cameras_->setPlaceholderText(tr("Select COLMAP camera"));
        cameras_->setEnabled(false);
        toolbar->addWidget(cameras_);
        connect(cameras_, &QComboBox::activated, this, [this](int index) {
            run([this, index] {
                viewport_->jump_to(static_cast<size_t>(index));
            });
        });

        auto* help = new QLabel(
            tr("Left drag to orbit · Right drag to pan · Scroll to zoom"),
            this);
        statusBar()->addPermanentWidget(help);
        statusBar()->showMessage(tr("Open a Graphdeco PLY to begin"));
    }

#ifdef ZSPLAT_VIEWER_TRAINING
    void start_training(ColmapTrainingConfig config, uint64_t publish_every) {
        training_->launch(std::move(config), publish_every);
    }
#endif

    void load_model(const QString& path) {
        run([this, &path] {
            auto model = load_gaussian_ply(path.toStdString());
            const auto count = model.size();
            viewport_->set_model(std::move(model));
#ifdef ZSPLAT_VIEWER_TRAINING
            training_->show_static_model();
#endif
            statusBar()->showMessage(tr("%1 Gaussians").arg(count));
            setWindowTitle(
                tr("%1 — zsplat Viewer").arg(QFileInfo(path).fileName()));
            cameras_->setCurrentIndex(-1);
        });
    }

    void load_cameras(const QString& path) {
        run([this, &path] {
            auto scene = load_colmap_sparse({path.toStdString(), {}});
            std::sort(
                scene.images.begin(),
                scene.images.end(),
                [](const Image& a, const Image& b) { return a.id < b.id; });
            std::vector<PinholeCamera> views;
            QStringList labels;
            views.reserve(scene.images.size());
            for (const auto& image : scene.images) {
                views.push_back(pinhole_camera_for(scene, image));
                labels.push_back(camera_label(image.id, image.name));
            }
            viewport_->set_cameras(std::move(views));
            set_camera_labels(labels);
            statusBar()->showMessage(
                tr("%1 registered cameras").arg(labels.size()));
        });
    }

private:
    QString camera_label(int64_t id, const std::string& name) const {
        return tr("%1 · %2").arg(id).arg(QString::fromStdString(name));
    }

    void set_camera_labels(const QStringList& labels) {
        cameras_->clear();
        cameras_->addItems(labels);
        cameras_->setCurrentIndex(-1);
        cameras_->setEnabled(!labels.empty());
    }

    void run(const std::function<void()>& action) {
        try {
            action();
        } catch (const std::exception& error) {
            show_error(QString::fromUtf8(error.what()));
        }
    }

    void show_error(const QString& error) {
        statusBar()->showMessage(error);
        qWarning().noquote() << error;
    }

    Viewport* viewport_;
    QComboBox* cameras_;
#ifdef ZSPLAT_VIEWER_TRAINING
    std::unique_ptr<TrainingPanel> training_;
#endif
};

}  // namespace
}  // namespace zsplat::viewer

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QCoreApplication::setApplicationName("zsplat_viewer");
    QCommandLineParser parser;
    parser.setApplicationDescription("Graphdeco Gaussian model viewer");
    parser.addHelpOption();
    parser.addPositionalArgument(
        "model.ply", "Graphdeco Gaussian model to open", "[model.ply]");
    const QCommandLineOption colmap(
        "colmap", "COLMAP sparse reconstruction directory", "sparse-dir");
    parser.addOption(colmap);
#ifdef ZSPLAT_VIEWER_TRAINING
    const QCommandLineOption train(
        "train", "Train a COLMAP scene", "scene-dir");
    const QCommandLineOption images(
        "images", "Training JPEG directory", "image-dir");
    const QCommandLineOption output(
        "output", "Training output directory", "output-dir");
    const QCommandLineOption steps(
        "steps", "Additional training iterations", "count", "1000");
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
        const auto count = parser.value(steps).toULongLong(&valid_steps);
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
            nullptr, "zsplat Viewer", "Could not create a Vulkan instance.");
        return 1;
    }
    zsplat::viewer::ViewerWindow window(instance, cuda_ordinal);
    if (!args.empty()) window.load_model(args.front());
    if (parser.isSet(colmap)) window.load_cameras(parser.value(colmap));
    window.show();
#ifdef ZSPLAT_VIEWER_TRAINING
    if (training)
        QTimer::singleShot(0, &window, [&window, &training, publish_every] {
            window.start_training(std::move(*training), publish_every);
        });
#endif
    return app.exec();
}
