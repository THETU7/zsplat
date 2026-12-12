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
#include <QToolBar>
#include <QVulkanInstance>
#include <stdexcept>
#include <vector>

#include "Viewport.h"
#include "zsplat/Colmap.h"
#include "zsplat/Ply.h"

namespace zsplat::viewer {
namespace {

class ViewerWindow : public QMainWindow {
public:
    explicit ViewerWindow(QVulkanInstance& instance)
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
        toolbar->addAction(tr("Open COLMAP…"), this, [this] {
            const auto path = QFileDialog::getExistingDirectory(
                this, tr("Open COLMAP sparse directory"));
            if (!path.isEmpty()) load_cameras(path);
        });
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

    void load_model(const QString& path) {
        run([this, &path] {
            auto model = load_gaussian_ply(path.toStdString());
            const auto count = model.size();
            viewport_->set_model(std::move(model));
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
                labels.push_back(tr("%1 · %2").arg(image.id).arg(
                    QString::fromStdString(image.name)));
            }
            viewport_->set_cameras(std::move(views));
            cameras_->clear();
            cameras_->addItems(labels);
            cameras_->setCurrentIndex(-1);
            cameras_->setEnabled(!labels.empty());
            statusBar()->showMessage(
                tr("%1 registered cameras").arg(labels.size()));
        });
    }

private:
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
};

}  // namespace
}  // namespace zsplat::viewer

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QCoreApplication::setApplicationName("zsplat_viewer");
    QCommandLineParser parser;
    parser.setApplicationDescription("Static Graphdeco Gaussian model viewer");
    parser.addHelpOption();
    parser.addPositionalArgument(
        "model.ply", "Graphdeco Gaussian model to open", "[model.ply]");
    const QCommandLineOption colmap(
        "colmap", "COLMAP sparse reconstruction directory", "sparse-dir");
    parser.addOption(colmap);
    parser.process(app);
    const auto args = parser.positionalArguments();
    if (args.size() > 1) parser.showHelp(2);

    QVulkanInstance instance;
    if (instance.supportedApiVersion() >= QVersionNumber(1, 1))
        instance.setApiVersion(QVersionNumber(1, 1));
    if (!instance.create()) {
        QMessageBox::critical(
            nullptr, "zsplat Viewer", "Could not create a Vulkan instance.");
        return 1;
    }
    zsplat::viewer::ViewerWindow window(instance);
    if (!args.empty()) window.load_model(args.front());
    if (parser.isSet(colmap)) window.load_cameras(parser.value(colmap));
    window.show();
    return app.exec();
}
