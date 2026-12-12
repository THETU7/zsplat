#include "TrainingPanel.h"

#include <algorithm>
#include <QDebug>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QTimer>
#include <QVBoxLayout>

#include "Viewport.h"

namespace zsplat::viewer {
namespace {

QLineEdit* path_field(QFormLayout& form,
                      const QString& label,
                      const std::filesystem::path& value,
                      bool checkpoint = false) {
    auto* row = new QWidget;
    auto* layout = new QHBoxLayout(row);
    layout->setContentsMargins(0, 0, 0, 0);
    auto* edit = new QLineEdit(QString::fromStdString(value.string()), row);
    auto* browse = new QPushButton(QObject::tr("Browse…"), row);
    layout->addWidget(edit);
    layout->addWidget(browse);
    form.addRow(label, row);
    QObject::connect(
        browse, &QPushButton::clicked, row, [row, label, edit, checkpoint] {
            const auto path =
                checkpoint ? QFileDialog::getOpenFileName(
                                 row,
                                 label,
                                 edit->text(),
                                 QObject::tr("Training checkpoints (*.ckpt)"))
                           : QFileDialog::getExistingDirectory(
                                 row, label, edit->text());
            if (!path.isEmpty()) edit->setText(path);
        });
    return edit;
}

}  // namespace

TrainingPanel::TrainingPanel(Viewport& viewport,
                             int cuda_ordinal,
                             QWidget* parent)
    : QDockWidget(tr("Training"), parent),
      viewport_(viewport),
      cuda_ordinal_(cuda_ordinal),
      state_(new QLabel),
      training_iteration_(new QLabel),
      model_iteration_(new QLabel),
      loss_(new QLabel),
      gaussians_(new QLabel),
      density_(new QLabel),
      artifacts_(new QLabel),
      stop_(new QPushButton(tr("Stop training"))),
      timer_(new QTimer(this)) {
    auto* content = new QWidget(this);
    auto* layout = new QVBoxLayout(content);
    auto* fields = new QFormLayout;
    fields->addRow(tr("Status"), state_);
    fields->addRow(tr("Training iteration"), training_iteration_);
    fields->addRow(tr("Displayed model iteration"), model_iteration_);
    fields->addRow(tr("Loss"), loss_);
    fields->addRow(tr("Gaussians"), gaussians_);
    fields->addRow(tr("Cloned / split / pruned"), density_);
    layout->addLayout(fields);
    state_->setWordWrap(true);
    state_->setTextFormat(Qt::PlainText);
    artifacts_->setWordWrap(true);
    artifacts_->setTextFormat(Qt::PlainText);
    artifacts_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    layout->addWidget(artifacts_);
    layout->addWidget(stop_);
    layout->addStretch();
    setWidget(content);
    set_status(tr("Ready"));
    stop_->setEnabled(false);
    timer_->setInterval(33);
    connect(timer_, &QTimer::timeout, this, [this] { tick(); });
    connect(stop_, &QPushButton::clicked, this, [this] {
        if (!session_) return;
        stopping_ = true;
        session_->stop();
        stop_->setEnabled(false);
        set_status(tr("Stopping…"));
    });
    viewport_.training_surface_lost = [this] {
        if (session_) {
            finish();
            set_status(tr("Training preview closed"));
        }
    };
}

TrainingPanel::~TrainingPanel() {
    viewport_.training_surface_lost = {};
    session_.reset();
}

void TrainingPanel::configure() {
    show();
    raise();
    if (active()) return;
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Train a COLMAP scene"));
    auto* form = new QFormLayout(&dialog);
    auto* scene = path_field(*form, tr("Scene directory"), config_.scene);
    auto* images = path_field(*form, tr("JPEG directory"), config_.images);
    auto* output = path_field(*form, tr("Output directory"), config_.output);
    auto* checkpoint = path_field(
        *form, tr("Resume checkpoint (optional)"), config_.checkpoint, true);
    auto* steps = new QSpinBox(&dialog);
    steps->setRange(1, 1000000000);
    steps->setValue(static_cast<int>(
        std::min<uint64_t>(config_.steps ? config_.steps : 1000, 1000000000)));
    form->addRow(tr("Additional iterations"), steps);
    auto* interval = new QSpinBox(&dialog);
    interval->setRange(1, 1000000000);
    interval->setValue(
        static_cast<int>(std::min<uint64_t>(publish_every_, 1000000000)));
    form->addRow(tr("Publish every N iterations"), interval);
    auto* buttons = new QDialogButtonBox(
        QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    auto* start = buttons->button(QDialogButtonBox::Ok);
    start->setText(tr("Start training"));
    const auto validate = [=] {
        start->setEnabled(!scene->text().trimmed().isEmpty() &&
                          !images->text().trimmed().isEmpty() &&
                          !output->text().trimmed().isEmpty());
    };
    for (auto* edit : {scene, images, output})
        connect(edit, &QLineEdit::textChanged, &dialog, validate);
    validate();
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    form->addRow(buttons);
    dialog.resize(560, dialog.sizeHint().height());
    if (dialog.exec() == QDialog::Accepted) {
        launch({scene->text().trimmed().toStdString(),
                images->text().trimmed().toStdString(),
                output->text().trimmed().toStdString(),
                checkpoint->text().trimmed().toStdString(),
                static_cast<uint64_t>(steps->value())},
               static_cast<uint64_t>(interval->value()));
    }
}

void TrainingPanel::launch(ColmapTrainingConfig config,
                           uint64_t publish_every) {
    if (active()) return;
    show();
    raise();
    artifacts_->clear();
    for (auto* label :
         {training_iteration_, model_iteration_, loss_, gaussians_, density_})
        label->setText(tr("—"));
    config_ = std::move(config);
    config_.device = zt::Device(zt::kCUDA, cuda_ordinal_);
    publish_every_ = publish_every;
    stopping_ = false;
    try {
        auto& exchange = viewport_.begin_training(cuda_ordinal_);
        session_ = std::make_unique<TrainingSession>(
            config_, publish_every_, exchange);
        set_status(tr("Loading scene…"));
        stop_->setEnabled(true);
        if (busy_changed) busy_changed(true);
        timer_->start();
    } catch (const std::exception& error) {
        set_status(QString::fromUtf8(error.what()));
        qWarning() << error.what();
    }
}

void TrainingPanel::show_static_model() { model_iteration_->setText(tr("—")); }

void TrainingPanel::tick() {
    if (!session_) return;
    try {
        if (auto scene = session_->take_scene(); scene && scene_ready)
            scene_ready(std::move(*scene));
        viewport_.poll_training();
        const auto progress = session_->progress();
        const auto displayed = viewport_.displayed_iteration();
        if (progress.target) {
            training_iteration_->setText(
                tr("%1 / %2").arg(progress.iteration).arg(progress.target));
            gaussians_->setText(QString::number(progress.gaussians));
        }
        if (displayed) model_iteration_->setText(QString::number(*displayed));
        if (progress.loss) {
            loss_->setText(QString::number(*progress.loss, 'g', 5));
            density_->setText(tr("%1 / %2 / %3")
                                  .arg(progress.cloned)
                                  .arg(progress.split)
                                  .arg(progress.pruned));
        }
        switch (progress.phase) {
            case TrainingPhase::Loading:
                break;
            case TrainingPhase::Running:
                if (!stopping_) set_status(tr("Training"));
                break;
            case TrainingPhase::PublishingFinal:
                if (!stopping_) set_status(tr("Publishing final model…"));
                break;
            case TrainingPhase::Saving:
                stop_->setEnabled(false);
                set_status(tr("Saving model and checkpoint…"));
                break;
            case TrainingPhase::Complete: {
                const auto path =
                    QString::fromStdString(config_.output.string());
                artifacts_->setText(tr("Saved in %1\nmodel.ply\ntraining.ckpt")
                                        .arg(QDir::toNativeSeparators(path)));
                stop_->setEnabled(false);
                if (displayed == progress.target) {
                    set_status(tr("Complete"));
                    const auto timing = viewport_.preview_timing();
                    qInfo().noquote()
                        << tr("Training complete. Displayed model iteration %1 "
                              "· %2 Gaussians · cloned %3, split %4, pruned %5")
                               .arg(*displayed)
                               .arg(progress.gaussians)
                               .arg(progress.cloned)
                               .arg(progress.split)
                               .arg(progress.pruned);
                    qInfo().noquote()
                        << tr("%1 steps/s · %2 presented frames/s · %3 ms mean "
                              "publication to present")
                               .arg(progress.steps_per_second, 0, 'f', 1)
                               .arg(timing.frames_per_second, 0, 'f', 1)
                               .arg(timing.mean_publication_ms, 0, 'f', 1);
                    finish();
                } else {
                    set_status(tr("Saved · waiting for final preview"));
                }
                break;
            }
            case TrainingPhase::Stopped:
                set_status(tr("Stopped"));
                finish();
                break;
            case TrainingPhase::Failed:
                set_status(QString::fromStdString(progress.error));
                qWarning().noquote() << state_->text();
                finish();
                break;
        }
    } catch (const std::exception& error) {
        set_status(QString::fromUtf8(error.what()));
        qWarning() << error.what();
        finish();
    }
}

void TrainingPanel::finish() {
    timer_->stop();
    session_.reset();
    stop_->setEnabled(false);
    if (busy_changed) busy_changed(false);
}

void TrainingPanel::set_status(const QString& text) { state_->setText(text); }

}  // namespace zsplat::viewer
