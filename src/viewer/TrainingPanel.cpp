#include "TrainingPanel.h"

#include <algorithm>
#include <cmath>
#include <QCheckBox>
#include <QComboBox>
#include <QDebug>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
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
    fields->addRow(tr("Cloned / split / pruned / relocated"), density_);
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
    connect(stop_, &QPushButton::clicked, this, [this] { stop(); });
    viewport_.training_surface_lost = [this] {
        if (session_) fail(tr("Training preview closed"));
    };
}

TrainingPanel::~TrainingPanel() {
    viewport_.training_surface_lost = {};
    shutdown();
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
    auto* mip = new QDoubleSpinBox(&dialog);
    mip->setDecimals(6);
    mip->setRange(0, 1e6);
    mip->setSingleStep(0.1);
    mip->setValue(config_.mip_variance);
    form->addRow(tr("2D Mip variance (px², 0 = off)"), mip);
    auto* balanced = new QCheckBox(
        tr("Pixel-center culling and warp load balancing"), &dialog);
    balanced->setChecked(config_.stop_the_pop_binning.value_or(
        RenderOptions{}.stop_the_pop_binning));
    form->addRow(tr("StopThePop binning"), balanced);
    auto* sh_mode = new QComboBox(&dialog);
    sh_mode->addItems({tr("Preset default"),
                       tr("FP32"),
                       tr("FP16 + BF16 Adam"),
                       tr("FP16 + BF16 Adam, sparse"),
                       tr("FP16 + compact Adam"),
                       tr("FP16 + compact Adam, sparse")});
    if (config_.compact_sh || config_.sparse_sh || config_.compact_adam) {
        const auto options = resolve_training(config_, 1);
        sh_mode->setCurrentIndex(
            options.compact_adam ? (options.sparse_sh ? 5 : 4)
            : options.compact_sh ? (options.sparse_sh ? 3 : 2)
                                 : 1);
    }
    form->addRow(tr("Higher SH"), sh_mode);
    auto* smooth = new QCheckBox(tr("Smooth using training cameras"), &dialog);
    smooth->setChecked(config_.smooth_3d);
    form->addRow(tr("3D smoothing"), smooth);
    auto* preset = new QComboBox(&dialog);
    for (auto name : preset_names) preset->addItem(QString::fromLatin1(name));
    preset->setCurrentText(QString::fromStdString(config_.preset));
    form->addRow(tr("Training preset"), preset);
    auto* total = new QSpinBox(&dialog);
    total->setRange(1, 2147483647);
    total->setValue(config_.total_steps ? static_cast<int>(config_.total_steps)
                                        : 30000);
    form->addRow(tr("Total plan steps"), total);
    auto* policy = new QComboBox(&dialog);
    policy->addItem(tr("Preset default"));
    for (auto name : policy_names) policy->addItem(QString::fromLatin1(name));
    auto* losses =
        new QLineEdit(QString::fromStdString(config_.losses), &dialog);
    losses->setPlaceholderText(tr("Off, or e.g. preset,depth=0,sh=0.001"));
    losses->setToolTip(
        tr("Optional preset followed by comma-separated name=weight overrides. "
           "Zero disables. Names: exposure, scale, scale_decay (0–1), "
           "gradient, fine, rank, depth, sh, dc, entropy, opacity."));
    form->addRow(tr("Loss weights"), losses);
    auto* sampling = new QComboBox(&dialog);
    sampling->addItems({"error", "opacity"});
    sampling->setCurrentText(QString::fromStdString(config_.mcmc_sampling));
    form->addRow(tr("MCMC sampling"), sampling);
    auto* noise = new QComboBox(&dialog);
    noise->addItems({tr("Preset default"), tr("On"), tr("Off")});
    if (config_.position_noise)
        noise->setCurrentIndex(*config_.position_noise ? 1 : 2);
    auto* seed = new QSpinBox(&dialog);
    seed->setRange(0, 2147483647);
    seed->setValue(static_cast<int>(config_.seed));
    form->addRow(tr("Training seed"), seed);
    auto* benchmark = new QCheckBox(&dialog);
    benchmark->setChecked(config_.benchmark);
    form->addRow(tr("Benchmark (hold out every 8th view)"), benchmark);
    auto* cap = new QSpinBox(&dialog);
    cap->setRange(0, 2147483647);
    cap->setSpecialValueText(tr("Preset default"));
    cap->setValue(static_cast<int>(config_.max_gaussians.value_or(0)));
    form->addRow(tr("Growth cap"), cap);
    auto* memory = new QSpinBox(&dialog);
    memory->setRange(0, 2147483647);
    memory->setSpecialValueText(tr("Available GPU memory"));
    memory->setValue(static_cast<int>(config_.refine_mib));
    form->addRow(tr("Refine budget (MiB)"), memory);
    form->addRow(tr("Position noise"), noise);
    policy->setCurrentText(QString::fromStdString(config_.density_policy));
    form->addRow(tr("Density policy"), policy);
    auto* abs_gradient = new QCheckBox(tr("Absolute pixel gradients"), &dialog);
    abs_gradient->setChecked(config_.abs_gradient);
    form->addRow(tr("AbsGS"), abs_gradient);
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
        mip->setEnabled(checkpoint->text().trimmed().isEmpty());
        balanced->setEnabled(mip->isEnabled());
        sh_mode->setEnabled(mip->isEnabled());
        smooth->setEnabled(mip->isEnabled());
        policy->setEnabled(mip->isEnabled());
        losses->setEnabled(mip->isEnabled());
        preset->setEnabled(mip->isEnabled());
        auto kind = parse_preset(preset->currentText().toStdString());
        total->setEnabled(mip->isEnabled() && kind != TrainingPreset::Legacy);
        auto effective =
            (policy->currentIndex()
                 ? parse_density_policy(policy->currentText().toStdString())
                 : training_preset(kind).density_policy);
        bool maps = uses_maps(effective);
        sampling->setEnabled(mip->isEnabled() && kind == TrainingPreset::Mcmc &&
                             effective == DensityPolicy::Mcmc);
        abs_gradient->setEnabled(mip->isEnabled() && !maps);
        noise->setEnabled(mip->isEnabled() && maps);
        seed->setEnabled(mip->isEnabled());
        benchmark->setEnabled(total->isEnabled());
        cap->setEnabled(mip->isEnabled());
        start->setEnabled(!scene->text().trimmed().isEmpty() &&
                          !images->text().trimmed().isEmpty() &&
                          !output->text().trimmed().isEmpty());
    };
    for (auto* edit : {scene, images, output, checkpoint})
        connect(edit, &QLineEdit::textChanged, &dialog, validate);
    connect(preset, &QComboBox::currentIndexChanged, &dialog, validate);
    connect(policy, &QComboBox::currentIndexChanged, &dialog, validate);
    validate();
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    form->addRow(buttons);
    dialog.resize(560, dialog.sizeHint().height());
    if (dialog.exec() == QDialog::Accepted) {
        try {
            ColmapTrainingConfig config{
                scene->text().trimmed().toStdString(),
                images->text().trimmed().toStdString(),
                output->text().trimmed().toStdString(),
                checkpoint->text().trimmed().toStdString(),
                static_cast<uint64_t>(steps->value())};
            config.refine_mib = memory->value();
            if (config.checkpoint.empty()) {
                config.seed = seed->value();
                config.benchmark =
                    benchmark->isEnabled() && benchmark->isChecked();
                config.mip_variance = static_cast<float>(mip->value());
                config.stop_the_pop_binning = balanced->isChecked();
                if (const int mode = sh_mode->currentIndex()) {
                    config.compact_sh = mode >= 2;
                    config.sparse_sh = mode == 3 || mode == 5;
                    config.compact_adam = mode >= 4;
                }
                config.smooth_3d = smooth->isChecked();
                config.losses = losses->text().trimmed().toStdString();
                config.preset = preset->currentText().toStdString();
                if (total->isEnabled())
                    config.total_steps = static_cast<uint64_t>(total->value());
                if (policy->currentIndex())
                    config.density_policy = policy->currentText().toStdString();
                config.abs_gradient =
                    abs_gradient->isEnabled() && abs_gradient->isChecked();
                if (sampling->isEnabled())
                    config.mcmc_sampling =
                        sampling->currentText().toStdString();
                if (noise->isEnabled() && noise->currentIndex())
                    config.position_noise = noise->currentIndex() == 1;
                if (cap->value()) config.max_gaussians = cap->value();
            }
            launch(std::move(config), static_cast<uint64_t>(interval->value()));
        } catch (const std::exception& error) {
            QMessageBox::warning(
                this, tr("Training"), QString::fromUtf8(error.what()));
        }
    }
}

QString TrainingPanel::launch(ColmapTrainingConfig config,
                              uint64_t publish_every) {
    if (active()) throw std::runtime_error("Training is already active");
    resolve_training(config, 1);
    if (!std::isfinite(config.mip_variance) || config.mip_variance < 0 ||
        (!config.checkpoint.empty() &&
         (config.mip_variance != 0 || config.smooth_3d ||
          config.stop_the_pop_binning.has_value())))
        throw std::invalid_argument(
            "Use nonnegative Mip variance for new training. Resume restores "
            "raster settings from checkpoint.");
    if (config.scene.empty() || config.images.empty() ||
        config.output.empty() || !config.steps || !publish_every)
        throw std::invalid_argument(
            "Training requires scene, image and output paths and positive "
            "iteration and publication counts");
    config.scene = std::filesystem::absolute(config.scene);
    config.images = std::filesystem::absolute(config.images);
    config.output = std::filesystem::absolute(config.output);
    if (!config.checkpoint.empty())
        config.checkpoint = std::filesystem::absolute(config.checkpoint);
    config.device = zt::Device(zt::kCUDA, cuda_ordinal_);
    auto& exchange = viewport_.begin_training(cuda_ordinal_);
    session_ =
        std::make_unique<TrainingSession>(config, publish_every, exchange);
    task_ = {};
    task_.id = QStringLiteral("training-%1").arg(++next_task_id_);
    show();
    raise();
    artifacts_->clear();
    for (auto* label :
         {training_iteration_, model_iteration_, loss_, gaussians_, density_})
        label->setText(tr("—"));
    config_ = std::move(config);
    publish_every_ = publish_every;
    set_status(tr("Loading scene…"));
    stop_->setEnabled(true);
    if (busy_changed) busy_changed(true);
    timer_->start();
    return task_.id;
}

TrainingTask TrainingPanel::task(const QString& id) {
    if (!id.isEmpty() && id != task_.id) {
        const auto it = finished_.constFind(id);
        if (it == finished_.cend())
            throw std::invalid_argument("Unknown training task ID");
        return it.value();
    }
    const auto current = snapshot();
    const auto phase = current.progress.phase;
    if (session_ &&
        (phase == TrainingPhase::Stopped || phase == TrainingPhase::Failed ||
         (phase == TrainingPhase::Complete && !current.waiting_for_preview))) {
        // Report a terminal task only once the worker has been joined and
        // the panel has released its scene and training commands.
        tick();
        return task_;
    }
    return current;
}

TrainingTask TrainingPanel::snapshot() const {
    auto result = task_;
    if (!session_) return result;
    result.progress = session_->progress();
    result.displayed_iteration = viewport_.displayed_iteration();
    const auto phase = result.progress.phase;
    result.can_stop =
        !result.stopping &&
        (phase == TrainingPhase::Loading || phase == TrainingPhase::Running ||
         phase == TrainingPhase::PublishingFinal);
    if (phase == TrainingPhase::Complete) {
        result.model_path =
            QString::fromStdString((config_.output / "model.ply").string());
        result.checkpoint_path =
            QString::fromStdString((config_.output / "training.ckpt").string());
        result.waiting_for_preview =
            result.displayed_iteration != result.progress.target;
    }
    return result;
}

TrainingTask TrainingPanel::stop(const QString& id) {
    const auto current = task(id);
    if (!current.can_stop || !session_->stop()) return task(id);
    task_.stopping = true;
    stop_->setEnabled(false);
    set_status(tr("Stopping…"));
    return task(id);
}

void TrainingPanel::show_static_model() { model_iteration_->setText(tr("—")); }

void TrainingPanel::shutdown() {
    timer_->stop();
    session_.reset();
}

void TrainingPanel::tick() {
    if (!session_) return;
    try {
        if (auto scene = session_->take_scene(); scene && scene_ready)
            scene_ready(std::move(*scene));
        viewport_.poll_training();
        const auto current = snapshot();
        const auto& progress = current.progress;
        const auto& displayed = current.displayed_iteration;
        stop_->setEnabled(current.can_stop);
        if (progress.target) {
            training_iteration_->setText(
                tr("%1 / %2").arg(progress.iteration).arg(progress.target));
            gaussians_->setText(QString::number(progress.gaussians));
        }
        if (displayed) model_iteration_->setText(QString::number(*displayed));
        if (progress.loss) {
            loss_->setText(QString::number(*progress.loss, 'g', 5));
            QString details = tr("Photometric %1, gain %2")
                                  .arg(progress.photometric)
                                  .arg(progress.gain);
            for (auto f : loss_fields)
                if (progress.weights.*f.value > 0 &&
                    f.value != &LossWeights::scale_decay)
                    details += QString("\n%1 %2").arg(f.name).arg(
                        progress.terms.*f.value);
            loss_->setToolTip(details);
            density_->setText(tr("%1 / %2 / %3 / %4")
                                  .arg(progress.cloned)
                                  .arg(progress.split)
                                  .arg(progress.pruned)
                                  .arg(progress.relocated));
            density_->setToolTip(tr("Candidates %1, exchanged %2, refilled %3, "
                                    "appended %4, retired %5")
                                     .arg(progress.candidates)
                                     .arg(progress.exchanged)
                                     .arg(progress.refilled)
                                     .arg(progress.appended)
                                     .arg(progress.retired));
            if (progress.memory.row_bytes)
                density_->setToolTip(
                    density_->toolTip() +
                    tr("\nLast Refine: appended %1 of %2, limit %3, capacity "
                       "%4")
                        .arg(progress.last_appended)
                        .arg(progress.memory.requested)
                        .arg(QString::fromLatin1(progress.memory.limit))
                        .arg(progress.memory.capacity));
            if (progress.igs_target)
                density_->setToolTip(
                    density_->toolTip() +
                    tr("\nIGS+ target %1, recovery %2, edge fallback %3, "
                       "uniform fallback %4")
                        .arg(progress.igs_target)
                        .arg(progress.igs_recovery ? tr("yes") : tr("no"))
                        .arg(progress.edge_fallback)
                        .arg(progress.uniform_fallback));
        }
        switch (progress.phase) {
            case TrainingPhase::Loading:
                break;
            case TrainingPhase::Running:
                if (!current.stopping) set_status(tr("Training"));
                break;
            case TrainingPhase::PublishingFinal:
                if (!current.stopping)
                    set_status(tr("Publishing final model…"));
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
                if (!current.waiting_for_preview) {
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
                    finish(current);
                } else {
                    set_status(tr("Saved · waiting for final preview"));
                }
                break;
            }
            case TrainingPhase::Stopped:
                set_status(tr("Stopped"));
                finish(current);
                break;
            case TrainingPhase::Failed:
                set_status(QString::fromStdString(progress.error));
                qWarning().noquote() << state_->text();
                finish(current);
                break;
        }
    } catch (const std::exception& error) {
        fail(QString::fromUtf8(error.what()));
    }
}

void TrainingPanel::fail(const QString& error) {
    auto failed = snapshot();
    failed.progress.phase = TrainingPhase::Failed;
    failed.progress.error = error.toStdString();
    failed.can_stop = failed.waiting_for_preview = false;
    set_status(error);
    qWarning().noquote() << error;
    finish(std::move(failed));
}

void TrainingPanel::finish(TrainingTask task) {
    timer_->stop();
    task_ = std::move(task);
    finished_[task_.id] = task_;
    session_.reset();
    stop_->setEnabled(false);
    if (busy_changed) busy_changed(false);
}

void TrainingPanel::set_status(const QString& text) { state_->setText(text); }

}  // namespace zsplat::viewer
