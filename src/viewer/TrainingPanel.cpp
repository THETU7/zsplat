#include "TrainingPanel.h"

#include <algorithm>
#include <cmath>
#include <QCheckBox>
#include <QComboBox>
#include <QDebug>
#include <QDesktopServices>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollArea>
#include <QSpinBox>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "LossChart.h"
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
    auto* browse = new QPushButton(QObject::tr("…"), row);
    browse->setFixedSize(30, 26);
    browse->setToolTip(QObject::tr("Browse for %1").arg(label));
    edit->setPlaceholderText(checkpoint ? QObject::tr("Optional")
                                        : QObject::tr("Choose folder"));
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
      artifacts_(new QPushButton(tr("Open output folder"))),
      settings_(new QWidget),
      progress_(new QProgressBar),
      chart_(new LossChart),
      start_(new QPushButton(tr("▶   Start training"))),
      stop_(new QPushButton(tr("Stop training"))),
      timer_(new QTimer(this)) {
    setFeatures(QDockWidget::DockWidgetClosable);
    auto* title = new QLabel(tr("Training"));
    title->setObjectName("title");
    setTitleBarWidget(title);
    setMinimumWidth(368);
    auto* content = new QWidget(this);
    auto* layout = new QVBoxLayout(content);
    layout->setContentsMargins(10, 8, 10, 10);
    auto* scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    auto* groups = new QVBoxLayout(settings_);
    groups->setContentsMargins(0, 0, 5, 0);
    groups->setSpacing(3);
    build_form(groups);
    groups->addStretch();
    scroll->setWidget(settings_);
    layout->addWidget(scroll, 1);
    start_->setObjectName("start");

    stop_->setObjectName("stop");
    stop_->hide();
    layout->addWidget(start_);
    layout->addWidget(stop_);
    auto* status = new QHBoxLayout;
    status->addWidget(state_, 1);
    status->addWidget(training_iteration_);
    layout->addLayout(status);
    progress_->setRange(0, 1000);
    progress_->setValue(0);
    progress_->setTextVisible(false);
    progress_->setFixedHeight(6);
    layout->addWidget(progress_);
    auto* metrics = new QHBoxLayout;
    for (auto pair : {std::make_pair(tr("Loss"), loss_),
                      {tr("Gaussians"), gaussians_},
                      {tr("Displayed step"), model_iteration_}}) {
        auto* column = new QVBoxLayout;
        column->setSpacing(2);
        column->addWidget(new QLabel(pair.first));
        pair.second->setObjectName("metric");
        pair.second->setText(tr("—"));
        column->addWidget(pair.second);
        metrics->addLayout(column, 1);
    }
    layout->addLayout(metrics);
    layout->addWidget(chart_);
    layout->addWidget(density_);
    density_->hide();
    state_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    state_->setTextFormat(Qt::PlainText);
    connect(artifacts_, &QPushButton::clicked, this, [this] {
        try {
            open_output();
        } catch (const std::exception& error) {
            QMessageBox::warning(
                this, tr("Output"), QString::fromUtf8(error.what()));
        }
    });
    layout->addWidget(artifacts_);
    artifacts_->hide();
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

void TrainingPanel::populate_menu(QMenu* menu) {
    auto* start =
        menu->addAction(tr("Start training"), start_, &QPushButton::click);
    auto* stop =
        menu->addAction(tr("Stop training"), stop_, &QPushButton::click);
    connect(menu, &QMenu::aboutToShow, this, [this, start, stop] {
        start->setEnabled(start_->isEnabled());
        stop->setEnabled(stop_->isEnabled());
    });
}

QJsonObject TrainingPanel::open_output(const QString& id) {
    const auto current = task(id);
    if (current.model_path.isEmpty() || current.waiting_for_preview)
        throw std::invalid_argument("Training output is not ready");
    const auto path = QFileInfo(current.model_path).absolutePath();
    if (!QDesktopServices::openUrl(QUrl::fromLocalFile(path)))
        throw std::runtime_error("Could not open the output directory");
    return {{"task_id", current.id}, {"output_path", path}};
}

QJsonObject TrainingPanel::panel_state() const {
    QJsonObject sections;
    for (auto it = sections_.cbegin(); it != sections_.cend(); ++it)
        sections.insert(it.key(), it.value()->isChecked());
    return {{"visible", isVisible()}, {"sections", sections}};
}

QJsonObject TrainingPanel::set_panel(const QString& section, bool visible) {
    if (section.isEmpty())
        setVisible(visible);
    else if (auto* button = sections_.value(section))
        button->setChecked(visible);
    else
        throw std::invalid_argument("Unknown training section");
    return panel_state();
}

QJsonObject TrainingPanel::loss_history() const {
    return {{"task_id", task_.id}, {"samples", chart_->samples()}};
}

void TrainingPanel::build_form(QVBoxLayout* layout) {
    auto section = [this, layout](const QString& id,
                                  const QString& label,
                                  bool open = false) {
        auto* button = new QPushButton;
        sections_.insert(id, button);
        button->setObjectName("section");
        button->setCheckable(true);
        auto* body = new QWidget;
        forms_.append(body);
        auto* fields = new QFormLayout(body);
        fields->setContentsMargins(6, 5, 4, 7);
        fields->setVerticalSpacing(4);
        fields->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        layout->addWidget(button);
        layout->addWidget(body);
        auto expand = [body, button, label](bool expanded) {
            button->setText(
                (expanded ? QStringLiteral("▾    ") : QStringLiteral("▸    ")) +
                label);
            body->setVisible(expanded);
        };
        connect(button, &QPushButton::toggled, body, expand);
        button->setChecked(open);
        expand(open);
        return fields;
    };
    auto* form = section("dataset", tr("Dataset"), true);
    auto* basic = section("training", tr("Training settings"), true);
    auto* density = section("density", tr("Densification"));
    auto* loss = section("loss", tr("Loss && regularization"));
    auto* render = section("rendering", tr("Rendering"));
    auto* advanced = section("advanced", tr("Advanced"));
    auto* scene = path_field(*form, tr("Scene"), config_.scene);
    auto* images = path_field(*form, tr("Images"), config_.images);
    auto* output = path_field(*form, tr("Output"), config_.output);
    auto* checkpoint =
        path_field(*form, tr("Checkpoint"), config_.checkpoint, true);
    auto* steps = new QSpinBox(settings_);
    steps->setRange(1, 1000000000);
    basic->addRow(tr("Run steps"), steps);
    auto* mip = new QDoubleSpinBox(settings_);
    mip->setDecimals(6);
    mip->setRange(0, 1e6);
    mip->setSingleStep(0.1);
    render->addRow(tr("Mip variance (px²)"), mip);
    auto* balanced = new QCheckBox(settings_);
    render->addRow(tr("StopThePop binning"), balanced);
    auto* sh_mode = new QComboBox(settings_);
    sh_mode->addItems({tr("Preset default"),
                       tr("FP32"),
                       tr("FP16 + BF16 Adam"),
                       tr("FP16 + BF16 Adam, sparse"),
                       tr("FP16 + compact Adam"),
                       tr("FP16 + compact Adam, sparse")});

    basic->addRow(tr("Higher SH"), sh_mode);
    auto* smooth = new QCheckBox(settings_);
    render->addRow(tr("3D smoothing"), smooth);
    auto* preset = new QComboBox(settings_);
    for (auto name : preset_names) preset->addItem(QString::fromLatin1(name));

    auto* total = new QSpinBox(settings_);
    total->setRange(1, 2147483647);
    basic->addRow(tr("Plan steps"), total);
    auto* policy = new QComboBox(settings_);
    policy->addItem(tr("Preset default"));
    for (auto name : policy_names) policy->addItem(QString::fromLatin1(name));
    auto* losses =
        new QLineEdit(QString::fromStdString(config_.losses), settings_);
    losses->setPlaceholderText(tr("Off, or e.g. preset,depth=0,sh=0.001"));
    losses->setToolTip(
        tr("Optional preset followed by comma-separated name=weight overrides. "
           "Zero disables. Names: exposure, scale, scale_decay (0–1), "
           "gradient, fine, rank, depth, sh, dc, entropy, opacity."));
    loss->addRow(tr("Loss weights"), losses);
    auto* sampling = new QComboBox(settings_);
    sampling->addItems({"error", "opacity"});
    density->addRow(tr("MCMC sampling"), sampling);
    auto* noise = new QComboBox(settings_);
    noise->addItems({tr("Preset default"), tr("On"), tr("Off")});

    auto* seed = new QSpinBox(settings_);
    seed->setRange(0, 2147483647);
    advanced->addRow(tr("Training seed"), seed);
    auto* benchmark = new QCheckBox(settings_);
    advanced->addRow(tr("Benchmark"), benchmark);
    auto* cap = new QSpinBox(settings_);
    cap->setRange(0, 2147483647);
    cap->setSpecialValueText(tr("Preset default"));
    density->addRow(tr("Growth cap"), cap);
    auto* memory = new QSpinBox(settings_);
    memory->setRange(0, 2147483647);
    memory->setSpecialValueText(tr("Auto"));
    advanced->addRow(tr("Refine budget (MiB)"), memory);
    advanced->addRow(tr("Position noise"), noise);

    auto* abs_gradient = new QCheckBox(settings_);
    density->addRow(tr("AbsGS"), abs_gradient);
    auto* interval = new QSpinBox(settings_);
    interval->setRange(1, 1000000000);
    advanced->addRow(tr("Preview interval"), interval);
    basic->insertRow(0, tr("Preset"), preset);
    density->insertRow(0, tr("Density policy"), policy);
    benchmark->setToolTip(tr("Hold out every eighth view"));
    steps->setToolTip(tr("Additional iterations in this run"));
    total->setToolTip(tr("Full schedule length across runs"));
    interval->setToolTip(tr("Publish a preview every N iterations"));
    balanced->setToolTip(tr("Pixel-center culling and warp load balancing"));
    smooth->setToolTip(tr("Smooth using training cameras"));
    abs_gradient->setToolTip(tr("Absolute pixel gradients"));
    mip->setToolTip(tr("2D filter variance in pixels squared, zero disables"));
    validate_ = [=] {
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
        const bool resume = !checkpoint->text().trimmed().isEmpty();
        start_->setText(resume ? tr("▶   Resume training")
                               : tr("▶   Start training"));
        start_->setEnabled(!active() && !scene->text().trimmed().isEmpty() &&
                           !images->text().trimmed().isEmpty() &&
                           !output->text().trimmed().isEmpty());
        start_->setToolTip(
            start_->isEnabled()
                ? QString()
                : tr("Select scene, images and output folders to start"));
    };
    for (auto* edit : {scene, images, output, checkpoint})
        connect(edit, &QLineEdit::textChanged, settings_, validate_);
    connect(preset, &QComboBox::currentIndexChanged, settings_, validate_);
    connect(policy, &QComboBox::currentIndexChanged, settings_, validate_);
    sync_form_ = [=] {
        scene->setText(QString::fromStdString(config_.scene.string()));
        images->setText(QString::fromStdString(config_.images.string()));
        output->setText(QString::fromStdString(config_.output.string()));
        checkpoint->setText(
            QString::fromStdString(config_.checkpoint.string()));
        steps->setValue(static_cast<int>(std::min<uint64_t>(
            config_.steps ? config_.steps : 1000, 1000000000)));
        total->setValue(static_cast<int>(
            config_.total_steps ? config_.total_steps : 30000));
        preset->setCurrentText(QString::fromStdString(config_.preset));
        policy->setCurrentIndex(0);
        policy->setCurrentText(QString::fromStdString(config_.density_policy));
        sampling->setCurrentText(
            config_.mcmc_sampling.empty()
                ? "error"
                : QString::fromStdString(config_.mcmc_sampling));
        noise->setCurrentIndex(
            config_.position_noise ? (*config_.position_noise ? 1 : 2) : 0);
        sh_mode->setCurrentIndex(0);
        if (config_.compact_sh || config_.sparse_sh || config_.compact_adam) {
            const auto options = resolve_training(config_, 1);
            sh_mode->setCurrentIndex(
                options.compact_adam ? (options.sparse_sh ? 5 : 4)
                : options.compact_sh ? (options.sparse_sh ? 3 : 2)
                                     : 1);
        }
        losses->setText(QString::fromStdString(config_.losses));
        mip->setValue(config_.mip_variance);
        balanced->setChecked(config_.stop_the_pop_binning.value_or(
            RenderOptions{}.stop_the_pop_binning));
        smooth->setChecked(config_.smooth_3d);
        seed->setValue(static_cast<int>(config_.seed));
        benchmark->setChecked(config_.benchmark);
        cap->setValue(static_cast<int>(config_.max_gaussians.value_or(0)));
        memory->setValue(static_cast<int>(config_.refine_mib));
        abs_gradient->setChecked(config_.abs_gradient);
        interval->setValue(
            static_cast<int>(std::min<uint64_t>(publish_every_, 1000000000)));
        validate_();
    };
    sync_form_();
    connect(start_, &QPushButton::clicked, this, [=] {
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
    });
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
    artifacts_->hide();
    density_->hide();
    loss_->setToolTip({});
    chart_->reset();
    progress_->setValue(0);
    training_iteration_->clear();
    start_->hide();
    stop_->show();
    for (auto* label : {model_iteration_, loss_, gaussians_, density_})
        label->setText(tr("—"));
    config_ = std::move(config);
    publish_every_ = publish_every;
    sync_form_();
    for (auto* form : forms_) form->setEnabled(false);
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
            const auto remaining = progress.target - progress.iteration;
            const auto done =
                config_.steps - std::min(remaining, config_.steps);
            progress_->setValue(
                static_cast<int>(1000.0 * done / config_.steps));
            training_iteration_->setText(tr("%1 / %2    ·    %3%")
                                             .arg(progress.iteration)
                                             .arg(progress.target)
                                             .arg(progress_->value() / 10));
            gaussians_->setText(QString::number(progress.gaussians));
        }
        if (displayed) model_iteration_->setText(QString::number(*displayed));
        if (progress.loss) {
            chart_->append(progress.iteration, *progress.loss);
            density_->show();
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
            density_->setText(tr("Clone %1   Split %2   Prune %3   Move %4")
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
                artifacts_->setToolTip(current.model_path + "\n" +
                                       current.checkpoint_path);
                stop_->setEnabled(false);
                if (!current.waiting_for_preview) {
                    artifacts_->show();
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
                qWarning().noquote() << QString::fromStdString(progress.error);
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
    for (auto* form : forms_) form->setEnabled(true);
    stop_->hide();
    start_->show();
    validate_();
    if (busy_changed) busy_changed(false);
}

void TrainingPanel::set_status(const QString& text) {
    state_->setText(text);
    state_->setToolTip(text);
    if (status_changed)
        status_changed(training_iteration_->text().isEmpty()
                           ? text
                           : tr("%1    ·    %2    ·    %3 Gaussians")
                                 .arg(text,
                                      training_iteration_->text(),
                                      gaussians_->text()));
}

}  // namespace zsplat::viewer
