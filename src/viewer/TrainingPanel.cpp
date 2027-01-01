#include "TrainingPanel.h"

#include <algorithm>
#include <cmath>
#include <QCheckBox>
#include <QComboBox>
#include <QDebug>
#include <QDesktopServices>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QMenu>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollArea>
#include <QSettings>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "LossChart.h"
#include "Viewport.h"

namespace zsplat::viewer {
namespace {

QString dataset_key(const QString& output) {
    return "datasets/" +
           QString::fromLatin1(QDir(output).absolutePath().toUtf8().toHex());
}

QStringList linked_dataset(const QString& output) {
    return QSettings("zsplat", "viewer")
        .value(dataset_key(output))
        .toStringList();
}

void remember_dataset(const QString& output,
                      const QString& scene,
                      const QString& images) {
    QSettings("zsplat", "viewer")
        .setValue(dataset_key(output),
                  QStringList{QDir(scene).absolutePath(),
                              QDir(images).absolutePath()});
}

// Show the resolved preset value until the user explicitly overrides it.
class ParameterEdit final : public QWidget {
public:
    ParameterEdit(QFormLayout& form,
                  const QString& label,
                  const QString& name,
                  const QString& help,
                  bool integer,
                  bool cap = false,
                  int minimum = 0) {
        auto* row = new QHBoxLayout(this);
        row->setSpacing(3);
        row->setContentsMargins(0, 0, 0, 0);
        box_ = new Number(this);
        box_->setObjectName(name);
        box_->setDecimals(integer ? 0 : 12);
        box_->setRange(cap ? 1 : minimum, 2147483647);
        box_->setKeyboardTracking(false);
        box_->setGroupSeparatorShown(cap);
        box_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
        box_->setMinimumWidth(106);
        box_->setLocale(QLocale(QLocale::English, QLocale::UnitedStates));
        reset_ = new QPushButton(tr("↶"), this);
        reset_->setFixedSize(28, 26);
        reset_->setToolTip(tr("Restore preset value"));
        reset_->setEnabled(false);
        row->addWidget(box_, 1);
        row->addWidget(reset_);
        setToolTip(help);
        form.addRow(label, this);
        connect(
            box_, &QDoubleSpinBox::valueChanged, this, [this](double value) {
                override_ = value;
                reset_->setEnabled(true);
                if (changed) changed();
            });
        connect(reset_, &QPushButton::clicked, this, [this] {
            override_.reset();
            reset_->setEnabled(false);
            if (changed) changed();
        });
    }
    std::function<void()> changed;
    std::optional<double> value() const { return override_; }
    void load(std::optional<double> value) {
        override_ = value;
        reset_->setEnabled(value.has_value());
    }
    void refresh(double fallback, bool enabled, bool restored = false) {
        setEnabled(enabled);
        QSignalBlocker block(box_);
        // Avoid displaying binary float tails on preset values.
        if (box_->decimals() && fallback > 0)
            fallback = QString::number(fallback, 'g', 7).toDouble();
        box_->setValue(restored ? fallback : override_.value_or(fallback));
        box_->setSingleStep(
            box_->isGroupSeparatorShown() ? 100000
            : box_->decimals() == 0       ? 1
            : fallback > 0 ? std::pow(10., std::floor(std::log10(fallback)) - 1)
                           : 0.001);
    }
    double displayed() const { return box_->value(); }

private:
    class Number final : public QDoubleSpinBox {
    public:
        using QDoubleSpinBox::QDoubleSpinBox;
        QString textFromValue(double v) const override {
            if (!decimals()) return QDoubleSpinBox::textFromValue(v);
            auto text = QString::number(v, 'f', decimals());
            while (text.endsWith('0')) text.chop(1);
            if (text.endsWith('.')) text.chop(1);
            return text;
        }
    };
    Number* box_;
    QPushButton* reset_;
    std::optional<double> override_;
};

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
    : QWidget(parent),
      viewport_(viewport),
      cuda_ordinal_(cuda_ordinal),
      state_(new QLabel),
      training_iteration_(new QLabel),
      model_iteration_(new QLabel),
      loss_(new QLabel),
      gaussians_(new QLabel),
      density_(new QLabel),
      evaluation_(new QLabel),
      artifacts_(new QPushButton(tr("Open output folder"))),
      settings_(new QWidget),
      progress_(new QProgressBar),
      chart_(new LossChart),
      start_(new QPushButton(tr("▶   Start training"))),
      stop_(new QPushButton(tr("Stop training"))),
      timer_(new QTimer(this)) {
    auto* layout = new QVBoxLayout(this);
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
    monitor_ = new QWidget;
    auto* monitoring = new QVBoxLayout(monitor_);
    monitoring->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(monitor_);
    monitor_->hide();
    monitoring->addWidget(progress_);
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
    monitoring->addLayout(metrics);
    monitoring->addWidget(evaluation_);
    evaluation_->hide();
    monitoring->addWidget(chart_);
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

QJsonObject TrainingPanel::set_parameters(const QJsonObject& args) {
    if (active()) throw std::runtime_error("Training is active");
    edit_parameters_(args);
    return panel_state();
}

QJsonObject TrainingPanel::link_dataset(const QString& output,
                                        const QString& scene,
                                        const QString& images) {
    if (active()) throw std::runtime_error("Training is active");
    if (output.isEmpty() || scene.isEmpty() || images.isEmpty() ||
        !QFileInfo(QDir(output).filePath("model.ply")).isFile() ||
        !QFileInfo(QDir(scene).filePath("sparse/0")).isDir() ||
        !QFileInfo(images).isDir())
        throw std::invalid_argument(
            "Select a scene with sparse/0, an images folder and an existing "
            "output with model.ply");
    remember_dataset(output, scene, images);
    fill_dataset_({}, QDir(output).absolutePath());
    return panel_state();
}

QJsonObject TrainingPanel::panel_state() const {
    QJsonObject sections;
    for (auto it = sections_.cbegin(); it != sections_.cend(); ++it)
        sections.insert(it.key(), it.value()->isChecked());
    return {{"visible", isVisible()},
            {"sections", sections},
            {"dataset", dataset_state_()},
            {"parameters", parameter_state_()}};
}

QJsonObject TrainingPanel::set_panel(const QString& section, bool visible) {
    if (section.isEmpty())
        show_panel(visible);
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
    auto* basic = section("training", tr("Training settings"), true);
    auto* form = section("dataset", tr("Dataset"), true);
    auto* schedule = section("schedule", tr("Refinement schedule"));
    auto* density = section("density", tr("Densification && pruning"));
    auto* rates = section("rates", tr("Learning rates"));
    auto* init = section("initialization", tr("Initialization"));
    auto* loss = section("loss", tr("Loss && regularization"));
    auto* render = section("rendering", tr("Rendering"));
    auto* advanced = section("advanced", tr("Advanced"));
    auto* cap = new ParameterEdit(
        *basic,
        tr("Max Gaussians"),
        "max_gaussians",
        tr("Growth ceiling. Larger initial point clouds are not truncated."),
        true,
        true);
    auto* scene = path_field(*form, tr("Scene"), config_.scene);
    auto* images = path_field(*form, tr("Images"), config_.images);
    auto* output = path_field(*form, tr("Output"), config_.output);
    auto* checkpoint =
        path_field(*form, tr("Checkpoint"), config_.checkpoint, true);
    auto* link = new QPushButton(tr("Link dataset"), settings_);
    link->setToolTip(
        tr("Remember Scene and Images on this computer for an existing output "
           "folder containing model.ply."));
    form->addRow(link);
    connect(link, &QPushButton::clicked, this, [=] {
        try {
            link_dataset(output->text().trimmed(),
                         scene->text().trimmed(),
                         images->text().trimmed());
            set_status(tr("Dataset linked"));
        } catch (const std::exception& e) {
            QMessageBox::warning(
                this, tr("Dataset"), QString::fromUtf8(e.what()));
        }
    });
    auto* steps = new ParameterEdit(
        *basic,
        tr("Run steps"),
        "steps",
        tr("Additional iterations. Reset to the full plan for new training, "
           "or 1,000 additional steps for a checkpoint."),
        true,
        false,
        1);
    steps->changed = [this] { validate_(); };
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

    advanced->addRow(tr("Higher SH"), sh_mode);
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
    losses->setPlaceholderText(tr("Automatic, or e.g. log_radius=0.0001"));
    losses->setToolTip(
        tr("Optional preset followed by comma-separated name=weight overrides. "
           "Zero disables. Names: exposure, scale, scale_decay (0–1), "
           "gradient, fine, rank, depth, sh, dc, entropy, opacity, log_scale "
           "(per axis), log_radius (RMS radius). Only one log weight may be "
           "positive. MRNF chooses log_radius (0–0.0001) unless preset, "
           "scale or either log weight is set."));
    auto* exposure = new QComboBox(settings_);
    exposure->setObjectName("exposure_mode");
    exposure->addItem(tr("Off"), "off");
    exposure->addItem(tr("Simple"), "simple");
    exposure->addItem(tr("PPISP"), "ppisp");
    exposure->addItem(tr("Exposure Correction"), "exposure_correction");
    exposure->setSizeAdjustPolicy(
        QComboBox::AdjustToMinimumContentsLengthWithIcon);
    exposure->setToolTip(tr(
        "Simple learns one gain per image. PPISP also learns color, lens "
        "shading and response. Exposure Correction replaces the response curve "
        "with a local residual grid. Preview and PLY stay uncorrected."));
    loss->addRow(tr("Exposure"), exposure);
    auto* grid = new QSpinBox(settings_);
    grid->setObjectName("grid_start");
    grid->setRange(1, 2147483647);
    grid->setValue(1000);
    grid->setToolTip(
        tr("First step with the 16 × 16 × 8 residual grid. For shorter runs, "
           "choose a step within the plan."));
    loss->addRow(tr("Grid start"), grid);
    auto* weight = new QDoubleSpinBox(settings_);
    weight->setDecimals(9);
    weight->setRange(0, 1e9);
    weight->setSingleStep(.001);
    weight->setSpecialValueText(tr("Off"));
    weight->setKeyboardTracking(false);
    weight->setToolTip(
        tr("Regularization of per-image log gain. Zero disables exposure "
           "optimization."));
    loss->addRow(tr("Simple weight"), weight);
    loss->addRow(tr("Loss weights"), losses);
    auto set_exposure = [=](double value) {
        auto spec = losses->text().trimmed();
        auto fields = spec.isEmpty() ? QStringList{} : spec.split(',');
        fields.removeIf(
            [](const QString& item) { return item.startsWith("exposure="); });
        if (value > 0 || (fields.contains("preset") &&
                          exposure->currentData().toString() == "off"))
            fields << "exposure=" + QString::number(value, 'g', 7);
        losses->setText(fields.join(','));
    };
    auto mode_name = [=] { return exposure->currentData().toString(); };
    auto advanced_mode = [=] {
        return mode_name() == "ppisp" || mode_name() == "exposure_correction";
    };
    auto display_exposure = [=](const QString& mode, double value) {
        const QSignalBlocker block(weight);
        exposure->setCurrentIndex(exposure->findData(mode));
        weight->setValue(value);
        weight->setVisible(mode == "simple");
        loss->labelForField(weight)->setVisible(mode == "simple");
        grid->setVisible(mode == "exposure_correction");
        loss->labelForField(grid)->setVisible(mode == "exposure_correction");
    };
    connect(exposure, &QComboBox::activated, settings_, [=] {
        if (mode_name() == "simple")
            set_exposure(weight->value() > 0 ? weight->value() : .001);
        else
            set_exposure(0);
        validate_();
    });
    connect(weight, &QDoubleSpinBox::valueChanged, settings_, set_exposure);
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

    total->setToolTip(tr("Full schedule length across runs"));
    interval->setToolTip(tr("Publish a preview every N iterations"));
    balanced->setToolTip(tr("Pixel-center culling and warp load balancing"));
    smooth->setToolTip(tr("Smooth using training cameras"));
    abs_gradient->setToolTip(tr("Absolute pixel gradients"));
    mip->setToolTip(tr("2D filter variance in pixels squared, zero disables"));
    const std::map<ParameterGroup, QFormLayout*> groups{
        {ParameterGroup::Schedule, schedule},
        {ParameterGroup::Density, density},
        {ParameterGroup::Rates, rates},
        {ParameterGroup::Initialization, init},
        {ParameterGroup::Loss, loss}};
    std::array<ParameterEdit*, std::size(training_parameters)> edits{};
    for (size_t i = 0; i < edits.size(); ++i) {
        const auto& field = training_parameters[i];
        edits[i] = new ParameterEdit(
            *groups.at(field.group),
            tr(field.label),
            field.name,
            tr(field.help) + (field.scheduled_only
                                  ? tr(" Select a non-legacy preset.")
                                  : QString()),
            field.integer());
    }
    dataset_state_ = [=] {
        return QJsonObject{{"scene_path", scene->text()},
                           {"images_path", images->text()},
                           {"output_path", output->text()},
                           {"checkpoint_path", checkpoint->text()}};
    };
    fill_dataset_ = [=](const QString& root, const QString& model_dir) {
        if (!model_dir.isEmpty()) {
            const auto file = QDir(model_dir).filePath("training.ckpt");
            checkpoint->setText(QFileInfo(file).isFile() ? file : QString());
            output->setText(model_dir);
            const auto paths = linked_dataset(model_dir);
            if (paths.size() == 2) {
                scene->setText(paths[0]);
                images->setText(paths[1]);
            } else {
                scene->clear();
                images->clear();
            }
            return;
        }
        if (root == scene->text() && !images->text().isEmpty()) return;
        if (!scene->text().isEmpty() && root != scene->text()) {
            checkpoint->clear();
            output->clear();
        }
        scene->setText(root);
        const QDir dir(root);
        auto candidates = dir.entryList({"images", "images_*"}, QDir::Dirs);
        const auto folder = candidates.contains("images") ? QString("images")
                            : candidates.size() == 1      ? candidates.first()
                                                          : QString();
        images->setText(folder.isEmpty() ? QString() : dir.filePath(folder));
    };
    parameter_state_ = [=] {
        QJsonObject result{
            {"max_gaussians", cap->displayed()},
            {"steps", steps->displayed()},
            {"losses", losses->text().trimmed()},
            {"exposure", weight->value()},
            {"exposure_mode", mode_name()},
            {"grid_start", grid->value()},
            {"preset", preset->currentText()},
            {"total_steps",
             preset->currentText() == "legacy" ? 0 : total->value()}};
        for (size_t i = 0; i < edits.size(); ++i)
            result[training_parameters[i].name] = edits[i]->displayed();
        return result;
    };
    restored_ = [=](const TrainingProgress& progress) {
        cap->refresh(progress.max_gaussians, false, true);
        display_exposure(QString::fromStdString(progress.exposure_mode),
                         progress.weights.exposure);
        grid->setValue(static_cast<int>(progress.grid_start));
        for (size_t i = 0; i < edits.size(); ++i)
            edits[i]->refresh(progress.parameters[i], false, true);
        const QSignalBlocker preset_block(preset), total_block(total);
        preset->setCurrentText(QString::fromStdString(progress.preset));
        if (progress.total_steps)
            total->setValue(static_cast<int>(progress.total_steps));
    };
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
        const bool resume = !checkpoint->text().trimmed().isEmpty();
        steps->refresh(resume                           ? 1000
                       : kind == TrainingPreset::Legacy ? 30000
                                                        : total->value(),
                       true);
        exposure->setEnabled(!resume);
        weight->setEnabled(!resume);
        grid->setEnabled(!resume);
        if (!resume || !restored_shown_) {
            TrainingOptions options;
            options.preset = kind;
            options.total_steps =
                kind == TrainingPreset::Legacy ? 0 : total->value();
            try {
                configure_losses(options,
                                 losses->text().trimmed().toStdString());
                if (advanced_mode())
                    configure_exposure(options, mode_name().toStdString(), {});
                display_exposure(exposure_name(options), options.exposure);
            } catch (const std::invalid_argument&) {
                exposure->setEnabled(false);
                weight->setEnabled(false);
            }
        }
        const auto defaults =
            training_preset(kind,
                            1,
                            kind == TrainingPreset::Legacy
                                ? 0
                                : static_cast<uint64_t>(total->value()),
                            static_cast<int64_t>(cap->value().value_or(0)));
        if (!resume || !restored_shown_) {
            cap->refresh(defaults.max_gaussians, !resume);
            for (size_t i = 0; i < edits.size(); ++i) {
                const auto& field = training_parameters[i];
                edits[i]->refresh(field.read(defaults),
                                  !resume && (!field.scheduled_only ||
                                              kind != TrainingPreset::Legacy));
            }
        }
        auto effective =
            (policy->currentIndex()
                 ? parse_density_policy(policy->currentText().toStdString())
                 : defaults.density_policy);
        bool maps = uses_maps(effective);
        sampling->setEnabled(mip->isEnabled() && kind == TrainingPreset::Mcmc &&
                             effective == DensityPolicy::Mcmc);
        abs_gradient->setEnabled(mip->isEnabled() && !maps);
        noise->setEnabled(mip->isEnabled() && maps);
        seed->setEnabled(mip->isEnabled());
        benchmark->setEnabled(total->isEnabled());

        link->setVisible(
            !output->text().isEmpty() &&
            QFileInfo(QDir(output->text()).filePath("model.ply")).isFile());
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
    cap->changed = validate_;
    for (auto* edit : edits) edit->changed = validate_;
    connect(losses, &QLineEdit::textChanged, settings_, validate_);
    connect(total, &QSpinBox::valueChanged, settings_, validate_);
    connect(
        checkpoint,
        &QLineEdit::textChanged,
        this,
        [this, steps, scene, images, output](const QString& file) {
            steps->load(std::nullopt);
            if (!active() && QFileInfo(file).fileName() == "training.ckpt") {
                const auto dir = QFileInfo(file).absolutePath();
                const auto paths = linked_dataset(dir);
                if (paths.size() == 2) {
                    scene->setText(paths[0]);
                    images->setText(paths[1]);
                    if (output->text().isEmpty()) output->setText(dir);
                }
            }
            restored_shown_ = false;
        });
    for (auto* edit : {scene, images, output, checkpoint})
        connect(edit, &QLineEdit::textChanged, settings_, validate_);
    connect(preset, &QComboBox::currentIndexChanged, settings_, validate_);
    connect(policy, &QComboBox::currentIndexChanged, settings_, validate_);
    edit_parameters_ = [=](const QJsonObject& args) {
        if (args.contains("checkpoint_path")) {
            if (args.size() != 1)
                throw std::invalid_argument(
                    "Set checkpoint_path separately from new training "
                    "parameters");
            checkpoint->setText(
                args.value("checkpoint_path").toString().trimmed());
            return;
        }
        if (!checkpoint->text().trimmed().isEmpty())
            throw std::invalid_argument(
                "Resume restores parameters from the checkpoint");
        const auto name = args.value("preset").toString(preset->currentText());
        const auto kind = parse_preset(name.toStdString());
        const auto length = args.value("total_steps").toInteger(total->value());
        if (length > 2147483647 ||
            (kind == TrainingPreset::Legacy && args.contains("total_steps")))
            throw std::invalid_argument("Invalid plan length for preset");
        const auto reset = args.value("reset").toString();
        bool known = reset.isEmpty() || reset == "steps" ||
                     reset == "grid_start" || reset == "all" ||
                     reset == "max_gaussians";
        const auto next = [&](const QString& key,
                              ParameterEdit* edit) -> std::optional<double> {
            if (args.contains(key)) return args.value(key).toDouble();
            if (reset == key || reset == "all") return std::nullopt;
            return edit->value();
        };
        const auto limit = next("max_gaussians", cap);
        if (limit && *limit > 2147483647)
            throw std::invalid_argument("Invalid Gaussian limit");
        auto options =
            training_preset(kind,
                            1,
                            kind == TrainingPreset::Legacy ? 0 : length,
                            static_cast<int64_t>(limit.value_or(0)));
        TrainingOverrides values;
        for (size_t i = 0; i < edits.size(); ++i) {
            const auto& field = training_parameters[i];
            if (reset == field.name) known = true;
            if (kind == TrainingPreset::Legacy && field.scheduled_only &&
                !args.contains(field.name))
                continue;
            if (auto value = next(field.name, edits[i]))
                values[field.name] = *value;
        }
        if (!known) throw std::invalid_argument("Unknown parameter to reset");
        const auto run = next("steps", steps);
        if (run && (*run < 1 || *run > 2147483647 ||
                    (options.total_steps && *run > options.total_steps)))
            throw std::invalid_argument("Invalid run length");
        const auto spec =
            args.value("losses").toString(losses->text()).trimmed();
        configure_losses(options, spec.toStdString());
        const auto mode =
            args.value("exposure_mode")
                .toString(advanced_mode() ? mode_name() : QString());
        std::optional<int64_t> start;
        if (args.contains("grid_start"))
            start = args.value("grid_start").toInteger();
        else if (mode == "exposure_correction" && reset != "grid_start" &&
                 reset != "all")
            start = grid->value();
        configure_exposure(options, mode.toStdString(), start);
        apply_training_parameters(options, values);
        steps->load(run);
        losses->setText(spec);
        grid->setValue(static_cast<int>(options.grid_start));
        display_exposure(exposure_name(options), options.exposure);
        if (args.contains("exposure_mode")) set_exposure(options.exposure);
        const QSignalBlocker preset_block(preset), total_block(total);
        preset->setCurrentText(name);
        total->setValue(static_cast<int>(length));
        cap->load(limit);
        for (size_t i = 0; i < edits.size(); ++i)
            edits[i]->load(next(training_parameters[i].name, edits[i]));
        validate_();
    };
    sync_form_ = [=] {
        scene->setText(QString::fromStdString(config_.scene.string()));
        images->setText(QString::fromStdString(config_.images.string()));
        output->setText(QString::fromStdString(config_.output.string()));
        checkpoint->setText(
            QString::fromStdString(config_.checkpoint.string()));
        steps->load(config_.steps ? std::optional<double>(config_.steps)
                                  : std::nullopt);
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
        auto resolved = resolve_training(config_, 1);
        grid->setValue(static_cast<int>(resolved.grid_start));
        display_exposure(exposure_name(resolved), resolved.exposure);
        if (!config_.exposure_mode.empty()) set_exposure(resolved.exposure);
        mip->setValue(config_.mip_variance);
        balanced->setChecked(config_.stop_the_pop_binning.value_or(
            RenderOptions{}.stop_the_pop_binning));
        smooth->setChecked(config_.smooth_3d);
        seed->setValue(static_cast<int>(config_.seed));
        benchmark->setChecked(config_.benchmark);
        cap->load(config_.max_gaussians);
        for (size_t i = 0; i < edits.size(); ++i) {
            const auto found =
                config_.parameters.find(training_parameters[i].name);
            if (found == config_.parameters.end())
                edits[i]->load(std::nullopt);
            else
                edits[i]->load(found->second);
        }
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
                static_cast<uint64_t>(steps->displayed())};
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
                config.exposure_mode = mode_name().toStdString();
                if (mode_name() == "exposure_correction")
                    config.grid_start = grid->value();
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
                if (auto limit = cap->value())
                    config.max_gaussians = static_cast<int64_t>(*limit);
                for (size_t i = 0; i < edits.size(); ++i) {
                    auto value = edits[i]->value();
                    if (value && edits[i]->isEnabled())
                        config.parameters[training_parameters[i].name] = *value;
                }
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
    show_viewport();
    auto& exchange = viewport_.begin_training(cuda_ordinal_);
    session_ =
        std::make_unique<TrainingSession>(config, publish_every, exchange);
    task_ = {};
    task_.id = QStringLiteral("training-%1").arg(++next_task_id_);
    show_panel(true);
    artifacts_->hide();
    density_->hide();
    evaluation_->hide();
    loss_->setToolTip({});
    monitor_->show();
    chart_->reset();
    progress_->setValue(0);
    training_iteration_->clear();
    start_->hide();
    stop_->show();
    for (auto* label : {model_iteration_, loss_, gaussians_, density_})
        label->setText(tr("—"));
    config_ = std::move(config);
    restored_shown_ = false;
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

void TrainingPanel::show_static_model(const QString& path) {
    model_iteration_->setText(tr("—"));
    const QFileInfo model(path);
    if (model.fileName() == "model.ply")
        fill_dataset_({}, model.absolutePath());
}
void TrainingPanel::show_dataset(const QString& sparse) {
    QDir dir(sparse);
    if (dir.dirName() == "0" && dir.cdUp() && dir.dirName() == "sparse" &&
        dir.cdUp())
        fill_dataset_(dir.absolutePath(), {});
}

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
            if (!config_.checkpoint.empty() && !restored_shown_) {
                restored_(progress);
                restored_shown_ = true;
            }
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
            gaussians_->setToolTip(
                tr("Growth ceiling: %1").arg(progress.max_gaussians));
        }
        if (displayed) model_iteration_->setText(QString::number(*displayed));
        if (progress.evaluation) {
            const auto& e = *progress.evaluation;
            auto scores = [](const QString& label, double psnr, double ssim) {
                return tr("%1   PSNR %2 dB   SSIM %3")
                    .arg(label)
                    .arg(psnr, 0, 'f', 2)
                    .arg(ssim, 0, 'f', 4);
            };
            evaluation_->setText(scores(
                e.corrected ? tr("Corrected") : tr("Raw"), e.psnr, e.ssim));
            auto details =
                tr("Step %1 · Held-out views %2").arg(e.iteration).arg(e.views);
            if (e.corrected) {
                details += "\n" + scores(tr("Raw"), e.raw_psnr, e.raw_ssim);
                details +=
                    tr("\nCorrected scores use RGB8 and complete SSIM "
                       "windows.\nRaw scores use float RGB and include "
                       "image borders.");
            }
            evaluation_->setToolTip(details);
            evaluation_->show();
        }
        if (progress.loss) {
            chart_->append(progress.iteration, *progress.loss);
            density_->show();
            loss_->setText(QString::number(*progress.loss, 'g', 5));
            QString details = tr("Photometric %1, gain %2")
                                  .arg(progress.photometric)
                                  .arg(progress.gain);
            for (auto f : loss_fields)
                if ((progress.weights.*f.value > 0 ||
                     progress.terms.*f.value != 0) &&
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
    if (task.progress.phase == TrainingPhase::Complete)
        remember_dataset(QFileInfo(task.model_path).absolutePath(),
                         QString::fromStdString(config_.scene.string()),
                         QString::fromStdString(config_.images.string()));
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
