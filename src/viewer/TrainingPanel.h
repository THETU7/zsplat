#pragma once

#include <memory>
#include <QJsonObject>
#include <QMap>
#include <QWidget>

#include "TrainingSession.h"

class QMenu;
class QProgressBar;
class QVBoxLayout;
class QLabel;
class QPushButton;
class QTimer;

namespace zsplat::viewer {

class Viewport;
class LossChart;

struct TrainingTask {
    QString id;
    TrainingProgress progress;
    std::optional<uint64_t> displayed_iteration;
    QString model_path;
    QString checkpoint_path;
    bool stopping = false;
    bool waiting_for_preview = false;
    bool can_stop = false;
};

class TrainingPanel final : public QWidget {
public:
    TrainingPanel(Viewport& viewport, int cuda_ordinal, QWidget* parent);
    ~TrainingPanel() override;

    std::function<void(bool)> show_panel;
    std::function<void()> show_viewport;
    void populate_menu(QMenu* menu);
    QJsonObject open_output(const QString& id = {});
    std::function<void()> status_changed;
    QString status_text() const;
    QJsonObject link_dataset(const QString& output,
                             const QString& scene,
                             const QString& images);
    QJsonObject panel_state() const;
    QJsonObject set_parameters(const QJsonObject& args);
    QJsonObject set_panel(const QString& section, bool visible);
    QJsonObject loss_history() const;
    QString launch(ColmapTrainingConfig config, uint64_t publish_every = 10);
    TrainingTask task(const QString& id = {});
    TrainingTask stop(const QString& id = {});
    void shutdown();
    void show_static_model(const QString& path);
    void show_dataset(const QString& sparse);
    bool active() const { return session_ != nullptr; }
    const std::filesystem::path& scene_path() const { return config_.scene; }

    std::function<void(TrainingScene)> scene_ready;
    std::function<void(bool)> busy_changed;

private:
    void build_form(QVBoxLayout* layout);
    TrainingTask snapshot() const;
    void tick();
    void finish(TrainingTask task);
    void fail(const QString& error);
    void set_status(const QString& source, bool error = false);
    void render_status();
    QString status_label() const;
    void render_metrics(const TrainingProgress& progress);
    QString status_source_;
    bool status_error_ = false;

    Viewport& viewport_;
    int cuda_ordinal_;
    ColmapTrainingConfig config_;
    uint64_t publish_every_ = 10;
    std::unique_ptr<TrainingSession> session_;
    QLabel* state_;
    QLabel* training_iteration_;
    QLabel* model_iteration_;
    QLabel* loss_;
    QLabel* gaussians_;
    QLabel* density_;
    QLabel* evaluation_;
    QPushButton* artifacts_;
    QMap<QString, QPushButton*> sections_;
    QList<QWidget*> forms_;
    std::function<void()> sync_form_;
    std::function<void(const QString&, const QString&)> fill_dataset_;
    std::function<QJsonObject()> dataset_state_;
    std::function<void()> validate_;
    std::function<QJsonObject()> parameter_state_;
    std::function<void(const QJsonObject&)> edit_parameters_;
    QWidget* monitor_;
    std::function<void(const TrainingProgress&)> restored_;
    bool restored_shown_ = false;
    QWidget* settings_;
    QProgressBar* progress_;
    LossChart* chart_;
    QPushButton* start_;
    QPushButton* stop_;
    QTimer* timer_;
    TrainingTask task_;
    QMap<QString, TrainingTask> finished_;
    uint64_t next_task_id_ = 0;
};

}  // namespace zsplat::viewer
