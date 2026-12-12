#pragma once

#include <memory>
#include <QDockWidget>
#include <QMap>

#include "TrainingSession.h"

class QLabel;
class QPushButton;
class QTimer;

namespace zsplat::viewer {

class Viewport;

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

class TrainingPanel final : public QDockWidget {
public:
    TrainingPanel(Viewport& viewport, int cuda_ordinal, QWidget* parent);
    ~TrainingPanel() override;

    void configure();
    QString launch(ColmapTrainingConfig config, uint64_t publish_every = 10);
    TrainingTask task(const QString& id = {});
    TrainingTask stop(const QString& id = {});
    void shutdown();
    void show_static_model();
    bool active() const { return session_ != nullptr; }
    const std::filesystem::path& scene_path() const { return config_.scene; }

    std::function<void(TrainingScene)> scene_ready;
    std::function<void(bool)> busy_changed;

private:
    TrainingTask snapshot() const;
    void tick();
    void finish(TrainingTask task);
    void fail(const QString& error);
    void set_status(const QString& text);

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
    QLabel* artifacts_;
    QPushButton* stop_;
    QTimer* timer_;
    TrainingTask task_;
    QMap<QString, TrainingTask> finished_;
    uint64_t next_task_id_ = 0;
};

}  // namespace zsplat::viewer
