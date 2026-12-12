#pragma once

#include <memory>
#include <QDockWidget>

#include "TrainingSession.h"

class QLabel;
class QPushButton;
class QTimer;

namespace zsplat::viewer {

class Viewport;

class TrainingPanel final : public QDockWidget {
public:
    TrainingPanel(Viewport& viewport, int cuda_ordinal, QWidget* parent);
    ~TrainingPanel() override;

    void configure();
    void launch(ColmapTrainingConfig config, uint64_t publish_every = 10);
    void show_static_model();
    bool active() const { return session_ != nullptr; }

    std::function<void(TrainingScene)> scene_ready;
    std::function<void(bool)> busy_changed;

private:
    void tick();
    void finish();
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
    bool stopping_ = false;
};

}  // namespace zsplat::viewer
