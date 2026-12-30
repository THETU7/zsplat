#pragma once

#include <functional>
#include <QWidget>

class QAction;
class QVBoxLayout;

namespace zsplat::viewer {
class Welcome final : public QWidget {
public:
    Welcome(QAction* open, QAction* cameras);
    std::function<void(QString)> load;
    std::function<void()> browse;
    void set_recent(const QStringList& paths);

private:
    QVBoxLayout* recent_;
};
}  // namespace zsplat::viewer
