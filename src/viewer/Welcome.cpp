#include "Welcome.h"

#include <cmath>
#include <QAction>
#include <QFileInfo>
#include <QLabel>
#include <QPainter>
#include <QPushButton>
#include <QVBoxLayout>

#include "Language.h"

namespace zsplat::viewer {
namespace {
class Mark final : public QWidget {
public:
    Mark() { setFixedHeight(112); }
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        p.translate(width() / 2, height() / 2);
        for (int i = 0; i < 200; ++i) {
            const double angle = i * 2.399963;
            const double r = std::sqrt(i / 200.);
            const double x = r * std::cos(angle), y = r * std::sin(angle);
            p.save();
            p.translate(66 * x, 35 * y - 14 * std::sin(3 * x));
            p.rotate(32 * y - 15);
            QRadialGradient glow(0, 0, 7);
            QColor c = QColor::fromHsvF(0.56 + 0.08 * x, 0.56, 1., 0.9);
            glow.setColorAt(0, c);
            c.setAlpha(0);
            glow.setColorAt(1, c);
            p.scale(1.5, 0.56);
            p.setPen(Qt::NoPen);
            p.setBrush(glow);
            p.drawEllipse(QPointF(), 7, 7);
            p.restore();
        }
    }
};
}  // namespace

Welcome::Welcome(QAction* open, QAction* cameras) {
    setObjectName("welcome");
    setAttribute(Qt::WA_StyledBackground);
    auto* outer = new QVBoxLayout(this);
    auto* center = new QWidget;
    center->setMaximumWidth(490);
    auto* layout = new QVBoxLayout(center);
    layout->setSpacing(12);
    layout->addWidget(new Mark);
    auto* title = new QLabel("zsplat");
    title->setObjectName("brand");
    layout->addWidget(title, 0, Qt::AlignCenter);
    auto* hint = ui_label("Drop a PLY file or COLMAP folder here");
    hint->setObjectName("hint");
    layout->addWidget(hint, 0, Qt::AlignCenter);
    layout->addSpacing(8);
    auto* row = new QHBoxLayout;
    for (auto* action : {open, cameras}) {
        auto* button = new QPushButton(action->icon(), action->text());
        connect(action, &QAction::changed, button, [action, button] {
            button->setText(action->text());
        });
        button->setMinimumHeight(30);
        connect(button, &QPushButton::clicked, action, &QAction::trigger);
        row->addWidget(button);
    }
    layout->addLayout(row);
    recent_ = new QVBoxLayout;
    layout->addLayout(recent_);
    auto* empty = ui_caption(new QPushButton, "Continue to viewport  →");
    empty->setFlat(true);
    connect(empty, &QPushButton::clicked, this, [this] { browse(); });
    layout->addWidget(empty, 0, Qt::AlignCenter);
    outer->addStretch();
    outer->addWidget(center, 0, Qt::AlignHCenter);
    outer->addStretch();
}
void Welcome::set_recent(const QStringList& paths) {
    if (paths.isEmpty()) return;
    auto* label = ui_label("Recently opened");
    label->setObjectName("hint");
    recent_->addSpacing(10);
    recent_->addWidget(label);
    for (const auto& path : paths) {
        QFileInfo info(path);
        auto* item = new QPushButton;
        item->setObjectName("recent");
        item->setIcon(
            QIcon(info.isDir() ? ":/icons/camera.svg" : ":/icons/folder.svg"));
        item->setText(item->fontMetrics()
                          .elidedText(path, Qt::ElideMiddle, 365)
                          .replace("&", "&&"));
        item->setToolTip(path);
        item->setEnabled(info.exists());
        connect(
            item, &QPushButton::clicked, this, [this, path] { load(path); });
        recent_->addWidget(item);
    }
}
}  // namespace zsplat::viewer
