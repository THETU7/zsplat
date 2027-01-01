#pragma once

#include <cmath>
#include <QJsonArray>
#include <QPainter>
#include <QWidget>

#include "Language.h"

namespace zsplat::viewer {

class LossChart final : public QWidget {
public:
    LossChart() {
        setFixedHeight(84);
        ui_tip(this, "Loss by iteration · sampled at preview refresh");
    }

    void reset() {
        points_.clear();
        update();
    }

    void append(uint64_t iteration, float loss) {
        if (!std::isfinite(loss) ||
            (!points_.empty() && points_.last().x() == iteration))
            return;
        // Retain the beginning of long runs without unbounded redraw costs.
        if (points_.size() >= 1024) {
            for (int i = 0; i < 512; ++i) points_[i] = points_[2 * i];
            points_.resize(512);
        }
        points_.append(QPointF(static_cast<double>(iteration), loss));
        update();
    }

    QJsonArray samples() const {
        QJsonArray result;
        for (auto p : points_) result.append(QJsonArray{p.x(), p.y()});
        return result;
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.fillRect(rect(), QColor("#191c22"));
        painter.setPen(QColor("#303540"));
        const auto area = QRectF(rect()).adjusted(6, 8, -6, -8);
        for (int i = 0; i <= 3; ++i) {
            const double y = area.top() + area.height() * i / 3;
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y));
        }
        if (points_.isEmpty()) {
            painter.setPen(QColor("#8993a5"));
            painter.drawText(
                rect(), Qt::AlignCenter, ui_text("Loss by iteration"));
            return;
        }
        const auto range = points_.boundingRect();
        QPolygonF line;
        for (auto point : points_) {
            const double x =
                (point.x() - range.left()) / std::max(1., range.width());
            const double y = range.height()
                                 ? (point.y() - range.top()) / range.height()
                                 : 0.5;
            line.append(QPointF(area.left() + x * area.width(),
                                area.bottom() - y * area.height()));
        }
        painter.setRenderHint(QPainter::Antialiasing);
        QLinearGradient fill(area.topLeft(), area.bottomLeft());
        fill.setColorAt(0, QColor(89, 163, 255, 100));
        fill.setColorAt(1, QColor(89, 163, 255, 5));
        auto under = line;
        under << area.bottomRight() << area.bottomLeft();
        painter.setPen(Qt::NoPen);
        if (line.size() > 1) {
            painter.setBrush(fill);
            painter.drawPolygon(under);
        }
        painter.setPen(QPen(QColor("#59a3ff"), 1.6));
        painter.drawPolyline(line);
        painter.setBrush(QColor("#95ceff"));
        painter.drawEllipse(line.last(), 2.5, 2.5);
    }

private:
    QPolygonF points_;
};
}  // namespace zsplat::viewer
