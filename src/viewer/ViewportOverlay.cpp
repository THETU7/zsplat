#include "ViewportOverlay.h"

#include <algorithm>
#include <cstring>
#include <QImage>
#include <QPainter>

#include "GaussianRaster.h"

namespace zsplat::viewer {
namespace {
constexpr int kStep = 38;
constexpr int kInset = 5;

void draw_tools(QPainter& p, const QString& tool, int hover) {
    p.setPen(QColor("#454e60"));
    p.setBrush(QColor(24, 28, 36, 236));
    p.drawRoundedRect(QRectF(0.5, 0.5, 47, 5 * kStep + 9), 9, 9);
    const int active = tool == "orbit" ? 0 : tool == "pan" ? 1 : 2;
    for (int i = 0; i < 5; ++i) {
        p.save();
        p.translate(24, kInset + kStep * i + kStep / 2);
        if (i == active || i == hover) {
            p.setPen(Qt::NoPen);
            p.setBrush(i == active ? QColor("#28538a") : QColor("#393f4d"));
            p.drawRoundedRect(QRectF(-17, -17, 34, 34), 6, 6);
        }
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(i == active ? QColor("#b9deff") : QColor("#dee6f4"),
                      1.7,
                      Qt::SolidLine,
                      Qt::RoundCap,
                      Qt::RoundJoin));
        if (i == 0) {
            p.drawEllipse(QPointF(), 4, 4);
            p.rotate(-35);
            p.drawArc(QRectF(-11, -5, 22, 10), 30 * 16, 306 * 16);
            p.drawLine(9, -3, 6, -5);
            p.drawLine(9, -3, 6, -1);
        } else if (i == 1) {
            for (int j = 0; j < 4; ++j) {
                p.drawLine(0, 0, 0, -10);
                p.drawLine(0, -10, -3, -7);
                p.drawLine(0, -10, 3, -7);
                p.rotate(90);
            }
        } else if (i == 2) {
            p.drawEllipse(QPointF(-2, -2), 7, 7);
            p.drawLine(3, 3, 9, 9);
            p.drawLine(-5, -2, 1, -2);
            p.drawLine(-2, -5, -2, 1);
        } else {
            if (i == 3) p.drawEllipse(QPointF(), 4, 4);
            for (int j = 0; j < 4; ++j) {
                p.drawLine(-9, -9, -3, -9);
                p.drawLine(-9, -9, -9, -3);
                p.rotate(90);
            }
        }
        p.restore();
    }
}

void draw_compass(QPainter& p, const QQuaternion& orientation) {
    p.translate(52, 52);
    p.setPen(QColor(145, 162, 190, 90));
    p.setBrush(QColor(19, 23, 31, 185));
    p.drawEllipse(QPointF(), 50, 50);
    const QColor colors[] = {"#ff707b", "#78dc96", "#6daaff"};
    struct Axis {
        int index;
        QVector3D v;
    };
    std::array<Axis, 6> axes;
    for (int i = 0; i < 6; ++i) {
        QVector3D v;
        v[i % 3] = i < 3 ? 1 : -1;
        axes[i] = {i, orientation.conjugated().rotatedVector(v)};
    }
    std::sort(axes.begin(), axes.end(), [](Axis a, Axis b) {
        return a.v.z() > b.v.z();
    });
    QFont font = p.font();
    font.setPixelSize(12);
    font.setBold(true);
    p.setFont(font);
    for (const auto& axis : axes) {
        const bool positive = axis.index < 3;
        const QPointF point(axis.v.x() * 37, axis.v.y() * 37);
        const auto color = colors[axis.index % 3];
        p.setPen(QPen(color, positive ? 2 : 1));
        p.drawLine(QPointF(), point);
        if (!positive) {
            p.setBrush(color.darker(240));
            p.drawEllipse(point, 4, 4);
        }
    }
    // Keep the labeled positive endpoints above foreshortened axes.
    for (int i = 5; i >= 0; --i) {
        const auto& axis = axes[i];
        if (axis.index >= 3) continue;
        const QPointF point(axis.v.x() * 37, axis.v.y() * 37);
        const auto color = colors[axis.index % 3];
        p.setPen(color);
        p.setBrush(color);
        p.drawEllipse(point, 9, 9);
        p.setPen(QColor("#151922"));
        p.drawText(QRectF(point.x() - 9, point.y() - 9, 18, 18),
                   Qt::AlignCenter,
                   QString("XYZ").mid(axis.index, 1));
    }
}
}  // namespace

int ViewportOverlay::hit(QPoint point) const {
    if (!visible || !tools_.adjusted(0, kInset, 0, -kInset).contains(point))
        return -1;
    return (point.y() - tools_.top() - kInset) / kStep;
}

void ViewportOverlay::set_marker(QPointF point, float opacity) {
    if (point == marker_ && opacity == opacity_) return;
    marker_ = point;
    opacity_ = opacity;
    dirty = true;
}

void ViewportOverlay::update(GaussianRaster& raster,
                             QSize size,
                             double scale,
                             const QQuaternion& orientation) {
    if (!dirty && size == size_ && scale == scale_ &&
        orientation == orientation_)
        return;
    dirty = false;
    size_ = size;
    scale_ = scale;
    orientation_ = orientation;
    tools_ = {};
    if (!visible || size.width() < 200 || size.height() < 228) {
        raster.set_overlay(nullptr, 0);
        return;
    }
    tools_ = QRect(14, 14, 48, 5 * kStep + 2 * kInset);
    const QRect canvas(QPoint(), size);
    QRect marker;
    if (opacity_ > 0 && QRectF(canvas).contains(marker_))
        marker = QRect(marker_.toPoint() - QPoint(10, 10), QSize(21, 21))
                     .intersected(canvas);
    const QRect rects[] = {
        tools_,
        compass ? QRect(size.width() - 116, size.height() - 116, 104, 104)
                : QRect(),
        marker};
    // Small RGBA images, preceded by their physical screen rectangles.
    QByteArray data(12 * sizeof(uint32_t), 0);
    for (int i = 0; i < 3; ++i) {
        if (rects[i].isEmpty()) continue;
        const auto physical =
            QRect(rects[i].topLeft() * scale, rects[i].size() * scale);
        const uint32_t header[] = {static_cast<uint32_t>(physical.x()),
                                   static_cast<uint32_t>(physical.y()),
                                   static_cast<uint32_t>(physical.width()),
                                   static_cast<uint32_t>(physical.height())};
        std::memcpy(data.data() + i * sizeof(header), header, sizeof(header));
        QImage image(physical.size(), QImage::Format_RGBA8888);
        image.fill(Qt::transparent);
        QPainter painter(&image);
        painter.scale(scale, scale);
        painter.setRenderHint(QPainter::Antialiasing);
        if (i == 0)
            draw_tools(painter, tool, hover);
        else if (i == 1)
            draw_compass(painter, orientation);
        else {
            painter.setOpacity(opacity_);
            painter.translate(marker_ - marker.topLeft());
            painter.setPen(QPen(QColor(0, 0, 0, 180), 4));
            painter.drawEllipse(QPointF(), 6, 6);
            painter.setPen(QPen(QColor("#ffdb70"), 2));
            painter.drawEllipse(QPointF(), 6, 6);
            painter.setBrush(Qt::white);
            painter.drawEllipse(QPointF(), 1, 1);
        }
        painter.end();
        data.append(reinterpret_cast<const char*>(image.constBits()),
                    image.sizeInBytes());
    }
    raster.set_overlay(data.constData(), data.size());
}
}  // namespace zsplat::viewer
