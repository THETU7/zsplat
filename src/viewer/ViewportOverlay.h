#pragma once

#include <QQuaternion>
#include <QRect>

namespace zsplat::viewer {
class GaussianRaster;

class ViewportOverlay {
public:
    QString tool = "orbit";
    bool visible = true;
    bool compass = true;
    bool dirty = true;
    int hover = -1;
    int hit(QPoint point) const;
    void set_marker(QPointF point, float opacity);
    void update(GaussianRaster& raster,
                QSize size,
                double scale,
                const QQuaternion& orientation);

private:
    QRect tools_;
    QPointF marker_;
    float opacity_ = 0;
    QSize size_;
    double scale_ = 0;
    QQuaternion orientation_;
};
}  // namespace zsplat::viewer
