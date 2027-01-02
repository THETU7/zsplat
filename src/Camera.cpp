#include "zsplat/Camera.h"

#include <cmath>
#include <utility>

#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/utility/Log.h"

namespace zsplat {
namespace {

void check_points(const zt::Tensor& points, int64_t columns) {
    ZT_CHECK(points.defined(), "points must be defined");
    ZT_CHECK(points.dim() == 2 && points.size(1) == columns,
             "points must have shape [N, {}], got {}",
             columns,
             points.string());
    ZT_CHECK(points.scalar_type() == zt::kFloat,
             "points must have float32 dtype, got {}",
             zt::toString(points.scalar_type()));
}

}  // namespace

std::array<float, 9> pose_rotation_matrix(const CameraPose& pose) {
    const std::array<float, 4>& q = pose.rotation_wxyz;
    double squared = 0;
    for (double component : q) squared += component * component;
    ZT_CHECK(squared > 0 && std::isfinite(squared),
             "pose quaternion must be finite and non-zero");
    const double norm = std::sqrt(squared);
    const float w = static_cast<float>(q[0] / norm);
    const float x = static_cast<float>(q[1] / norm);
    const float y = static_cast<float>(q[2] / norm);
    const float z = static_cast<float>(q[3] / norm);
    return {
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    };
}

Camera::Camera(CameraIntrinsics intrinsics, CameraPose pose)
    : intrinsics_(std::move(intrinsics)), pose_(pose) {
    ZT_CHECK(width() > 0 && height() > 0, "camera extent must be positive");
    if (const auto* k = std::get_if<OrthographicIntrinsics>(&intrinsics_)) {
        ZT_CHECK(std::isfinite(k->sx) && std::isfinite(k->sy) && k->sx > 0 &&
                     k->sy > 0 && std::isfinite(k->cx) && std::isfinite(k->cy),
                 "invalid orthographic camera intrinsics");
        return;
    }
    const auto& k = intrinsics_as<PinholeIntrinsics>();
    ZT_CHECK(k.width > 0 && k.height > 0, "camera extent must be positive");
    ZT_CHECK(std::isfinite(k.fx) && std::isfinite(k.fy) && k.fx > 0 &&
                 k.fy > 0 && std::isfinite(k.cx) && std::isfinite(k.cy),
             "invalid pinhole camera intrinsics");
}

CameraModel Camera::model() const {
    return std::visit([](const auto& k) { return k.model; }, intrinsics_);
}

int64_t Camera::width() const {
    return std::visit([](const auto& k) { return k.width; }, intrinsics_);
}

int64_t Camera::height() const {
    return std::visit([](const auto& k) { return k.height; }, intrinsics_);
}

Camera Camera::resized(int64_t width, int64_t height) const {
    const float sx = static_cast<float>(width) / this->width();
    const float sy = static_cast<float>(height) / this->height();
    return std::visit(
        [&](auto k) {
            k.width = width;
            k.height = height;
            if constexpr (decltype(k)::model == CameraModel::Orthographic) {
                k.sx *= sx;
                k.sy *= sy;
            } else {
                k.fx *= sx;
                k.fy *= sy;
            }
            k.cx *= sx;
            k.cy *= sy;
            return Camera(k, pose_);
        },
        intrinsics_);
}

std::array<float, 2> Camera::project_point(std::array<float, 3> p) const {
    if (const auto* k = std::get_if<OrthographicIntrinsics>(&intrinsics_)) {
        return {p[0] * k->sx + k->cx, p[1] * k->sy + k->cy};
    }
    const auto& k = intrinsics_as<PinholeIntrinsics>();
    return {p[0] / p[2] * k.fx + k.cx, p[1] / p[2] * k.fy + k.cy};
}

std::array<float, 3> Camera::unproject_pixel(float u,
                                             float v,
                                             float depth) const {
    if (const auto* k = std::get_if<OrthographicIntrinsics>(&intrinsics_)) {
        return {(u - k->cx) / k->sx, (v - k->cy) / k->sy, depth};
    }
    const auto& k = intrinsics_as<PinholeIntrinsics>();
    return {(u - k.cx) / k.fx * depth, (v - k.cy) / k.fy * depth, depth};
}

zt::Tensor Camera::world_to_camera(const zt::Tensor& world_points) const {
    check_points(world_points, 3);
    // Constants live on the stack; from_blob views them and .to() copies to
    // the input device when it differs. Both views are consumed below, while
    // the arrays are still alive.
    std::array<float, 9> rotation = pose_rotation_matrix(pose_);
    std::array<float, 3> translation = pose_.translation;
    zt::Tensor rotation_matrix_t =
        zt::from_blob(rotation.data(), {3, 3}).to(world_points.device());
    zt::Tensor translation_t =
        zt::from_blob(translation.data(), {3, 1}).to(world_points.device());
    return rotation_matrix_t.matmul(world_points.transpose())
        .add(translation_t)
        .transpose();
}

zt::Tensor Camera::camera_to_world(const zt::Tensor& camera_points) const {
    check_points(camera_points, 3);
    auto rotation = pose_rotation_matrix(pose_);
    auto translation = pose_.translation;
    const auto device = camera_points.device();
    const auto r = zt::from_blob(rotation.data(), {3, 3}).to(device);
    const auto t = zt::from_blob(translation.data(), {1, 3}).to(device);
    return camera_points.sub(t).matmul(r);
}

zt::Tensor Camera::project(const zt::Tensor& world_points) const {
    const zt::Tensor camera_points = world_to_camera(world_points);
    const zt::Tensor columns = camera_points.transpose();  // [3, N]
    if (const auto* k = std::get_if<OrthographicIntrinsics>(&intrinsics_)) {
        return zt::stack({columns[0].mul(k->sx).add(k->cx),
                          columns[1].mul(k->sy).add(k->cy)},
                         1);
    }
    const auto& k = intrinsics_as<PinholeIntrinsics>();
    const zt::Tensor u = columns[0].div(columns[2]).mul(k.fx).add(k.cx);
    const zt::Tensor v = columns[1].div(columns[2]).mul(k.fy).add(k.cy);
    return zt::stack({u, v}, 1);
}

zt::Tensor Camera::unproject(const zt::Tensor& pixels,
                             const zt::Tensor& depths) const {
    check_points(pixels, 2);
    ZT_CHECK(depths.defined() && depths.dim() == 1 &&
                 depths.size(0) == pixels.size(0),
             "depths must have shape [N] matching pixels");
    ZT_CHECK(depths.scalar_type() == zt::kFloat &&
                 depths.device() == pixels.device(),
             "depths must have float32 dtype on the pixels device");
    const auto uv = pixels.transpose();
    if (const auto* k = std::get_if<OrthographicIntrinsics>(&intrinsics_)) {
        const auto x = uv[0].sub(k->cx).div(k->sx);
        const auto y = uv[1].sub(k->cy).div(k->sy);
        return camera_to_world(zt::stack({x, y, depths}, 1));
    }
    const auto& k = intrinsics_as<PinholeIntrinsics>();
    const auto x = uv[0].sub(k.cx).div(k.fx).mul(depths);
    const auto y = uv[1].sub(k.cy).div(k.fy).mul(depths);
    return camera_to_world(zt::stack({x, y, depths}, 1));
}

}  // namespace zsplat
