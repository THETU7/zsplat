#include "zsplat/PinholeCamera.h"

#include <cmath>
#include <utility>

#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/utility/Log.h"

namespace zsplat {
namespace {

void check_world_points(const zt::Tensor& world_points) {
    ZT_CHECK(world_points.defined(), "world_points must be defined");
    ZT_CHECK(world_points.dim() == 2 && world_points.size(1) == 3,
             "world_points must have shape [N, 3], got {}",
             world_points.string());
    ZT_CHECK(world_points.scalar_type() == zt::kFloat,
             "world_points must have float32 dtype, got {}",
             zt::toString(world_points.scalar_type()));
}

// Row-major rotation matrix of the pose quaternion, normalized first.
std::array<float, 9> rotation_matrix(const CameraPose& pose) {
    const std::array<float, 4>& q = pose.rotation_wxyz;
    const float norm =
        std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    ZT_CHECK(norm > 0.0F, "pose quaternion must be non-zero");
    const float w = q[0] / norm;
    const float x = q[1] / norm;
    const float y = q[2] / norm;
    const float z = q[3] / norm;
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

}  // namespace

PinholeCamera::PinholeCamera(PinholeIntrinsics intrinsics, CameraPose pose)
    : intrinsics_(intrinsics), pose_(std::move(pose)) {}

zt::Tensor PinholeCamera::world_to_camera(
    const zt::Tensor& world_points) const {
    check_world_points(world_points);
    // Constants live on the stack; from_blob views them and .to() copies to
    // the input device when it differs. Both views are consumed below, while
    // the arrays are still alive.
    std::array<float, 9> rotation = rotation_matrix(pose_);
    std::array<float, 3> translation = pose_.translation;
    zt::Tensor rotation_matrix_t =
        zt::from_blob(rotation.data(), {3, 3}).to(world_points.device());
    zt::Tensor translation_t =
        zt::from_blob(translation.data(), {3, 1}).to(world_points.device());
    return rotation_matrix_t.matmul(world_points.transpose())
        .add(translation_t)
        .transpose();
}

zt::Tensor PinholeCamera::project(const zt::Tensor& world_points) const {
    check_world_points(world_points);
    const zt::Tensor camera_points = world_to_camera(world_points);
    const zt::Tensor columns = camera_points.transpose();  // [3, N]
    const zt::Tensor u =
        columns[0].div(columns[2]).mul(intrinsics_.fx).add(intrinsics_.cx);
    const zt::Tensor v =
        columns[1].div(columns[2]).mul(intrinsics_.fy).add(intrinsics_.cy);
    return zt::stack({u, v}, 1);
}

}  // namespace zsplat
