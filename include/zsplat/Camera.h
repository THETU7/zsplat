#pragma once

#include <array>
#include <cstdint>
#include <variant>

#include "ztensor/zt/Tensor.h"

namespace zsplat {

// Distortion-free pinhole intrinsics in pixels: image extent plus focal
// lengths and principal point. Projected coordinates are continuous, with
// the center of the top-left pixel at (0.5, 0.5), matching COLMAP.
struct PinholeIntrinsics {
    int64_t width = 0;   // image width in pixels
    int64_t height = 0;  // image height in pixels
    float fx = 0.0F;     // focal length along the image x axis
    float fy = 0.0F;     // focal length along the image y axis
    float cx = 0.0F;     // principal point u coordinate
    float cy = 0.0F;     // principal point v coordinate
};

enum class CameraModel : uint32_t { Pinhole = 0 };

using CameraIntrinsics = std::variant<PinholeIntrinsics>;

// Rigid world-to-camera pose following COLMAP: Xc = R * Xw + t, with the
// camera x axis pointing right, y down and z forward. The quaternion is
// stored in wxyz order and may be unnormalized; rotations use its normalized
// direction, so positive scalar multiples describe the same pose.
struct CameraPose {
    std::array<float, 4> rotation_wxyz = {1.0F, 0.0F, 0.0F, 0.0F};
    std::array<float, 3> translation = {0.0F, 0.0F, 0.0F};
};

// Row-major world-to-camera rotation matrix of the pose quaternion,
// normalized first. Positive scalar multiples of the quaternion describe the
// same pose, so the result is scale invariant; a zero quaternion throws.
std::array<float, 9> pose_rotation_matrix(const CameraPose& pose);

// Intrinsics plus a world-to-camera pose.
class Camera {
public:
    Camera(CameraIntrinsics intrinsics, CameraPose pose);
    // Preserve the six-value pinhole initializer.
    Camera(PinholeIntrinsics intrinsics, CameraPose pose)
        : Camera(CameraIntrinsics{intrinsics}, pose) {}

    CameraModel model() const;
    int64_t width() const;
    int64_t height() const;
    // Scale pixel coordinates independently on both axes. Preserves pose.
    Camera resized(int64_t width, int64_t height) const;

    template<typename T>
    const T& intrinsics_as() const {
        const auto* value = std::get_if<T>(&intrinsics_);
        ZT_CHECK(value != nullptr, "incompatible camera projection model");
        return *value;
    }

    const CameraIntrinsics& intrinsics() const { return intrinsics_; }
    const CameraPose& pose() const { return pose_; }

    // Transform [N, 3] float32 world points into camera coordinates
    // (x right, y down, z forward). Allocates a new [N, 3] tensor; the input
    // is left untouched. Works on any single device.
    zt::Tensor world_to_camera(const zt::Tensor& world_points) const;

    // Inverse rigid transform, with the same shape and allocation contract.
    zt::Tensor camera_to_world(const zt::Tensor& camera_points) const;

    // Project [N, 3] float32 world points to [N, 2] continuous pixel
    // coordinates (u right, v down). Allocates a new [N, 2] tensor; the input
    // is left untouched. Points at non-positive camera z divide by that
    // depth; callers screen them with world_to_camera first.
    zt::Tensor project(const zt::Tensor& world_points) const;

    // Map continuous [N, 2] pixel coordinates and [N] camera-space z
    // values to newly allocated [N, 3] world points. Both inputs must
    // have float32 dtype and share a device.
    zt::Tensor unproject(const zt::Tensor& pixels,
                         const zt::Tensor& depths) const;

private:
    CameraIntrinsics intrinsics_;
    CameraPose pose_;
};

}  // namespace zsplat
