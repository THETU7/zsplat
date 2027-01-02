#pragma once

#include <array>
#include <cstdint>
#include <variant>

#include "ztensor/zt/Tensor.h"

namespace zsplat {

enum class CameraModel : uint32_t {
    Pinhole = 0,
    Orthographic = 1,
    Fisheye = 2,
    Equirectangular = 3,
    OpenCV = 4,
    ThinPrismFisheye = 5,
};

// Distortion-free pinhole intrinsics in pixels: image extent plus focal
// lengths and principal point. Projected coordinates are continuous, with
// the center of the top-left pixel at (0.5, 0.5), matching COLMAP.
struct PinholeIntrinsics {
    static constexpr CameraModel model = CameraModel::Pinhole;
    int64_t width = 0;   // image width in pixels
    int64_t height = 0;  // image height in pixels
    float fx = 0.0F;     // focal length along the image x axis
    float fy = 0.0F;     // focal length along the image y axis
    float cx = 0.0F;     // principal point u coordinate
    float cy = 0.0F;     // principal point v coordinate
};

// Parallel rays along camera +z. Scales are pixels per world unit.
// The camera-space z axis projects to (cx, cy) for all depths.
struct OrthographicIntrinsics {
    static constexpr CameraModel model = CameraModel::Orthographic;
    int64_t width = 0;
    int64_t height = 0;
    float sx = 0.0F;
    float sy = 0.0F;
    float cx = 0.0F;
    float cy = 0.0F;
};

struct FisheyeIntrinsics {
    static constexpr CameraModel model = CameraModel::Fisheye;
    int64_t width = 0;
    int64_t height = 0;
    float fx = 0;
    float fy = 0;
    float cx = 0;
    float cy = 0;
    std::array<float, 4> radial{};
};

struct OpenCVIntrinsics {
    static constexpr CameraModel model = CameraModel::OpenCV;
    int64_t width = 0;
    int64_t height = 0;
    float fx = 0;
    float fy = 0;
    float cx = 0;
    float cy = 0;
    std::array<float, 4> radial{};      // k1, k2, k3, 0
    std::array<float, 2> tangential{};  // p1, p2
};

struct ThinPrismFisheyeIntrinsics {
    static constexpr CameraModel model = CameraModel::ThinPrismFisheye;
    int64_t width = 0;
    int64_t height = 0;
    float fx = 0;
    float fy = 0;
    float cx = 0;
    float cy = 0;
    std::array<float, 4> radial{};
    std::array<float, 2> tangential{};  // p1, p2
    std::array<float, 2> prism{};       // sx1, sy1
};

struct EquirectangularIntrinsics {
    static constexpr CameraModel model = CameraModel::Equirectangular;
    int64_t width = 0;
    int64_t height = 0;
};

using CameraIntrinsics = std::variant<PinholeIntrinsics,
                                      OrthographicIntrinsics,
                                      FisheyeIntrinsics,
                                      EquirectangularIntrinsics,
                                      OpenCVIntrinsics,
                                      ThinPrismFisheyeIntrinsics>;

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

    // Exclusive squared radius before the first stationary point of
    // radial distortion, in normalized pinhole or fisheye angle units.
    // Returns the largest finite float for an unrestricted domain.
    float distortion_limit_squared() const { return distortion_limit_squared_; }

    // Scalar helpers for camera-space coordinates (no pose transform).
    // Depth is ray length for fisheye and panoramic lenses, camera-space
    // z otherwise. Undefined directions or failed inverse distortion give
    // NaNs. No clipping to image boundaries.
    std::array<float, 2> project_point(std::array<float, 3> p) const;
    std::array<float, 3> unproject_pixel(float u, float v, float depth) const;

    // Transform [N, 3] float32 world points into camera coordinates
    // (x right, y down, z forward). Allocates a new [N, 3] tensor; the input
    // is left untouched. Works on any single device.
    zt::Tensor world_to_camera(const zt::Tensor& world_points) const;

    // Inverse rigid transform, with the same shape and allocation contract.
    zt::Tensor camera_to_world(const zt::Tensor& camera_points) const;

    // Tensor project/unproject support all devices for pinhole and
    // orthographic models. Other projections require CPU tensors.
    // Project [N, 3] float32 world points to [N, 2] continuous pixel
    // coordinates (u right, v down). Allocates a new [N, 2] tensor; the input
    // is left untouched. Pinhole projection divides by camera z even for
    // non-positive depths. Callers handle clipping.
    zt::Tensor project(const zt::Tensor& world_points) const;

    // Map continuous [N, 2] pixel coordinates and [N] depth
    // values to newly allocated [N, 3] world points. Both inputs must
    // have float32 dtype and share a device.
    zt::Tensor unproject(const zt::Tensor& pixels,
                         const zt::Tensor& depths) const;

private:
    CameraIntrinsics intrinsics_;
    CameraPose pose_;
    float distortion_limit_squared_;
};

}  // namespace zsplat
