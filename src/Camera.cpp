#include "zsplat/Camera.h"

#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/utility/Log.h"

namespace zsplat {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

bool nonlinear(CameraModel model) {
    return model != CameraModel::Pinhole && model != CameraModel::Orthographic;
}

template<typename T>
void validate_intrinsics(const T& k) {
    if constexpr (T::model == CameraModel::Equirectangular) {
        return;
    } else if constexpr (T::model == CameraModel::Orthographic) {
        ZT_CHECK(std::isfinite(k.sx) && std::isfinite(k.sy) && k.sx > 0 &&
                     k.sy > 0 && std::isfinite(k.cx) && std::isfinite(k.cy),
                 "invalid orthographic camera intrinsics");
    } else {
        ZT_CHECK(std::isfinite(k.fx) && std::isfinite(k.fy) && k.fx > 0 &&
                     k.fy > 0 && std::isfinite(k.cx) && std::isfinite(k.cy),
                 "invalid camera focal length or principal point");
        if constexpr (T::model != CameraModel::Pinhole) {
            for (auto c : k.radial)
                ZT_CHECK(std::isfinite(c), "invalid radial coefficient");
            if constexpr (T::model == CameraModel::OpenCV)
                ZT_CHECK(k.radial[3] == 0, "OpenCV supports k1 through k3");
            if constexpr (T::model != CameraModel::Fisheye)
                for (auto c : k.tangential)
                    ZT_CHECK(std::isfinite(c),
                             "invalid tangential coefficient");
            if constexpr (T::model == CameraModel::ThinPrismFisheye)
                for (auto c : k.prism)
                    ZT_CHECK(std::isfinite(c), "invalid prism coefficient");
        }
    }
}

// A radial polynomial can turn back and then acquire positive slope
// again. Split at its derivative's roots so no monotone interval is
// missed, including narrow folds that fixed-step sampling would skip.
using Polynomial = std::array<double, 5>;
constexpr float kUnlimited = std::numeric_limits<float>::max();

int sign_at(const Polynomial& c, int degree, double x) {
    double value = c[degree], bound = std::abs(value);
    for (int i = degree - 1; i >= 0; --i) {
        value = value * x + c[i];
        bound = bound * x + std::abs(c[i]);
    }
    // Catch a repeated root at a critical point within evaluation error.
    if (std::abs(value) <= 16 * std::numeric_limits<double>::epsilon() * bound)
        return 0;
    return value > 0 ? 1 : -1;
}

int positive_roots(const Polynomial& c, int degree, Polynomial& roots) {
    while (degree > 0 && c[degree] == 0) --degree;
    if (degree == 0) return 0;
    Polynomial derivative{}, limits{};
    for (int i = 1; i <= degree; ++i) derivative[i - 1] = i * c[i];
    const int count = positive_roots(derivative, degree - 1, limits);
    limits[count] = kUnlimited;
    int found = 0;
    double left = 0;
    int start = sign_at(c, degree, left);
    for (int i = 0; i <= count; ++i) {
        const double right = limits[i];
        const int end = sign_at(c, degree, right);
        if (end == 0) {
            roots[found++] = right;
        } else if (start * end < 0) {
            double lo = left, hi = right;
            while (true) {
                const double mid = (lo + hi) * 0.5;
                if (mid == lo || mid == hi) break;
                const int sign = sign_at(c, degree, mid);
                if (sign == 0) {
                    lo = mid;
                    break;
                }
                if (sign == start)
                    lo = mid;
                else
                    hi = mid;
            }
            roots[found++] = lo;
        }
        left = right;
        start = end;
    }
    return found;
}

template<typename T>
float radial_limit(const T& k) {
    if constexpr (T::model == CameraModel::Fisheye ||
                  T::model == CameraModel::OpenCV ||
                  T::model == CameraModel::ThinPrismFisheye) {
        const auto& r = k.radial;
        if (r[0] >= 0 && r[1] >= 0 && r[2] >= 0 && r[3] >= 0) return kUnlimited;
        // d(r * scale(r^2))/dr, expressed as a polynomial in r^2.
        const Polynomial c{1, 3. * r[0], 5. * r[1], 7. * r[2], 9. * r[3]};
        Polynomial roots{};
        if (positive_roots(c, 4, roots) > 0)
            return static_cast<float>(roots[0]);
    }
    return kUnlimited;
}

struct LensSample {
    double u, v;
    double ux, uy, vx, vy;

    bool positive_definite() const {
        // Prism distortion can make the Jacobian asymmetric.
        const double off = (uy + vx) * .5;
        return ux > 0 && ux * vy > off * off;
    }
};

// Coordinates on the normalized image plane, or on the equidistant
// angle plane for both fisheye models. All terms use the same input.
template<typename T>
LensSample distort(const T& k, double x, double y) {
    const auto& r = k.radial;
    const double t = x * x + y * y;
    const double scale = 1 + t * (r[0] + t * (r[1] + t * (r[2] + t * r[3])));
    const double d =
        2 * (r[0] + t * (2 * r[1] + t * (3 * r[2] + t * 4 * r[3])));
    double p = 0, q = 0, a = 0, b = 0;
    if constexpr (T::model != CameraModel::Fisheye) {
        p = k.tangential[0];
        q = k.tangential[1];
    }
    if constexpr (T::model == CameraModel::ThinPrismFisheye) {
        a = k.prism[0];
        b = k.prism[1];
    }
    const double cross = d * x * y + 2 * (p * x + q * y);
    return {x * scale + 2 * p * x * y + q * (t + 2 * x * x) + a * t,
            y * scale + 2 * q * x * y + p * (t + 2 * y * y) + b * t,
            scale + d * x * x + 2 * p * y + 6 * q * x + 2 * a * x,
            cross + 2 * a * y,
            cross + 2 * b * x,
            scale + d * y * y + 2 * q * x + 6 * p * y + 2 * b * y};
}

template<typename T>
std::array<double, 2> inverse_distortion(const T& k,
                                         float limit,
                                         double tx,
                                         double ty) {
    // Newton inversion from the optical axis, on the orientation-preserving
    // branch. Never turn a failed inverse into a spurious surface pick.
    double x = 0, y = 0;
    auto f = distort(k, x, y);
    for (int i = 0; i < 32; ++i) {
        const double det = f.ux * f.vy - f.uy * f.vx;
        if (!f.positive_definite() || !std::isfinite(det)) break;
        const double dx = f.u - tx, dy = f.v - ty;
        const double residual = dx * dx + dy * dy;
        if (residual < 1e-22) return {x, y};

        // A full Newton step can cross a fold even for a valid target.
        // Backtrack until the step stays regular and reduces the error.
        const double sx = (f.vy * dx - f.uy * dy) / det;
        const double sy = (f.ux * dy - f.vx * dx) / det;
        bool accepted = false;
        for (double t = 1; t >= 1. / 32768; t *= .5) {
            const double u = x - t * sx, v = y - t * sy;
            if (!(u * u + v * v < limit)) continue;
            const auto next = distort(k, u, v);
            const double du = next.u - tx, dv = next.v - ty;
            if (next.positive_definite() && du * du + dv * dv < residual) {
                x = u;
                y = v;
                f = next;
                accepted = true;
                break;
            }
        }
        if (!accepted) break;
    }
    return {kNan, kNan};
}

template<typename T>
std::array<float, 2> project_lens(
    const T& k, float limit, double x, double y, double z) {
    if constexpr (T::model == CameraModel::OpenCV) {
        x /= z;
        y /= z;
    } else {
        const double r = std::hypot(x, y);
        if (r == 0 && z <= 0) return {kNan, kNan};
        const double s = r == 0 ? 0 : std::atan2(r, z) / r;
        x *= s;
        y *= s;
    }
    if (!(x * x + y * y < limit)) return {kNan, kNan};
    const auto lens = distort(k, x, y);
    if (!lens.positive_definite()) return {kNan, kNan};
    // Tangential and prism terms can create a second locally regular
    // branch inside the radial limit. Keep only rays recovered by picking.
    if constexpr (T::model != CameraModel::Fisheye) {
        bool mixed = k.tangential[0] != 0 || k.tangential[1] != 0;
        if constexpr (T::model == CameraModel::ThinPrismFisheye)
            mixed = mixed || k.prism[0] != 0 || k.prism[1] != 0;
        if (mixed) {
            const auto [a, b] = inverse_distortion(k, limit, lens.u, lens.v);
            if (!(std::hypot(a - x, b - y) <= 1e-5 * (1 + std::hypot(x, y))))
                return {kNan, kNan};
        }
    }
    return {static_cast<float>(lens.u * k.fx + k.cx),
            static_cast<float>(lens.v * k.fy + k.cy)};
}

template<typename T>
std::array<float, 3> unproject_lens(
    const T& k, float limit, double u, double v, double depth) {
    const double tx = (u - k.cx) / k.fx;
    const double ty = (v - k.cy) / k.fy;
    const auto [x, y] = inverse_distortion(k, limit, tx, ty);
    if (!std::isfinite(x)) return {kNan, kNan, kNan};
    double z = depth;
    if constexpr (T::model != CameraModel::OpenCV) {
        const double theta = std::hypot(x, y);
        if (theta >= kPi) return {kNan, kNan, kNan};
        z *= std::cos(theta);
        if (theta > 0) depth *= std::sin(theta) / theta;
    }
    return {static_cast<float>(x * depth),
            static_cast<float>(y * depth),
            static_cast<float>(z)};
}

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
    distortion_limit_squared_ = std::visit(
        [](const auto& k) {
            validate_intrinsics(k);
            return radial_limit(k);
        },
        intrinsics_);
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
            } else if constexpr (decltype(k)::model !=
                                 CameraModel::Equirectangular) {
                k.fx *= sx;
                k.fy *= sy;
            }
            if constexpr (decltype(k)::model != CameraModel::Equirectangular) {
                k.cx *= sx;
                k.cy *= sy;
            }
            return Camera(k, pose_);
        },
        intrinsics_);
}

std::array<float, 2> Camera::project_point(std::array<float, 3> p) const {
    const float x = p[0], y = p[1], z = p[2];
    return std::visit(
        [&](const auto& k) -> std::array<float, 2> {
            constexpr auto m = std::decay_t<decltype(k)>::model;
            if constexpr (m == CameraModel::Pinhole) {
                return {x / z * k.fx + k.cx, y / z * k.fy + k.cy};
            } else if constexpr (m == CameraModel::Orthographic) {
                return {x * k.sx + k.cx, y * k.sy + k.cy};
            } else if constexpr (m == CameraModel::Equirectangular) {
                const double horizontal = std::hypot(double(x), double(z));
                if (horizontal == 0 && y == 0) return {kNan, kNan};
                const double longitude =
                    horizontal == 0 ? 0 : std::atan2(double(x), double(z));
                const double latitude = std::atan2(double(y), horizontal);
                return {
                    static_cast<float>(k.width * (0.5 + longitude / (2 * kPi))),
                    static_cast<float>(k.height * (0.5 + latitude / kPi))};
            } else {
                return project_lens(k, distortion_limit_squared_, x, y, z);
            }
        },
        intrinsics_);
}

std::array<float, 3> Camera::unproject_pixel(float u,
                                             float v,
                                             float depth) const {
    return std::visit(
        [&](const auto& k) -> std::array<float, 3> {
            constexpr auto m = std::decay_t<decltype(k)>::model;
            if constexpr (m == CameraModel::Pinhole) {
                return {(u - k.cx) / k.fx * depth,
                        (v - k.cy) / k.fy * depth,
                        depth};
            } else if constexpr (m == CameraModel::Orthographic) {
                return {(u - k.cx) / k.sx, (v - k.cy) / k.sy, depth};
            } else if constexpr (m == CameraModel::Equirectangular) {
                const double longitude = (double(u) / k.width - 0.5) * 2 * kPi;
                const double latitude = (double(v) / k.height - 0.5) * kPi;
                const double horizontal = depth * std::cos(latitude);
                return {static_cast<float>(horizontal * std::sin(longitude)),
                        static_cast<float>(depth * std::sin(latitude)),
                        static_cast<float>(horizontal * std::cos(longitude))};
            } else {
                return unproject_lens(
                    k, distortion_limit_squared_, u, v, depth);
            }
        },
        intrinsics_);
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
    if (nonlinear(model())) {
        check_points(world_points, 3);
        ZT_CHECK(world_points.is_cpu(),
                 "nonlinear camera projection requires CPU tensors");
        const auto xyz = world_to_camera(world_points).contiguous();
        auto pixels = zt::empty({xyz.size(0), 2}, xyz.options());
        for (int64_t i = 0; i < xyz.size(0); ++i) {
            const auto* p = xyz.data_ptr<float>() + i * 3;
            const auto uv = project_point({p[0], p[1], p[2]});
            pixels.data_ptr<float>()[2 * i] = uv[0];
            pixels.data_ptr<float>()[2 * i + 1] = uv[1];
        }
        return pixels;
    }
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
    if (nonlinear(model())) {
        ZT_CHECK(pixels.is_cpu(),
                 "nonlinear camera unprojection requires CPU tensors");
        const auto uv = pixels.contiguous();
        const auto d = depths.contiguous();
        auto xyz = zt::empty({uv.size(0), 3}, uv.options());
        for (int64_t i = 0; i < uv.size(0); ++i) {
            const auto* p = uv.data_ptr<float>() + i * 2;
            const auto point =
                unproject_pixel(p[0], p[1], d.data_ptr<float>()[i]);
            for (int j = 0; j < 3; ++j)
                xyz.data_ptr<float>()[i * 3 + j] = point[j];
        }
        return camera_to_world(xyz);
    }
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
