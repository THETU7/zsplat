#include "zsplat/Init.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/utility/Log.h"

namespace zsplat {
namespace {

// SH basis constant C0 shared by the reference implementation.
constexpr double kShC0 = 0.28209479177387814;

void check_points(const SparsePoints& points) {
    ZT_CHECK(points.xyz.defined(), "points.xyz must be defined");
    ZT_CHECK(points.xyz.dim() == 2 && points.xyz.size(1) == 3,
             "points.xyz must have shape [P, 3], got {}",
             points.xyz.string());
    ZT_CHECK(points.xyz.scalar_type() == zt::kFloat,
             "points.xyz must have float32 dtype");
    ZT_CHECK(points.xyz.is_cpu(), "points.xyz must live on the CPU");
    ZT_CHECK(points.xyz.is_contiguous(),
             "points.xyz must be contiguous; call contiguous() first");
    ZT_CHECK(points.rgb.defined(), "points.rgb must be defined");
    ZT_CHECK(points.rgb.dim() == 2 && points.rgb.size(1) == 3,
             "points.rgb must have shape [P, 3], got {}",
             points.rgb.string());
    ZT_CHECK(points.rgb.size(0) == points.xyz.size(0),
             "points.rgb has {} rows, expected {}",
             points.rgb.size(0),
             points.xyz.size(0));
    ZT_CHECK(points.rgb.scalar_type() == zt::kByte,
             "points.rgb must have uint8 dtype");
    ZT_CHECK(points.rgb.is_cpu(), "points.rgb must live on the CPU");
    ZT_CHECK(points.rgb.is_contiguous(),
             "points.rgb must be contiguous; call contiguous() first");
}

// The three smallest squared distances seen so far, kept sorted descending
// so d2[0] is the current 3rd nearest.
struct Nearest3 {
    std::array<float, 3> d2 = {std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::infinity()};
    int found = 0;

    void offer(float distance) {
        if (found < 3) {
            int slot = found;
            while (slot > 0 && d2[static_cast<size_t>(slot - 1)] < distance) {
                d2[static_cast<size_t>(slot)] =
                    d2[static_cast<size_t>(slot - 1)];
                --slot;
            }
            d2[static_cast<size_t>(slot)] = distance;
            ++found;
            return;
        }
        if (distance >= d2[0]) {
            return;
        }
        d2[0] = distance;
        // Sift the replaced value down so d2 stays sorted descending.
        int slot = 0;
        while (slot < 2 && d2[static_cast<size_t>(slot + 1)] >
                               d2[static_cast<size_t>(slot)]) {
            std::swap(d2[static_cast<size_t>(slot)],
                      d2[static_cast<size_t>(slot + 1)]);
            ++slot;
        }
    }

    // Distance of the current 3rd-nearest candidate; infinite until three
    // candidates are known, so collection is never pruned early.
    float worst() const {
        return found < 3 ? std::numeric_limits<float>::infinity() : d2[0];
    }
};

// Balanced kd-tree over external point positions. Tree slots hold point
// indices; the median split axis maximizes each range's extent.
class KdTree {
public:
    KdTree(const float* xyz, int64_t count) : xyz_(xyz) {
        ZT_CHECK(count > 0, "kd-tree needs at least one point");
        slots_.resize(static_cast<size_t>(count));
        std::iota(slots_.begin(), slots_.end(), 0);
        // Heap-style node numbering with a median-balanced tree stays below
        // 4 * count + 4 entries.
        nodes_.assign(4 * static_cast<size_t>(count) + 4, Node{-1, 0, -1, -1});
        build(/*node=*/1, 0, count);
        positions_.resize(slots_.size());
        for (size_t pos = 0; pos < slots_.size(); ++pos) {
            positions_[static_cast<size_t>(slots_[pos])] =
                static_cast<int64_t>(pos);
        }
    }

    template<bool Mrnf>
    Nearest3 neighbors(int64_t index) const {
        const int64_t slot = positions_[static_cast<size_t>(index)];
        Nearest3 nearest;
        collect<Mrnf>(1, point(slot), slot, nearest);
        return nearest;
    }

private:
    struct Node {
        int64_t slot;  // Position within slots_.
        int axis;
        int64_t left;
        int64_t right;
    };

    const float* point(int64_t slot) const {
        return xyz_ +
               3 * static_cast<size_t>(slots_[static_cast<size_t>(slot)]);
    }

    void build(int64_t node, int64_t lo, int64_t hi) {
        const int64_t mid = (lo + hi) / 2;
        int axis = 0;
        float widest = -1.0F;
        for (int a = 0; a < 3; ++a) {
            float low = std::numeric_limits<float>::infinity();
            float high = -std::numeric_limits<float>::infinity();
            for (int64_t i = lo; i < hi; ++i) {
                const float v = point(i)[static_cast<size_t>(a)];
                low = std::min(low, v);
                high = std::max(high, v);
            }
            if (high - low > widest) {
                widest = high - low;
                axis = a;
            }
        }
        // nth_element hands the comparator slot VALUES (original point
        // indices), so compare through xyz_ directly.
        std::nth_element(slots_.begin() + lo,
                         slots_.begin() + mid,
                         slots_.begin() + hi,
                         [this, axis](int64_t a, int64_t b) {
                             const size_t ca = 3 * static_cast<size_t>(a) +
                                               static_cast<size_t>(axis);
                             const size_t cb = 3 * static_cast<size_t>(b) +
                                               static_cast<size_t>(axis);
                             return xyz_[ca] < xyz_[cb];
                         });
        nodes_[static_cast<size_t>(node)] = {mid, axis, -1, -1};
        if (mid > lo) {
            nodes_[static_cast<size_t>(node)].left = node * 2;
            build(node * 2, lo, mid);
        }
        if (hi > mid + 1) {
            nodes_[static_cast<size_t>(node)].right = node * 2 + 1;
            build(node * 2 + 1, mid + 1, hi);
        }
    }

    template<bool Mrnf>
    void collect(int64_t node,
                 const float* q,
                 int64_t self_slot,
                 Nearest3& nearest) const {
        if (node < 0 || node >= static_cast<int64_t>(nodes_.size())) {
            return;
        }
        const Node& n = nodes_[static_cast<size_t>(node)];
        if (n.slot < 0) {
            return;
        }
        const float* p = point(n.slot);
        if (n.slot != self_slot) {
            const float dx = q[0] - p[0];
            const float dy = q[1] - p[1];
            const float dz = q[2] - p[2];
            // Match the fused squared-distance accumulation of MRNF seeds.
            if constexpr (Mrnf)
                nearest.offer(std::fma(dz, dz, std::fma(dy, dy, dx * dx)));
            else
                nearest.offer(dx * dx + dy * dy + dz * dz);
        }
        const float diff =
            q[static_cast<size_t>(n.axis)] - p[static_cast<size_t>(n.axis)];
        const int64_t near_child = diff < 0 ? n.left : n.right;
        const int64_t far_child = diff < 0 ? n.right : n.left;
        collect<Mrnf>(near_child, q, self_slot, nearest);
        if (diff * diff <= nearest.worst()) {
            collect<Mrnf>(far_child, q, self_slot, nearest);
        }
    }

    const float* xyz_;                // 3 floats per point, borrowed.
    std::vector<int64_t> slots_;      // Tree slot -> original point index.
    std::vector<int64_t> positions_;  // Original point index -> tree slot.
    std::vector<Node> nodes_;
};

// Order statistics are computed on a copy, preserving the input row IDs.
std::array<float, 3> sorted_spans(const float* xyz,
                                  int64_t count,
                                  int64_t low,
                                  int64_t high) {
    std::vector<float> values(static_cast<size_t>(count));
    std::array<float, 3> spans{};
    for (size_t axis = 0; axis < 3; ++axis) {
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = xyz[3 * i + axis];
            ZT_CHECK(std::isfinite(values[i]), "nonfinite MRNF seed position");
        }
        auto lo = values.begin() + low, hi = values.begin() + high;
        std::nth_element(values.begin(), hi, values.end());
        std::nth_element(values.begin(), lo, hi);
        spans[axis] = *hi - *lo;
    }
    std::sort(spans.begin(), spans.end());
    return spans;
}

GaussianCloud initialize(const SparsePoints& points,
                         int sh_degree,
                         float scale_multiplier,
                         float opacity,
                         bool mrnf) {
    ZT_CHECK(std::isfinite(scale_multiplier) && scale_multiplier > 0 &&
                 opacity > 0 && opacity < 1,
             "invalid initial scale or opacity");
    check_points(points);
    const int64_t count = points.xyz.size(0);
    const int64_t rest = sh_rest_count(sh_degree);
    const float* xyz = points.xyz.data_ptr<float>();
    const uint8_t* rgb = points.rgb.data_ptr<uint8_t>();

    zt::Tensor means = zt::empty({count, 3});
    zt::Tensor log_scales = zt::empty({count, 3});
    zt::Tensor rotations = zt::zeros({count, 4});
    zt::Tensor opacity_logits =
        zt::full({count, 1}, std::log(double(opacity) / (1 - opacity)));
    zt::Tensor sh_dc = zt::empty({count, 3});
    zt::Tensor sh_rest = zt::zeros({count, rest, 3});
    float* mean_ptr = means.data_ptr<float>();
    float* scale_ptr = log_scales.data_ptr<float>();
    float* dc_ptr = sh_dc.data_ptr<float>();
    float* rotation_ptr = rotations.data_ptr<float>();

    // Centers copy XYZ; RGB becomes degree-0 SH coefficients; rotations and
    // higher orders start at identity and zero.
    for (int64_t n = 0; n < count; ++n) {
        mean_ptr[3 * n] = xyz[3 * n];
        mean_ptr[3 * n + 1] = xyz[3 * n + 1];
        mean_ptr[3 * n + 2] = xyz[3 * n + 2];
        for (int c = 0; c < 3; ++c) {
            const double channel = rgb[3 * n + c] / 255.0;
            dc_ptr[3 * n + c] = static_cast<float>((channel - 0.5) / kShC0);
        }
        rotation_ptr[4 * n] = 1.0F;  // Identity quaternion, wxyz.
    }

    if (mrnf && count >= 3) {
        const auto spans = sorted_spans(xyz, count, count / 8, count * 7 / 8);
        const auto cap = std::max(.001F, .1F * spans[1]);
        const KdTree tree(xyz, count);
        for (int64_t n = 0; n < count; ++n) {
            const auto nearest = tree.neighbors<true>(n);
            const auto last = static_cast<size_t>(nearest.found - 1);
            const float distance = .25F * (std::sqrt(nearest.d2[last]) +
                                           std::sqrt(nearest.d2[last - 1]));
            const auto scale = std::clamp(distance, .001F, cap);
            std::fill_n(scale_ptr + 3 * n,
                        3,
                        static_cast<float>(std::log(double(scale))));
        }
        scale_multiplier /= .1F;
    } else if (count > 1) {
        // Reference initialization uses the RMS of up to three neighbours.
        const KdTree tree(xyz, count);
        for (int64_t n = 0; n < count; ++n) {
            const auto nearest = tree.neighbors<false>(n);
            const double sum = std::accumulate(
                nearest.d2.begin(), nearest.d2.begin() + nearest.found, 0.0);
            const double dist2 = std::max(sum / nearest.found, 1e-7);
            const float log_scale = static_cast<float>(0.5 * std::log(dist2));
            scale_ptr[3 * n] = log_scale;
            scale_ptr[3 * n + 1] = log_scale;
            scale_ptr[3 * n + 2] = log_scale;
        }
    } else {
        const float log_scale = static_cast<float>(0.5 * std::log(1e-7));
        for (int64_t n = 0; n < count; ++n) {
            scale_ptr[3 * n] = log_scale;
            scale_ptr[3 * n + 1] = log_scale;
            scale_ptr[3 * n + 2] = log_scale;
        }
    }

    if (scale_multiplier != 1)
        log_scales = log_scales + std::log(scale_multiplier);
    return GaussianCloud(means,
                         log_scales,
                         rotations,
                         opacity_logits,
                         sh_dc,
                         sh_rest,
                         sh_degree);
}

}  // namespace

GaussianCloud init_from_points(const SparsePoints& points,
                               int sh_degree,
                               float scale_multiplier,
                               float opacity) {
    return initialize(points, sh_degree, scale_multiplier, opacity, false);
}

GaussianCloud init_mrnf_from_points(const SparsePoints& points,
                                    int sh_degree,
                                    float scale_multiplier,
                                    float opacity) {
    return initialize(points, sh_degree, scale_multiplier, opacity, true);
}

float mrnf_scene_extent(const SparsePoints& points, float fallback) {
    check_points(points);
    ZT_CHECK(std::isfinite(fallback) && fallback > 0,
             "invalid fallback extent");
    const auto count = points.xyz.size(0);
    if (count < 3) return fallback;
    // Position updates use 10th and 90th percentiles of the initial cloud.
    // The scale cap above uses a different (75%) interval.
    const auto last = count - 1;
    const auto spans = sorted_spans(
        points.xyz.data_ptr<float>(), count, last / 10, last * 9 / 10);
    const auto extent = spans[1] > 0 ? spans[1] : spans[2];
    return std::isfinite(extent) && extent > 0 ? extent : fallback;
}

}  // namespace zsplat
