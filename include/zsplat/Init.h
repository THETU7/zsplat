#pragma once

#include "zsplat/GaussianCloud.h"
#include "zsplat/Scene.h"

namespace zsplat {

// Creates the initial Gaussians from a sparse point cloud, following the
// reference implementation's create_from_pcd: centers copy XYZ; RGB is
// converted to degree-zero spherical harmonic coefficients via
// (rgb / 255 - 0.5) / C0; higher orders start at zero; every axis gets log
// scale log(sqrt(mean squared distance to the 3 nearest points)), clamped
// so the squared distance is at least 1e-7; quaternions are identity and
// by default the opacity logit is log(0.1 / 0.9). sh_degree (0..3, default 3)
// sizes the coefficient buffer. Allocates fresh CPU tensors; points must be CPU
// float32. Throws through SparsePoints/GaussianCloud validation.
GaussianCloud init_from_points(const SparsePoints& points,
                               int sh_degree = 3,
                               float scale_multiplier = 1,
                               float opacity = .1F);

// MRNF uses half the mean distance to two nearest neighbours. At the
// preset scale of 0.1, clamp to [0.001, max(0.001, 0.1 * scene span)],
// where span is the median of the central 75% spans on each axis. Other
// multipliers scale this result proportionally. For fewer than three
// points, use init_from_points. Same CPU input and ownership requirements.
GaussianCloud init_mrnf_from_points(const SparsePoints& points,
                                    int sh_degree = 3,
                                    float scale_multiplier = .1F,
                                    float opacity = .5F);

// Extent for the MRNF position learning rates. Use the median axis span
// of the central 80% of the sparse points, the longest span for a line,
// and fallback for fewer than three points or degenerate bounds.
float mrnf_scene_extent(const SparsePoints& points, float fallback = 1.F);

}  // namespace zsplat
