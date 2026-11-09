#pragma once

#include <string>

#include "zsplat/Scene.h"

namespace zsplat {

// Options controlling load_colmap_sparse.
struct ColmapSparseOptions {
    // Directory holding cameras.bin, images.bin and points3D.bin, for
    // example "<scene>/sparse/0".
    std::string sparse_dir;

    // Directory holding the images the intrinsics must match. Every image
    // file is probed for its actual pixel size and the intrinsics read from
    // cameras.bin are rescaled by the actual/model width ratio (fx, cx) and
    // height ratio (fy, cy). Point it at downsampled folders such as
    // images_4; leave empty to keep the cameras.bin intrinsics unchanged.
    // Keypoints always stay in the cameras.bin coordinate frame, so callers
    // consuming rescaled intrinsics rescale observations by the same ratios.
    std::string image_dir;
};

// Reads a COLMAP binary sparse model into a Scene. Only the PINHOLE camera
// model is supported. Throws std::runtime_error on unreadable or malformed
// files, unsupported camera models, duplicate or dangling ids, and on
// images sharing a camera while differing in actual pixel size.
Scene load_colmap_sparse(const ColmapSparseOptions& options);

}  // namespace zsplat
