#pragma once

#include <string>

#include "zsplat/GaussianCloud.h"

namespace zsplat {

// Reads a binary little-endian PLY holding a 3DGS model in the Graphdeco
// layout (x y z, scale_0..2, rot_0..3, opacity, f_dc_0..2, f_rest_*),
// parsed with the vendored miniply library. Properties are matched by name,
// so files with a different property order or extra fields (for example
// nx, ny, nz) load unchanged; other elements are skipped. The spherical
// harmonic degree is inferred from the number of f_rest_* properties
// (0, 3, 8 or 15 per channel for degrees 0..3); higher-order coefficients
// keep the file's channel grouping, with f_rest_j mapping to channel j / K
// and coefficient j % K. Parameters stay in their raw representation.
// Allocates fresh CPU float32 tensors. Throws std::runtime_error on
// unsupported formats (ascii, big-endian), missing or duplicated fields,
// list-valued gaussian properties and malformed files.
GaussianCloud load_gaussian_ply(const std::string& path);

// Writes binary little-endian PLY with the reference implementation's
// property order: x y z nx ny nz f_dc_0..2 f_rest_0..(3K-1) opacity
// scale_0..2 rot_0..3, all float32, where K = sh_rest_count(sh_degree).
// Normals are written as zeros. Parameters living on another device are
// copied to the host once; strided views are read through their strides
// and the input cloud is left untouched.
void save_gaussian_ply(const std::string& path, const GaussianCloud& cloud);

}  // namespace zsplat
