#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "ztensor/zt/Tensor.h"

#include "zsplat/PinholeCamera.h"

namespace zsplat {

// Intrinsics shared by every image referencing the camera id.
struct Camera {
    int64_t id = 0;
    PinholeIntrinsics intrinsics;
};

// One registered image: world-to-camera pose plus 2D keypoints and their
// sparse-point associations. keypoints is a [K, 2] float32 tensor of
// continuous pixel coordinates and point3D_ids a [K] int64 tensor whose
// entries are -1 for keypoints without an associated 3D point. Both are
// freshly allocated by the loader and share no storage.
struct Image {
    int64_t id = 0;
    std::string name;
    int64_t camera_id = -1;
    CameraPose pose;         // world_to_camera
    zt::Tensor keypoints;    // [K, 2] float32
    zt::Tensor point3D_ids;  // [K] int64, -1 when unassociated
};

// Sparse 3D points. xyz is a [P, 3] float32 tensor of world coordinates and
// rgb a [P, 3] uint8 tensor; rows are addressed by position, with point_row
// mapping a point id to its row.
struct SparsePoints {
    zt::Tensor xyz;  // [P, 3] float32
    zt::Tensor rgb;  // [P, 3] uint8
    std::unordered_map<int64_t, int64_t> row_of_id;

    // Row of the point with the given id, or -1 when absent.
    int64_t point_row(int64_t point_id) const {
        const auto it = row_of_id.find(point_id);
        return it == row_of_id.end() ? -1 : it->second;
    }
};

// A sparse reconstruction: cameras, posed images and 3D points. The
// structure is independent of any file format; loaders populate it.
struct Scene {
    std::vector<Camera> cameras;
    std::vector<Image> images;
    SparsePoints points;

    // Lookups by id, or nullptr when the id is absent.
    const Camera* camera(int64_t id) const {
        for (const Camera& camera : cameras) {
            if (camera.id == id) return &camera;
        }
        return nullptr;
    }
    const Image* image(int64_t id) const {
        for (const Image& image : images) {
            if (image.id == id) return &image;
        }
        return nullptr;
    }
};

// The image's camera intrinsics combined with the image pose. Throws when
// the image references an unknown camera.
inline PinholeCamera pinhole_camera_for(const Scene& scene,
                                        const Image& image) {
    const Camera* camera = scene.camera(image.camera_id);
    ZT_CHECK(camera != nullptr,
             "image {} references unknown camera {}",
             image.id,
             image.camera_id);
    return PinholeCamera(camera->intrinsics, image.pose);
}

}  // namespace zsplat
