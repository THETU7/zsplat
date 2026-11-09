// Roadmap stage-2 acceptance harness. Loads a 360_v2 scene's COLMAP sparse
// model, reprojects the points observed by IMAGE_ID 1 and reports the median
// pixel distance to their observations, then repeats against the images_4
// folder to verify the rescaled intrinsics. Run from the repository root:
//
//   ./build/zsplat_colmap_check [scene]
//
// The scene root comes from $ZSPLAT_DATA_ROOT or ./.env.local and defaults to
// the bicycle scene, whose expected values are asserted; other scenes are
// measured and sanity-checked only.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "ztensor/zt/TensorFactories.h"

#include "zsplat/Colmap.h"
#include "zsplat/Scene.h"

namespace {

int failures = 0;

void check(bool ok, const std::string& label) {
    std::cout << (ok ? "[ PASS ] " : "[ FAIL ] ") << label << '\n';
    if (!ok) {
        ++failures;
    }
}

std::string trim(const std::string& value) {
    const auto begin = value.find_first_not_of(" \t\r");
    if (begin == std::string::npos) return "";
    const auto end = value.find_last_not_of(" \t\r");
    return value.substr(begin, end - begin + 1);
}

std::string data_root() {
    if (const char* env = std::getenv("ZSPLAT_DATA_ROOT")) {
        return env;
    }
    std::ifstream file(".env.local");
    std::string line;
    while (std::getline(file, line)) {
        const std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }
        const auto equals = trimmed.find('=');
        if (equals == std::string::npos) {
            continue;
        }
        if (trim(trimmed.substr(0, equals)) == "ZSPLAT_DATA_ROOT") {
            return trim(trimmed.substr(equals + 1));
        }
    }
    throw std::runtime_error(
        "ZSPLAT_DATA_ROOT is unset: export it or write .env.local");
}

struct Reprojection {
    int64_t unique_points = 0;
    float median_distance = -1.0F;
};

// Reprojects the unique 3D points observed by `image` and measures the
// median distance to their observations. Observations are scaled by
// (u_scale, v_scale) to match intrinsics rescaled for another image folder.
Reprojection reproject_median(const zsplat::Scene& scene,
                              const zsplat::Image& image,
                              float u_scale,
                              float v_scale) {
    const zsplat::PinholeCamera camera =
        zsplat::pinhole_camera_for(scene, image);
    std::unordered_set<int64_t> seen;
    std::vector<int64_t> rows;
    std::vector<float> expected;
    const int64_t num_keypoints = image.point3D_ids.size(0);
    const int64_t* ids = image.point3D_ids.data_ptr<int64_t>();
    const float* keypoints = image.keypoints.data_ptr<float>();
    for (int64_t k = 0; k < num_keypoints; ++k) {
        const int64_t point_id = ids[k];
        const int64_t row = scene.points.point_row(point_id);
        if (point_id == -1 || row < 0 || !seen.insert(point_id).second) {
            continue;
        }
        rows.push_back(row);
        expected.push_back(keypoints[2 * k] * u_scale);
        expected.push_back(keypoints[2 * k + 1] * v_scale);
    }

    zt::Tensor world = zt::empty({static_cast<int64_t>(rows.size()), 3});
    for (size_t i = 0; i < rows.size(); ++i) {
        std::memcpy(world.data_ptr<float>() + 3 * i,
                    scene.points.xyz.data_ptr<float>() + 3 * rows[i],
                    3 * sizeof(float));
    }
    const zt::Tensor uv = camera.project(world);
    std::vector<float> distances;
    distances.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const float du = uv.data_ptr<float>()[2 * i] - expected[2 * i];
        const float dv = uv.data_ptr<float>()[2 * i + 1] - expected[2 * i + 1];
        distances.push_back(std::hypot(du, dv));
    }
    if (distances.empty()) {
        return {0, -1.0F};
    }
    const size_t mid = distances.size() / 2;
    std::nth_element(
        distances.begin(), distances.begin() + mid, distances.end());
    const float upper = distances[mid];
    const float median =
        distances.size() % 2 == 1
            ? upper
            : 0.5F * (upper + *std::max_element(distances.begin(),
                                                distances.begin() + mid));
    return {static_cast<int64_t>(rows.size()), median};
}

void print_intrinsics(const char* label, const zsplat::Camera& camera) {
    std::cout << label << camera.intrinsics.width << "x"
              << camera.intrinsics.height << " fx=" << camera.intrinsics.fx
              << " fy=" << camera.intrinsics.fy
              << " cx=" << camera.intrinsics.cx
              << " cy=" << camera.intrinsics.cy << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string scene_name = argc > 1 ? argv[1] : "bicycle";
        const std::string scene_dir = data_root() + "/" + scene_name;
        std::cout << "scene: " << scene_dir << '\n';

        const zsplat::Scene scene = zsplat::load_colmap_sparse(
            {scene_dir + "/sparse/0", scene_dir + "/images"});
        std::cout << "loaded " << scene.cameras.size() << " cameras, "
                  << scene.images.size() << " images, "
                  << scene.points.xyz.size(0) << " points3D\n";
        const zsplat::Image* image = scene.image(1);
        check(image != nullptr, "image with IMAGE_ID 1 is registered");
        if (image == nullptr) {
            return 1;
        }
        std::cout << "image 1: " << image->name << '\n';

        const Reprojection full = reproject_median(scene, *image, 1.0F, 1.0F);
        std::cout << "unique associated points: " << full.unique_points
                  << ", median reprojection distance: " << full.median_distance
                  << " px\n";
        check(full.unique_points > 0 && full.median_distance > 0.0F,
              "reprojects observed points");
        if (scene_name == "bicycle") {
            check(image->name == "_DSC8679.JPG",
                  "image 1 is images/_DSC8679.JPG");
            check(full.unique_points == 1009, "observes 1009 unique points");
            check(std::abs(full.median_distance - 1.11F) <= 0.05F,
                  "median reprojection distance is about 1.11 px");
        }

        const zsplat::Scene scaled = zsplat::load_colmap_sparse(
            {scene_dir + "/sparse/0", scene_dir + "/images_4"});
        const zsplat::Camera* full_camera = scene.camera(image->camera_id);
        const zsplat::Camera* scaled_camera = scaled.camera(image->camera_id);
        check(full_camera != nullptr && scaled_camera != nullptr,
              "shared camera resolves in both loads");
        if (full_camera == nullptr || scaled_camera == nullptr) {
            return 1;
        }
        print_intrinsics("original intrinsics: ", *full_camera);
        print_intrinsics("images_4 intrinsics: ", *scaled_camera);

        const float width_ratio =
            static_cast<float>(scaled_camera->intrinsics.width) /
            static_cast<float>(full_camera->intrinsics.width);
        const float height_ratio =
            static_cast<float>(scaled_camera->intrinsics.height) /
            static_cast<float>(full_camera->intrinsics.height);
        const auto close = [](float scaled, float original, float ratio) {
            return std::abs(scaled - original * ratio) <=
                   1e-3F * std::abs(original * ratio);
        };
        check(close(scaled_camera->intrinsics.fx,
                    full_camera->intrinsics.fx,
                    width_ratio) &&
                  close(scaled_camera->intrinsics.fy,
                        full_camera->intrinsics.fy,
                        height_ratio) &&
                  close(scaled_camera->intrinsics.cx,
                        full_camera->intrinsics.cx,
                        width_ratio) &&
                  close(scaled_camera->intrinsics.cy,
                        full_camera->intrinsics.cy,
                        height_ratio),
              "intrinsics scale by the actual size ratio");
        if (scene_name == "bicycle") {
            check(scaled_camera->intrinsics.width == 1237 &&
                      scaled_camera->intrinsics.height == 822,
                  "images_4/_DSC8679.JPG is actually 1237x822");
        }

        const zsplat::Image* scaled_image = scaled.image(1);
        check(scaled_image != nullptr, "image 1 present after rescale");
        if (scaled_image != nullptr) {
            const Reprojection quarter = reproject_median(
                scaled, *scaled_image, width_ratio, height_ratio);
            std::cout << "images_4 median reprojection distance: "
                      << quarter.median_distance << " px\n";
            const float predicted =
                full.median_distance * 0.5F * (width_ratio + height_ratio);
            check(std::abs(quarter.median_distance - predicted) <=
                      0.05F * predicted,
                  "images_4 reprojection follows the rescaled intrinsics");
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "all checks passed" : "checks failed")
              << '\n';
    return failures == 0 ? 0 : 1;
}
