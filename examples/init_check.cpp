// Roadmap stage-3 initialization acceptance harness. Loads a 360_v2
// scene's sparse points, builds the initial gaussian model and verifies
// centers, colors, scales and the remaining defaults, then round-trips the
// model through PLY. Run from the repository root:
//
//   ./build/zsplat_init_check [scene]
//
// The scene root comes from $ZSPLAT_DATA_ROOT or ./.env.local.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "zsplat/Colmap.h"
#include "zsplat/Init.h"
#include "zsplat/Ply.h"

namespace {

constexpr double kShC0 = 0.28209479177387814;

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

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string scene_name = argc > 1 ? argv[1] : "bicycle";
        const std::string scene_dir = data_root() + "/" + scene_name;
        std::cout << "scene: " << scene_dir << '\n';

        const zsplat::Scene scene =
            zsplat::load_colmap_sparse({scene_dir + "/sparse/0", ""});
        const int64_t count = scene.points.xyz.size(0);
        std::cout << "sparse points: " << count << '\n';
        check(count > 0, "scene has sparse points");

        const zsplat::GaussianCloud cloud =
            zsplat::init_from_points(scene.points);
        check(cloud.size() == count, "one gaussian per point");
        check(cloud.sh_degree() == 3, "coefficient buffer sized for degree 3");

        // Centers copy XYZ exactly.
        bool means_match = cloud.means().size(0) == count;
        for (int64_t i = 0; means_match && i < 3 * count; ++i) {
            means_match = cloud.means().data_ptr<float>()[i] ==
                          scene.points.xyz.data_ptr<float>()[i];
        }
        check(means_match, "centers copy the sparse XYZ");

        // Colors convert to SH DC and back within quantization error.
        const float* dc = cloud.sh_dc().data_ptr<float>();
        const uint8_t* rgb = scene.points.rgb.data_ptr<uint8_t>();
        double dc_worst = 0.0;
        double color_worst = 0.0;
        bool rest_zero = true;
        const float* rest = cloud.sh_rest().data_ptr<float>();
        for (int64_t i = 0; i < count; ++i) {
            for (int c = 0; c < 3; ++c) {
                const double expected = (rgb[3 * i + c] / 255.0 - 0.5) / kShC0;
                dc_worst =
                    std::max(dc_worst, std::abs(dc[3 * i + c] - expected));
                color_worst =
                    std::max(color_worst,
                             std::abs((dc[3 * i + c] * kShC0 + 0.5) * 255.0 -
                                      static_cast<double>(rgb[3 * i + c])));
            }
            for (int64_t k = 0; k < 15; ++k) {
                for (int c = 0; c < 3; ++c) {
                    rest_zero = rest_zero && rest[(i * 15 + k) * 3 + c] == 0.0F;
                }
            }
        }
        std::cout << "f_dc worst |delta|: " << dc_worst
                  << ", SH2RGB worst error: " << color_worst
                  << " (of 255 levels)\n";
        check(dc_worst < 1e-6, "RGB converts to degree-0 SH coefficients");
        check(color_worst <= 1.0, "SH2RGB recovers the original colors");
        check(rest_zero, "higher orders start at zero");

        // Rotations, opacity and scale statistics.
        bool identity = true;
        for (int64_t i = 0; i < count; ++i) {
            const float* r = cloud.rotations().data_ptr<float>() + 4 * i;
            identity = identity && r[0] == 1.0F && r[1] == 0.0F &&
                       r[2] == 0.0F && r[3] == 0.0F;
        }
        check(identity, "rotations start at identity");
        bool opacity_ok = true;
        const float opacity_logit = static_cast<float>(std::log(0.1 / 0.9));
        for (int64_t i = 0; i < count; ++i) {
            opacity_ok = opacity_ok &&
                         std::abs(cloud.opacity_logits().data_ptr<float>()[i] -
                                  opacity_logit) < 1e-6F;
        }
        check(opacity_ok, "opacity logits start at log(0.1 / 0.9)");

        std::vector<float> std_devs;
        std_devs.reserve(static_cast<size_t>(count));
        const float* scales = cloud.log_scales().data_ptr<float>();
        for (int64_t i = 0; i < count; ++i) {
            for (int c = 0; c < 3; ++c) {
                std_devs.push_back(std::exp(scales[3 * i + c]));
            }
        }
        const auto minmax =
            std::minmax_element(std_devs.begin(), std_devs.end());
        std::vector<float> sorted = std_devs;
        const size_t mid = sorted.size() / 2;
        std::nth_element(sorted.begin(), sorted.begin() + mid, sorted.end());
        std::cout << "scale std devs: min " << *minmax.first << ", median "
                  << sorted[mid] << ", max " << *minmax.second << '\n';
        check(*minmax.first > 0.0F && std::isfinite(*minmax.second),
              "scales are positive and finite");

        // PLY round trip of the initialized model.
        const std::string path = "/tmp/zsplat_" + scene_name + "_init.ply";
        zsplat::save_gaussian_ply(path, cloud);
        const zsplat::GaussianCloud reloaded = zsplat::load_gaussian_ply(path);
        bool round_trip = reloaded.size() == cloud.size() &&
                          reloaded.sh_degree() == cloud.sh_degree();
        const zt::Tensor* a[] = {&cloud.means(),
                                 &cloud.log_scales(),
                                 &cloud.rotations(),
                                 &cloud.opacity_logits(),
                                 &cloud.sh_dc(),
                                 &cloud.sh_rest()};
        const zt::Tensor* b[] = {&reloaded.means(),
                                 &reloaded.log_scales(),
                                 &reloaded.rotations(),
                                 &reloaded.opacity_logits(),
                                 &reloaded.sh_dc(),
                                 &reloaded.sh_rest()};
        for (size_t f = 0; round_trip && f < 6; ++f) {
            round_trip = a[f]->numel() == b[f]->numel() &&
                         std::equal(a[f]->data_ptr<float>(),
                                    a[f]->data_ptr<float>() + a[f]->numel(),
                                    b[f]->data_ptr<float>());
        }
        check(round_trip, "initialized model round-trips through PLY");
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "all checks passed" : "checks failed")
              << '\n';
    return failures == 0 ? 0 : 1;
}
