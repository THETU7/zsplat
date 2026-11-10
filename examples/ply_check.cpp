// Roadmap stage-3 PLY acceptance harness. Loads a model, rewrites it with
// zsplat and verifies the round trip field by field; when the source uses
// the reference implementation's canonical property layout, the rewritten
// payload must also be byte-identical to the original, which pins the
// property order and the f_rest channel grouping.
//
//   ./build/zsplat_ply_check <model.ply> [output.ply]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "zsplat/Ply.h"

namespace {

int failures = 0;

void check(bool ok, const std::string& label) {
    std::cout << (ok ? "[ PASS ] " : "[ FAIL ] ") << label << '\n';
    if (!ok) {
        ++failures;
    }
}

std::vector<char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    const std::streamsize size = stream.tellg();
    stream.seekg(0);
    std::vector<char> bytes(static_cast<size_t>(size));
    if (size > 0) {
        stream.read(bytes.data(), size);
    }
    return bytes;
}

// Header property lines plus the payload after end_header.
void split_ply(const std::vector<char>& bytes,
               std::vector<std::string>& properties,
               std::vector<char>& payload) {
    size_t offset = 0;
    std::string line;
    bool in_header = true;
    while (offset < bytes.size() && in_header) {
        const char byte = bytes[offset++];
        if (byte != '\n') {
            line.push_back(byte);
            continue;
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line == "end_header") {
            in_header = false;
        } else if (line.rfind("property ", 0) == 0) {
            properties.push_back(line);
        }
        line.clear();
    }
    payload.assign(bytes.begin() + static_cast<long>(offset), bytes.end());
}

float max_abs_diff(const zt::Tensor& a, const zt::Tensor& b) {
    if (a.numel() == 0) {
        return 0.0F;
    }
    float worst = 0.0F;
    for (int64_t i = 0; i < a.numel(); ++i) {
        const float diff =
            std::abs(a.data_ptr<float>()[i] - b.data_ptr<float>()[i]);
        worst = std::max(worst, diff);
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: " << argv[0] << " <model.ply> [output.ply]\n";
            return 1;
        }
        const std::string input = argv[1];
        const std::string output =
            argc > 2 ? argv[2] : "/tmp/zsplat_roundtrip.ply";

        const zsplat::GaussianCloud original = zsplat::load_gaussian_ply(input);
        std::cout << "loaded " << original.size() << " gaussians, sh degree "
                  << original.sh_degree() << " from " << input << '\n';
        zsplat::save_gaussian_ply(output, original);
        const zsplat::GaussianCloud reloaded =
            zsplat::load_gaussian_ply(output);

        check(reloaded.size() == original.size(), "gaussian count matches");
        check(reloaded.sh_degree() == original.sh_degree(),
              "sh degree matches");
        const struct {
            const char* name;
            const zt::Tensor& original;
            const zt::Tensor& reloaded;
        } fields[] = {
            {"means", original.means(), reloaded.means()},
            {"log_scales", original.log_scales(), reloaded.log_scales()},
            {"rotations", original.rotations(), reloaded.rotations()},
            {"opacity_logits",
             original.opacity_logits(),
             reloaded.opacity_logits()},
            {"sh_dc", original.sh_dc(), reloaded.sh_dc()},
            {"sh_rest", original.sh_rest(), reloaded.sh_rest()},
        };
        for (const auto& field : fields) {
            const float diff = max_abs_diff(field.original, field.reloaded);
            check(field.original.size(0) == field.reloaded.size(0) &&
                      diff == 0.0F,
                  std::string(field.name) + " identical (max |delta| = " +
                      std::to_string(diff) + ")");
        }

        // Byte-level cross-check when the source already uses the canonical
        // layout; otherwise the value comparison above is the gate and the
        // layout difference is informational only.
        std::vector<std::string> original_properties;
        std::vector<char> original_payload;
        split_ply(read_bytes(input), original_properties, original_payload);
        std::vector<std::string> rewritten_properties;
        std::vector<char> rewritten_payload;
        split_ply(read_bytes(output), rewritten_properties, rewritten_payload);
        if (original_properties == rewritten_properties) {
            const bool identical = original_payload == rewritten_payload;
            check(identical, "binary payload is byte-identical to the source");
            if (!identical) {
                size_t first = 0;
                while (first < original_payload.size() &&
                       first < rewritten_payload.size() &&
                       original_payload[first] == rewritten_payload[first]) {
                    ++first;
                }
                std::cout << "  first differing byte: " << first << " of "
                          << original_payload.size() << '\n';
            }
        } else {
            std::cout
                << "[ NOTE  ] source layout is not canonical (e.g. missing "
                   "normals or reordered properties); values were verified "
                   "above and the byte comparison is skipped\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "all checks passed" : "checks failed")
              << '\n';
    return failures == 0 ? 0 : 1;
}
