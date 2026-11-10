#include "zsplat/Ply.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/utility/Log.h"

#include "miniply.h"

namespace zsplat {
namespace {

constexpr int kMaxShDegree = 3;

// Numeric suffix of names such as f_rest_12; returns -1 when `name` does
// not start with `prefix`. Throws when the prefix matches but the suffix is
// missing or not a plain number.
int64_t numeric_suffix(const std::string& name,
                       const std::string& prefix,
                       const std::string& path) {
    if (name.size() <= prefix.size() ||
        name.compare(0, prefix.size(), prefix) != 0) {
        return -1;
    }
    const std::string digits = name.substr(prefix.size());
    const bool numeric = !digits.empty() && digits.size() <= 18 &&
                         std::all_of(digits.begin(), digits.end(), [](char c) {
                             return c >= '0' && c <= '9';
                         });
    ZT_CHECK(
        numeric, "{}: property {} has a malformed numeric suffix", path, name);
    return std::stoll(digits);
}

struct VertexFields {
    // Property index by exact name for every non-rest gaussian field.
    std::unordered_map<std::string, uint32_t> index_of;
    // Property index of f_rest_j at entry j.
    std::vector<uint32_t> rest_property_of_coefficient;
};

// Validates and indexes the gaussian fields inside the vertex element:
// exact names x/y/z/opacity, indexed families f_dc_*/scale_*/rot_* and the
// dense f_rest_* run. Everything else (normals, extras) is ignored. All
// recognized properties must be float32 and not lists.
VertexFields map_vertex_fields(const miniply::PLYElement& vertex,
                               const std::string& path) {
    VertexFields fields;
    const std::vector<std::pair<const char*, int64_t>> indexed_fields = {
        {"f_dc_", 3}, {"scale_", 3}, {"rot_", 4}};
    for (size_t p = 0; p < vertex.properties.size(); ++p) {
        const miniply::PLYProperty& property = vertex.properties[p];
        const std::string& name = property.name;

        int64_t rest_coefficient = numeric_suffix(name, "f_rest_", path);
        if (rest_coefficient >= 0) {
            ZT_CHECK(property.countType == miniply::PLYPropertyType::None &&
                         property.type == miniply::PLYPropertyType::Float,
                     "{}: property {} must be a plain float32",
                     path,
                     name);
            const auto size = fields.rest_property_of_coefficient.size();
            if (static_cast<size_t>(rest_coefficient) >= size) {
                fields.rest_property_of_coefficient.resize(
                    static_cast<size_t>(rest_coefficient) + 1,
                    miniply::kInvalidIndex);
            }
            ZT_CHECK(fields.rest_property_of_coefficient[static_cast<size_t>(
                         rest_coefficient)] == miniply::kInvalidIndex,
                     "{}: duplicate f_rest_{}",
                     path,
                     rest_coefficient);
            fields.rest_property_of_coefficient[static_cast<size_t>(
                rest_coefficient)] = static_cast<uint32_t>(p);
            continue;
        }

        bool recognized =
            name == "x" || name == "y" || name == "z" || name == "opacity";
        for (const auto& [prefix, width] : indexed_fields) {
            const int64_t index = numeric_suffix(name, prefix, path);
            if (index < 0) {
                continue;
            }
            ZT_CHECK(index < width,
                     "{}: unexpected property {} (valid indices are 0..{})",
                     path,
                     name,
                     width - 1);
            recognized = true;
            break;
        }
        if (!recognized) {
            continue;
        }
        ZT_CHECK(property.countType == miniply::PLYPropertyType::None &&
                     property.type == miniply::PLYPropertyType::Float,
                 "{}: property {} must be a plain float32",
                 path,
                 name);
        ZT_CHECK(fields.index_of.emplace(name, static_cast<uint32_t>(p)).second,
                 "{}: duplicate property {}",
                 path,
                 name);
    }

    const char* required[] = {"x",
                              "y",
                              "z",
                              "opacity",
                              "f_dc_0",
                              "f_dc_1",
                              "f_dc_2",
                              "scale_0",
                              "scale_1",
                              "scale_2",
                              "rot_0",
                              "rot_1",
                              "rot_2",
                              "rot_3"};
    for (const char* name : required) {
        ZT_CHECK(fields.index_of.count(name) == 1,
                 "{}: missing required property {}",
                 path,
                 name);
    }
    for (uint32_t index : fields.rest_property_of_coefficient) {
        ZT_CHECK(index != miniply::kInvalidIndex,
                 "{}: f_rest_* indices must form a dense run from 0",
                 path);
    }
    return fields;
}

// Spherical harmonic degree implied by the f_rest property count.
int infer_sh_degree(const std::vector<uint32_t>& rest_properties,
                    const std::string& path) {
    const int64_t total = static_cast<int64_t>(rest_properties.size());
    ZT_CHECK(total % 3 == 0,
             "{}: f_rest property count {} is not a multiple of 3",
             path,
             total);
    const int64_t per_channel = total / 3;
    for (int degree = 0; degree <= kMaxShDegree; ++degree) {
        if (per_channel == sh_rest_count(degree)) {
            return degree;
        }
    }
    ZT_CHECK(per_channel == 0,
             "{}: {} f_rest properties per channel do not match degrees 0..3",
             path,
             per_channel);
    return 0;
}

// Row-major strided accessor for the cloud's possibly non-contiguous
// tensors; indices count elements along each dimension.
template<typename... Indices>
float tensor_at(const zt::Tensor& tensor, Indices... index) {
    const int64_t indices[] = {static_cast<int64_t>(index)...};
    int64_t element = 0;
    for (size_t d = 0; d < sizeof...(Indices); ++d) {
        element += indices[d] * tensor.stride(static_cast<int64_t>(d));
    }
    return *(tensor.data_ptr<float>() + element);
}

void extract_columns(const miniply::PLYReader& reader,
                     const std::unordered_map<std::string, uint32_t>& fields,
                     std::initializer_list<const char*> names,
                     float* dest,
                     const std::string& path) {
    std::vector<uint32_t> indices;
    indices.reserve(names.size());
    for (const char* name : names) {
        indices.push_back(fields.at(name));
    }
    ZT_CHECK(reader.extract_properties(indices.data(),
                                       static_cast<uint32_t>(indices.size()),
                                       miniply::PLYPropertyType::Float,
                                       dest),
             "{}: failed to extract {}",
             path,
             *names.begin());
}

}  // namespace

GaussianCloud load_gaussian_ply(const std::string& path) {
    miniply::PLYReader reader(path.c_str());
    ZT_CHECK(reader.valid(), "{}: not a readable PLY file", path);
    ZT_CHECK(reader.file_type() == miniply::PLYFileType::Binary,
             "{}: only binary little-endian PLY is supported",
             path);

    // Walk to the vertex element; earlier elements are skipped unread.
    bool found_vertex = false;
    while (reader.has_element()) {
        if (reader.element_is("vertex")) {
            ZT_CHECK(reader.load_element(), "{}: truncated vertex data", path);
            found_vertex = true;
            break;
        }
        reader.next_element();
    }
    ZT_CHECK(found_vertex, "{}: no vertex element", path);
    const miniply::PLYElement* vertex = reader.element();
    const int64_t count = vertex->count;

    const VertexFields fields = map_vertex_fields(*vertex, path);
    const int sh_degree =
        infer_sh_degree(fields.rest_property_of_coefficient, path);
    const int64_t rest = sh_rest_count(sh_degree);

    zt::Tensor means = zt::empty({count, 3});
    zt::Tensor log_scales = zt::empty({count, 3});
    zt::Tensor rotations = zt::empty({count, 4});
    zt::Tensor opacity_logits = zt::empty({count, 1});
    zt::Tensor sh_dc = zt::empty({count, 3});
    zt::Tensor sh_rest = zt::empty({count, rest, 3});
    extract_columns(reader,
                    fields.index_of,
                    {"x", "y", "z"},
                    means.data_ptr<float>(),
                    path);
    extract_columns(reader,
                    fields.index_of,
                    {"scale_0", "scale_1", "scale_2"},
                    log_scales.data_ptr<float>(),
                    path);
    extract_columns(reader,
                    fields.index_of,
                    {"rot_0", "rot_1", "rot_2", "rot_3"},
                    rotations.data_ptr<float>(),
                    path);
    extract_columns(reader,
                    fields.index_of,
                    {"opacity"},
                    opacity_logits.data_ptr<float>(),
                    path);
    extract_columns(reader,
                    fields.index_of,
                    {"f_dc_0", "f_dc_1", "f_dc_2"},
                    sh_dc.data_ptr<float>(),
                    path);

    if (rest > 0) {
        // Properties arrive channel-major (f_rest_j is coefficient j % K of
        // channel j / K); repack into the [N, K, 3] channel-last layout.
        std::vector<float> interleaved(static_cast<size_t>(count) * 3 *
                                       static_cast<size_t>(rest));
        ZT_CHECK(reader.extract_properties(
                     fields.rest_property_of_coefficient.data(),
                     static_cast<uint32_t>(
                         fields.rest_property_of_coefficient.size()),
                     miniply::PLYPropertyType::Float,
                     interleaved.data()),
                 "{}: failed to extract f_rest_*",
                 path);
        float* rest_ptr = sh_rest.data_ptr<float>();
        for (int64_t n = 0; n < count; ++n) {
            for (int64_t j = 0; j < 3 * rest; ++j) {
                const int64_t coefficient = j % rest;
                const int64_t channel = j / rest;
                rest_ptr[(n * rest + coefficient) * 3 + channel] =
                    interleaved[static_cast<size_t>(n * 3 * rest + j)];
            }
        }
    }

    return GaussianCloud(means,
                         log_scales,
                         rotations,
                         opacity_logits,
                         sh_dc,
                         sh_rest,
                         sh_degree);
}

void save_gaussian_ply(const std::string& path, const GaussianCloud& cloud) {
    const int64_t count = cloud.size();
    const int64_t rest = sh_rest_count(cloud.sh_degree());
    const int64_t fields =
        17 + 3 * rest;  // 3 xyz + 3 normals + 3 dc + 1 opacity + 3 scale +
                        // 4 rot + 3K rest coefficients.

    // Stage the parameters on the host first: .cpu() keeps sharing the
    // storage of CPU tensors and copies once for other devices. The locals
    // hold any temporary copy alive through the row loop below.
    const zt::Tensor means = cloud.means().cpu();
    const zt::Tensor log_scales = cloud.log_scales().cpu();
    const zt::Tensor rotations = cloud.rotations().cpu();
    const zt::Tensor opacity_logits = cloud.opacity_logits().cpu();
    const zt::Tensor sh_dc = cloud.sh_dc().cpu();
    const zt::Tensor sh_rest = cloud.sh_rest().cpu();

    std::string header = "ply\nformat binary_little_endian 1.0\n";
    header += "element vertex " + std::to_string(count) + "\n";
    auto add = [&header](const std::string& name) {
        header += "property float " + name + "\n";
    };
    add("x");
    add("y");
    add("z");
    add("nx");
    add("ny");
    add("nz");
    add("f_dc_0");
    add("f_dc_1");
    add("f_dc_2");
    for (int64_t j = 0; j < 3 * rest; ++j) {
        add("f_rest_" + std::to_string(j));
    }
    add("opacity");
    add("scale_0");
    add("scale_1");
    add("scale_2");
    add("rot_0");
    add("rot_1");
    add("rot_2");
    add("rot_3");
    header += "end_header\n";

    std::ofstream stream(path, std::ios::binary);
    ZT_CHECK(stream, "cannot open {}", path);
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));

    std::vector<float> row(static_cast<size_t>(fields));
    for (int64_t n = 0; n < count; ++n) {
        size_t column = 0;
        row[column++] = tensor_at(means, n, 0);
        row[column++] = tensor_at(means, n, 1);
        row[column++] = tensor_at(means, n, 2);
        row[column++] = 0.0F;  // normals
        row[column++] = 0.0F;
        row[column++] = 0.0F;
        row[column++] = tensor_at(sh_dc, n, 0);
        row[column++] = tensor_at(sh_dc, n, 1);
        row[column++] = tensor_at(sh_dc, n, 2);
        for (int64_t j = 0; j < 3 * rest; ++j) {
            row[column++] = tensor_at(sh_rest, n, j % rest, j / rest);
        }
        row[column++] = tensor_at(opacity_logits, n, 0);
        row[column++] = tensor_at(log_scales, n, 0);
        row[column++] = tensor_at(log_scales, n, 1);
        row[column++] = tensor_at(log_scales, n, 2);
        row[column++] = tensor_at(rotations, n, 0);
        row[column++] = tensor_at(rotations, n, 1);
        row[column++] = tensor_at(rotations, n, 2);
        row[column++] = tensor_at(rotations, n, 3);
        stream.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
    ZT_CHECK(stream, "cannot write {}", path);
}

}  // namespace zsplat
