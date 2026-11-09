#include "zsplat/Colmap.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/utility/Log.h"

namespace zsplat {
namespace {

// COLMAP binary files are little-endian, as is the host we require here.
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "COLMAP readers assume a little-endian host"
#endif

constexpr int32_t kColmapPinholeModelId = 1;

std::vector<char> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    ZT_CHECK(stream, "cannot open {}", path);
    const std::streamsize size = stream.tellg();
    stream.seekg(0);
    std::vector<char> bytes(size > 0 ? static_cast<size_t>(size) : 0);
    if (!bytes.empty()) {
        stream.read(bytes.data(), size);
    }
    ZT_CHECK(stream, "cannot read {}", path);
    return bytes;
}

// Bounds-checked cursor over one file's bytes.
class ByteReader {
public:
    ByteReader(std::vector<char> bytes, std::string label)
        : bytes_(std::move(bytes)), label_(std::move(label)) {}

    size_t remaining() const { return bytes_.size() - offset_; }

    template<typename T>
    T read() {
        ZT_CHECK(remaining() >= sizeof(T),
                 "{}: unexpected end of file at byte {}",
                 label_,
                 offset_);
        T value;
        std::memcpy(&value, bytes_.data() + offset_, sizeof(T));
        offset_ += sizeof(T);
        return value;
    }

    double read_double() { return read<double>(); }

    std::string read_cstring() {
        size_t end = offset_;
        while (end < bytes_.size() && bytes_[end] != '\0') {
            ++end;
        }
        ZT_CHECK(end < bytes_.size(),
                 "{}: unterminated string at byte {}",
                 label_,
                 offset_);
        std::string value(bytes_.data() + offset_, end - offset_);
        offset_ = end + 1;
        return value;
    }

    void skip(size_t count) {
        ZT_CHECK(remaining() >= count,
                 "{}: unexpected end of file at byte {}",
                 label_,
                 offset_);
        offset_ += count;
    }

private:
    std::vector<char> bytes_;
    std::string label_;
    size_t offset_ = 0;
};

// Reads the pixel size from a JPEG by locating its first SOF marker. Only
// the header is consumed; the entropy-coded image data is never touched.
std::pair<uint32_t, uint32_t> read_jpeg_size(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    ZT_CHECK(stream, "cannot open {}", path);
    auto read_byte = [&stream]() -> int {
        char byte = 0;
        if (!stream.get(byte)) return -1;
        return static_cast<unsigned char>(byte);
    };
    auto read_u16 = [&read_byte, &path]() -> int {  // JPEG is big-endian.
        const int hi = read_byte();
        const int lo = read_byte();
        ZT_CHECK(hi >= 0 && lo >= 0, "{}: truncated JPEG header", path);
        return hi * 256 + lo;
    };
    ZT_CHECK(read_byte() == 0xFF && read_byte() == 0xD8,
             "{}: not a JPEG (missing SOI marker)",
             path);
    for (;;) {
        int byte = read_byte();
        ZT_CHECK(byte >= 0, "{}: no SOF marker before end of file", path);
        if (byte != 0xFF) {
            continue;  // Resynchronize on the next marker prefix.
        }
        int marker = read_byte();
        while (marker == 0xFF) {
            marker = read_byte();  // Fill bytes before the marker code.
        }
        ZT_CHECK(marker >= 0, "{}: truncated JPEG header", path);
        const bool standalone =
            marker == 0x01 || (marker >= 0xD0 && marker <= 0xD9);
        if (standalone) {
            continue;  // RST, TEM, SOI, EOI carry no length.
        }
        const int length = read_u16();
        ZT_CHECK(length >= 2, "{}: JPEG segment shorter than its length", path);
        const bool is_sof = marker >= 0xC0 && marker <= 0xCF &&
                            marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if (is_sof) {
            ZT_CHECK(length >= 7, "{}: undersized SOF segment", path);
            ZT_CHECK(read_byte() >= 0, "{}: truncated JPEG header", path);
            const int height = read_u16();
            const int width = read_u16();
            ZT_CHECK(height > 0 && width > 0, "{}: zero SOF extent", path);
            return {static_cast<uint32_t>(width),
                    static_cast<uint32_t>(height)};
        }
        ZT_CHECK(marker != 0xDA, "{}: no SOF marker before SOS", path);
        stream.seekg(static_cast<std::streamoff>(length) - 2, std::ios::cur);
        ZT_CHECK(stream, "{}: truncated JPEG header", path);
    }
}

struct RawCamera {
    int64_t id = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
};

std::vector<RawCamera> parse_cameras(ByteReader& reader) {
    const uint64_t num_cameras = reader.read<uint64_t>();
    std::vector<RawCamera> cameras;
    cameras.reserve(num_cameras);
    for (uint64_t i = 0; i < num_cameras; ++i) {
        const int32_t id = reader.read<int32_t>();
        const int32_t model_id = reader.read<int32_t>();
        ZT_CHECK(
            model_id == kColmapPinholeModelId,
            "camera {}: only PINHOLE (model {}) is supported, got model {}",
            id,
            kColmapPinholeModelId,
            model_id);
        RawCamera camera;
        camera.id = id;
        camera.width = reader.read<uint64_t>();
        camera.height = reader.read<uint64_t>();
        ZT_CHECK(camera.width > 0 && camera.height > 0,
                 "camera {}: zero image extent",
                 id);
        camera.fx = reader.read_double();
        camera.fy = reader.read_double();
        camera.cx = reader.read_double();
        camera.cy = reader.read_double();
        cameras.push_back(camera);
    }
    ZT_CHECK(reader.remaining() == 0,
             "cameras.bin: {} trailing bytes",
             reader.remaining());
    return cameras;
}

struct RawImage {
    int64_t id = 0;
    std::string name;
    int64_t camera_id = -1;
    std::array<float, 4> rotation_wxyz = {1.0F, 0.0F, 0.0F, 0.0F};
    std::array<float, 3> translation = {0.0F, 0.0F, 0.0F};
    zt::Tensor keypoints;    // [K, 2] float32
    zt::Tensor point3D_ids;  // [K] int64
};

std::vector<RawImage> parse_images(ByteReader& reader) {
    const uint64_t num_images = reader.read<uint64_t>();
    std::vector<RawImage> images;
    images.reserve(num_images);
    for (uint64_t i = 0; i < num_images; ++i) {
        RawImage image;
        image.id = reader.read<int32_t>();
        for (float& q : image.rotation_wxyz) {
            q = static_cast<float>(reader.read_double());
        }
        for (float& t : image.translation) {
            t = static_cast<float>(reader.read_double());
        }
        image.camera_id = reader.read<int32_t>();
        image.name = reader.read_cstring();
        const uint64_t num_points2D = reader.read<uint64_t>();
        image.keypoints = zt::empty({static_cast<int64_t>(num_points2D), 2});
        image.point3D_ids = zt::empty({static_cast<int64_t>(num_points2D)},
                                      zt::TensorOptions().dtype(zt::kLong));
        float* keypoint_ptr = image.keypoints.data_ptr<float>();
        int64_t* id_ptr = image.point3D_ids.data_ptr<int64_t>();
        for (uint64_t k = 0; k < num_points2D; ++k) {
            keypoint_ptr[2 * k] = static_cast<float>(reader.read_double());
            keypoint_ptr[2 * k + 1] = static_cast<float>(reader.read_double());
            id_ptr[k] = reader.read<int64_t>();
        }
        images.push_back(std::move(image));
    }
    ZT_CHECK(reader.remaining() == 0,
             "images.bin: {} trailing bytes",
             reader.remaining());
    return images;
}

}  // namespace

Scene load_colmap_sparse(const ColmapSparseOptions& options) {
    Scene scene;

    std::vector<RawCamera> raw_cameras;
    {
        ByteReader reader(read_file(options.sparse_dir + "/cameras.bin"),
                          "cameras.bin");
        raw_cameras = parse_cameras(reader);
    }
    std::vector<RawImage> raw_images;
    {
        ByteReader reader(read_file(options.sparse_dir + "/images.bin"),
                          "images.bin");
        raw_images = parse_images(reader);
    }
    {
        ByteReader reader(read_file(options.sparse_dir + "/points3D.bin"),
                          "points3D.bin");
        const uint64_t num_points = reader.read<uint64_t>();
        scene.points.xyz = zt::empty({static_cast<int64_t>(num_points), 3});
        scene.points.rgb = zt::empty({static_cast<int64_t>(num_points), 3},
                                     zt::TensorOptions().dtype(zt::kByte));
        float* xyz_ptr = scene.points.xyz.data_ptr<float>();
        uint8_t* rgb_ptr = scene.points.rgb.data_ptr<uint8_t>();
        for (uint64_t p = 0; p < num_points; ++p) {
            const int64_t point_id = reader.read<int64_t>();
            const auto [it, inserted] =
                scene.points.row_of_id.emplace(point_id, p);
            ZT_CHECK(inserted, "duplicate point3D id {}", point_id);
            for (int c = 0; c < 3; ++c) {
                xyz_ptr[3 * p + c] = static_cast<float>(reader.read_double());
            }
            for (int c = 0; c < 3; ++c) {
                rgb_ptr[3 * p + c] = static_cast<uint8_t>(reader.read<char>());
            }
            reader.skip(sizeof(double));  // Reprojection error.
            const uint64_t track_length = reader.read<uint64_t>();
            reader.skip(track_length * 8);  // (image_id, point2D_idx) pairs.
        }
        ZT_CHECK(reader.remaining() == 0,
                 "points3D.bin: {} trailing bytes",
                 reader.remaining());
    }

    scene.cameras.reserve(raw_cameras.size());
    for (const RawCamera& raw : raw_cameras) {
        Camera camera;
        camera.id = raw.id;
        camera.intrinsics.width = static_cast<int64_t>(raw.width);
        camera.intrinsics.height = static_cast<int64_t>(raw.height);
        camera.intrinsics.fx = static_cast<float>(raw.fx);
        camera.intrinsics.fy = static_cast<float>(raw.fy);
        camera.intrinsics.cx = static_cast<float>(raw.cx);
        camera.intrinsics.cy = static_cast<float>(raw.cy);
        scene.cameras.push_back(camera);
    }

    scene.images.reserve(raw_images.size());
    for (RawImage& raw : raw_images) {
        Image image;
        image.id = raw.id;
        image.name = std::move(raw.name);
        image.camera_id = raw.camera_id;
        image.pose.rotation_wxyz = raw.rotation_wxyz;
        image.pose.translation = raw.translation;
        image.keypoints = std::move(raw.keypoints);
        image.point3D_ids = std::move(raw.point3D_ids);
        scene.images.push_back(std::move(image));
    }

    // Cross-reference validation: duplicate camera and image ids are
    // ambiguous, shared intrinsics must exist, and observed points must
    // resolve.
    std::unordered_set<int64_t> camera_ids;
    for (const Camera& camera : scene.cameras) {
        ZT_CHECK(camera_ids.insert(camera.id).second,
                 "duplicate camera id {}",
                 camera.id);
    }
    std::unordered_set<int64_t> image_ids;
    for (const Image& image : scene.images) {
        ZT_CHECK(image_ids.insert(image.id).second,
                 "duplicate image id {}",
                 image.id);
        ZT_CHECK(scene.camera(image.camera_id) != nullptr,
                 "image {} references unknown camera {}",
                 image.id,
                 image.camera_id);
        const int64_t num_keypoints = image.point3D_ids.size(0);
        for (int64_t k = 0; k < num_keypoints; ++k) {
            const int64_t point_id = image.point3D_ids.data_ptr<int64_t>()[k];
            if (point_id == -1) {
                continue;
            }
            ZT_CHECK(scene.points.point_row(point_id) >= 0,
                     "image {} keypoint {} references unknown point3D {}",
                     image.id,
                     k,
                     point_id);
        }
    }

    // Optional rescaling to the actual size of the images in image_dir.
    if (!options.image_dir.empty()) {
        std::unordered_map<int64_t, std::pair<uint32_t, uint32_t>> actual_size;
        for (const Image& image : scene.images) {
            const auto size =
                read_jpeg_size(options.image_dir + "/" + image.name);
            const auto [it, inserted] =
                actual_size.emplace(image.camera_id, size);
            ZT_CHECK(inserted || it->second == size,
                     "images {} share camera {} but differ in pixel size",
                     image.id,
                     image.camera_id);
        }
        for (Camera& camera : scene.cameras) {
            const auto it = actual_size.find(camera.id);
            if (it == actual_size.end()) {
                continue;  // Camera without images keeps cameras.bin values.
            }
            const double width_ratio =
                static_cast<double>(it->second.first) /
                static_cast<double>(camera.intrinsics.width);
            const double height_ratio =
                static_cast<double>(it->second.second) /
                static_cast<double>(camera.intrinsics.height);
            camera.intrinsics.fx =
                static_cast<float>(camera.intrinsics.fx * width_ratio);
            camera.intrinsics.cx =
                static_cast<float>(camera.intrinsics.cx * width_ratio);
            camera.intrinsics.fy =
                static_cast<float>(camera.intrinsics.fy * height_ratio);
            camera.intrinsics.cy =
                static_cast<float>(camera.intrinsics.cy * height_ratio);
            camera.intrinsics.width = it->second.first;
            camera.intrinsics.height = it->second.second;
        }
    }

    return scene;
}

}  // namespace zsplat
