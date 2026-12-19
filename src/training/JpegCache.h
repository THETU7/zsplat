#pragma once

#include <charconv>
#include <cstddef>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ztensor/zt/utility/Log.h"

namespace zsplat {

inline std::size_t jpeg_cache_limit(const char* value) {
    constexpr std::size_t mib = 1024 * 1024;
    if (!value) return 512 * mib;
    const auto* end = value + std::string_view(value).size();
    std::size_t limit = 0;
    const auto parsed = std::from_chars(value, end, limit);
    ZT_CHECK(parsed.ec == std::errc{} && parsed.ptr == end &&
                 limit <= std::numeric_limits<std::size_t>::max() / mib,
             "invalid ZSPLAT_JPEG_CACHE_MIB: {}",
             value);
    return limit * mib;
}

// One cache per training run. Input files must remain unchanged during the
// run. Only retained JPEG payloads count towards the host memory budget.
class JpegCache {
public:
    using Bytes = std::shared_ptr<const std::vector<unsigned char>>;

    explicit JpegCache(std::size_t limit) : limit_(limit) {}
    JpegCache(const JpegCache&) = delete;
    JpegCache& operator=(const JpegCache&) = delete;

    Bytes load(const std::string& path) {
        auto found = index_.find(path);
        if (found != index_.end()) {
            ++hits_;
            entries_.splice(entries_.begin(), entries_, found->second);
            return found->second->bytes;
        }

        std::ifstream file(path, std::ios::binary | std::ios::ate);
        ZT_CHECK(file.good(), "could not open {}", path);
        const std::streamoff size = file.tellg();
        ZT_CHECK(size > 0, "could not read {}", path);
        file.seekg(0);
        auto bytes = std::make_shared<std::vector<unsigned char>>(
            static_cast<std::size_t>(size));
        file.read(reinterpret_cast<char*>(bytes->data()), size);
        ZT_CHECK(file.good(), "could not read {}", path);
        ++misses_;
        if (bytes->size() > limit_) return bytes;

        while (used_ > limit_ - bytes->size()) {
            const auto& oldest = entries_.back();
            used_ -= oldest.bytes->size();
            index_.erase(oldest.path);
            entries_.pop_back();
            ++evictions_;
        }
        entries_.push_front({path, bytes});
        index_.emplace(path, entries_.begin());
        used_ += bytes->size();
        return bytes;
    }

    std::size_t used_bytes() const { return used_; }
    std::size_t hits() const { return hits_; }
    std::size_t misses() const { return misses_; }
    std::size_t evictions() const { return evictions_; }

private:
    struct Entry {
        std::string path;
        Bytes bytes;
    };
    const std::size_t limit_;
    std::size_t used_ = 0, hits_ = 0, misses_ = 0, evictions_ = 0;
    std::list<Entry> entries_;
    std::unordered_map<std::string, std::list<Entry>::iterator> index_;
};

}  // namespace zsplat
