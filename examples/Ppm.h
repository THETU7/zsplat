#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ztensor/zt/Tensor.h"

namespace zsplat_example {

inline void write_ppm(const zt::Tensor& image, const std::string& path) {
    const int64_t height = image.size(1);
    const int64_t width = image.size(2);
    const int64_t plane = width * height;
    const float* rgb = image.data_ptr<float>();
    std::ofstream output(path, std::ios::binary);
    output << "P6\n" << width << ' ' << height << "\n255\n";
    std::vector<unsigned char> row(static_cast<size_t>(3 * width));
    for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float value = rgb[c * plane + y * width + x];
                row[3 * x + c] = static_cast<unsigned char>(std::lround(
                    255.0F * std::fmin(1.0F, std::fmax(0.0F, value))));
            }
        }
        output.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(row.size()));
    }
    output.close();
    if (!output) {
        throw std::runtime_error("could not write " + path);
    }
}

}  // namespace zsplat_example
