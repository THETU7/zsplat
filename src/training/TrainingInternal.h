#pragma once

#include "zsplat/Training.h"

namespace zsplat {
// Shared order of Trainer parameters, moments and learning rates.
constexpr std::size_t kMeans = 0;
constexpr std::size_t kLogScales = 1;
constexpr std::size_t kRotations = 2;
constexpr std::size_t kOpacity = 3;
constexpr std::size_t kShDc = 4;
constexpr std::size_t kShRest = 5;

namespace detail {
inline zt::ScalarType moment_type(const TrainingOptions& o, size_t group) {
    if (o.compact_adam) return group == kShRest ? zt::kByte : zt::kBFloat16;
    return o.compact_sh && group == kShRest ? zt::kBFloat16 : zt::kFloat;
}
inline int64_t moment_savings(const TrainingOptions& o, int64_t higher) {
    // Per row, relative to three FP32 copies of all parameters.
    return (o.compact_sh ? 18 * higher : 0) +
           (o.compact_adam ? 56 + 6 * higher : 0);
}

std::size_t sample_view(uint64_t seed,
                        uint64_t iteration,
                        std::size_t view_count);
void validate_options(const TrainingOptions&);
}  // namespace detail
}  // namespace zsplat
