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
std::size_t sample_view(uint64_t seed,
                        uint64_t iteration,
                        std::size_t view_count);
void validate_options(const TrainingOptions&);
}  // namespace detail
}  // namespace zsplat
