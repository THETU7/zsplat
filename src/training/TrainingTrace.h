#pragma once

#include <cstdint>

namespace zsplat::detail {
// Only the single-threaded diagnostic executable installs a phase observer.
#ifdef ZSPLAT_TRAINING_TRACE
inline thread_local void (*training_observer)(const char*,
                                              int64_t,
                                              int64_t) = nullptr;
inline void training_phase(const char* name,
                           int64_t visible = 0,
                           int64_t elements = 0) {
    if (training_observer) training_observer(name, visible, elements);
}
#else
inline void training_phase(const char*, int64_t = 0, int64_t = 0) {}
#endif
}  // namespace zsplat::detail
