#pragma once

#include <filesystem>

namespace probe {
// Single host thread, one CUDA device. End the trace before pool shutdown.
void start(const std::filesystem::path& output, bool nvtx_only);
void begin(int step, const char* phase);
void finish();
}  // namespace probe
