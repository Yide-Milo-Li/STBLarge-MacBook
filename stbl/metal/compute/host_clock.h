#pragma once

#include <time.h>

namespace stbl::metal::compute {

// Mach absolute time in seconds, the clock of GPUStartTime and GPUEndTime. macOS only.
inline double host_seconds() {
    return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9;
}

}  // namespace stbl::metal::compute
