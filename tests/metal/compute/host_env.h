#pragma once

// Host OS, toolchain, power mode, and thermal state provenance helpers.
// Pure C++17 header: no Metal or Foundation dependencies; runtime macOS queries live in
// host_env.mm so host-only targets do not link Foundation or Metal.

#include <string>

#include "report.h"

namespace stbl::metal::compute::selection {

struct ToolchainInfo {
    std::string compiler;
    std::string cxx_standard;
    std::string flags_fingerprint;
};

struct HostEnvironment {
    std::string os_name;
    std::string os_version;
    std::string os_build;
    std::string kernel_release;
    std::string architecture;
    std::string power_source;         // "ac_power", "battery_power", or "" if unavailable
    std::string power_mode;           // "automatic", "low_power", "high_power", or "" if unavailable
    bool has_low_power_mode = false;  // false -> serialize low_power_mode as null
    bool low_power_mode = false;
    std::string thermal_state_start;  // "nominal", "fair", "serious", "critical", or ""
    std::string thermal_state_end;    // "nominal", "fair", "serious", "critical", or ""
};

inline bool is_valid_power_source(const std::string &s) {
    return s == "ac_power" || s == "battery_power";
}

inline bool is_valid_power_mode(const std::string &s) {
    return s == "automatic" || s == "low_power" || s == "high_power";
}

inline bool is_valid_thermal_state(const std::string &s) {
    return s == "nominal" || s == "fair" || s == "serious" || s == "critical";
}

inline bool is_thermal_throttled(const std::string &s) {
    return s == "serious" || s == "critical";
}

static inline ToolchainInfo current_toolchain_info() {
    ToolchainInfo info;
#ifdef __VERSION__
    info.compiler = __VERSION__;
#else
    info.compiler = "unknown";
#endif
#if __cplusplus >= 202002L
    info.cxx_standard = "c++20+";
#elif __cplusplus >= 201703L
    info.cxx_standard = "c++17";
#else
    info.cxx_standard = "c++" + std::to_string(static_cast<long>(__cplusplus));
#endif
    info.flags_fingerprint = report::qualification_build();
    return info;
}

inline std::string nullable_string_json(const std::string &s) {
    return s.empty() ? std::string("null") : report::json_escape(s);
}

inline std::string toolchain_json(const ToolchainInfo &tc) {
    return "{\"compiler\": " + nullable_string_json(tc.compiler) +
           ", \"cxx_standard\": " + nullable_string_json(tc.cxx_standard) +
           ", \"flags_fingerprint\": " + nullable_string_json(tc.flags_fingerprint) + "}";
}

inline std::string host_environment_json(const HostEnvironment &env) {
    std::string js = "{";
    js += "\"os_name\": " + nullable_string_json(env.os_name);
    js += ", \"os_version\": " + nullable_string_json(env.os_version);
    js += ", \"os_build\": " + nullable_string_json(env.os_build);
    js += ", \"kernel_release\": " + nullable_string_json(env.kernel_release);
    js += ", \"architecture\": " + nullable_string_json(env.architecture);
    js += ", \"power_source\": " + nullable_string_json(env.power_source);
    js += ", \"power_mode\": " + nullable_string_json(env.power_mode);
    js += ", \"low_power_mode\": ";
    if (!env.has_low_power_mode) {
        js += "null";
    } else {
        js += (env.low_power_mode ? "true" : "false");
    }
    js += ", \"thermal_state_start\": " + nullable_string_json(env.thermal_state_start);
    js += ", \"thermal_state_end\": " + nullable_string_json(env.thermal_state_end);
    js += "}";
    return js;
}

// Runtime macOS host queries implemented in host_env.mm.
HostEnvironment capture_host_environment_start();
void capture_host_environment_end(HostEnvironment &env);

struct MemorySample {
    uint64_t device_bytes = 0, recommended_bytes = 0;
    uint64_t footprint_bytes = 0, peak_rss_bytes = 0;
    uint64_t pageins = 0, pageouts = 0, swapins = 0, swapouts = 0;
    int pressure = 0;
};

bool sample_memory(MemorySample &s);

inline bool memory_pressure(const MemorySample &start, const MemorySample &now) {
    // File-backed page-ins are expected while loading weights. Swapping or
    // elevated system pressure disqualifies the run even if allocation succeeds.
    return now.pressure != 1 || now.swapins != start.swapins || now.swapouts != start.swapouts ||
           now.device_bytes > now.recommended_bytes;
}

}  // namespace stbl::metal::compute::selection
