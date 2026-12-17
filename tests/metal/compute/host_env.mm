#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "host_env.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <sys/sysctl.h>
#include <sys/resource.h>
#include <mach/mach.h>

namespace stbl::metal::compute::selection {

namespace {

std::string query_sysctl_string(const char *name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) {
        return "";
    }
    std::string buf(len, '\0');
    if (sysctlbyname(name, buf.data(), &len, nullptr, 0) != 0) {
        return "";
    }
    while (!buf.empty() && buf.back() == '\0') {
        buf.pop_back();
    }
    return buf;
}

std::string query_thermal_state() {
    @autoreleasepool {
        const NSProcessInfoThermalState state = [[NSProcessInfo processInfo] thermalState];
        switch (state) {
            case NSProcessInfoThermalStateNominal: return "nominal";
            case NSProcessInfoThermalStateFair: return "fair";
            case NSProcessInfoThermalStateSerious: return "serious";
            case NSProcessInfoThermalStateCritical: return "critical";
        }
        return "";
    }
}

std::string query_power_source() {
    FILE *p = popen("/usr/bin/pmset -g batt 2>/dev/null", "r");
    if (!p) return "";
    char line[256] = {};
    std::string out;
    if (fgets(line, sizeof line, p)) {
        // Inspect only line 1 for the power source label; discard battery ID/serial lines.
        if (strstr(line, "AC Power") != nullptr) {
            out = "ac_power";
        } else if (strstr(line, "Battery Power") != nullptr) {
            out = "battery_power";
        }
    }
    while (fgets(line, sizeof line, p)) {
    }
    pclose(p);
    return out;
}

std::string query_power_mode() {
    FILE *p = popen("/usr/bin/pmset -g 2>/dev/null", "r");
    if (!p) return "";
    char line[256] = {};
    std::string out;
    while (fgets(line, sizeof line, p)) {
        char key[64] = {};
        int val = -1;
        if (sscanf(line, " %63s %d", key, &val) == 2 && strcmp(key, "powermode") == 0) {
            if (val == 0) out = "automatic";
            else if (val == 1) out = "low_power";
            else if (val == 2) out = "high_power";
        }
    }
    pclose(p);
    return out;
}

}  // namespace

HostEnvironment capture_host_environment_start() {
    HostEnvironment env;
    env.os_name = "macOS";
    env.os_version = query_sysctl_string("kern.osproductversion");
    env.os_build = query_sysctl_string("kern.osversion");
    env.kernel_release = query_sysctl_string("kern.osrelease");
    env.architecture = query_sysctl_string("hw.machine");
    env.power_source = query_power_source();
    env.power_mode = query_power_mode();
    @autoreleasepool {
        if (@available(macOS 12.0, *)) {
            env.has_low_power_mode = true;
            env.low_power_mode = ([[NSProcessInfo processInfo] isLowPowerModeEnabled] == YES);
        }
    }
    env.thermal_state_start = query_thermal_state();
    return env;
}

void capture_host_environment_end(HostEnvironment &env) {
    env.thermal_state_end = query_thermal_state();
}

bool sample_memory(MemorySample &s) {
    @autoreleasepool {
        // Same device selection as Dispatcher::create. Sample outside submissions.
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return false;
        s.device_bytes = device.currentAllocatedSize;
        s.recommended_bytes = device.recommendedMaxWorkingSetSize;
    }
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    auto host = mach_host_self();
    const auto rc = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    task_vm_info_data_t task{};
    count = TASK_VM_INFO_COUNT;
    rusage usage{};
    size_t size = sizeof(s.pressure);
    if (rc != KERN_SUCCESS ||
        task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&task), &count) != KERN_SUCCESS ||
        getrusage(RUSAGE_SELF, &usage) ||
        sysctlbyname("kern.memorystatus_vm_pressure_level", &s.pressure, &size, nullptr, 0)) return false;
    s.footprint_bytes = task.phys_footprint;
    s.peak_rss_bytes = usage.ru_maxrss;
    s.pageins = vm.pageins;
    s.pageouts = vm.pageouts;
    s.swapins = vm.swapins;
    s.swapouts = vm.swapouts;
    return true;
}

}  // namespace stbl::metal::compute::selection
