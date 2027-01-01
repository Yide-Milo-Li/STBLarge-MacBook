#pragma once

// What macOS says about the machine's memory and about this process, in one cheap sample.

#include <cstdint>

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace stbl::metal::engine {

// Bytes, except where a name says otherwise.
struct MemorySample {
    uint64_t free = 0;         // neither speculative nor in use
    uint64_t file_backed = 0;  // cached files, dropped without a write if they are clean
    uint64_t compressed = 0;   // held by the compressor
    uint64_t compressions = 0, swapouts = 0;  // pages since the machine started
    uint32_t pressure = 0;     // 1 normal, 2 warning, 4 critical, 0 unknown
    uint64_t footprint = 0;    // of this process, as Activity Monitor and the limits of macOS count it
    uint64_t resident = 0;     // of this process, shared pages included

    uint64_t available() const { return free + file_backed; }
};

// False if the system refuses a counter, and always away from macOS.
inline bool sample_memory(MemorySample &out) {
    out = {};
#ifdef __APPLE__
    const host_t host = mach_host_self();
    vm_size_t page = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool ok = host_page_size(host, &page) == KERN_SUCCESS &&
                    host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS &&
                    count >= HOST_VM_INFO64_REV1_COUNT;
    mach_port_deallocate(mach_task_self(), host);
    if (!ok || vm.speculative_count > vm.free_count) return false;
    // XNU counts speculative pages both as free and as file-backed.
    out.free = uint64_t{vm.free_count - vm.speculative_count} * page;
    out.file_backed = uint64_t{vm.external_page_count} * page;
    out.compressed = uint64_t{vm.compressor_page_count} * page;
    out.compressions = vm.compressions;
    out.swapouts = vm.swapouts;
    int level = 0;
    size_t size = sizeof level;
    if (!sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nullptr, 0) && level > 0)
        out.pressure = static_cast<uint32_t>(level);
    task_vm_info_data_t task{};
    count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&task), &count) != KERN_SUCCESS ||
        count < TASK_VM_INFO_REV1_COUNT) return false;
    out.footprint = task.phys_footprint;
    out.resident = task.resident_size;
    return true;
#else
    return false;
#endif
}

}  // namespace stbl::metal::engine
