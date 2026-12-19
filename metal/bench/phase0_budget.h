// The expert cache budget of the Phase 0 model suite.
//
// Host-only arithmetic, so the cases that need a machine we do not have (a 256 GB Ultra, a Pro
// with little memory left) run as plain tests.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace phase0 {

struct BudgetInput {
    uint64_t working_set_bytes = 0;  // MTLDevice.recommendedMaxWorkingSetSize
    uint64_t max_buffer_bytes = 0;   // MTLDevice.maxBufferLength: the cache is one buffer
    uint64_t slot_bytes = 0;
    uint64_t total_experts = 0;      // the cache holds each expert once at most
    uint64_t min_slots = 0;          // the capacity below which ExpertCache::create refuses
    // What has to fit beside the cache.
    uint64_t resident_bytes = 0;
    uint64_t kv_state_bytes = 0;     // KV cache and recurrent state
    uint64_t staging_bytes = 0;      // I/O staging, GPU scratch, n-gram row cache
    uint64_t headroom_bytes = 0;     // left free so the system does not compress or swap slots
};

struct Budget {
    bool ok = false;
    std::string error;
    uint64_t reserved_bytes = 0;  // everything beside the cache
    uint64_t memory_bytes = 0;    // working set less the reserve
    // Slots that memory_bytes holds. This is a raw capacity: on a large machine it exceeds the
    // number of experts, so it is not a cache size.
    uint64_t nominal_slots = 0;
    uint64_t buffer_slots = 0;    // slots one buffer of the device's maximum length holds
    uint64_t usable_slots = 0;    // the smallest of nominal, buffer and total experts
    uint64_t usable_bytes = 0;
    double usable_pct = 0.0;      // of total experts, never above 100
    const char *limit = "";       // which bound gave usable_slots: experts, max_buffer_length, memory
};

inline uint64_t saturating_add(uint64_t a, uint64_t b) {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

inline Budget compute_budget(const BudgetInput &in) {
    Budget b;
    if (in.working_set_bytes == 0 || in.max_buffer_bytes == 0) {
        b.error = "expert cache budget: the device reported no working set or buffer limit";
        return b;
    }
    if (in.slot_bytes == 0 || in.total_experts == 0) {
        b.error = "expert cache budget: slot size and expert count must be above zero";
        return b;
    }

    b.reserved_bytes = saturating_add(saturating_add(in.resident_bytes, in.kv_state_bytes),
                                      saturating_add(in.staging_bytes, in.headroom_bytes));
    b.memory_bytes = in.working_set_bytes > b.reserved_bytes ? in.working_set_bytes - b.reserved_bytes : 0;
    b.nominal_slots = b.memory_bytes / in.slot_bytes;
    b.buffer_slots = in.max_buffer_bytes / in.slot_bytes;

    // On a tie the report names the model first: "experts" then means every expert fits.
    b.usable_slots = in.total_experts;
    b.limit = "experts";
    if (b.buffer_slots < b.usable_slots) {
        b.usable_slots = b.buffer_slots;
        b.limit = "max_buffer_length";
    }
    if (b.nominal_slots < b.usable_slots) {
        b.usable_slots = b.nominal_slots;
        b.limit = "memory";
    }
    b.usable_bytes = b.usable_slots * in.slot_bytes;
    b.usable_pct = 100.0 * static_cast<double>(b.usable_slots) / static_cast<double>(in.total_experts);

    if (b.usable_slots < in.min_slots) {
        const double gib = static_cast<double>(1ULL << 30);
        char msg[512];
        snprintf(msg, sizeof(msg),
                 "expert cache budget: %llu slots fit (limit: %s), the cache needs at least %llu. "
                 "Working set %.2f GiB, reserved beside the cache %.2f GiB, largest buffer %.2f GiB, "
                 "slot %llu bytes",
                 static_cast<unsigned long long>(b.usable_slots), b.limit,
                 static_cast<unsigned long long>(in.min_slots), static_cast<double>(in.working_set_bytes) / gib,
                 static_cast<double>(b.reserved_bytes) / gib, static_cast<double>(in.max_buffer_bytes) / gib,
                 static_cast<unsigned long long>(in.slot_bytes));
        b.error = msg;
        return b;
    }
    b.ok = true;
    return b;
}

}  // namespace phase0
