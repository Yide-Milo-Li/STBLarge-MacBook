#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "metal/cache/cache_budget.h"

namespace stbl::metal::engine {

// Python folds --reserve into the engine's own headroom. The host's later
// allocations (e.g. saved server sessions) are a separate, additive amount.
inline uint64_t limit_bytes(const char *name, const char *value, bool upper_bound = false) {
    std::istringstream input(value);
    input.imbue(std::locale::classic());
    double gib;
    if (!(input >> gib) || !(input >> std::ws).eof() || !std::isfinite(gib) || gib < 0 || gib >= 0x1p34)
        throw std::invalid_argument(std::string(name) + " requires a finite, nonnegative GiB value that fits in bytes");
    // Some implementations silently parse a nonzero significand as zero on underflow.
    const std::string_view text(value);
    if (gib == 0 && text.substr(0, text.find_first_of("eE")).find_first_of("123456789") != text.npos)
        throw std::invalid_argument(std::string(name) + " is too small to represent in GiB");
    const double bytes = gib * (1ULL << 30);
    // Do not let a positive sub-byte maximum turn into the no-limit sentinel.
    if (upper_bound && gib > 0 && bytes < 1)
        throw std::invalid_argument(std::string(name) + " is smaller than one byte");
    return static_cast<uint64_t>(upper_bound ? bytes : std::ceil(bytes));
}

// Match kTurboBaseGiB and kHostPerPos in core/engine_types.h.
inline uint64_t default_headroom(uint32_t context) {
    return (4ull << 30) + uint64_t{context} * 4096;
}

inline uint64_t session_reserve() {
    const char *host = std::getenv("STBL_CACHE_RESERVE_GIB");
    return host && *host ? limit_bytes("STBL_CACHE_RESERVE_GIB", host) : 0;
}

inline bool read_cache_limits(uint32_t context, cache::CacheBudget &budget, bool use_defaults = false) {
    const char *head = std::getenv("STBL_CACHE_HEADROOM_GIB");
    const char *cap = std::getenv("STBL_CACHE_MAX_GIB");
    budget.host_reserve = session_reserve();
    budget.cache_max = cap && *cap ? limit_bytes("STBL_CACHE_MAX_GIB", cap, true) : 0;
    if (!use_defaults && (!head || !*head) && !budget.host_reserve && !budget.cache_max) return false;
    budget.headroom = head && *head ? limit_bytes("STBL_CACHE_HEADROOM_GIB", head) : default_headroom(context);
    return true;
}

// XNU includes speculative pages in both free and pageable file-backed
// memory. Inactive anonymous pages would require compression or swap.
inline uint64_t available_bytes(uint64_t free_pages, uint64_t speculative, uint64_t external, uint64_t page_bytes) {
    if (speculative > free_pages || speculative > external || !page_bytes ||
        free_pages - speculative > UINT64_MAX - external ||
        free_pages - speculative + external > UINT64_MAX / page_bytes)
        throw std::runtime_error("invalid VM counters while sizing the Metal expert cache");
    return (free_pages - speculative + external) * page_bytes;
}

}  // namespace stbl::metal::engine
