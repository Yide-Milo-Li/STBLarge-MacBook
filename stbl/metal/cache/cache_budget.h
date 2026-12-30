#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "expert_cache.h"

namespace stbl::metal::cache {

// A snapshot taken after staging the main weights. The remaining fixed buffers
// may be backed by physical pages only as the context fills.
struct CacheBudget {
    uint64_t available = 0;
    uint64_t pending = 0;
    uint64_t headroom = 0;
    uint64_t host_reserve = 0;
    uint64_t cache_max = 0;  // zero means no user cap

    uint64_t remaining(uint64_t cache_bytes = 0) const {
        uint64_t room = available;
        for (uint64_t bytes : {pending, headroom, host_reserve, cache_bytes}) {
            room -= std::min(room, bytes);
        }
        return room;
    }

    uint32_t slots_that_fit(const CacheConfig &cache, uint64_t buffer_limit) const {
        uint64_t room = std::min(remaining(), buffer_limit);
        if (cache_max) room = std::min(room, cache_max);
        return cache.slot_bytes ? static_cast<uint32_t>(std::min<uint64_t>(cache.capacity, room / cache.slot_bytes)) : 0;
    }

    // Limit the usual automatic capacity. A shortfall must never produce the
    // zero slot argument that asks the engine to choose its default again.
    bool limit(CacheConfig &cache, uint64_t buffer_limit, std::string &error) const {
        const uint32_t slots = slots_that_fit(cache, buffer_limit);
        if (!slots || slots < cache.minimum_slots()) {
            error = "not enough memory for the expert cache: " + std::to_string(slots) +
                    " slots fit, need " + std::to_string(cache.minimum_slots()) +
                    " (bytes: available " + std::to_string(available) + ", pending " + std::to_string(pending) +
                    ", headroom including --reserve " + std::to_string(headroom) +
                    ", host reserve " + std::to_string(host_reserve) + ", cache limit " +
                    std::to_string(cache_max) + ", slot " + std::to_string(cache.slot_bytes) + ")";
            return false;
        }
        cache.capacity = slots;
        return true;
    }
};

}  // namespace stbl::metal::cache
