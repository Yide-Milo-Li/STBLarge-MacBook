#pragma once

// Main-model demand reads only. The planner borrows a membership snapshot.
// Neither its scratch slots nor the synthetic weight indices name cache slots.
#include <set>
#include <stdexcept>

#include "core/crc32c.h"
#include "models/qwen4_moe/metal/prefill_fast_plan.h"

namespace stbl::models::qwen4_moe::metal::replay {

inline void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

struct Record {
    uint32_t crc = 0;
    void add(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        const uint32_t fields[]{a, b, c, d};
        crc = stblcrc::crc32c(crc, fields, sizeof fields);
    }
};

struct LeaseStats {
    uint32_t capacity = 0, pool = 0, pinned_routes = 0, limit = 0, width = 0;
    bool requested = false, pipeline = false;
    uint32_t leases = 0, ahead = 0, peak_pinned = 0, peak_union = 0;
    uint32_t lookups = 0, misses = 0, evictions = 0;
    Record order;
    uint32_t victims_crc = 0, resident_crc = 0;
};

class LeaseCache {
    using Group = reference::prefill::Group;
    LeaseStats &stats;
    // A nonzero stamp is resident. Only released keys may be evicted.
    std::vector<uint32_t> stamp;
    std::set<std::pair<uint32_t, uint32_t>> released;
    uint32_t pinned = 0;

    void acquire(uint32_t start, uint32_t layer, uint32_t base, const Group *groups, uint32_t count) {
        stats.order.add(start, layer, count, pinned != 0);
        ++stats.leases;
        if (pinned) ++stats.ahead;
        const auto held = pinned + count;
        check(count && count <= stats.width && held <= stats.pool && held <= stats.capacity, "invalid pin count");
        stats.peak_pinned = std::max(stats.peak_pinned, held);
        // Protect all hits before choosing the first victim, as ExpertCache does.
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t key = base + groups[i].id;
            check(groups[i].hit == bool(stamp.at(key)), "stale layer membership");
            if (stamp[key]) {
                check(released.erase({stamp[key], key}) == 1, "overlapping leases");
                ++pinned;
            }
        }
        for (uint32_t i = 0; i < count; ++i) {
            const auto &g = groups[i];
            const uint32_t key = base + g.id;
            uint32_t victim = UINT32_MAX;
            if (!g.hit) {
                check(!stamp[key], "duplicate miss");
                if (pinned + released.size() == stats.capacity) {
                    check(!released.empty(), "no evictable key");
                    victim = released.begin()->second;
                    stamp[victim] = 0;
                    released.erase(released.begin());
                    ++stats.evictions;
                    stats.victims_crc = stblcrc::crc32c(stats.victims_crc, &victim, sizeof victim);
                }
                ++pinned;
                ++stats.misses;
            }
            stamp[key] = ++stats.lookups;
            stats.order.add(key, g.count, g.hit, victim);
        }
        check(pinned == held, "lost lease");
    }

public:
    LeaseCache(LeaseStats &s, const ModelShape &shape) : stats(s), stamp(shape.qsa.size() * shape.experts) {
        s.limit = std::min(shape.experts, kForwardWidth * shape.top_k);
        if (!s.pool) s.pool = shape.experts;
        check(s.pool <= shape.experts && s.capacity >= uint64_t{s.limit} * s.pinned_routes &&
              s.capacity <= stamp.size(), "invalid lease pool, capacity or pinned routes");
        s.pipeline = s.requested && s.pinned_routes >= 2 && s.pool >= 2;
        s.width = std::min(s.limit, s.pipeline ? s.pool / 2 : s.pool);
    }

    template <class Emit>
    void layer(PrefillFastPlan &plan, const ModelShape &shape, uint32_t start, uint32_t layer,
               const std::vector<RouteSelection> &routes, std::vector<reference::PrefillSlot> &slots, Emit emit) {
        const auto base = layer * shape.experts;
        for (uint32_t id = 0; id < shape.experts; ++id)
            slots[id] = {{0, layer, id}, stamp[base + id], false};

        uint32_t used = 0;
        const auto batch = stats.pipeline ? shape.experts : stats.width;
        plan.schedule(shape, layer, routes, slots, batch, [&](const Group *groups, size_t size, const auto *pairs) {
            const uint32_t count = size;
            used += count;
            auto n = std::min(stats.width, count);
            acquire(start, layer, base, groups, n);
            for (uint32_t first = 0; first < count;) {
                // Only pipeline sees the whole union in this callback. Keep
                // both leases pinned through every submission of the current one.
                const auto next = std::min(stats.width, count - first - n);
                if (next) acquire(start, layer, base, groups + first + n, next);
                emit(groups + first, n, pairs);
                for (uint32_t i = first; i < first + n; ++i) {
                    const auto key = base + groups[i].id;
                    check(released.emplace(stamp[key], key).second, "duplicate lease release");
                }
                pinned -= n;
                first += n;
                n = next;
            }
        });
        stats.peak_union = std::max(stats.peak_union, used);
        check(!pinned && released.size() == stats.misses - stats.evictions, "incomplete lease drain");
    }

    void finish() {
        for (const auto &entry : released)
            stats.resident_crc = stblcrc::crc32c(stats.resident_crc, &entry.second, sizeof entry.second);
    }
};

}  // namespace stbl::models::qwen4_moe::metal::replay
