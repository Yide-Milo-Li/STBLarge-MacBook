#pragma once

// Host-side event stream shared by the manifest check and the selection runner.
#include <algorithm>
#include <array>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "selection_manifest.h"

namespace stbl::metal::compute::selection {

struct SelectionEvent {
    uint32_t pool;
    uint32_t workload;
    uint32_t cycle;
    uint32_t item;
    uint32_t config;  // Index into WorkloadSpec::configs, zero is BF16.
    bool warmup;

    bool operator==(const SelectionEvent &b) const {
        return pool == b.pool && workload == b.workload && cycle == b.cycle && item == b.item && config == b.config &&
               warmup == b.warmup;
    }
};

using SelectionLog = std::vector<SelectionEvent>;

// A request can see exactly one group. Single projections use one rank of
// that group. Only isolated down GEMVs consume a saved intermediate.
struct SelectionRequest {
    const SelectionGroup &group;
    uint32_t first;
    uint32_t count;
    bool isolated_down;

    const std::vector<uint16_t> &input(uint32_t rank) const {
        return isolated_down ? group.slots[first + rank].down_input : group.x;
    }
};

inline SelectionRequest resolve_item(const SelectionManifest &groups, const WorkloadSpec &w, uint32_t item) {
    return {groups.at(w.per_slot ? item / kRanks : item), w.per_slot ? item % kRanks : 0u, w.per_slot ? 1u : kRanks,
            !w.has_gate_up && w.has_down};
}

inline void append_cycle(SelectionLog &log, uint32_t pool, uint32_t workload, uint32_t cycle, bool warmup,
                         bool reverse) {
    const auto &w = workload_specs().at(workload);
    const uint32_t n = w.per_slot ? kSelectionSlots : kSelectionGroups;
    const uint32_t m = w.configs.size() - 1;
    const size_t start = log.size();
    for (uint32_t pass = 0; pass < m; ++pass) {
        for (uint32_t i = 0; i < n; ++i) {
            log.push_back({pool, workload, cycle, i, 1 + (i + pass) % m, warmup});
            if ((i + 1) % m == 0) log.push_back({pool, workload, cycle, (pass * n + i) / m, 0, warmup});
        }
    }
    if (reverse) std::reverse(log.begin() + start, log.end());
}

// The dry run exercises one whole warmup cycle per cell. A timed caller can
// append further whole warmups until every config meets its wall-time budget.
inline SelectionLog selection_schedule(bool reverse, uint32_t warmups = 1) {
    SelectionLog log;
    for (uint32_t p = 0; p < kNumRequiredPools; ++p) {
        const uint32_t pool = reverse ? kNumRequiredPools - 1 - p : p;
        for (uint32_t i = 0; i < workload_specs().size(); ++i) {
            const uint32_t w = reverse ? workload_specs().size() - 1 - i : i;
            for (uint32_t c = 0; c < warmups; ++c) append_cycle(log, pool, w, c, true, reverse);
            for (uint32_t c = 0; c < kSelectionCycles; ++c) {
                append_cycle(log, pool, w, reverse ? kSelectionCycles - 1 - c : c, false, reverse);
            }
        }
    }
    return log;
}

// Last access per distinct packed range. All ranks of a dispatch group have
// the same timestamp. Neither siblings in that group nor repeated reads of
// an intervening range can inflate the distance. There is a separate history
// for each projection, shared by every F11 config and workload in a pool.
struct PackedHistory {
    std::array<uint64_t, kSelectionSlots> last{};
    uint64_t clock = 0;

    uint64_t visit(const SelectionRequest &req, uint64_t bytes) {
        uint64_t latest = 0;
        for (uint32_t i = 0; i < req.count; ++i) {
            const auto index = req.group.slots[req.first + i].physical;
            latest = std::max(latest, last[index]);
        }
        // The most recently used rank has the fewest intervening ranges.
        uint64_t distance = UINT64_MAX;
        if (latest) {
            uint64_t distinct = 0;
            for (uint64_t seen : last) distinct += seen > latest;
            distance = distinct * bytes;
        }
        ++clock;
        for (uint32_t i = 0; i < req.count; ++i) last[req.group.slots[req.first + i].physical] = clock;
        return distance;
    }
};

struct ScheduleAudit {
    uint64_t gate_up = UINT64_MAX;
    uint64_t down = UINT64_MAX;
    size_t warmup = 0;
    size_t measured = 0;
};

// Audit the supplied log, including warmup and workload boundaries. Decode the
// expected event by position in blocks of M F11 visits followed by one BF16.
// This inverse check is independent of the pass loop used to emit the events.
inline std::string audit_schedule(const SelectionManifest &groups, const SelectionLog &log, bool reverse,
                                  ScheduleAudit &audit) {
    audit = {};
    const std::string placement = check_placement(groups);
    if (!placement.empty()) return placement;
    size_t cursor = 0;
    for (uint32_t pi = 0; pi < kNumRequiredPools; ++pi) {
        const uint32_t pool = reverse ? kNumRequiredPools - 1 - pi : pi;
        PackedHistory gate_up, down;
        for (uint32_t wi = 0; wi < workload_specs().size(); ++wi) {
            const uint32_t index = reverse ? workload_specs().size() - 1 - wi : wi;
            const auto &w = workload_specs()[index];
            const uint32_t n = w.per_slot ? kSelectionSlots : kSelectionGroups;
            const uint32_t m = w.configs.size() - 1;
            const uint32_t length = n * (m + 1);
            uint32_t warmups = 0, measured = 0;
            while (measured < kSelectionCycles) {
                if (log.size() - cursor < length) return "missing or incomplete cycle";
                const bool warm = log[cursor].warmup;
                if ((warm && measured) || (!warm && !warmups)) return "missing or misplaced warmup";
                const uint32_t cycle = warm ? warmups : (reverse ? kSelectionCycles - 1 - measured : measured);
                for (uint32_t pos = 0; pos < length; ++pos, ++cursor) {
                    const auto &e = log[cursor];
                    if (e.pool != pool || e.workload != index || e.warmup != warm || e.cycle != cycle || e.item >= n ||
                        e.config > m)
                        return "invalid event key at " + std::to_string(cursor);
                    if (e.config != 0) {
                        const auto req = resolve_item(groups, w, e.item);
                        if (w.has_gate_up)
                            audit.gate_up = std::min(audit.gate_up, gate_up.visit(req, kGateUpPackedBytes));
                        if (w.has_down) audit.down = std::min(audit.down, down.visit(req, kDownPackedBytes));
                        if (std::min(audit.gate_up, audit.down) < kMinReuseDistanceBytes) {
                            return "packed reuse below 512 MiB at event " + std::to_string(cursor);
                        }
                    }
                    const uint32_t at = reverse ? length - 1 - pos : pos;
                    const uint32_t block = at / (m + 1), lane = at % (m + 1);
                    const uint32_t f11 = block * m + lane;
                    const uint32_t item = lane == m ? block : f11 % n;
                    const uint32_t config = lane == m ? 0 : 1 + (item + f11 / n) % m;
                    if (e.config != config || e.item != item)
                        return "unpaired or reordered visit at " + std::to_string(cursor);
                }
                if (warm) {
                    ++warmups;
                    audit.warmup += length;
                } else {
                    ++measured;
                    audit.measured += length;
                }
            }
        }
    }
    if (cursor != log.size()) return "extra events after final cycle";
    if (audit.gate_up == UINT64_MAX || audit.down == UINT64_MAX) return "no repeated packed ranges";
    return "";
}

// Hash the measured events of a log in the order given, leaving out warmup. Both runs
// record the hash of the forward order, so they share it although their own order differs.
// workload_manifest_json binds it to the groups.
inline std::string schedule_sha256(const SelectionLog &log) {
    std::ostringstream stream;
    for (const auto &e : log) {
        if (e.warmup) continue;
        const auto &w = workload_specs().at(e.workload);
        stream << kRequiredPools[e.pool] << '/' << w.name << '/' << e.cycle << '/' << e.item << '/'
               << w.configs.at(e.config) << '\n';
    }
    return report::sha256_hex(stream.str());
}

inline std::string workload_manifest_json(const SelectionManifest &groups, const ScheduleAudit &audit,
                                          const std::string &forward_sha256) {
    const auto data = groups_json(groups);
    std::ostringstream js;
    js << "{\"manifest_version\":1,\"manifest_sha256\":\"" << report::sha256_hex(forward_sha256 + "\n" + data)
       << "\",\"forward_schedule_sha256\":\"" << forward_sha256 << "\",\"route_archive_sha256\":\""
       << kRouteArchiveSha256 << "\",\"seed\":1,\"slot_count\":" << groups.size() * kRanks
       << ",\"group_count\":" << groups.size() << ",\"cycles\":" << kSelectionCycles
       << ",\"min_reuse_distance_bytes\":" << kMinReuseDistanceBytes
       << ",\"observed_min_reuse_distance_bytes\":{\"gate_up\":" << audit.gate_up << ",\"down\":" << audit.down
       << "},\"groups\":" << data << "}";
    return js.str();
}

}  // namespace stbl::metal::compute::selection
