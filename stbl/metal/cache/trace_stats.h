#pragma once

// What a route trace says about expert reuse, over its decode records from a cold start.
//
// An access is one (layer, expert) of a route; a token's accesses come layer by layer, each
// layer's in rank order. An access's reuse distance is the number of distinct (layer, expert)
// keys accessed since the previous access to the same key, so a demand-only LRU cache of C slots
// over all layers hits exactly the accesses whose distance is below C. The first access to a key
// has no distance and is counted as cold.

#include <stdint.h>

#include <string>
#include <vector>

#include "route_trace.h"

namespace stbl::metal::cache {

struct LayerStats {
    uint32_t unique_experts = 0;      // distinct experts the layer's decode routes use
    double previous_overlap = 0.0;    // mean share of a route the previous decode route of the layer also holds
};

struct ReuseBucket {
    uint64_t from = 0;   // distances in [from, to)
    uint64_t to = 0;
    uint64_t count = 0;
};

struct TraceStats {
    uint64_t decode_records = 0;
    uint64_t accesses = 0;
    uint64_t cold_accesses = 0;
    std::vector<LayerStats> layers;
    // [0, 1), [1, 2), [2, 4), [4, 8), ... up to the bucket that holds the largest distance.
    std::vector<ReuseBucket> reuse_distance;
};

TraceStats compute_trace_stats(const RouteTrace &trace);

// A JSON report of the trace's header and its stats; names no local path.
std::string trace_stats_json(const RouteTrace &trace, const TraceStats &stats);

}  // namespace stbl::metal::cache
