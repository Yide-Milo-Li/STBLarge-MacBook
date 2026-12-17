#pragma once

// Synthetic route traces for testing the cache's mechanics. Each layer ranks the experts in its
// own random order and draws them with Zipf popularity: the expert at popularity rank r (from 0)
// has weight 1 / (r + 1)^zipf_s. Each rank of a route first repeats, with probability reuse, an
// expert of the previous position's route in the same layer that the route does not hold yet;
// otherwise it draws by popularity among the experts the route does not hold yet. A synthetic
// trace is flagged as one and carries no look-ahead scores, so nothing can take its hit rates for
// a real workload's. A trace holds at most 2^30 ids (tokens * layers * top_k).
//
// The same options give the same bytes on one platform. The weights use std::pow, so another C
// library may round one differently and change a rare draw.

#include <stdint.h>

#include <string>

#include "route_trace.h"

namespace stbl::metal::cache {

struct SynthOptions {
    uint32_t layers = 40;
    uint32_t experts = 256;
    uint32_t top_k = 8;
    uint64_t prefill_tokens = 0;
    uint64_t decode_tokens = 2000;
    double zipf_s = 1.0;   // at least 0; 0 draws uniformly
    double reuse = 0.5;    // within 0..1
    uint64_t seed = 1;
    // Above 0 the trace also carries L + 1 look-ahead scores, as a stand-in for a look-ahead
    // router of that accuracy: on layer L's input every expert of layer L + 1 scores uniformly in
    // [0, 1), and each expert of the position's true route of L + 1 scores 2 higher with this
    // probability. So the top n of the scores hold about `lookahead` of the true route, for n of
    // top_k or more, and other experts for the rest. Within 0..1. The ids do not depend on it.
    double lookahead = 0.0;
};

bool make_synthetic_trace(const SynthOptions &options, RouteTrace &out, std::string &error);

}  // namespace stbl::metal::cache
