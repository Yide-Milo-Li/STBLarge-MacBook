#pragma once

#include <chrono>
#include <vector>

#include "models/qwen4_moe/metal/decoder.h"

namespace stbl::models::qwen4_moe::metal {

// Optional observations of the existing command buffers. A scope measures
// encoding on the host. Only a complete submission has a GPU timestamp.
struct ForwardProfile {
    using Clock = std::chrono::steady_clock;
    struct Stage {
        double encode_us = 0;
        uint32_t dispatches = 0;
    };
    struct Scope {
        const stbl::metal::compute::CommandBatch &batch;
        Stage *stage;
        uint32_t first;
        Clock::time_point start;

        Scope(const stbl::metal::compute::CommandBatch &b, Stage *s)
            : batch(b), stage(s), first(s ? b.dispatches() : 0), start(s ? Clock::now() : Clock::time_point{}) {}
        ~Scope() {
            if (!stage) return;
            stage->encode_us += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            stage->dispatches += batch.dispatches() - first;
        }
    };
    struct Submit {
        uint32_t dispatches;
        double commit_us, wait_us;
    };
    struct Layer {
        Stage entry, ple, attention, exit, router_shared, routed;
        double select_us = 0, qsa_select_us = 0, lookup_us = 0, slot_wait_us = 0, row_wait_us = 0, ready_us = 0;
        uint32_t hits = 0, misses = 0, late = 0;
    };
    std::vector<Layer> layers;
    std::vector<Submit> submits;
    Stage head;
    Stage fold;  // the GDN state of the forward before, in this one's first submission

    void reset(uint32_t count) {
        layers.assign(count, {});
        submits.clear();
        submits.reserve(2 * count + 1);
        head = {};
        fold = {};
        previous = {};
    }

    // Sample the existing cumulative counters before the next layer.
    // The routed stage itself is encoded in the next submission.
    void finish_layer(uint32_t i, const DecodeTokenReport &r) {
        auto &l = layers[i];
        l.select_us = r.select_us - previous.select_us - l.qsa_select_us;
        l.lookup_us = r.lookup_us - previous.lookup_us;
        l.slot_wait_us = r.read_wait_us - previous.read_wait_us;
        l.row_wait_us = r.row_wait_us - previous.row_wait_us;
        l.hits = r.hits - previous.hits;
        l.misses = r.demand_misses - previous.demand_misses;
        l.late = r.late_hits - previous.late_hits;
        previous = {r.select_us, r.lookup_us, r.read_wait_us, r.row_wait_us, r.hits, r.demand_misses, r.late_hits};
    }

private:
    struct {
        double select_us, lookup_us, read_wait_us, row_wait_us;
        uint32_t hits, demand_misses, late_hits;
    } previous{};
};

}  // namespace stbl::models::qwen4_moe::metal
