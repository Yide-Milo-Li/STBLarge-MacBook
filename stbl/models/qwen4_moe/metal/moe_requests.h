#pragma once

#include <array>
#include <chrono>
#include <memory>

#include "models/qwen4_moe/metal/moe_batch.h"
#include "models/qwen4_moe/metal/moe_chain.h"
#include "models/qwen4_moe/metal/moe_hot_cache.h"

namespace stbl::models::qwen4_moe::metal {

// A single-owner FIFO for independent positions at the same resident layer.
// Keep the dispatcher and immutable weight allocations alive for its lifetime.
// The caller drives the event loop. Drain available requests up to capacity,
// then flush when ready, at the oldest request's timeout, or at end of stream.
class MoeRequestBatcher {
public:
    using Clock = std::chrono::steady_clock;
    using Error = stbl::metal::compute::ComputeError;
    static constexpr uint32_t target = 512;
    static constexpr uint32_t capacity = 1024;

    MoeRequestBatcher(const stbl::metal::compute::Dispatcher &dispatcher, const MoeChainLayer &layer,
                      std::chrono::microseconds max_wait);

    // Copies one CPU-readable BF16 input. A failed enqueue leaves the queue intact.
    bool enqueue(uint64_t id, const uint16_t *input, size_t words, Error &err,
                 Clock::time_point now = Clock::now());
    uint32_t pending() const { return pending_; }
    bool ready(Clock::time_point now = Clock::now()) const;

    // Optional. Observe successful groups, then explicitly refresh between
    // groups using only their past routes. No conversion on a cache miss.
    bool enable_hot_cache(uint64_t budget_bytes, Error &err);
    bool refresh_hot_cache(Error &err);
    void disable_hot_cache() { cache_.reset(); }
    const MoeHotCache *hot_cache() const { return cache_.get(); }

    // Synchronous. A failed flush consumes the failed group and exposes no results.
    bool flush(Error &err);
    struct Result {
        uint64_t id;
        const uint16_t *output;
        const uint16_t *logits;
        const stbl::metal::compute::RouteResultDevice *routes;
    };
    // Views are in enqueue order and expire on the next successful enqueue or flush.
    uint32_t completed() const { return completed_; }
    Result result(uint32_t index) const;
    const MoeBatchWorkspace *batch() const { return completed_ ? &workspace_ : nullptr; }

private:
    const stbl::metal::compute::Dispatcher &dispatcher_;
    MoeChainLayer layer_;
    std::chrono::microseconds max_wait_;
    Clock::time_point oldest_{};
    stbl::metal::compute::DeviceBuffer inputs_;
    MoeBatchWorkspace workspace_;
    std::unique_ptr<MoeHotCache> cache_;
    std::array<uint64_t, capacity> ids_{};
    uint32_t pending_ = 0;
    uint32_t completed_ = 0;
};

}  // namespace stbl::models::qwen4_moe::metal
