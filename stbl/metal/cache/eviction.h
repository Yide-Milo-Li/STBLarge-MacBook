#pragma once

// The eviction policy of the expert cache (expert_cache.h): the order in which cached slots are
// given up. The cache reports what happens to a slot and asks for a victim among the slots it may
// take. Not thread-safe: the cache calls a policy under its own lock.

#include <stdint.h>

#include <functional>
#include <memory>

#include "slot_table.h"

namespace stbl::metal::cache {

// One lookup of a layer, as a policy that counts uses learns from it.
struct LayerUse {
    uint32_t row = 0;                // the layer, draft layers after the main ones
    const float *weights = nullptr;  // by expert: 1 if it was routed, less if it nearly was, else 0
    uint32_t routed = 0;             // experts
    uint32_t missed = 0;             // of them, those that only this lookup or a guess for it brought in
};

class EvictionPolicy {
public:
    virtual ~EvictionPolicy() = default;
    virtual const char *name() const = 0;
    // Called once, before reset(): who holds which slot. Only for the calls that come under the cache's lock.
    virtual void attach(const SlotTable &) {}
    // Forgets every slot and sizes the policy for slots 0 .. capacity - 1.
    virtual void reset(uint32_t capacity) = 0;
    // Start a new interval with no protected slots. Return the supported
    // limit. A zero limit restores normal eviction without changing order.
    // With `adaptive`, misses lower the limit and hits restore it.
    virtual uint32_t protect(uint32_t, bool = false) { return 0; }
    // The slot now holds an expert: most recent among unprotected slots.
    virtual void inserted(uint32_t slot) = 0;
    // The same for a prefetch, when its read is queued and again when its layer routes it. No route missed it, so it
    // does not count as a miss.
    virtual void guessed(uint32_t slot) { inserted(slot); }
    // The slot's expert was routed.
    virtual void used(uint32_t slot) = 0;
    // The slot holds a prefetch that no route took: least recently used.
    virtual void demoted(uint32_t slot) = 0;
    // The slot no longer holds an expert. A slot the policy does not know is ignored.
    virtual void removed(uint32_t slot) = 0;
    // Visit in manifest order, most valuable first.
    virtual void visit(const std::function<void(uint32_t)> &emit) const = 0;
    // The slot to give up among those `evictable` accepts. False if it accepts none.
    virtual bool pick(const std::function<bool(uint32_t)> &evictable, uint32_t &slot) = 0;

    // Whether the policy wants to learn from lookups now. Changes only in protect() and reset().
    virtual bool learns() const { return false; }
    // learn() does the work, without the cache's lock and beside every other call but protect(), reset() and itself.
    // publish() then puts the result in force, under the lock.
    virtual void learn(const LayerUse &) {}
    virtual void publish() {}
};

// Least recently used first, the order that expert_cache.h describes.
std::unique_ptr<EvictionPolicy> make_lru_policy();
// The same until protect() and after protect(0). In between, the expert with the lowest fading count of uses goes first
// (docs/metal/prefill.md#fading-counts-in-decode). The cache has `rows` layers, draft layers included.
std::unique_ptr<EvictionPolicy> make_fade_policy(uint32_t rows, uint32_t experts);

}  // namespace stbl::metal::cache
