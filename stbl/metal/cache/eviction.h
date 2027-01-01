#pragma once

// The eviction policy of the expert cache (expert_cache.h): the order in which cached slots are
// given up. The cache reports what happens to a slot and asks for a victim among the slots it may
// take. Not thread-safe: the cache calls a policy under its own lock.

#include <stdint.h>

#include <functional>
#include <memory>

namespace stbl::metal::cache {

class EvictionPolicy {
public:
    virtual ~EvictionPolicy() = default;
    virtual const char *name() const = 0;
    // Forgets every slot and sizes the policy for slots 0 .. capacity - 1.
    virtual void reset(uint32_t capacity) = 0;
    // Start a new interval with no protected slots. Return the supported
    // limit. A zero limit restores normal eviction without changing order.
    // With `adaptive`, misses lower the limit and hits restore it.
    virtual uint32_t protect(uint32_t, bool = false) { return 0; }
    // The cache has more or fewer slots now. Move the limit of protect() within the running
    // interval and return it. Zero while nothing is protected.
    virtual uint32_t resize(uint32_t) { return 0; }
    // The slot now holds an expert: most recent among unprotected slots.
    virtual void inserted(uint32_t slot) = 0;
    // The same for a prefetch. No route missed it, so it does not count as a miss.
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
    virtual bool pick(const std::function<bool(uint32_t)> &evictable, uint32_t &slot) const = 0;
};

// Least recently used first, the order that expert_cache.h describes.
std::unique_ptr<EvictionPolicy> make_lru_policy();

}  // namespace stbl::metal::cache
