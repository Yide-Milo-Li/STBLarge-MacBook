#include "eviction.h"

#include <algorithm>
#include <vector>

namespace stbl::metal::cache {

namespace {

constexpr uint32_t kNone = UINT32_MAX;
// Adaptive protection shrinks while more than 2 of 7 lookups miss, as they do
// after a change of topic, and grows back to its ceiling once fewer do.
constexpr uint32_t kMissCost = 5, kHitCredit = 2;

// Each segment runs from most to least recent. Eviction starts at back_.
class LruPolicy final : public EvictionPolicy {
public:
    const char *name() const override { return ceiling_ ? "slru" : "lru"; }

    void reset(uint32_t capacity) override {
        prev_.assign(capacity, kNone);
        next_.assign(capacity, kNone);
        linked_.assign(capacity, kAbsent);
        head_ = back_ = last_hot_ = kNone;
        hot_ = limit_ = ceiling_ = 0;
        adaptive_ = false;
    }

    uint32_t protect(uint32_t slots, bool adaptive) override {
        for (uint32_t s = head_; s != kNone && linked_[s] == kProtected; s = next_[s]) linked_[s] = kRecent;
        last_hot_ = kNone;
        hot_ = 0;
        limit_ = ceiling_ = slots;
        adaptive_ = adaptive;
        return ceiling_;
    }

    // With `adaptive` a higher ceiling is reached by hits, as after misses.
    uint32_t resize(uint32_t slots) override {
        if (!ceiling_) return 0;
        ceiling_ = slots;
        limit_ = adaptive_ ? std::min(limit_, slots) : slots;
        while (hot_ > limit_) demote_last();
        return ceiling_;
    }

    // Keep both segments in manifest order. A miss goes just behind the protected prefix.
    void inserted(uint32_t slot) override {
        unlink(slot);
        if (adaptive_) {
            limit_ -= std::min(limit_, kMissCost);
            while (hot_ > limit_) demote_last();
        }
        guessed(slot);
    }

    void guessed(uint32_t slot) override {
        unlink(slot);
        if (!hot_) return link_front(slot);
        const uint32_t after = next_[last_hot_];
        prev_[slot] = last_hot_;
        next_[slot] = after;
        next_[last_hot_] = slot;
        if (after != kNone) prev_[after] = slot;
        else back_ = slot;
        linked_[slot] = kRecent;
    }

    void used(uint32_t slot) override {
        unlink(slot);
        link_front(slot);
        if (adaptive_) limit_ += std::min(ceiling_ - limit_, kHitCredit);
        if (!limit_) return;
        linked_[slot] = kProtected;
        if (!hot_) last_hot_ = slot;
        if (++hot_ > limit_) demote_last();
    }

    void demoted(uint32_t slot) override {
        unlink(slot);
        link_back(slot);
    }

    void removed(uint32_t slot) override { unlink(slot); }

    void visit(const std::function<void(uint32_t)> &emit) const override {
        for (uint32_t s = head_; s != kNone; s = next_[s]) emit(s);
    }

    bool pick(const std::function<bool(uint32_t)> &evictable, uint32_t &slot) const override {
        for (uint32_t s = back_; s != kNone; s = prev_[s]) {
            if (!evictable(s)) continue;
            slot = s;
            return true;
        }
        return false;
    }

private:
    enum : uint8_t { kAbsent, kRecent, kProtected };

    // The oldest protected slot is already first in the other segment.
    void demote_last() {
        linked_[last_hot_] = kRecent;
        last_hot_ = prev_[last_hot_];
        --hot_;
    }

    void link_front(uint32_t s) {
        prev_[s] = kNone;
        next_[s] = head_;
        if (head_ != kNone) prev_[head_] = s;
        head_ = s;
        if (back_ == kNone) back_ = s;
        linked_[s] = kRecent;
    }

    void link_back(uint32_t s) {
        next_[s] = kNone;
        prev_[s] = back_;
        if (back_ != kNone) next_[back_] = s;
        back_ = s;
        if (head_ == kNone) head_ = s;
        linked_[s] = kRecent;
    }

    void unlink(uint32_t s) {
        if (s >= linked_.size() || linked_[s] == kAbsent) return;
        if (linked_[s] == kProtected) {
            if (last_hot_ == s) last_hot_ = prev_[s];
            --hot_;
        }
        if (prev_[s] != kNone) next_[prev_[s]] = next_[s];
        else head_ = next_[s];
        if (next_[s] != kNone) prev_[next_[s]] = prev_[s];
        else back_ = prev_[s];
        prev_[s] = next_[s] = kNone;
        linked_[s] = kAbsent;
    }

    std::vector<uint32_t> prev_, next_;
    std::vector<uint8_t> linked_;
    uint32_t last_hot_ = kNone, hot_ = 0, limit_ = 0, ceiling_ = 0;
    bool adaptive_ = false;
    uint32_t head_ = kNone, back_ = kNone;
};

}  // namespace

std::unique_ptr<EvictionPolicy> make_lru_policy() { return std::make_unique<LruPolicy>(); }

}  // namespace stbl::metal::cache
