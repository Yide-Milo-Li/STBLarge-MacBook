#include "eviction.h"

#include <vector>

namespace stbl::metal::cache {

namespace {

constexpr uint32_t kNone = UINT32_MAX;

// A recency list over slot numbers. head_ is the most recently used slot, back_ the least.
class LruPolicy final : public EvictionPolicy {
public:
    const char *name() const override { return "lru"; }

    void reset(uint32_t capacity) override {
        prev_.assign(capacity, kNone);
        next_.assign(capacity, kNone);
        linked_.assign(capacity, 0);
        head_ = back_ = kNone;
    }

    void inserted(uint32_t slot) override {
        unlink(slot);
        link_front(slot);
    }

    void used(uint32_t slot) override {
        unlink(slot);
        link_front(slot);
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
    void link_front(uint32_t s) {
        prev_[s] = kNone;
        next_[s] = head_;
        if (head_ != kNone) prev_[head_] = s;
        head_ = s;
        if (back_ == kNone) back_ = s;
        linked_[s] = 1;
    }

    void link_back(uint32_t s) {
        next_[s] = kNone;
        prev_[s] = back_;
        if (back_ != kNone) next_[back_] = s;
        back_ = s;
        if (head_ == kNone) head_ = s;
        linked_[s] = 1;
    }

    void unlink(uint32_t s) {
        if (s >= linked_.size() || !linked_[s]) return;
        if (prev_[s] != kNone) next_[prev_[s]] = next_[s];
        else head_ = next_[s];
        if (next_[s] != kNone) prev_[next_[s]] = prev_[s];
        else back_ = prev_[s];
        prev_[s] = next_[s] = kNone;
        linked_[s] = 0;
    }

    std::vector<uint32_t> prev_, next_;
    std::vector<uint8_t> linked_;
    uint32_t head_ = kNone, back_ = kNone;
};

}  // namespace

std::unique_ptr<EvictionPolicy> make_lru_policy() { return std::make_unique<LruPolicy>(); }

}  // namespace stbl::metal::cache
