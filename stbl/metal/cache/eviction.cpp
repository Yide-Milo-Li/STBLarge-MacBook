#include "eviction.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

namespace stbl::metal::cache {

namespace {

constexpr uint32_t kNone = UINT32_MAX;
// Adaptive protection shrinks while more than 2 of 7 lookups miss, as they do
// after a change of topic, and grows back to its ceiling once fewer do. A lookup
// that finds a prefetched expert is neither a hit nor a miss here.
constexpr uint32_t kMissCost = 5, kHitCredit = 2;

// Each segment runs from most to least recent. Eviction starts at back_.
class LruPolicy : public EvictionPolicy {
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

    bool pick(const std::function<bool(uint32_t)> &evictable, uint32_t &slot) override {
        for (uint32_t s = back_; s != kNone; s = prev_[s]) {
            if (!evictable(s)) continue;
            slot = s;
            return true;
        }
        return false;
    }

protected:
    // The list, for a policy that starts from its order.
    uint32_t first() const { return head_; }
    uint32_t after(uint32_t slot) const { return next_[slot]; }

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

// Every expert has a score, with a slot or without. A lookup of its layer lets the score fade and adds the weight the
// expert had in it. The lowest score among the slots goes first.
constexpr float kKeep = 0.93f;  // what a lookup of the layer leaves of a score
// Two limits for a change of topic, where the old experts would outlive the new ones:
constexpr float kCap = 4.0f;                   // no score grows above it
constexpr float kCalm = 0.28f, kFlush = 2.0f;  // above this share of misses, kKeep loses the excess times kFlush
constexpr float kMissLookups = 15.0f;          // how far back the share of misses looks

// The list below it goes on, but only says which slots are in use while the scores decide.
//
// A layer's scores change only at its own lookup, so its slots are sorted once there. A victim is then the best among the
// heads of these lists. A slot that is filled later is on no list until the next lookup of its layer. Until then it is
// pinned or held, except for a guess that was wrong.
class FadePolicy final : public LruPolicy {
public:
    FadePolicy(uint32_t rows, uint32_t experts)
        : rows_(rows), experts_(experts), scores_(size_t{rows} * experts), entries_(scores_.size()), lists_(rows),
          orders_(scores_.size()), next_scores_(experts), faded_(experts), raised_(experts) {}

    const char *name() const override { return counts_ ? "fade" : LruPolicy::name(); }
    void attach(const SlotTable &table) override { table_ = &table; }

    void reset(uint32_t capacity) override {
        LruPolicy::reset(capacity);
        counts_ = false;
        ranked_.reserve(capacity);
    }

    // No change here moves a slot in the order of visit(). The scores start from the ranks in the list, and at the end the
    // list takes the order of the scores.
    uint32_t protect(uint32_t slots, bool) override {
        if (counts_) {
            rank();
            for (auto i = ranked_.rbegin(); i != ranked_.rend(); ++i) LruPolicy::used(table_->find(key_of(*i)));
        }
        LruPolicy::protect(0, false);
        counts_ = slots != 0;
        if (counts_) start();
        return slots;
    }

    void visit(const std::function<void(uint32_t)> &emit) const override {
        if (!counts_) return LruPolicy::visit(emit);
        rank();
        for (const uint64_t r : ranked_) emit(table_->find(key_of(r)));
    }

    bool pick(const std::function<bool(uint32_t)> &evictable, uint32_t &slot) override {
        if (!counts_) return LruPolicy::pick(evictable, slot);
        if (lowest(evictable, slot)) return true;
        // Decode learns from every lookup before the next one, so it does not run out of listed slots. A caller that
        // fills slots without learn() can.
        for (uint32_t row = 0; row < rows_; ++row) list(row);
        return lowest(evictable, slot);
    }

    bool learns() const override { return counts_; }

    // Writes only what no other call reads. The scores in force change in publish().
    void learn(const LayerUse &use) override {
        missed_ += (float(use.missed) / float(use.routed) - missed_) / kMissLookups;
        const float keep = std::max(0.0f, kKeep - kFlush * std::max(0.0f, missed_ - kCalm));
        const float *scores = &scores_[size_t{use.row} * experts_];
        uint64_t *const order = &orders_[size_t{use.row} * experts_];
        // Experts without a weight keep their order as they fade. Only the others have to be sorted.
        size_t faded = 0, raised = 0;
        for (uint32_t i = 0; i < experts_; ++i) {
            const uint32_t e = key_of(order[i]);
            next_scores_[e] = std::min(kCap, scores[e] * keep + use.weights[e]);
            const bool up = use.weights[e] > 0;
            faded_[faded] = raised_[raised] = ranking(next_scores_[e], e);
            faded += !up, raised += up;
        }
        const auto end = faded_.begin() + static_cast<std::ptrdiff_t>(faded), top = raised_.begin() + static_cast<std::ptrdiff_t>(raised);
        // Rounding can make scores equal, which then order by expert.
        if (!std::is_sorted(faded_.begin(), end)) std::sort(faded_.begin(), end);
        std::sort(raised_.begin(), top);
        std::merge(faded_.begin(), end, raised_.begin(), top, order);
        learned_ = use.row;
    }

    void publish() override {
        const uint32_t key = learned_ * experts_;  // of the layer's first expert
        std::copy(next_scores_.begin(), next_scores_.end(), scores_.begin() + key);
        uint32_t n = 0;
        for (uint32_t i = 0; i < experts_; ++i) add(key + key_of(orders_[key + i]), &entries_[key], n);
        lists_[learned_] = {0, n};
    }

private:
    struct Entry { float score; uint32_t slot, key; };
    struct List { uint32_t at, end; };  // of a layer's part of entries_

    // Orders by score, then by key. No score is negative, so its bits order like its value.
    static uint64_t ranking(float score, uint32_t key) {
        uint32_t bits;
        memcpy(&bits, &score, sizeof bits);
        return uint64_t{bits} << 32 | key;
    }
    static uint32_t key_of(uint64_t ranking) { return static_cast<uint32_t>(ranking); }

    void start() {
        missed_ = 0.0f;
        std::fill(scores_.begin(), scores_.end(), 0.0f);
        uint32_t n = 0, i = 0;
        for (uint32_t s = first(); s != kNone; s = after(s)) ++n;
        for (uint32_t s = first(); s != kNone; s = after(s)) scores_[table_->at(s).key] = 1 - float(i++) / float(n);
        for (uint32_t row = 0; row < rows_; ++row) {
            const auto order = orders_.begin() + static_cast<std::ptrdiff_t>(size_t{row} * experts_);
            for (uint32_t e = 0; e < experts_; ++e) order[e] = ranking(scores_[size_t{row} * experts_ + e], e);
            std::sort(order, order + experts_);
            list(row);
        }
    }

    void add(uint32_t key, Entry *row, uint32_t &n) const {
        if (const uint32_t slot = table_->find(key); slot != kNoSlot) row[n++] = {scores_[key], slot, key};
    }

    // Sorts the layer's slots by the scores in force.
    void list(uint32_t row) {
        const uint32_t key = row * experts_;
        Entry *const entries = &entries_[key];
        uint32_t n = 0;
        for (uint32_t e = 0; e < experts_; ++e) add(key + e, entries, n);
        std::sort(entries, entries + n, [](const Entry &a, const Entry &b) { return a.score != b.score ? a.score < b.score : a.key < b.key; });
        lists_[row] = {0, n};
    }

    bool lowest(const std::function<bool(uint32_t)> &evictable, uint32_t &slot) {
        float least = std::numeric_limits<float>::infinity();
        for (uint32_t row = 0; row < rows_; ++row) {
            List &list = lists_[row];
            const Entry *const entries = &entries_[size_t{row} * experts_];
            const auto there = [&](const Entry &e) { return table_->find(e.key) == e.slot; };
            while (list.at < list.end && !there(entries[list.at])) ++list.at;
            for (uint32_t i = list.at; i < list.end && entries[i].score < least; ++i) {
                if (!there(entries[i]) || !evictable(entries[i].slot)) continue;
                least = entries[i].score;
                slot = entries[i].slot;
                break;
            }
        }
        return least < std::numeric_limits<float>::infinity();
    }

    // Every slot in use, the highest score first. The reverse of the order in which they would go.
    void rank() const {
        ranked_.clear();
        for (uint32_t s = first(); s != kNone; s = after(s)) {
            const auto key = static_cast<uint32_t>(table_->at(s).key);
            ranked_.push_back(ranking(scores_[key], key));
        }
        std::sort(ranked_.begin(), ranked_.end(), std::greater<uint64_t>());
    }

    const uint32_t rows_, experts_;
    const SlotTable *table_ = nullptr;
    bool counts_ = false;
    std::vector<float> scores_;              // by key
    std::vector<Entry> entries_;             // rows x experts
    std::vector<List> lists_;                // by row
    mutable std::vector<uint64_t> ranked_;   // of the last rank()
    // The rest belongs to learn(), which has no lock.
    float missed_ = 0.0f;                    // the share of misses, a fading mean
    std::vector<uint64_t> orders_;           // rows x experts: every expert of a layer, the lowest score first
    std::vector<float> next_scores_;         // of the layer learned last, until publish()
    std::vector<uint64_t> faded_, raised_;
    uint32_t learned_ = 0;
};

}  // namespace

std::unique_ptr<EvictionPolicy> make_lru_policy() { return std::make_unique<LruPolicy>(); }

std::unique_ptr<EvictionPolicy> make_fade_policy(uint32_t rows, uint32_t experts) {
    return std::make_unique<FadePolicy>(rows, experts);
}

}  // namespace stbl::metal::cache
