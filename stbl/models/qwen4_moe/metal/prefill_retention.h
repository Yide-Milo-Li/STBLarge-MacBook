#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "metal/cache/expert_cache.h"
#include "models/qwen4_moe/metal/forward_routes.h"

namespace stbl::models::qwen4_moe::metal {

// A layer pass can sweep more distinct experts than fit in the cache.
// Rank each key by its age within its own layer. At handoff every layer has
// reached the same tile, so surviving keys can follow the eight-position order.
class PrefillRetention {
    using Cache = stbl::metal::cache::ExpertCache;
    using Config = stbl::metal::cache::CacheConfig;
    using Key = stbl::metal::cache::ExpertKey;

    uint32_t layers_, experts_, ranks_, slots_;
    uint32_t boundary_ = 0;
    size_t unrouted_ = 0;  // keys at the end of order_ that no read ahead may evict
    uint64_t origin_ = 0, shift_ = 0;
    std::vector<uint64_t> last_;
    std::vector<uint32_t> order_;

    Key key(uint32_t id) const { return Key::from_ordinal(layers_, id / experts_, id % experts_); }
    uint64_t priority(uint32_t id) const {
        // A draft key can survive a warm start, but no prompt span advances its layer.
        return last_[id] + (id >= boundary_ && id < layers_ * experts_ ? shift_ : 0);
    }
    auto newer() const {
        return [this](uint32_t a, uint32_t b) {
            // An adjusted warm rank can tie a new tile. Keep victim selection
            // independent of the standard library's heap implementation.
            const auto pa = priority(a), pb = priority(b);
            return pa == pb ? a > b : pa > pb;
        };
    }

    // Warm ranks and first touches have distinct absolute stamps. The heap
    // for the K newest keys can reuse the victim list once all leases end.
    uint64_t target_cutoff(uint32_t capacity) {
        order_.clear();
        const auto recent = [&](uint32_t a, uint32_t b) { return last_[a] > last_[b]; };
        for (uint32_t id = 0; id < last_.size(); ++id) {
            if (!last_[id]) continue;
            if (order_.size() < capacity) {
                order_.push_back(id);
                if (order_.size() == capacity) std::make_heap(order_.begin(), order_.end(), recent);
            } else if (recent(id, order_.front())) {
                std::pop_heap(order_.begin(), order_.end(), recent);
                order_.back() = id;
                std::push_heap(order_.begin(), order_.end(), recent);
            }
        }
        return order_.size() < capacity ? 0 : last_[order_.front()];
    }

    // Later layers still end one span earlier. Compare them at equal
    // progress, keeping the absolute stamps intact for the final LRU.
    void advance(uint32_t layer, size_t positions) {
        boundary_ = (layer + 1) * experts_;
        const auto tiles = (positions + kForwardWidth - 1) / kForwardWidth;
        shift_ = tiles * layers_ * kForwardWidth * ranks_;
    }

public:
    static uint64_t bytes(const Config &cfg) {
        return (uint64_t{cfg.layers} + cfg.mtp_layers) * cfg.experts * sizeof(uint64_t) +
               uint64_t{cfg.capacity} * sizeof(uint32_t);
    }

    // Only opt in if a whole position fits outside the live leases. In a
    // pipeline the next batch can be reading while the GPU owns the previous one.
    static uint32_t target_slots(const Config &cfg, uint32_t ranks, uint32_t width, bool pipeline) {
        const uint64_t live = uint64_t{width} * (pipeline ? 2 : 1);
        const uint64_t keys = uint64_t{cfg.layers} * cfg.experts;
        if (!cfg.layers || !ranks || !width || keys > UINT32_MAX || (cfg.prefetch_round && !cfg.prefetch_after_prompt) ||
            cfg.capacity >= keys || cfg.capacity <= live) return 0;
        const auto slots = static_cast<uint32_t>(cfg.capacity - live);
        return slots / cfg.layers >= ranks ? slots : 0;
    }

    PrefillRetention(const Config &cfg, uint32_t ranks, uint32_t slots)
        : layers_(cfg.layers), experts_(cfg.experts), ranks_(ranks), slots_(slots),
          last_((size_t{cfg.layers} + cfg.mtp_layers) * cfg.experts) {
        order_.reserve(cfg.capacity);
    }

    uint32_t slots() const { return slots_; }

    // Called once before the first span. Earlier entries keep their order
    // behind every new access, even when no prompt tile uses them.
    bool seed(const Cache &cache) {
        if (!cache.idle_order(order_)) return false;
        origin_ = order_.size();
        for (size_t i = 0; i < order_.size(); ++i) last_.at(order_[i]) = origin_ - i;
        return true;
    }

    // Optional, before observe(): allows prepare_ahead() while only some tiles of the layer are routed.
    // Any cached expert of the layer may still turn out to be a hit, so all of them stay.
    void begin(uint32_t layer, size_t positions) {
        advance(layer, positions);
        const auto own = std::partition(order_.begin(), order_.end(), [&](uint32_t id) { return id / experts_ != layer; });
        unrouted_ = order_.end() - own;
        std::make_heap(order_.begin(), own, newer());
    }

    // Like prepare() for one miss. False if only experts of the layer could go.
    bool prepare_ahead(Cache &cache) {
        if (cache.free_slots()) return true;
        const size_t others = order_.size() - unrouted_;
        if (!others) return false;
        std::pop_heap(order_.begin(), order_.begin() + others, newer());
        const uint32_t victim = order_[others - 1];
        order_[others - 1] = order_.back();
        order_.pop_back();
        if (!cache.set_recency(key(victim), Cache::Recency::kLeastRecent))
            throw std::logic_error("prefill eviction candidate is unavailable");
        return true;
    }

    void observe(uint32_t layer, uint64_t first, const std::vector<RouteSelection> &routes) {
        if (layer >= layers_ || ranks_ > kMaxRoutedExperts || first % kForwardWidth)
            throw std::logic_error("bad retention dimensions");
        const auto start = origin_ + (first / kForwardWidth * layers_ + layer) * kForwardWidth * ranks_;
        for (size_t j = 0; j < routes.size(); ++j) {
            const auto &row = routes[j];
            if (row.top_k != ranks_) throw std::logic_error("wrong retention route width");
            const uint64_t pos = first + j;
            const auto tile = origin_ + (pos / kForwardWidth * layers_ + layer) * kForwardWidth * ranks_;
            for (uint32_t r = 0; r < ranks_; ++r) {
                const uint32_t id = row.expert_ids[r];
                if (id >= experts_) throw std::logic_error("bad retention expert");
                // forward_routes acquires each key at its first occurrence in the tile.
                auto &last = last_[layer * experts_ + id];
                if (last <= tile) last = tile + pos % kForwardWidth * ranks_ + r + 1;
            }
        }
        advance(layer, routes.size());
        unrouted_ = 0;

        // Each layer leases its union exactly once, hits first. Its hits
        // become eviction candidates again only as those leases finish.
        order_.erase(std::remove_if(order_.begin(), order_.end(), [&](uint32_t id) {
            return id >= layer * experts_ && id < boundary_ && last_[id] > start;
        }), order_.end());
        std::make_heap(order_.begin(), order_.end(), newer());
    }

    // The decoder is the only cache client during this pass. Put just
    // the victims needed for the next acquire at the cold end of the LRU.
    void prepare(Cache &cache, uint32_t misses) {
        if (!misses) return;
        for (uint32_t i = cache.free_slots(); i < misses; ++i) {
            if (order_.empty()) throw std::logic_error("missing prefill eviction candidate");
            std::pop_heap(order_.begin(), order_.end(), newer());
            if (!cache.set_recency(key(order_.back()), Cache::Recency::kLeastRecent))
                throw std::logic_error("prefill eviction candidate is unavailable");
            order_.pop_back();
        }
    }

    // Called after the GPU's last use, while the lease still pins these slots.
    void completed(const stbl::metal::cache::RouteLease &lease) {
        for (const auto &s : lease.slots()) {
            order_.push_back(s.key.layer * experts_ + s.key.expert);
            std::push_heap(order_.begin(), order_.end(), newer());
        }
    }

    // Visit oldest first. The newest capacity keys are the Chunked target.
    // Leave gaps for decode to fill on demand. A missing cache entry should
    // never cause an extra disk read or I/O failure after computing the prompt.
    uint32_t restore(Cache &cache) {
        const auto cutoff = target_cutoff(cache.config().capacity);
        const auto expected = order_.size();
        if (!cache.idle_order(order_) || order_.size() != expected)
            throw std::logic_error("unexpected prefill cache occupancy");
        std::sort(order_.begin(), order_.end(), [&](auto a, auto b) { return last_[a] < last_[b]; });
        // Equal set sizes mean each survivor older than the cutoff displaces
        // exactly one missing target. Reorder survivors without probing misses.
        uint32_t missing = 0;
        for (auto id : order_) {
            if (!last_[id] || !cache.set_recency(key(id), Cache::Recency::kMostRecent))
                throw std::logic_error("unexpected prefill cache occupancy");
            missing += last_[id] < cutoff;
        }
        return missing;
    }
};

}  // namespace stbl::models::qwen4_moe::metal
