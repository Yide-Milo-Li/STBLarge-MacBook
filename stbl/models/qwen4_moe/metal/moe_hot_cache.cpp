#include "models/qwen4_moe/metal/moe_hot_cache.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include <algorithm>
#include <numeric>

namespace stbl::models::qwen4_moe::metal {
using namespace stbl::metal::compute;

bool MoeHotCache::init(const Dispatcher &disp, const std::vector<ReadyExpertSlot> &packed,
                       uint64_t budget, Error &err) {
    if (budget < expert_bytes || packed.size() < kQwen4RoutedShape.top_k ||
        packed.size() > location_.size()) {
        err = {"hot_cache", "invalid resident set or budget below one expert"};
        return false;
    }
    std::array<bool, kQwen4RoutedShape.num_experts> seen{};
    for (const auto &s : packed) {
        if (s.expert_id >= seen.size() || seen[s.expert_id] ||
            s.gate_up.layout != WeightLayout::kF11K || s.down.layout != WeightLayout::kF11K) {
            err = {"hot_cache", "expected unique packed F11 experts"};
            return false;
        }
        seen[s.expert_id] = true;
    }
    capacity_ = static_cast<uint32_t>(std::min<uint64_t>(packed.size(), budget / expert_bytes));
    if (!disp.alloc_shared(capacity_ * expert_bytes, storage_, err)) return false;
    location_.fill(UINT32_MAX);
    slots_ = packed;
    return true;
}

void MoeHotCache::observe(const RouteResultDevice *routes, uint32_t count) {
    last_hits_ = 0;
    for (uint32_t c = 0; c < count; ++c) {
        for (uint32_t r = 0; r < kQwen4RoutedShape.top_k; ++r) {
            const uint32_t id = routes[c].expert_ids[r];  // validated by run_moe_batch
            ++frequency_[id];
            last_hits_ += contains(id);
        }
    }
}

bool MoeHotCache::refresh(const Dispatcher &disp, const std::vector<ReadyExpertSlot> &packed, Error &err) {
    err = {};
    std::vector<uint32_t> order(packed.size());
    std::iota(order.begin(), order.end(), 0u);
    // Break ties in favor of keeping an existing copy, then by logical ID.
    std::sort(order.begin(), order.end(), [&](uint32_t i, uint32_t j) {
        const uint32_t a = packed[i].expert_id, b = packed[j].expert_id;
        if (frequency_[a] != frequency_[b]) return frequency_[a] > frequency_[b];
        if (contains(a) != contains(b)) return contains(a);
        return a < b;
    });
    std::array<bool, kQwen4RoutedShape.num_experts> used{};
    for (uint32_t rank = 0; rank < order.size(); ++rank) {
        const uint32_t i = order[rank], id = packed[i].expert_id;
        if (!contains(id)) continue;
        if (rank < capacity_) {
            used[location_[id]] = true;
        } else {
            slots_[i] = packed[i];
            location_[id] = UINT32_MAX;
            ++evictions_;
        }
    }
    struct Fill {
        uint32_t slot, dst;
        ReadyExpertSlot next;
        Error error;
    };
    std::vector<Fill> fills;
    fills.reserve(capacity_);
    uint32_t dst = 0;
    for (uint32_t rank = 0; rank < capacity_; ++rank) {
        const uint32_t i = order[rank], id = packed[i].expert_id;
        if (!frequency_[id] || contains(id)) continue;
        while (dst < capacity_ && used[dst]) ++dst;
        if (dst == capacity_) {
            err = {"hot_cache", "no free slot for promotion"};
            return false;
        }
        fills.push_back({i, dst++, packed[i], {}});
    }
    // Each worker owns a disjoint destination. Bound simultaneous Metal
    // waits even on a cold fill, and keep the owner thread on the join.
    const size_t workers = std::min<size_t>(8, fills.size());
    auto decode = [&](Fill &fill) {
        uint64_t offset = fill.dst * expert_bytes;
        auto promote = [&](ReadyProjection &p, int32_t rows, int32_t k) {
            const uint64_t bytes = 2ull * rows * k;
            DecodeView view{rows, k, p.weights_slice, p.exception_mode, p.exceptions_slice,
                            p.exception_base, p.exception_length, storage_.slice(offset, bytes)};
            if (!disp.run_f11_decode_dec4(view, {p.weights, p.exceptions, &storage_},
                                          F11DecodeKind::kDec4Words, fill.error)) return false;
            p = {};
            p.layout = WeightLayout::kBf16RowMajor;
            p.weights = &storage_;
            p.weights_slice = view.output_bf16;
            offset += bytes;
            return true;
        };
        constexpr auto shape = kQwen4RoutedShape;
        return promote(fill.next.gate_up, 2 * shape.inter, shape.hidden) &&
               promote(fill.next.down, shape.hidden, shape.inter);
    };
    auto run = [&](size_t worker) {
        for (size_t i = worker; i < fills.size(); i += workers)
            if (!decode(fills[i])) return;
    };
#ifdef __APPLE__
    if (workers > 1) {
        dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &run, [](void *ctx, size_t part) {
            (*static_cast<decltype(run) *>(ctx))(part);
        });
    } else if (workers) {
        run(0);
    }
#else
    for (size_t w = 0; w < workers; ++w) run(w);
#endif
    // All evicted descriptors already point back at F11. Publish the new
    // generation only after both projections of every replacement succeeded.
    for (const auto &fill : fills) {
        if (!fill.error.ok() || fill.next.down.layout != WeightLayout::kBf16RowMajor) {
            err = fill.error;
            if (err.ok()) err = {"hot_cache", "incomplete promotion"};
            return false;
        }
    }
    for (const auto &fill : fills) {
        slots_[fill.slot] = fill.next;
        location_[fill.next.expert_id] = fill.dst;
        ++promotions_;
    }
    frequency_.fill(0);
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
