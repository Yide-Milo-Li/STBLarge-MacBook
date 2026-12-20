#include "models/qwen4_moe/metal/moe_requests.h"

#include <cstring>

namespace stbl::models::qwen4_moe::metal {
namespace {
constexpr auto model = kQwen4RoutedShape;
constexpr size_t bytes = model.hidden * sizeof(uint16_t);
}

MoeRequestBatcher::MoeRequestBatcher(const stbl::metal::compute::Dispatcher &dispatcher,
                                     const MoeChainLayer &layer, std::chrono::microseconds max_wait)
    : dispatcher_(dispatcher), layer_(layer), max_wait_(max_wait) {}

bool MoeRequestBatcher::enqueue(uint64_t id, const uint16_t *input, size_t words, Error &err,
                               Clock::time_point now) {
    err = {};
    if (!input || words != model.hidden || pending_ == capacity) {
        err = {"moe_requests", pending_ == capacity ? "queue full" : "expected one BF16 hidden vector"};
        return false;
    }
    if (!inputs_.valid() && !dispatcher_.alloc_shared(bytes * capacity, inputs_, err)) return false;
    if (!pending_) oldest_ = now;
    completed_ = 0;
    std::memcpy(static_cast<uint8_t *>(inputs_.contents()) + pending_ * bytes, input, bytes);
    ids_[pending_++] = id;
    return true;
}

bool MoeRequestBatcher::ready(Clock::time_point now) const {
    return pending_ >= target ||
           (pending_ && std::chrono::duration_cast<std::chrono::microseconds>(now - oldest_) >= max_wait_);
}

bool MoeRequestBatcher::enable_hot_cache(uint64_t budget_bytes, Error &err) {
    err = {};
    if (pending_ || cache_) {
        err = {"hot_cache", "enable requires an empty queue with no cache"};
        return false;
    }
    std::unique_ptr<MoeHotCache> cache(new MoeHotCache);
    if (!cache->init(dispatcher_, layer_.slots, budget_bytes, err)) return false;
    cache_ = std::move(cache);
    return true;
}

bool MoeRequestBatcher::refresh_hot_cache(Error &err) {
    if (pending_ || !cache_) {
        err = {"hot_cache", "refresh requires an empty queue with a cache"};
        return false;
    }
    return cache_->refresh(dispatcher_, layer_.slots, err);
}

bool MoeRequestBatcher::flush(Error &err) {
    completed_ = 0;
    if (!pending_) {
        err = {"moe_requests", "empty queue"};
        return false;
    }
    const auto count = pending_;
    pending_ = 0;
    const auto &slots = cache_ ? cache_->slots() : layer_.slots;
    const MoeBatchRequest request{&layer_.router, &layer_.shared, slots.data(),
                                  static_cast<uint32_t>(slots.size()), &inputs_,
                                  inputs_.slice(0, count * bytes), count};
    if (!run_moe_batch(dispatcher_, request, workspace_, err)) return false;
    if (cache_) {
        const auto *base = static_cast<const uint8_t *>(workspace_.storage.contents());
        cache_->observe(reinterpret_cast<const stbl::metal::compute::RouteResultDevice *>(
                            base + workspace_.routes.offset_bytes), count);
    }
    completed_ = count;
    return true;
}

MoeRequestBatcher::Result MoeRequestBatcher::result(uint32_t index) const {
    if (index >= completed_) return {};
    const auto *base = static_cast<const uint8_t *>(workspace_.storage.contents());
    return {ids_[index],
            reinterpret_cast<const uint16_t *>(base + workspace_.outputs.offset_bytes) + index * model.hidden,
            reinterpret_cast<const uint16_t *>(base + workspace_.logits.offset_bytes) + index * model.num_experts,
            reinterpret_cast<const stbl::metal::compute::RouteResultDevice *>(base + workspace_.routes.offset_bytes) + index};
}
}  // namespace stbl::models::qwen4_moe::metal
