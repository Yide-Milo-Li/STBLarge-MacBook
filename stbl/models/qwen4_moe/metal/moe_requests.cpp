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

bool MoeRequestBatcher::flush(Error &err) {
    completed_ = 0;
    if (!pending_) {
        err = {"moe_requests", "empty queue"};
        return false;
    }
    const auto count = pending_;
    pending_ = 0;
    const MoeBatchRequest request{&layer_.router, &layer_.shared, layer_.slots.data(),
                                  static_cast<uint32_t>(layer_.slots.size()), &inputs_,
                                  inputs_.slice(0, count * bytes), count};
    if (!run_moe_batch(dispatcher_, request, workspace_, err)) return false;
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
