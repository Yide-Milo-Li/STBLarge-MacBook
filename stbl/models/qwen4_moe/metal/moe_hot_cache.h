#pragma once

#include <array>
#include <vector>

#include "models/qwen4_moe/metal/moe_sublayer.h"

namespace stbl::models::qwen4_moe::metal {

// Extra storage for lossless BF16 copies. The queue keeps the original
// immutable F11 descriptors alive, including for every promoted expert.
class MoeHotCache {
public:
    static constexpr uint64_t expert_bytes =
        3ull * kQwen4RoutedShape.hidden * kQwen4RoutedShape.inter * sizeof(uint16_t);

    uint64_t bytes() const { return storage_.bytes(); }
    uint32_t capacity() const { return capacity_; }
    uint32_t promotions() const { return promotions_; }
    uint32_t evictions() const { return evictions_; }
    uint32_t last_hits() const { return last_hits_; }
    bool contains(uint32_t id) const { return id < location_.size() && location_[id] != UINT32_MAX; }

    // Read-only descriptors for the current generation. Invalidated by refresh.
    const std::vector<ReadyExpertSlot> &slots() const { return slots_; }

private:
    friend class MoeRequestBatcher;
    using Dispatcher = stbl::metal::compute::Dispatcher;
    using Error = stbl::metal::compute::ComputeError;
    MoeHotCache() = default;
    MoeHotCache(const MoeHotCache &) = delete;
    MoeHotCache &operator=(const MoeHotCache &) = delete;

    bool init(const Dispatcher &disp, const std::vector<ReadyExpertSlot> &packed,
              uint64_t budget, Error &err);
    void observe(const stbl::metal::compute::RouteResultDevice *routes, uint32_t count);
    bool refresh(const Dispatcher &disp, const std::vector<ReadyExpertSlot> &packed, Error &err);

    stbl::metal::compute::DeviceBuffer storage_;
    std::vector<ReadyExpertSlot> slots_;
    std::array<uint64_t, kQwen4RoutedShape.num_experts> frequency_{};
    std::array<uint32_t, kQwen4RoutedShape.num_experts> location_{};
    uint32_t capacity_ = 0, promotions_ = 0, evictions_ = 0, last_hits_ = 0;
};

}  // namespace stbl::models::qwen4_moe::metal
