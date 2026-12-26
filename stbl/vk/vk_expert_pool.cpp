#include "vk_expert_pool.h"

#include <algorithm>
#include <stdexcept>

namespace stbl_vk {

static size_t align_up(size_t v, size_t a) {
    return ((v + a - 1) / a) * a;
}

VkExpertPool::~VkExpertPool() { destroy(); }

void VkExpertPool::init(VkContext &ctx, size_t slot_payload_bytes, size_t headroom_bytes,
                        size_t max_slots, size_t max_bank_bytes, bool try_host_import) {
    destroy();
    ctx_ = &ctx;

    // Respect Borealis maxStorageBufferRange (4 GiB - 1) strictly.
    const uint64_t hw_max = ctx.max_storage_range();
    if (hw_max > 0 && max_bank_bytes >= hw_max) {
        max_bank_bytes = (size_t)(hw_max - 64ULL * 1024 * 1024);
    }

    const size_t align = std::max<size_t>(4096, ctx.min_ssbo_offset_align());
    slot_stride_ = align_up(slot_payload_bytes, align);
    if (slot_stride_ == 0 || slot_stride_ > max_bank_bytes) {
        throw std::runtime_error("Expert slot exceeds max_bank_bytes");
    }

    slots_per_bank_ = max_bank_bytes / slot_stride_;
    if (slots_per_bank_ == 0) slots_per_bank_ = 1;

    // Query LIVE remaining Vulkan budget AFTER all resident tensors are allocated.
    const HeapBudget hb = ctx.query_budget();
    const uint64_t avail = hb.heap_budget > hb.heap_usage ? (hb.heap_budget - hb.heap_usage) : 0;
    size_t budget_slots = 0;
    if (avail > headroom_bytes) {
        budget_slots = (size_t)((avail - headroom_bytes) / slot_stride_);
    }

    const size_t target_slots = (max_slots > 0) ? std::min(max_slots, budget_slots) : budget_slots;
    if (target_slots == 0) {
        throw std::runtime_error("Insufficient remaining Vulkan memory budget for expert cache");
    }

    size_t remaining = target_slots;
    while (remaining > 0) {
        const size_t n = std::min(remaining, slots_per_bank_);
        const size_t bytes = n * slot_stride_;
        banks_.push_back(ctx.alloc_buffer(bytes, try_host_import));
        total_slots_ += n;
        total_bytes_ += bytes;
        remaining -= n;
    }
}

void VkExpertPool::destroy() {
    if (ctx_) {
        for (auto &b : banks_) ctx_->free_buffer(b);
    }
    banks_.clear();
    ctx_ = nullptr;
    slot_stride_ = 0;
    slots_per_bank_ = 0;
    total_slots_ = 0;
    total_bytes_ = 0;
}

ExpertSlotRef VkExpertPool::slot(size_t slot_idx) const {
    if (slot_idx >= total_slots_) throw std::out_of_range("ExpertSlotRef out of range");
    const size_t b = slot_idx / slots_per_bank_;
    const size_t local = slot_idx % slots_per_bank_;
    const size_t off = local * slot_stride_;
    ExpertSlotRef r{};
    r.bank_idx = b;
    r.bank_buf = &banks_[b];
    r.byte_offset = off;
    r.slot_stride = slot_stride_;
    r.host_ptr = (uint8_t *)banks_[b].mapped + off;
    return r;
}

VkBufSlice VkExpertPool::subslice(size_t slot_idx, size_t inner_offset, size_t inner_bytes) const {
    ExpertSlotRef r = slot(slot_idx);
    if (inner_offset + inner_bytes > slot_stride_) {
        throw std::out_of_range("ExpertPool subslice exceeds slot_stride");
    }
    return VkBufSlice{r.bank_buf, (VkDeviceSize)(r.byte_offset + inner_offset), (VkDeviceSize)inner_bytes};
}

}  // namespace stbl_vk
