#pragma once

#include "vk_runtime.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stbl_vk {

struct ExpertSlotRef {
    size_t bank_idx = 0;
    const VkBuf *bank_buf = nullptr;
    size_t byte_offset = 0;
    size_t slot_stride = 0;
    uint8_t *host_ptr = nullptr;
};

// Sharded zero-copy Vulkan expert cache pool.
// Automatically shards allocations into banks <= max_bank_bytes (default 3.5 GiB, strictly
// below Borealis's maxStorageBufferRange = 4 GiB - 1) and aligns every slot stride to
// lcm(4096, min_ssbo_offset_align) so both O_DIRECT io_uring reads and sub-buffer SSBO
// bindings land cleanly without copying or exceeding storage-buffer range limits.
class VkExpertPool {
public:
    VkExpertPool() = default;
    ~VkExpertPool();
    VkExpertPool(const VkExpertPool &) = delete;
    VkExpertPool &operator=(const VkExpertPool &) = delete;

    // Allocates `num_slots` (or if max_slots == 0, sizes dynamically from live remaining
    // Vulkan budget minus `headroom_bytes` AFTER resident buffers have already been allocated).
    void init(VkContext &ctx, size_t slot_payload_bytes, size_t headroom_bytes,
              size_t max_slots = 0,
              size_t max_bank_bytes = (size_t)3584 * 1024 * 1024,  // 3.5 GiB < 4 GiB limit
              bool try_host_import = true);

    void destroy();

    ExpertSlotRef slot(size_t slot_idx) const;
    VkBufSlice subslice(size_t slot_idx, size_t inner_offset, size_t inner_bytes) const;

    size_t num_slots() const { return total_slots_; }
    size_t num_banks() const { return banks_.size(); }
    size_t slots_per_bank() const { return slots_per_bank_; }
    size_t slot_stride() const { return slot_stride_; }
    size_t bank_bytes(size_t b) const { return banks_[b].size; }
    size_t total_bytes() const { return total_bytes_; }

private:
    VkContext *ctx_ = nullptr;
    std::vector<VkBuf> banks_;
    size_t slot_stride_ = 0;
    size_t slots_per_bank_ = 0;
    size_t total_slots_ = 0;
    size_t total_bytes_ = 0;
};

}  // namespace stbl_vk
