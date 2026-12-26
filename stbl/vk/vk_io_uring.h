#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace stbl_vk {

enum class DirectReadMode {
    DirectIntoMapped = 0,  // io_uring O_DIRECT straight into mapped VkBuffer (zero-copy)
    StagedMemcpy = 1,      // io_uring O_DIRECT into aligned staging buffer + memcpy to mapped VkBuffer
};

struct DirectReadResult {
    bool ok = false;
    DirectReadMode mode = DirectReadMode::DirectIntoMapped;
    int first_direct_errno = 0;  // 0 if DirectIntoMapped succeeded, else errno from O_DIRECT probe
    size_t bytes_read = 0;
    double elapsed_s = 0.0;
    double gib_per_s = 0.0;
    std::string error;
};

// Reads `total_bytes` from `file_path` starting at `file_offset` into `dst_mapped`
// using Linux io_uring + O_DIRECT in `piece_bytes` chunks with up to `qd` reads in flight.
// Tries true zero-copy O_DIRECT straight into `dst_mapped` first; if the kernel refuses
// O_DIRECT into a DRM/Vulkan PFNMAP VMA (-EFAULT / -EINVAL), records `first_direct_errno`
// and transparently falls back to O_DIRECT into page-aligned staging buffers + memcpy.
DirectReadResult uring_read_into_mapped(const std::string &file_path, uint64_t file_offset,
                                        void *dst_mapped, size_t total_bytes,
                                        size_t piece_bytes = 2 * 1024 * 1024,
                                        unsigned qd = 16);

}  // namespace stbl_vk
