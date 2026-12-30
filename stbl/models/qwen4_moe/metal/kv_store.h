#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>

namespace stbl::models::qwen4_moe::metal {

// Private spill for one layer of one sequence generation (main or MTP).
// Destroy the store to reset it. No path survives a successful open.
class KvStore {
public:
    KvStore(const std::string &directory, uint64_t max_groups, size_t row_bytes);
    ~KvStore();
    KvStore(const KvStore &) = delete;
    KvStore &operator=(const KvStore &) = delete;

    uint64_t groups() const { return groups_; }
    uint64_t generation() const { return generation_; }

    // Each buffer holds four consecutive BF16 rows. Only a verified append
    // advances groups(), so a retry overwrites any incomplete last record.
    // The readback can come from the page cache. If the device loses the data
    // later, read() throws.
    void append(const void *keys, const void *values);

    // Read a published group into two disjoint buffers. Discard both on
    // exception. Reads can run together, but must not race an append.
    void read(uint64_t group, void *keys, void *values) const;

private:
    int fd_ = -1;
    uint64_t generation_ = 0, groups_ = 0, max_groups_;
    size_t block_bytes_, record_bytes_;
};

}  // namespace stbl::models::qwen4_moe::metal
