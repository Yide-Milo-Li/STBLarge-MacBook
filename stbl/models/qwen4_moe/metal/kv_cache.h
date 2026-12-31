#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "metal/engine/session_state.h"
#include "models/qwen4_moe/metal/kv_store.h"

namespace stbl::models::qwen4_moe::metal {

struct KvSettings {
    uint32_t hot = 0;
    std::string directory;
};

// A four-row group is the unit of both QSA selection and eviction. Twelve
// extra rows protect the partial group and a reversible forward of up to eight.
// Eight further rows let the device write across the end without splitting a GEMM.
class KvCache {
public:
    static uint64_t rows(uint32_t hot) { return uint64_t{hot} + 12 + 8; }
    KvCache(const KvSettings &settings, uint64_t context, size_t row_bytes, void *keys, void *values, bool time_io = false);

    uint64_t rows() const { return capacity_ + 8; }
    uint64_t offset(uint64_t position) const { return position % capacity_; }
    // Whether writing `width` rows at `first` replaces neither a committed
    // row nor a hot one that is not in the file yet. Drafts start past the
    // committed prefix, so `first` may be ahead of it.
    bool fits(uint64_t first, uint32_t width) const {
        return first >= committed_ && first + width <= 4 * cold() + capacity_;
    }
    uint64_t cold() const { return file_ ? file_->groups() : 0; }
    uint64_t generation() const { return file_ ? file_->generation() : 0; }
    uint64_t committed() const { return committed_; }
    size_t row_bytes() const { return row_; }
    bool bound_to(const void *keys, const void *values) const { return keys_ == keys && values_ == values; }
    uint64_t reads() const { return reads_; }
    uint64_t writes() const { return writes_; }
    uint64_t read_ns() const { return read_ns_; }
    uint64_t write_ns() const { return write_ns_; }
    void reset();
    void commit(uint64_t first, uint32_t keep);
    void session(stbl::metal::engine::SessionState &image, size_t positions);
    void read(uint64_t group, void *keys, void *values);

private:
    uint64_t spilled(uint64_t prefix) const;
    void save(uint8_t *dst, size_t positions) const;
    stbl::metal::engine::SessionState::Publish prepare(const uint8_t *src, size_t positions);
    std::shared_ptr<KvStore> new_file() const;

    KvSettings settings_;
    uint64_t context_, capacity_;
    size_t row_;
    uint8_t *keys_, *values_;
    uint64_t committed_ = 0, reads_ = 0, writes_ = 0;
    const bool time_io_;
    uint64_t read_ns_ = 0, write_ns_ = 0;
    std::shared_ptr<KvStore> file_;
};

// One gather serves all queries of one layer. A map word names the first
// row of a group in the ring, or a staging row with the high bit set.
class KvGather {
public:
    static constexpr uint32_t kCold = 1u << 31;
    void reserve(uint64_t cold, uint32_t groups) {
        slots_.reserve(cold);
        groups_.reserve(groups);
    }
    void begin(const KvCache &cache, uint64_t first, uint32_t max_groups, void *keys, void *values,
               bool next_prefill_tile = false);
    void map(KvCache &cache, uint64_t position, const uint32_t *blocks, uint32_t entries, uint32_t *rows);
    size_t used() const { return used_; }

private:
    uint64_t first_ = 0, generation_ = 0, committed_ = 0;
    // Each inverse entry stores a group ID below 2^28. A pin protects its
    // physical slot until all columns of the current tile finish reading it.
    static constexpr uint32_t kPinned = 1u << 31;
    static constexpr uint32_t kInvalid = kPinned - 1;
    size_t group_bytes_ = 0, used_ = 0, valid_ = 0, victim_ = 0;
    uint8_t *keys_ = nullptr, *values_ = nullptr;
    std::vector<uint32_t> slots_, groups_;
};

}  // namespace stbl::models::qwen4_moe::metal
