#pragma once

#include "models/qwen4_moe/metal/kv_cache.h"
#include "models/qwen4_moe/metal/qsa.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kTieredLibrary[] = "qwen4_tiered";

// One compact block list at a time, even for a multi-column tile. The
// aligned count, maxima and partial sums have qw_block_reduce's layout.
inline uint64_t kv_parallel_bytes(const ModelShape &s, uint32_t entries) {
    return 16 + uint64_t{s.heads} * entries * (s.head_dim + 9) * sizeof(float);
}

struct KvStagingLayout {
    uint32_t groups = 0;
    uint64_t device_bytes = 0;  // BF16 planes and per-query row maps
    uint64_t host_bytes = 0;    // KvGather's cold group to slot map and its inverse
};
bool kv_staging_layout(const ModelShape &shape, uint64_t max_cold, KvStagingLayout &out,
                       stbl::metal::compute::ComputeError &err);

// The main decoder and MTP use this workspace one submission at a time.
// The caller waits for completion before reusing it for the next layer.
class KvAttention {
public:
    // Fix the main decoder's geometry at open, even if MTP makes the first cold query.
    bool prepare(const stbl::metal::compute::Dispatcher &dispatcher, const ModelShape &shape, uint64_t max_cold,
                 stbl::metal::compute::ComputeError &err, bool lazy = false);
    // A deferred allocation can be retried before either decoder commits any state.
    bool ensure(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::ComputeError &err);
    // Checks the view against the cache and reads the cold groups before the
    // first dispatch. False also reports a failed read or an invalid block list.
    bool encode(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                const ModelShape &shape, const QsaView &view, KvCache &cache, uint32_t columns,
                const uint32_t *entries, stbl::metal::compute::ComputeError &err,
                const stbl::metal::compute::DeviceSpan &parallel = {}, bool next_prefill_tile = false);
    uint64_t bytes() const { return storage_.valid() ? storage_.bytes() : 0; }

private:
    bool allocate(const stbl::metal::compute::Dispatcher &dispatcher, uint64_t max_cold,
                  const KvStagingLayout &layout, stbl::metal::compute::ComputeError &err);
    stbl::metal::compute::DeviceBuffer storage_;
    KvGather gather_;
    KvStagingLayout layout_;
    uint64_t max_cold_ = 0;
};

// A step and a width-one column forward keep their selection at different offsets.
uint64_t qsa_blocks_offset(const QsaLayout &step, bool columns, uint32_t column, bool wide = false);

}  // namespace stbl::models::qwen4_moe::metal
