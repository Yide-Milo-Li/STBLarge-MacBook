#pragma once

#include <memory>
#include <vector>

#include "models/qwen4_moe/metal/moe_sublayer.h"

namespace stbl::models::qwen4_moe::metal {

// An experimental, dependent sequence of Qwen4 MoE blocks. The bridge is a
// two-term Metal weighted sum of the input and MoE output with unit weights.
// It exercises sequential decoding dependencies without modeling attention
// or normalization. All 256 slots of each layer must be in expert-ID order.
struct MoeChainLayer {
    ReadyRouter router;
    ReadySharedExpert shared;
    std::vector<ReadyExpertSlot> slots;
};

enum class ChainRouting { kSerial, kHostProjection, kCheckedDevice };

struct ChainOptions {
    ChainRouting routing = ChainRouting::kSerial;
    uint32_t layers_per_submission = 1;
    bool cache_tables = false;
};

struct ChainTiming {
    uint32_t submissions = 0, dispatches = 0, replayed_layers = 0;
    uint64_t table_hits = 0;
    double gpu_seconds = 0;
};

class MoeChain {
public:
    // Copies descriptors. Keep their allocations alive, immutable and
    // disjoint from writers for the chain's lifetime. Use one chain per
    // concurrent caller. The dispatcher must outlive the chain.
    static bool create(const stbl::metal::compute::Dispatcher &dispatcher,
                       std::vector<MoeChainLayer> layers,
                       std::unique_ptr<MoeChain> &out, stbl::metal::compute::ComputeError &err);

    // Copies one input. Only a successful run exposes results. All pointers
    // returned below expire at the next run. Routes are always host selections.
    bool run(const uint16_t *input, size_t words, ChainOptions options,
             ChainTiming &timing, stbl::metal::compute::ComputeError &err);
    const uint16_t *logits(size_t layer) const;
    const uint16_t *moe(size_t layer) const;
    const uint16_t *output(size_t layer) const;
    const RouteSelection *routes(size_t layer) const;

private:
    using Error = stbl::metal::compute::ComputeError;
    using Batch = stbl::metal::compute::CommandBatch;
    using Slice = stbl::metal::compute::BufferSlice;
    explicit MoeChain(const stbl::metal::compute::Dispatcher &dispatcher) : dispatcher_(dispatcher) {}
    const stbl::metal::compute::Dispatcher &dispatcher_;
    std::vector<MoeChainLayer> layers_;
    std::vector<MoeWeightCache> caches_;
    std::vector<RouteSelection> selections_;
    MoeSublayerLayout layout_;
    stbl::metal::compute::DeviceBuffer storage_;
    bool valid_ = false;

    Slice state(size_t layer) const;
    Slice scratch(size_t layer) const;
    Slice device_routes(size_t layer) const;
    uint16_t *words_at(Slice slice) const;
    bool bridge(size_t i, Batch &batch, Error &err);
    bool submit(Batch &batch, ChainTiming &timing, Error &err);
    bool serial(size_t i, bool host, ChainTiming &timing, Error &err);
    bool encode(size_t i, Batch &batch, bool cache, ChainTiming &timing, Error &err);
    bool check(size_t i, bool &matches, Error &err);
};

}  // namespace stbl::models::qwen4_moe::metal
