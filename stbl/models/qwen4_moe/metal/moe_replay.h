#pragma once

// The streaming MoE replay of Phase 3: the MoE sublayer of every main layer for one position, with
// the routed experts leased from the expert cache (expert_stream.h) and the routes taken from a
// route trace (metal/cache/route_trace.h). docs/metal/moe-replay.md describes it.
//
// By default a token is layers + 1 submissions, each committed and waited for, so the host waits once per
// layer instead of twice as the Phase 2 path does:
//   batch 0        router(0), shared(0)
//   batch L        routed(L - 1), combine(L - 1), router(L), shared(L)        0 < L < layers
//   batch layers   routed(layers - 1), combine(layers - 1)
// With the default trace window, between completion of batch L and commit of batch L + 1 the host
//   1. releases the slots of layer L - 1, which batch L was the last to read
//   2. runs select_routes on layer L's logits and discards the result: the trace has the routes
//      and no weights, so each rank takes a fixed weight
//   3. acquires the trace's routes of layer L from the cache, which starts a read for every miss
//   4. hints the prefetch mode's guess for layer L + 1 (cache_sim.h's prefetch_guess), so the
//      cache's contents follow the simulator's step for step
//   5. waits until the layer's slots are ready and encodes batch L + 1 against them
//
// Layer inputs are one dense BF16 vector per layer, written when the replay opens. A layer's
// output goes to its own slice and is not fed forward: no attention and no norm runs here, so a
// chain would overflow or vanish. Every layer also has a scratch slice of its own, so after a
// token the intermediates of all layers can be read back.
//
// Nothing here is thread safe: one thread drives a replay.

#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "metal/cache/cache_sim.h"
#include "metal/cache/route_trace.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_stream.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"

namespace stbl::models::qwen4_moe::metal {

struct MoeReplayConfig {
    // shape.routed must be the stream's shape.
    MoeSublayerShape shape = kQwen4MoeSublayerShape;
    // The kernels of the routed experts, as F11Policy bound them for this dispatcher and shape.
    stbl::metal::compute::F11GemvVariant gate_up_variant = stbl::metal::compute::kF11ControlVariant;
    stbl::metal::compute::F11GemvVariant down_variant = stbl::metal::compute::kF11ControlVariant;
    // Experimental rank-wide projections from throughput.metal.
    bool batch_ranks = false;
    // The weight of each route rank; the first shape.routed.top_k are used.
    float rank_weights[kMaxRoutedExperts] = {0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f};
    // Offline replay only. Above one, acquire this many layers of known routes
    // in order and overlap their loads with earlier batches of the same token.
    // Requires enough pinned_routes and no speculative prefetch.
    uint32_t trace_window = 1;
    // Above one, group complete, independent trace layers in one command
    // buffer. Host selection then runs after the group. Must fit trace_window.
    uint32_t layers_per_batch = 1;
    // The guess hinted for layer L + 1 while layer L's slots load. Anything but kNone needs a
    // stream whose prefetch_round holds the mode's guesses.
    stbl::metal::cache::PrefetchMode prefetch = stbl::metal::cache::PrefetchMode::kNone;
    uint32_t prefetch_n = 0;  // kLookahead only
    // Wait for every read to land right after the hint. The cache's contents then follow the
    // simulator whatever the timing: a wasted guess whose read is still under way when its layer
    // routes is dropped, where the simulator keeps it. For correctness runs; it serializes the I/O.
    bool settle_prefetch = false;
    // How long one layer's slots may take to load before the token fails.
    int64_t slot_wait_ms = 60000;
    // Layer L's input is make_dense_bf16_vec(hidden, input_seed + L, input_scale).
    uint64_t input_seed = 1;
    float input_scale = 0.125f;
};

// What one token cost and how its lookups went.
struct MoeTokenReport {
    uint64_t record = 0;
    uint32_t batches = 0;
    uint32_t dispatches = 0;
    uint32_t rebuilt_batches = 0;  // encoded again after a commit refused with f11_binding

    double wall_us = 0.0;       // the whole token
    double gpu_us = 0.0;        // the command buffers' GPU time
    double batch_us = 0.0;      // commit through completion, summed over the batches
    double read_wait_us = 0.0;  // inside ExpertCache::wait
    double select_us = 0.0;     // select_routes
    double lookup_us = 0.0;     // release, acquire and the prefetch hint
    double encode_us = 0.0;     // the loader's check of the leased slots and the encoding

    uint32_t hits = 0;                // cached before the layer, not through its prefetch
    uint32_t prefetch_hits = 0;       // held through the prefetch hinted for the layer
    uint32_t demand_misses = 0;
    uint32_t late_prefetch_hits = 0;  // prefetch hits whose read had not landed at the lookup
    uint32_t late_hits = 0;           // hits still loading at the lookup (a cancelled guess asked for again)
    uint32_t stalled_layers = 0;      // layers with a slot that was not ready at the lookup
    uint32_t prefetch_guesses = 0;    // keys hinted
};

class MoeReplay {
public:
    // Called before each commit of a batch that reads routed slots: the layer whose routed experts
    // the batch holds, the attempt (0, or 1 after a rebuild) and the slots it was encoded against.
    // For tests that invalidate a binding between encode and commit.
    using CommitHook = std::function<void(uint64_t record, uint32_t layer, uint32_t attempt,
                                          const std::vector<ReadyExpertSlot> &slots)>;

    // Stages the router and the shared expert of every main layer of the store
    // (load_layer_residents, which decodes them and compares them with the checkpoint), lays out a
    // scratch and an output slice per layer and writes the layer inputs. `dispatcher`, `store`
    // and `stream` must outlive the replay. Refuses a shape other than the stream's.
    static bool open(const stbl::metal::compute::Dispatcher &dispatcher,
                     const stbl::metal::weights::WeightStore &store,
                     ExpertStream &stream,
                     const MoeReplayConfig &config,
                     std::unique_ptr<MoeReplay> &out,
                     std::string &error);

    MoeReplay(const MoeReplay &) = delete;
    MoeReplay &operator=(const MoeReplay &) = delete;

    // Whether run_token can replay this trace: its layers, experts and top_k are the replay's, a
    // lookahead prefetch finds its scores, and the stream's prefetch round holds the mode's guesses.
    bool accepts(const stbl::metal::cache::RouteTrace &trace, std::string &error) const;

    // Replays one record of a trace accepts() passed. On failure `error` names the token, the
    // layer and the stage (select, acquire, prefetch, load, slots, encode, commit, wait); the slots the
    // failed batch may still read are quarantined, any others released, the outstanding guesses
    // dropped, and the replay refuses further tokens.
    bool run_token(const stbl::metal::cache::RouteTrace &trace, uint64_t record, MoeTokenReport &report, std::string &error);

    void set_commit_hook(CommitHook hook) { hook_ = std::move(hook); }
    // Fills every layer's scratch and output with `byte`, so a dispatch that did not run shows.
    void poison(uint8_t byte);

    const MoeReplayConfig &config() const { return config_; }
    uint32_t layers() const { return layers_; }
    uint32_t batches_per_token() const {
        return config_.layers_per_batch == 1 ? layers_ + 1 : 1 + (layers_ - 1) / config_.layers_per_batch;
    }
    uint32_t dispatches_per_token() const { return layers_ * (config_.batch_ranks ? 10 : 2 * config_.shape.routed.top_k + 8); }
    const MoeSublayerLayout &layout() const { return layout_; }
    uint64_t vector_bytes() const { return vector_bytes_; }
    uint64_t resident_bytes() const { return residents_.bytes(); }

    // Layer L's input, scratch and output are the slices of these at L x the stride.
    const stbl::metal::compute::DeviceBuffer &inputs() const { return inputs_; }
    const stbl::metal::compute::DeviceBuffer &scratch() const { return scratch_; }
    const stbl::metal::compute::DeviceBuffer &outputs() const { return outputs_; }
    uint64_t scratch_stride() const { return scratch_stride_; }
    stbl::metal::compute::BufferSlice input_slice(uint32_t layer) const;
    stbl::metal::compute::BufferSlice scratch_slice(uint32_t layer) const;
    stbl::metal::compute::BufferSlice output_slice(uint32_t layer) const;
    // The staged residents of a layer, for a reference run on the same weights.
    const ReadyRouter &router(uint32_t layer) const { return routers_[layer]; }
    const ReadySharedExpert &shared(uint32_t layer) const { return shareds_[layer]; }

private:
    MoeReplay(const stbl::metal::compute::Dispatcher &dispatcher, ExpertStream &stream) : disp_(dispatcher), stream_(stream) {}

    bool encode_head(uint32_t layer, stbl::metal::compute::CommandBatch &batch,
                     stbl::metal::compute::ComputeError &err) const;
    bool encode_body(const stbl::metal::cache::RouteTrace &trace, uint64_t record, uint32_t layer,
                     const std::vector<ReadyExpertSlot> &slots, stbl::metal::compute::CommandBatch &batch,
                     stbl::metal::compute::ComputeError &err) const;

    const stbl::metal::compute::Dispatcher &disp_;
    ExpertStream &stream_;
    MoeReplayConfig config_;
    uint32_t layers_ = 0;
    MoeSublayerLayout layout_;
    uint64_t vector_bytes_ = 0;
    uint64_t scratch_stride_ = 0;
    stbl::metal::compute::DeviceBuffer residents_, inputs_, scratch_, outputs_;
    std::vector<ReadyRouter> routers_;
    std::vector<ReadySharedExpert> shareds_;
    CommitHook hook_;
    bool failed_ = false;
};

}  // namespace stbl::models::qwen4_moe::metal
