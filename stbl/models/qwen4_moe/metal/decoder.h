#pragma once

// Single and multi-position decode of Qwen4 on the device: the gated residual (gated_residual.h), the GDN and
// QSA attention bodies (gdn.h, qsa.h), the n-gram update (ple.h) and the MoE sublayer
// (moe_sublayer.h) with its routed experts leased from the expert cache (expert_stream.h).
//
// A token is one submission per layer and one for the head, each committed and waited for:
//
//   batch L        routed(L - 1), combine(L - 1)                           0 < L
//                  the write-back of layer L - 1 with the norm of layer L  0 < L
//                  the n-gram update and its norm                          the n-gram layer
//                  mix, attention body, write-back with the norm, mix
//                  router(L), shared(L)
//   batch layers   routed, combine, the write-back with the mixer's norm, mix, lm_head
//
// Between batch L and batch L + 1 the host releases the slots of layer L - 1, selects layer L's
// routes from its logits (route_select.h), acquires their slots and waits until they are ready.
// When a QSA layer selects key groups, the host selector needs a second submission.
// The parallel encoder can consume the scores in the same submission.
//
// The token's embedding row and its n-gram rows are read from the checkpoint's files while the
// first layers run (metal/engine/row_reader.h).
//
// Every layer has its own vectors and scratch, so after a token every intermediate value of
// every layer can be read back. Nothing here is thread safe: one thread drives a decoder.

#include <stdint.h>

#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "metal/cache/fault_source.h"
#include "metal/cache/posix_files.h"
#include "metal/compute/dense.h"
#include "metal/compute/dispatcher.h"
#include "metal/engine/row_reader.h"
#include "metal/engine/session_state.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/decode_weights.h"
#include "models/qwen4_moe/metal/expert_guess.h"
#include "models/qwen4_moe/metal/expert_stream.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/gdn.h"
#include "models/qwen4_moe/metal/kv_attention.h"
#include "models/qwen4_moe/metal/kv_trace.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/ple.h"
#include "models/qwen4_moe/metal/qsa.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "models/qwen4_moe/metal/token_rows.h"

namespace stbl::models::qwen4_moe::metal {

class MtpDecoder;
struct ForwardProfile;

// Whether positions that route to the same F11 expert may share a dispatch. The grouped kernel
// always decodes four values at once, so a run that must stay on the scalar decoder passes kNever.
// kAuto follows STBL_METAL_F11_COLUMNS, then the device. kNever refuses that option set to 1.
enum class F11Grouping { kAuto, kNever };
bool load_forward_libraries(stbl::metal::compute::Dispatcher &dispatcher, const std::string &dense_path,
                            const std::string &qwen_path, bool mtp, stbl::metal::compute::ComputeError &err,
                            F11Grouping grouping = F11Grouping::kAuto);

struct Qwen4DecoderConfig {
    // Positions a sequence may reach. The QSA caches are laid out for it.
    uint64_t context = 4096;
    // The kernels of the routed experts, as F11Policy bound them for this dispatcher and shape.
    stbl::metal::compute::F11GemvVariant gate_up_variant = stbl::metal::compute::kF11ControlVariant;
    stbl::metal::compute::F11GemvVariant down_variant = stbl::metal::compute::kF11ControlVariant;
    // MoeTraceFlags of every MoE sublayer, for a comparison with the host reference.
    uint32_t moe_trace = kMoeTraceNone;
    // For a route capture: every layer but the last also runs the next layer's router on its
    // own MoE input, one more projection a layer. A prefetch guess can rank those logits.
    bool lookahead = false;
    // How long one layer's slots, and a token's rows, may take to load before the token fails.
    int64_t slot_wait_ms = 60000;
    int64_t row_wait_ms = 30000;
    unsigned row_threads = 4;
    // F_NOCACHE for the row reads on macOS, as the expert cache reads.
    bool uncached_rows = true;
    // A test's injection (metal/cache/fault_source.h): when set, the rows are read through it.
    // It must outlive the decoder.
    stbl::metal::cache::FaultSource *row_fault_source = nullptr;
    // Speculate on the next layer only while a whole round fits in free slots.
    // An explicit RouteGuess takes precedence. Independent of full route capture.
    bool prefetch_on_fill = false;
    // In a forward after the prompt, read up to this many likely experts of the next layer while the device
    // works. They may evict. 0 turns it off. Needs a stream with a prefetch round of at least as many. With the
    // stream's guess_readers the guesses are also timed, and they learn what the guessed logits lack.
    uint32_t decode_guesses = 0;
    double guess_least = 0.25;  // the lowest chance worth a guess
    // The draft layer scores with 4-bit weights (draft_weights.h). Needs the kernels of kDraftLibrary.
    bool draft_q4 = false;
    KvSettings kv;
    std::shared_ptr<KvTrace> kv_trace;
    // Charge staging to the startup budget even if no query needs it yet.
    bool lazy_staging = false;
    bool balance_prefill = false;
    // Layer-wise prefill, its read-ahead, its retention and its work ahead are on unless the environment turns them off.
    bool layer_prefill = false;
    // While a layer waits for expert reads, the device already projects the experts that are ready, if
    // they have at least this many jobs, one for each position that an expert is for. 0 turns it off.
    uint32_t early_jobs = 0;

    bool tiered_kv() const { return kv.hot && kv.hot < context; }
    // The last query sees at most context - 1 committed positions. Draft extensions cannot evict more.
    uint64_t max_cold_groups() const { return tiered_kv() ? (context - 1 - kv.hot) / 4 : 0; }
};

// Decoder buffers still to budget after staging the main weights. Includes the chosen KV layout,
// shared staging and host maps, optional MTP (drafts > 0) and the parallel QSA workspace.
// The caller accounts for the expert stream, layer-wise prefill and host headroom separately.
bool decoder_budget_bytes(const stbl::metal::compute::Dispatcher &dispatcher, const ModelShape &shape,
                          const Qwen4DecoderConfig &config, uint32_t width, uint32_t drafts,
                          uint64_t &bytes, std::string &error);

// Where one site of the gated residual keeps its vectors, as byte offsets into the work buffer.
struct SiteArea {
    uint64_t n = 0;      // [streams][hidden]: the norm
    uint64_t trace = 0;  // kHcTraceBytes
    uint64_t mix = 0;    // hc_mix_layout().total_bytes
    uint64_t x = 0;      // [hidden]: the sublayer's input
    uint64_t inj = 0;    // [streams]: the write-back coefficients; unused by the mixer
};

// One layer's vectors, as byte offsets into the work buffer. Every offset is a multiple of 16.
struct LayerArea {
    uint64_t h = 0;        // [streams][hidden]: the streams the layer starts from
    uint64_t rows = 0;     // the n-gram layer: [hidden], the position's sixteen rows
    uint64_t ple = 0;      // the n-gram layer: ple_layout().total_bytes
    uint64_t ple_out = 0;  // the n-gram layer: [streams][hidden], the streams after the update
    SiteArea attn;
    uint64_t body = 0;     // gdn_layout() or qsa_layout() bytes
    uint64_t att = 0;      // [hidden]: the attention body's output
    uint64_t res = 0;      // [streams][hidden]: the streams after the attention's write-back
    SiteArea mlp;
    uint64_t moe = 0;      // the MoE sublayer's scratch
    uint64_t shared = 0;   // column projections, packed by field
    uint64_t moe_out = 0;  // [hidden]
    uint64_t ahead = 0;    // with lookahead: [experts], the next layer's router logits on this layer's MoE input
};

struct DecodeLayout {
    std::vector<LayerArea> layers;
    uint64_t final_h = 0;  // [streams][hidden]: the streams after the last layer
    SiteArea final_site;   // the mixer; its x is what lm_head reads
    SiteArea guess_site;   // with decode guesses: encode_ahead's work, for one layer at a time
    // Optional block partials, one part per position of a forward and shared across
    // layers. Zero for the host selector.
    uint64_t qsa_workspace = 0;
    bool qsa_compact = false;  // the workspace is that of qsa_compact.h
    uint64_t work_bytes = 0;

    std::vector<uint64_t> state;  // per layer, into the state buffer: gdn_state_layout or qsa_state_layout bytes
    uint64_t ple_ring = 0;        // into the state buffer
    uint64_t state_bytes = 0;

    HcMixLayout mix;
    GdnLayout gdn;
    GdnStateLayout gdn_state;
    QsaLayout qsa;
    QsaStateLayout qsa_state;
    PleLayout ple;
    MoeSublayerLayout moe;
};

// What a tile of the layer-wise prefill shares with the tiles and layers after it (layer_prefill.cpp). While one is
// set, the encoders of a layer bind these vectors of its positions in place of their own in the work buffer.
struct PrefillTile {
    stbl::metal::compute::DeviceSpan res, inj;  // the write-back of the layer before, then that of this layer
    stbl::metal::compute::DeviceSpan out;       // the MoE output of the layer before
    stbl::metal::compute::DeviceSpan x, logits, shared, gate;
    stbl::metal::compute::DeviceSpan ple_history;  // PleView::history
};

// One submission of a token.
struct DecodeBatchTime {
    uint32_t layer = 0;     // the layer the batch begins; the layer count for the head
    uint8_t part = 0;       // 0: whole layer or head; 1: split QSA front; 2: split QSA back
    float gpu_us = 0.0f;    // the command buffer's GPU time
    float wall_us = 0.0f;   // commit through completion
    float encode_us = 0.0f; // begin through the last encode
    float done_us = 0.0f;   // from the token's start to the batch's completion
};

// The early batches: what a layer's experts that needed no read gave the device to do during the reads
// of the others. An expert has one job for each position that routes to it.
struct EarlyExperts {
    uint64_t batches = 0, experts = 0, jobs = 0;
    uint64_t overtaken = 0;  // batches that still ran when the last read had landed
    double gpu_us = 0.0;
    double idle_us = 0.0;    // from the end of each batch to the end of the wait for the reads
};

// What one token cost and how its lookups went.
struct DecodeTokenReport {
    uint64_t position = 0;
    uint32_t batches = 0;  // here, in batch_us and in batch_times without the early ones
    uint32_t dispatches = 0;
    uint32_t rebuilt_batches = 0;  // encoded again after a commit refused with f11_binding

    double wall_us = 0.0;       // the whole token
    double gpu_us = 0.0;        // the command buffers' GPU time
    double batch_us = 0.0;      // commit through completion, summed over the batches. Of batches ahead only the wait
    double read_wait_us = 0.0;  // inside ExpertCache::wait
    double row_wait_us = 0.0;   // inside RowReader::wait
    double select_us = 0.0;     // select_routes and the QSA block lists
    double lookup_us = 0.0;     // release, acquire and the prefetch hint
    double encode_us = 0.0;     // the loader's check of the leased slots and the encoding
    double head_us = 0.0;       // host logit scan or finite-range checks
    bool head_skipped = false;  // a prompt prefix whose vocabulary projection was proved unnecessary
    uint32_t prefill_spans = 0;
    uint32_t batches_ahead = 0;  // of a layer-wise prefill, committed while the one before was in flight
    uint32_t wide_tiles = 0;     // of a layer-wise prefill, with kWideWidth positions
    uint32_t span_capacity = 0;
    uint64_t span_bytes = 0;
    uint32_t retention_slots = 0;
    uint32_t handoff_gaps = 0;  // absent Chunked keys, loaded only on demand

    uint32_t hits = 0;
    uint32_t prefetch_hits = 0;
    uint32_t demand_misses = 0;
    uint32_t late_hits = 0;       // cached, still loading at the lookup
    uint32_t stalled_layers = 0;  // layers with a slot that was not ready at the lookup
    uint32_t guesses = 0;         // keys hinted
    EarlyExperts early;
    std::vector<DecodeBatchTime> batch_times;  // in the order the batches ran
};

class Qwen4Decoder {
public:
    // Called before each commit of a batch that reads routed slots: the layer whose routed experts
    // the batch holds, the attempt (0, or 1 after a rebuild) and the slots it was encoded against.
    // An early batch has the slots that were ready, and the layer's next batch all of them.
    // For tests that invalidate a binding between encode and commit.
    using CommitHook = std::function<void(uint64_t position, uint32_t layer, uint32_t attempt,
                                          const std::vector<ReadyExpertSlot> &slots)>;

    // Takes the staged tensors, packs each verified router and shared expert into the
    // MoE sublayer layout and drops their separate copies, lays out
    // the work and state buffers and opens the checkpoint's files for the row reads. The
    // dispatcher must hold the decode libraries (load_decode_libraries). `dispatcher`, `store`
    // and `stream` must outlive the decoder. Refuses a stream of another routed shape and a
    // shape one of the encoders refuses.
    static bool open(const stbl::metal::compute::Dispatcher &dispatcher,
                     const stbl::metal::weights::WeightStore &store,
                     ExpertStream &stream,
                     DecodeWeights &&weights,
                     const Qwen4DecoderConfig &config,
                     std::unique_ptr<Qwen4Decoder> &out,
                     std::string &error);
    ~Qwen4Decoder();

    Qwen4Decoder(const Qwen4Decoder &) = delete;
    Qwen4Decoder &operator=(const Qwen4Decoder &) = delete;

    // A new sequence: position 0, zeroed recurrent states and rings. Also the way on after a
    // failed token, unless a submission's completion was not reported: the device may then still
    // use the buffers. Throws in that case, and when a row read of the failed token has not ended
    // within row_wait_ms; the decoder goes on refusing tokens.
    void restart();
    uint64_t position() const { return position_; }
    // Between steps only. A load checks the entire session before replacing any state. After a
    // failed token it restarts first, so a session it then refuses leaves an empty sequence.
    size_t state_size() const;
    size_t save_state(void *dst, size_t capacity);
    void load_state(const void *src, size_t length);

    // Feeds one token at the next position. `next` is the first largest logit. On failure
    // `error` names the position, the layer and the stage (rows, encode, commit, wait, release,
    // select, acquire, prefetch, load, slots, head); the slots a batch of uncertain completion
    // may still read are quarantined, any others released, and the decoder takes no more tokens
    // until restart() or load_state(). An exception, such as a hook's, ends the sequence in the
    // same way before it leaves. A token outside the vocabulary and a position past the context are
    // refused before anything is touched, and the sequence can go on.
    bool step(int64_t token, int32_t &next, DecodeTokenReport &report, std::string &error);

    // A forward leaves one reversible suffix. The next call that consumes
    // the state folds its retained GDN records and commits its ring rows.
    bool forward(const int64_t *tokens, uint32_t count, int32_t *next, DecodeTokenReport &report, std::string &error);
    bool rollback(uint32_t keep, std::string &error);
    bool commit(std::string &error);
    void attach_mtp(std::unique_ptr<MtpDecoder> mtp, bool norm_per_stream);
    const std::vector<int64_t> &history() const { return history_; }

    // One stbl_prefill call owns a prefix. It never consumes intermediate
    // predictions. Keep the weight bound local to that call and that decoder.
    class PromptPrefix {
    public:
        explicit PromptPrefix(Qwen4Decoder &decoder) : decoder_(decoder) {}
        bool forward(const int64_t *tokens, uint32_t count, DecodeTokenReport &report, std::string &error);

    private:
        friend class Qwen4Decoder;
        Qwen4Decoder &decoder_;
        bool checked_ = false;
        bool bounded_ = false;
    };

    // The logits of the last regular step, invalidated by any step including a prefix row.
    const uint16_t *logits() const { return static_cast<const uint16_t *>(logits_.contents()); }

    void set_commit_hook(CommitHook hook) { hook_ = std::move(hook); }

    // A guess of the experts layer `layer` will route at this position: fills up to `max` of
    // them and returns their count. The decoder asks for layer L + 1 once layer L's routes are
    // acquired and hints the guess to the cache, whose reads then overlap layer L's loads and
    // batch. Needs a stream with a prefetch round; `max` is that round.
    using RouteGuess = std::function<uint32_t(uint64_t position, uint32_t layer, uint32_t *experts, uint32_t max)>;
    void set_route_guess(RouteGuess guess) { guess_ = std::move(guess); }

    // Called after each batch has completed, with the layer the batch begins (the layer count
    // for the head). An early batch follows the batch that uses its results, with the same layer.
    // A false return or an exception stands for a completion that was not reported:
    // the decoder then does not know whether the batch still runs. For fault tests.
    using WaitFault = std::function<bool(uint64_t position, uint32_t layer)>;
    void set_wait_fault(WaitFault fault) { wait_fault_ = std::move(fault); }

    // Called just before that hook. A true return stands for a GPU error, which Dispatcher::wait
    // reports once the batch has ended. For fault tests.
    using DeviceFault = std::function<bool(uint64_t position, uint32_t layer)>;
    void set_device_fault(DeviceFault fault) { device_fault_ = std::move(fault); }

    // Ends the pins of the routed slots the decoder holds. Refused until the batch that reads
    // them has completed: a released slot may be evicted and overwritten under a submission in
    // flight. The decoder calls this itself after that batch; a test calls it earlier to see
    // the refusal. Nothing to release is not an error.
    bool release_routes(std::string &error);

    const ModelShape &shape() const { return weights_.shape; }
    const Qwen4DecoderConfig &config() const { return config_; }
    const DecodeLayout &layout() const { return layout_; }
    // Before a call can spill or read cold rows. Failure leaves the reversible suffix intact.
    bool prepare_kv_staging(std::string &error);
    std::array<uint64_t, 8> kv_stats() const;
    void trace_feed(const char *phase) { trace_feed_ = phase; }
    // The vectors of the last step and the state after it. Read them between steps only.
    const stbl::metal::compute::DeviceBuffer &work() const { return work_; }
    const stbl::metal::compute::DeviceBuffer &state() const { return state_; }
    // The routes the last step took at a layer, and the entries of a QSA layer's block list.
    const RouteSelection &routes(uint32_t layer, uint32_t column = 0) const { return routes_[layer + layers_ * column]; }
    uint32_t qsa_entries(uint32_t layer, uint32_t column = 0) const { return qsa_entries_[layer][column]; }
    // Whether a QSA layer selects on the device and attends in one submission for these positions.
    bool parallel_qsa(uint32_t layer, uint64_t position, uint32_t count) const {
        return weights_.shape.qsa[layer] && layout_.qsa_workspace && !gather_kv(layer) &&
               (layout_.qsa_compact || (parallel_qsa_position(position) && parallel_qsa_position(position + count - 1)));
    }
    // With lookahead: layer + 1's router logits on layer's MoE input at the last step, shape().experts
    // BF16 words. Null for the last layer and without lookahead.
    const uint16_t *lookahead(uint32_t layer) const;
    // The table rows of the last step's sixteen n-gram reads.
    const int64_t *ngram_rows() const { return ngram_rows_; }
    // A staged tensor by its checkpoint name, null when the decoder holds none of that name
    // (the router and the shared expert are staged per layer: router(), shared()).
    const stbl::metal::compute::DeviceBuffer *tensor(const std::string &name) const;
    // Null while lm_head.weight is a tensor of its own.
    const PackedHead *packed_head() const { return weights_.head.get(); }
    const ReadyRouter &router(uint32_t layer) const { return routers_[layer]; }
    const ReadySharedExpert &shared(uint32_t layer) const { return shareds_[layer]; }
    const stbl::metal::compute::DeviceBuffer &moe_residents() const { return residents_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    stbl::metal::engine::RowStats row_stats() const { return rows_->stats(); }
    // Where the rows are read from. A range's file_id is the file's index in the reader's byte source.
    const TokenRowSources &row_sources() const { return sources_; }

private:
    friend struct DecoderFaultTest;
    friend class MtpDecoder;
    friend class LayerPrefill;
    struct SiteWeights {
        stbl::metal::compute::DeviceSpan norm;
        GatedResidualWeights mix;
    };
    struct LayerWeights {
        SiteWeights attn, mlp;
        GdnWeights gdn;
        QsaWeights qsa;
    };
    using Encode = std::function<bool(stbl::metal::compute::CommandBatch &, stbl::metal::compute::ComputeError &)>;

    Qwen4Decoder(const stbl::metal::compute::Dispatcher &dispatcher, ExpertStream &stream);

    bool bind_weights(std::string &error, bool mtp = false);
    bool lay_out(std::string &error, bool mtp = false);
    void bind_kv(std::shared_ptr<KvAttention> workspace = {});
    bool gather_kv(uint32_t layer) const { return !kv_.empty() && kv_[layer] && kv_[layer]->cold(); }
    bool encode_selected(uint32_t layer, const QsaView &view, stbl::metal::compute::CommandBatch &batch,
                         stbl::metal::compute::ComputeError &err, bool next_prefill_tile = false);
    void trace_selection(const char *phase, uint32_t layer) const;
    // Records a restart or a load, which has already replaced the sequence and must not fail any more.
    // A trace that cannot be written ends here for both decoders. Without its trailer no replay accepts it.
    void trace_new_sequence(const char *event);
    void commit_kv(uint32_t layer, uint64_t first, uint32_t keep);
    void reset_kv();
    void session_kv(stbl::metal::engine::SessionState &file, uint32_t layer, size_t positions) const;
    stbl::metal::engine::SessionState session(size_t positions) const;
    uint64_t model_id_ = 0;
    stbl::metal::compute::DeviceSpan at(uint64_t offset) const { return {&work_, offset}; }
    MoeSublayerShape moe_shape() const;

    // The routed experts that the early batch has not projected, their sums and the combine. With
    // `early` the projections of early_ranks_ alone.
    bool encode_routed(uint32_t layer, stbl::metal::compute::CommandBatch &batch, stbl::metal::compute::ComputeError &err,
                       bool early = false);
    bool encode_union(uint32_t layer, stbl::metal::compute::CommandBatch &batch, stbl::metal::compute::ComputeError &err,
                      bool early);
    bool prepare_fold(std::string &error);
    bool encode_fold(uint32_t keep, stbl::metal::compute::CommandBatch &batch, stbl::metal::compute::ComputeError &err) const;
    bool encode_shared_columns(uint32_t layer, bool ahead, stbl::metal::compute::CommandBatch &batch,
                               stbl::metal::compute::ComputeError &err) const;
    bool encode_entry(uint32_t layer, stbl::metal::compute::CommandBatch &batch, stbl::metal::compute::ComputeError &err) const;
    bool encode_attention(uint32_t layer, bool front, bool back, stbl::metal::compute::CommandBatch &batch,
                          stbl::metal::compute::ComputeError &err, bool parallel = false, bool next_prefill_tile = false);
    // What the next layer's router says to the streams after this layer's attention, into the layer's `ahead`.
    // They lack this layer's experts and the next layer's attention. The rest of the way is the real one: the
    // norm and the mix of the next MoE site.
    bool encode_ahead(uint32_t layer, stbl::metal::compute::CommandBatch &batch, stbl::metal::compute::ComputeError &err) const;
    bool encode_exit(uint32_t layer, bool project_next, stbl::metal::compute::CommandBatch &batch,
                     stbl::metal::compute::ComputeError &err) const;
    bool encode_head(stbl::metal::compute::CommandBatch &batch, stbl::metal::compute::ComputeError &err,
                     bool project = true) const;
    bool bounded_head() const;
    bool bounded_head_input(uint32_t count) const;
    bool project_head(stbl::metal::compute::CommandBatch &batch, stbl::metal::compute::ComputeError &err) const;
    bool run(const int64_t *tokens, uint32_t count, int32_t *next, DecodeTokenReport &report, std::string &error,
             bool columns, PromptPrefix *prefix);
    QsaView qsa_view(uint32_t layer) const { return qsa_view(layer, position_); }
    QsaView qsa_view(uint32_t layer, uint64_t position) const;
    // Records the block counts a completed parallel batch left for `count` positions.
    bool read_parallel_blocks(uint32_t layer, uint32_t count, std::string &why);

    // Begins, encodes, commits and waits for one batch. `reads_slots` batches hold the routed
    // experts of the layer before `layer` and are rebuilt once after an f11_binding refusal.
    // The early batch (kEarlyPart) is only committed. The next submit() runs behind it and waits for both.
    bool submit(uint32_t layer, uint8_t part, bool reads_slots, const Encode &encode, DecodeTokenReport &report, std::string &error);
    // Commits the early batch of the layer that lease_ was just acquired for, if that is worth it.
    bool submit_early(uint32_t layer, DecodeTokenReport &report, std::string &error);
    // Tells an eviction policy that counts uses what lease_ was just acquired for. `logits`: the layer's own router, a
    // row for each column, or null to count the routes alone.
    void count_uses(const uint16_t *logits, uint32_t columns);
    // Waits for a batch of submit() and applies the fault hooks.
    bool complete(stbl::metal::compute::CommandBatch &batch, uint32_t layer, stbl::metal::compute::GemvTiming &timing,
                  std::string &error);
    // Returns once the early batch has ended, whatever its result. False if that is not known.
    bool drain_early();
    bool fail(uint32_t layer, const char *stage, const std::string &why, std::string &error, bool uncertain = false);
    // Gives up what a failed step holds and refuses further steps.
    void end_sequence(bool uncertain);
    void abandon_rows(uint64_t ticket);
    // Hints the likely experts of `layer`, from the logits the batch of the layer before left behind.
    bool prefetch_likely(uint32_t layer, uint32_t columns, DecodeTokenReport &report, std::string &why);
    // How long the lookup of `layer` usually comes after the end of the wait before it, or for layer 0 after the start of
    // the forward. Zero until one was noted.
    std::chrono::microseconds usual_span(uint32_t columns, uint32_t layer) const;
    void note_span(uint32_t columns, uint32_t layer, std::chrono::steady_clock::duration span);
    // What the guesses learn from a layer that was looked up. submit() calls it while the device works.
    void learn_later() noexcept;
    // Makes a failed decoder's buffers safe to write again. Its sequence stays unusable.
    bool recover(std::string &error);

    const stbl::metal::compute::Dispatcher &disp_;
    ExpertStream &stream_;
    Qwen4DecoderConfig config_;
    DecodeWeights weights_;
    DecodeLayout layout_;
    uint32_t layers_ = 0;
    uint64_t weight_bytes_ = 0;

    std::vector<LayerWeights> layer_weights_;
    SiteWeights mixer_;
    PleWeights ple_;
    stbl::metal::compute::DeviceSpan head_;
    std::vector<ReadyRouter> routers_;
    std::vector<ReadySharedExpert> shareds_;
    stbl::metal::compute::DeviceBuffer residents_, work_, state_, logits_;
    std::vector<std::unique_ptr<KvCache>> kv_;
    std::shared_ptr<KvAttention> kv_attention_;
    const char *trace_feed_ = nullptr;
    // Keep the pass buffer alive if a routed submission lost completion.
    stbl::metal::compute::DeviceBuffer uncertain_prefill_;
    const PrefillTile *tile_ = nullptr;  // during the dense tiles of a layer-wise prefill that binds its span

    TokenRowSources sources_;
    stbl::metal::cache::PosixFiles row_files_;
    // After the buffers its reads land in, so it is destroyed first.
    std::unique_ptr<stbl::metal::engine::RowReader> rows_;

    uint64_t position_ = 0;
    std::vector<int64_t> history_;
    std::unique_ptr<MtpDecoder> mtp_;
    uint32_t session_layout_ = 1;
    uint32_t columns_ = 0;  // zero selects the original step kernels
    bool f11_columns_ = false;
    uint32_t pending_ = 0;
    bool reversible_ = false;
    std::vector<ForwardExpert> union_;
    std::vector<RouteSelection> routes_;
    std::vector<std::array<uint32_t, kWideWidth>> qsa_entries_;
    int64_t ngram_rows_[kForwardWidth * kNgramRows] = {};
    stbl::metal::cache::RouteLease lease_;  // of the layer whose routed experts the next batch reads
    uint32_t lease_layer_ = 0;
    uint64_t lease_position_ = 0;
    bool lease_read_ = false;  // the batch that reads the leased slots has completed
    stbl::metal::compute::CommandBatch early_;              // in flight from submit_early() to the next submit()
    std::array<uint32_t, kForwardWidth> early_ranks_ = {};  // by column, the ranks it projects, one bit each
    std::chrono::steady_clock::time_point early_start_, loaded_at_;  // its commit, the end of the wait for the slots
    EarlyExperts early_total_;
    uint64_t counted_lookups_ = 0;  // by count_uses(), and the time it took
    double count_us_ = 0.0;
    std::chrono::steady_clock::time_point token_start_;
    std::vector<ReadyExpertSlot> slots_;
    CommitHook hook_;
    RouteGuess guess_;
    std::unique_ptr<ExpertGuess> likely_;  // with decode_guesses
    std::vector<uint8_t> missing_;
    struct Later {
        uint32_t layer = UINT32_MAX, columns = 0;
        const uint16_t *logits = nullptr;  // of the layer's router, in work_ until the next forward
    } later_;
    std::vector<float> spans_;  // in us, by width of the forward and layer. Row 0: the last one at any width
    WaitFault wait_fault_;
    DeviceFault device_fault_;
    ForwardProfile *forward_profile_ = nullptr;  // borrowed by the diagnostic driver only
    bool failed_ = false;
    bool uncertain_ = false;           // a submission may still be running
    bool submitted_ = false;           // a batch is committed and its completion not reported yet
    std::vector<uint64_t> late_rows_;  // tickets of failed tokens with a read that may still write into work_
};

}  // namespace stbl::models::qwen4_moe::metal
