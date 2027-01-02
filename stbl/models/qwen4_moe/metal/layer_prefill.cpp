#include "models/qwen4_moe/metal/layer_prefill.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>

#include "models/qwen4_moe/metal/gdn_columns.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/ple_columns.h"
#include "models/qwen4_moe/metal/prefill_retention.h"
#include "models/qwen4_moe/metal/prefill_storage.h"
#include "models/qwen4_moe/metal/prefill_trace.h"
#include "models/qwen4_moe/metal/qsa_columns.h"
#include "models/qwen4_moe/metal/qsa_compact.h"
#include "models/qwen4_moe/metal/reference/prefill.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;
namespace cache = stbl::metal::cache;
namespace engine = stbl::metal::engine;
namespace pf = reference::prefill;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

// An unset switch takes the default that the library chose for the device.
bool enabled(const char *name, bool fallback) {
    const char *flag = std::getenv(name);
    return flag && *flag ? !std::strcmp(flag, "1") : fallback;
}

bool pipeline_enabled(const cache::CacheConfig &cfg, uint32_t pool, bool by_default) {
    // ExpertCache reserves each route set in addition to MTP pins and a
    // prefetch round. Spare slots alone do not grant a second route set.
    return enabled("STBL_METAL_PREFILL_PIPELINE", by_default) && cfg.pinned_routes >= 2 && pool >= 2;
}

uint32_t group_width(const cache::CacheConfig &cfg, uint32_t pool, bool pipeline) {
    return std::min(cfg.top_k, pipeline ? pool / 2 : pool);
}

bool retention_enabled(bool by_default) {
    return enabled("STBL_METAL_PREFILL_RETAIN", by_default);
}

// Dense tiles that share a command buffer under STBL_METAL_PREFILL_DENSE_AHEAD. While the device runs one such
// batch, the host selects the routes of the one before and encodes the next, which takes it far less time.
constexpr uint32_t kBatchTiles = 4;
// The same positions in wide tiles (STBL_METAL_PREFILL_WIDE).
constexpr uint32_t kBatchWideTiles = kBatchTiles * kForwardWidth / kWideWidth;
// Blocks of the last layer's reduction in a command buffer. Every other one is part of the next layer's tiles.
constexpr uint32_t kBatchReduceRows = 4 * kPrefillReduceRows;

// Expert batches that follow each other on the device without waiting for this thread.
bool experts_ahead_enabled(bool by_default) { return enabled("STBL_METAL_PREFILL_EXPERTS_AHEAD", by_default); }
// Expert reads beside the dense tiles of their layer.
bool reads_ahead_enabled(bool by_default) { return enabled("STBL_METAL_PREFILL_READS_AHEAD", by_default); }

// Reads the missing experts of a layer as soon as a tile has routed to them, beside the tiles that follow.
// Each holds its slot by a lease of its own until the lease that computes the expert has taken it over.
class ReadsAhead {
public:
    explicit ReadsAhead(cache::ExpertCache &cache) : cache_(cache) {}
    ~ReadsAhead() { drop(); }
    ReadsAhead(const ReadsAhead &) = delete;
    ReadsAhead &operator=(const ReadsAhead &) = delete;

    static uint64_t bytes(uint32_t experts) {
        // A lease of one key allocates its slot and its load. The cache's own records of reads come on top, as they
        // do for any lease.
        return uint64_t{experts} * (sizeof(Read) + sizeof(cache::LeasedSlot) + sizeof(std::shared_ptr<void>) + sizeof(Guard) + 1);
    }

    // The reads of a layer that may hold slots at once. All pins of a layer are experts of one union, so a
    // pool for every expert allows any number, and a smaller one what the leases leave. Every lease must
    // still find its slots: spare those that the cache counts for pins and guesses, and those that reads
    // of an earlier pass or step still hold.
    static uint32_t limit(const cache::ExpertCache &cache, uint32_t pool, uint32_t leased) {
        const auto &cfg = cache.config();
        uint64_t spared = cfg.minimum_slots();
        for (uint32_t i = 0; i < cfg.capacity; ++i) {
            const auto slot = cache.slot(i);
            const bool idle = slot.state == cache::SlotState::kReady && !slot.pins && !slot.holds;
            spared += !idle && slot.state != cache::SlotState::kFree;
        }
        const uint32_t own = pool >= cfg.experts ? cfg.experts : pool - std::min(pool, leased);
        return static_cast<uint32_t>(std::min<uint64_t>(own, cfg.capacity - std::min<uint64_t>(cfg.capacity, spared)));
    }

    void reserve(uint32_t limit) {
        limit_ = issued_ = limit;  // none before begin()
        const uint32_t experts = cache_.config().experts;
        reads_.resize(experts);
        guards_.reserve(experts);
        wanted_.reserve(experts);
    }

    // `retention` keeps the layer's cached experts by itself. Without it a pin does: they are the oldest
    // of a cache that the layers sweep in turn, and the tiles that follow may still route to them.
    void begin(uint32_t layer, size_t positions, PrefillRetention *retention) {
        layer_ = layer;
        issued_ = 0;
        retention_ = retention;
        cache_.missing(0, layer, wanted_);
        if (retention) return retention->begin(layer, positions);
        for (uint32_t id = 0; id < wanted_.size(); ++id) {
            if (wanted_[id]) continue;
            const uint32_t slot = cache_.find({0, layer, id});
            const uint64_t generation = cache_.slot(slot).generation;
            if (cache_.pin(slot, generation, why_)) guards_.push_back({slot, generation});
        }
    }

    // Starts the read of an expert of the layer unless it has a slot. Returns whether it did.
    bool read(uint32_t id) {
        if (!wanted_[id] || issued_ == limit_) return false;
        if (retention_ && !retention_->prepare_ahead(cache_)) return false;
        const cache::ExpertKey key{0, layer_, id};
        if (!cache_.acquire(&key, 1, reads_[id].lease, why_)) {
            // A victim that retention gave up is lost to it. Without retention the cache has just run out.
            if (retention_) throw std::runtime_error("acquire: " + why_);
            issued_ = limit_;
            return false;
        }
        wanted_[id] = 0;
        reads_[id].order = ++issued_;
        return true;
    }

    // The layer is routed: its other cached experts may go, and nothing is read until the next begin().
    void routed() {
        issued_ = limit_;
        for (const Guard &g : guards_) cache_.unpin(g.slot, g.generation, why_);
        guards_.clear();
    }

    // The place of an expert's read among those of the layer, from 1, or 0.
    uint32_t order(uint32_t id) const { return reads_.empty() ? 0 : reads_[id].order; }

    // `slot` is the same expert in the lease that computes it. False if it was not read ahead.
    bool join(const cache::LeasedSlot &slot) {
        if (!order(slot.key.expert)) return false;
        Read &read = reads_[slot.key.expert];
        // A failed read leaves no slot behind, so the lease has started another. It must not hide the error.
        const bool failed = cache_.wait(read.lease, 0, why_) == cache::WaitResult::kFailed;
        cache_.release(read.lease);
        read.order = 0;
        if (failed) throw std::runtime_error("expert load: " + why_);
        return true;
    }

    // Ends what a failed pass still holds. No batch reads a slot by one of these leases alone.
    void drop() {
        routed();
        for (Read &read : reads_) {
            if (!read.lease.empty()) cache_.release(read.lease);
            read.order = 0;
        }
    }

private:
    struct Read {
        cache::RouteLease lease;
        uint32_t order = 0;
    };
    struct Guard {
        uint32_t slot;
        uint64_t generation;
    };

    cache::ExpertCache &cache_;
    PrefillRetention *retention_ = nullptr;
    std::vector<Read> reads_;  // by expert
    std::vector<Guard> guards_;
    std::vector<uint8_t> wanted_;  // by expert: without a slot and not read yet
    uint32_t layer_ = 0, limit_ = 0, issued_ = 0;
    std::string why_;
};

uint64_t span_limit() {
    const char *p = std::getenv("STBL_METAL_LAYER_PREFILL_BYTES");
    if (!p || !*p) return 64ull << 20;
    uint64_t bytes = 0;
    for (; *p; ++p) {
        if (*p < '0' || *p > '9' || bytes > (UINT64_MAX - (*p - '0')) / 10)
            throw std::invalid_argument("STBL_METAL_LAYER_PREFILL_BYTES requires an unsigned byte count");
        bytes = bytes * 10 + (*p - '0');
    }
    return bytes;
}

PrefillStorage plan_span(const ModelShape &s, RoutedShape one, uint32_t count, uint64_t budget,
                         bool balance, uint64_t history = 0) {
    ComputeError err;
    one.top_k = 1;
    RoutedScratchLayout rank;
    if (!routed_scratch_layout(one, kRoutedTraceNone, rank, err)) throw std::runtime_error(err.format());
    return plan_prefill_storage(s, rank, count, budget, enabled("STBL_METAL_PREFILL_BATCH_SWIGLU", false), balance, history);
}

}  // namespace

uint64_t layer_prefill_budget(bool by_default) {
    return enabled("STBL_METAL_LAYER_PREFILL", by_default) ? span_limit() : 0;
}

uint64_t layer_prefill_max_bytes(const ModelShape &s, RoutedShape routed, uint32_t context, bool balance, bool by_default) {
    const uint64_t limit = layer_prefill_budget(by_default);
    const uint64_t span = limit && context > kForwardWidth ? plan_span(s, routed, context, limit, balance).max_bytes : 0;
    return span && reads_ahead_enabled(by_default) ? std::min(limit, span + ReadsAhead::bytes(s.experts)) : span;
}

uint64_t layer_prefill_retention_bytes(const cache::CacheConfig &cfg, uint32_t ranks, uint64_t span, bool by_default) {
    if (!span || !retention_enabled(by_default)) return 0;
    const uint64_t limit = span_limit();
    if (span >= limit) return 0;
    const bool pipeline = pipeline_enabled(cfg, cfg.experts, by_default);
    const uint32_t width = group_width(cfg, cfg.experts, pipeline);
    if (!PrefillRetention::target_slots(cfg, ranks, width, pipeline)) return 0;
    // The context can cap span storage below the configured byte limit.
    return std::min(limit - span, PrefillRetention::bytes(cfg));
}

void check_layer_prefill_switches() {
    for (const char *name : {"STBL_METAL_LAYER_PREFILL", "STBL_METAL_PREFILL_PIPELINE", "STBL_METAL_PREFILL_RETAIN", "STBL_METAL_PREFILL_BATCH_SWIGLU",
                             "STBL_METAL_PREFILL_DENSE_AHEAD", "STBL_METAL_PREFILL_WIDE", "STBL_METAL_PREFILL_EXPERTS_AHEAD",
                             "STBL_METAL_PREFILL_READS_AHEAD"}) {
        const char *v = std::getenv(name);
        if (v && *v && std::strcmp(v, "0") && std::strcmp(v, "1")) throw std::invalid_argument(std::string(name) + " must be 0 or 1");
    }
    span_limit();
}

class LayerPrefill {
public:
    LayerPrefill(Qwen4Decoder &decoder, DecodeTokenReport &report, uint32_t pool_slots)
        : d(decoder), s(d.shape()), cache_(d.stream_.cache()), stats(report),
          pool(std::min(pool_slots, s.experts)), pipeline(pipeline_enabled(cache_.config(), pool, d.config_.layer_prefill)),
          experts_ahead(experts_ahead_enabled(d.config_.layer_prefill)), vec(uint64_t{s.hidden} * 2), streams(vec * s.streams), inj(uint64_t{s.streams} * 2), early_reads(cache_),
          ahead(enabled("STBL_METAL_PREFILL_DENSE_AHEAD", d.config_.layer_prefill) && uint64_t{s.experts} * 2 <= vec) {}
    ~LayerPrefill() {
        d.tile_ = nullptr;
        if (areas.empty()) return;
        std::copy(areas.begin(), areas.end(), d.layout_.layers.begin());
        d.layout_.qsa_workspace = qsa_workspace;
    }

    bool run(const int *tokens, uint32_t count, uint64_t budget, int &next);

private:
    Qwen4Decoder &d;
    const ModelShape &s;
    cache::ExpertCache &cache_;
    DecodeTokenReport &stats;
    const uint32_t pool;
    const bool pipeline, experts_ahead;
    const uint64_t vec, streams, inj;
    uint32_t capacity = 0, layer = 0;
    uint64_t res = 0, coeff = 0, x = 0, shared = 0, gate = 0, out = 0, ranks = 0;
    PrefillStorage storage;
    std::optional<PrefillRetention> retention;
    uint64_t workspace = 0;
    DeviceBuffer span;
    std::vector<RouteSelection> routes;
    std::vector<reference::PrefillSlot> residents;
    std::vector<PrefillJob> jobs;
    std::string why;
    bool reads_ahead = false;
    ReadsAhead early_reads;  // after `retention`, which it uses

    // A batch that reads d.lease_ or the lease before it.
    struct ExpertBatch {
        CommandBatch batch;
        bool before = false;  // reads `before`
        double encode_us = 0;
    };
    // One batch runs while the next waits behind it and this thread encodes a third. On an M5 Pro a batch
    // takes 0.29 ms of GPU time and 0.10 ms to encode, so more would only hold slots longer.
    static constexpr size_t kExpertBatches = 2;
    std::array<ExpertBatch, kExpertBatches + 1> expert_ring;  // after `span`, so a lost batch ends before the span does
    size_t oldest_batch = 0, experts_flying = 0;
    // Those in flight from the oldest on, then the one to encode.
    ExpertBatch &expert_batch(size_t i) { return expert_ring[(oldest_batch + i) % expert_ring.size()]; }
    cache::RouteLease before, next;  // around d.lease_. Never both, so two leases at most are pinned

    // Dense tiles ahead. Up to two batches are in flight, and the encoders bind the span, so that a tile needs
    // nothing from the host that the one before leaves behind. One area of the work buffer for the GDN layers and
    // one for the QSA layers then do for all layers. The others hold what the host writes for a tile while the
    // device runs earlier ones. Like the tile buffer before, that memory outlives a failed pass, and restart()
    // waits for reads into it.
    static constexpr uint32_t kNoSlot = UINT32_MAX;
    struct Tile {
        uint32_t first = 0, width = 0;
        uint32_t slot = kNoSlot;  // of the memory of its own, unless nothing else is in flight
    };
    struct Flight {
        CommandBatch batch;
        std::array<Tile, kBatchTiles> tiles;
        uint32_t count = 0;  // tiles whose results the host still has to take, 0 for a reduction
        uint32_t layer = 0;
        uint64_t position = 0;  // of its first row
        double encode_us = 0;
    };
    struct TokenRows {
        uint64_t at = 0;                // [capacity][hidden] in the work buffer
        std::vector<uint64_t> tickets;  // one for each eight positions, 0 once it has ended
    };
    struct QsaSlot {
        uint64_t body, workspace;
    };
    const bool ahead;
    uint64_t origin = 0;           // the position of the span's first row
    std::vector<LayerArea> areas;  // the decoder's own layout, which the pass changes for each tile
    std::optional<LayerArea> wide_area;  // for wide tiles of any layer, over the areas of wide_layer and the one after it
    uint32_t wide_layer = 0;
    uint64_t qsa_workspace = 0;
    uint32_t shared_area[2] = {};  // the layers whose areas serve all GDN and all QSA layers
    std::vector<int64_t> text;     // the tokens up to the end of the prompt
    TokenRows embeddings, ngrams;  // without tickets the rows are read tile by tile
    std::vector<uint64_t> first_streams;  // layer 0's input, by slot
    std::vector<QsaSlot> qsa_slots;
    bool wide_qsa = false;  // the slots have room for wide tiles
    std::optional<uint64_t> ple_history;  // [9 + capacity][streams][hidden]
    PrefillTile tile;
    // Declared after the span, so that it is destroyed first and waits for what is in flight.
    Flight flights[2];
    uint32_t turn = 0;  // the flight to use next, which is the older one

    uint8_t *work(uint64_t at) { return static_cast<uint8_t *>(d.work_.contents()) + at; }
    uint8_t *data(uint64_t at) { return static_cast<uint8_t *>(span.contents()) + at; }
    bool reserve(uint32_t count, uint64_t budget);
    void submit(const Qwen4Decoder::Encode &encode, bool leased = false, uint8_t part = 0);
    void rows(uint32_t first);
    void await_rows(uint64_t ticket);
    void restore(uint32_t previous, uint32_t first);
    void dense(uint32_t first);
    bool encode_dense(CommandBatch &batch, uint32_t first, bool parallel, ComputeError &err);
    void finish_dense(uint32_t first, bool parallel);
    void widen();
    void borrow(uint32_t count);
    void read_ahead(uint64_t position, uint32_t count);
    void land(TokenRows &rows, uint32_t first);
    bool takes_wide(uint32_t first) const;
    Tile next_tile(uint32_t first, uint32_t count) const;
    uint32_t tiles_ahead(const Tile &next) const;
    void bind(const Tile &next);
    void dense_ahead(uint32_t count);
    void commit_ahead(const Qwen4Decoder::Encode &encode);
    void settle(Flight &flight);
    void settle() { settle(flights[turn]), settle(flights[turn ^ 1]); }
    void experts();
    void routed(uint32_t first, uint32_t count);
    bool acquire(const pf::Group *groups, size_t n, cache::RouteLease &lease, bool optional = false);
    uint32_t lease_width() const { return group_width(cache_.config(), pool, pipeline); }
    void lease(const pf::Group *groups, size_t n, const pf::Pair *pairs, size_t next);
    void overlap(const pf::Group *groups, size_t count, const pf::Pair *pairs);
    void commit_jobs(const Qwen4Decoder::Encode &encode);
    void release_before();
    void finish_expert_batch();
    void finish_expert_batches() { while (experts_flying) finish_expert_batch(); }
    void settle_experts(bool lost) noexcept;
    [[noreturn]] void stop(const char *stage, const ComputeError &err);
    bool encode_lease(const pf::Group *groups, size_t n, size_t count, CommandBatch &batch, ComputeError &err);
    [[noreturn]] void abort_pass(uint64_t original, const char *message);
    bool prepare(PrefillJob &job, ComputeError &err);
    bool encode_jobs(CommandBatch &batch, size_t count, ComputeError &err);
    bool encode_reduce(CommandBatch &batch, uint32_t first, uint32_t end, ComputeError &err);
    void reduce(uint32_t first, uint32_t end);
    void reduce_ahead(uint32_t count);
    int head(const int *tokens, uint32_t count, bool final_span, bool bounded);
};

bool LayerPrefill::reserve(uint32_t count, uint64_t budget) {
    if (!pool || count <= kForwardWidth || d.stream_.config().forward_width != kForwardWidth ||
        d.config_.moe_trace || d.config_.lookahead || d.guess_) return false;
    ComputeError err;
    storage = plan_span(s, d.moe_shape().routed, count, budget, d.config_.balance_prefill);
    capacity = storage.capacity;
    if (!capacity) return false;
    // Even a single span can change which experts survive into decode.
    if (retention_enabled(d.config_.layer_prefill) && !d.position_ && !d.pending_ &&
        !d.config_.prefetch_on_fill && (!d.mtp_ || !d.mtp_->hints_enabled())) {
        const auto &cfg = cache_.config();
        const auto target = PrefillRetention::target_slots(cfg, s.top_k, lease_width(), pipeline);
        const auto extra = PrefillRetention::bytes(cfg);
        if (target && extra < budget) {
            const auto retained = plan_span(s, d.moe_shape().routed, count, budget, d.config_.balance_prefill, extra);
            if (retained.capacity == capacity) {
                retention.emplace(cfg, s.top_k, target);
                if (retention->seed(cache_)) storage = retained;
                else retention.reset();
            }
        }
    }
    if (reads_ahead_enabled(d.config_.layer_prefill)) {
        const uint32_t slots = ReadsAhead::limit(cache_, pool, lease_width() * (pipeline ? 2 : 1));
        const auto extra = ReadsAhead::bytes(s.experts) + (retention ? PrefillRetention::bytes(cache_.config()) : 0);
        // Like retention, this must not shorten the span.
        if (slots && extra < budget) {
            const auto with = plan_span(s, d.moe_shape().routed, count, budget, d.config_.balance_prefill, extra);
            if (with.capacity == capacity) {
                early_reads.reserve(slots);
                storage = with;
                reads_ahead = true;
            }
        }
    }
    uint64_t bytes = 0;
    const auto take = [&](uint64_t width) {
        const auto offset = bytes;
        bytes += (width * capacity + 15) & ~uint64_t{15};
        return offset;
    };
    res = take(streams);
    coeff = take(inj);
    x = take(vec);
    shared = take(vec);
    gate = take(kSharedGateRows * 2);
    out = take(vec);
    // Dense has restored every preceding output before the first expert writes a rank.
    bytes -= storage.output_overlap;
    ranks = take(s.top_k * storage.rank_stride);
    // submit() waits before reuse, and overlapping batches run one after the other. Keeping scratch in
    // the same allocation also retains it with the ranks if completion becomes uncertain.
    workspace = bytes;
    bytes += storage.workspace_bytes;
    if (!d.disp_.alloc_shared(bytes, span, err)) return false;
    routes.reserve(capacity);
    residents.resize(s.experts);
    jobs.resize(size_t{kForwardWidth} * s.top_k);
    d.history_.reserve(d.position_ + count);
    d.late_rows_.reserve(1);
    if (ahead) borrow(count);
    return true;
}

// The areas of two GDN layers in a row, as one with twice the room in every field. All GDN layers share it, except
// one with the n-gram update.
void LayerPrefill::widen() {
    const auto &own = d.layout_.layers;
    const auto plain = [&](uint32_t i) { return !s.qsa[i] && i != s.ple_layer; };
    for (uint32_t i = 0; i + 1 < d.layers_; ++i) {
        if (!plain(i) || !plain(i + 1)) continue;
        LayerArea wide = own[i];
        for (SiteArea *site : {&wide.attn, &wide.mlp})
            for (uint64_t *field : {&site->n, &site->trace, &site->mix, &site->x, &site->inj}) *field += *field - own[i].h;
        for (uint64_t *field : {&wide.body, &wide.att, &wide.res, &wide.moe, &wide.shared, &wide.moe_out}) *field += *field - own[i].h;
        wide_area = wide;
        wide_layer = i;
        if (shared_area[0] != s.ple_layer) shared_area[0] = i;
        return;
    }
}

// Hands out the areas of the layers that lend theirs. What does not fit costs speed only: the tiles that
// would need it run one by one.
void LayerPrefill::borrow(uint32_t count) {
    const auto &own = d.layout_;
    for (uint32_t i = d.layers_; i-- > 0;) shared_area[s.qsa[i]] = i;
    shared_area[s.qsa[s.ple_layer]] = s.ple_layer;  // the only one with the fields of the n-gram update
    if (enabled("STBL_METAL_PREFILL_WIDE", d.config_.layer_prefill)) widen();

    struct Range {
        uint64_t begin, end;
    };
    std::vector<Range> idle;
    for (uint32_t i = 0; i < d.layers_; ++i) {
        if (i == shared_area[s.qsa[i]] || (wide_area && (i == wide_layer || i == wide_layer + 1))) continue;
        const Range range{own.layers[i].h, i + 1 < d.layers_ ? own.layers[i + 1].h : own.final_h};
        if (!idle.empty() && idle.back().end == range.begin) idle.back().end = range.end;
        else idle.push_back(range);
    }
    const auto take = [&](uint64_t bytes, uint64_t &at) {
        for (auto &range : idle) {
            // The host writes here next to bytes that the device writes, so neither shares a cache line.
            const uint64_t begin = (range.begin + 255) & ~uint64_t{255};
            if (begin > range.end || bytes > range.end - begin) continue;
            at = begin;
            range.begin = (begin + bytes + 255) & ~uint64_t{255};
            return true;
        }
        return false;
    };
    uint64_t at = 0, work = 0;
    // The same bytes for wide tiles, which are half as many.
    const uint32_t streams_width = wide_area ? kWideWidth : kForwardWidth;
    while (first_streams.size() < 2 * (wide_area ? kBatchWideTiles : kBatchTiles) && take(streams_width * streams, at))
        first_streams.push_back(at);
    if (take(capacity * vec, embeddings.at) && take(capacity * vec, ngrams.at)) {
        const size_t tickets = (size_t{capacity} + kForwardWidth - 1) / kForwardWidth;
        embeddings.tickets.resize(tickets);
        ngrams.tickets.resize(tickets);
        d.late_rows_.reserve(2 * tickets + 1);
        text.reserve(d.position_ + count);
        if (take((kPleRingRows - 1 + uint64_t{capacity}) * streams, at)) ple_history = at;
    }
    const auto slots = [&](size_t count, bool wide) {
        QsaLayout body;
        ComputeError ignored;
        if (!qsa_columns_layout(s, d.config_.context, body, ignored, d.config_.tiered_kv(), wide)) return;
        const uint64_t bytes = wide ? compact_qsa_layout(s, kWideWidth).total_bytes : own.work_bytes - own.qsa_workspace;
        while (qsa_slots.size() < count && take(body.total_bytes, at) && take(bytes, work)) qsa_slots.push_back({at, work});
    };
    if (wide_area && own.qsa_compact && !d.config_.kv_trace) {  // the trace takes forwards of at most eight
        const auto before = idle;
        slots(2 * kBatchWideTiles, true);
        wide_qsa = qsa_slots.size() >= 2;  // one for each batch in flight
        if (!wide_qsa) idle = before, qsa_slots.clear();
    }
    if (own.qsa_workspace && !wide_qsa) slots(2 * kBatchTiles, false);
    qsa_workspace = own.qsa_workspace;
    areas = own.layers;
}

void LayerPrefill::submit(const Qwen4Decoder::Encode &encode, bool leased, uint8_t part) {
    // The API uses aggregate times only. Bound the trace even on long prompts.
    stats.batch_times.clear();
    if (leased) d.lease_read_ = false;
    if (!d.submit(layer + leased, part, leased, encode, stats, why)) throw std::runtime_error(why);
}

void LayerPrefill::await_rows(uint64_t ticket) {
    const auto start = Clock::now();
    const auto waited = d.rows_->wait(ticket, d.config_.row_wait_ms, why);
    stats.row_wait_us += elapsed(start);
    if (waited == engine::RowWait::kTimedOut) {
        d.abandon_rows(ticket);
        throw std::runtime_error("rows timed out after " + std::to_string(d.config_.row_wait_ms) + " ms");
    }
    if (waited != engine::RowWait::kReady) throw std::runtime_error("rows: " + why);
}

// Queues the reads of the rows of `count` positions. Layer 0 waits for the embeddings, so they go first.
void LayerPrefill::read_ahead(uint64_t position, uint32_t count) {
    for (TokenRows *kind : {&embeddings, &ngrams}) {
        for (uint32_t first = 0; first < count; first += kForwardWidth) {
            engine::RowRead reads[kForwardWidth * kNgramRows];
            size_t n = 0;
            for (uint32_t j = 0; j < std::min(kForwardWidth, count - first); ++j) {
                const uint64_t row = (first + j) * vec;
                engine::RowRead plan[kTokenRows];
                if (!plan_token_rows(s, d.sources_, text.data(), position + first + j,
                                     reinterpret_cast<uint16_t *>(work(embeddings.at + row)),
                                     reinterpret_cast<uint16_t *>(work(ngrams.at + row)),
                                     plan, d.ngram_rows_ + j * kNgramRows, why)) throw std::runtime_error("rows: " + why);
                if (kind == &embeddings) reads[n++] = plan[0];
                else n = std::copy_n(plan + 1, kNgramRows, reads + n) - reads;
            }
            kind->tickets[first / kForwardWidth] = d.rows_->submit(reads, n);
        }
    }
}

// Waits for the rows of the current tile.
void LayerPrefill::land(TokenRows &rows, uint32_t first) {
    for (uint32_t i = first / kForwardWidth; i <= (first + d.columns_ - 1) / kForwardWidth; ++i)
        if (rows.tickets[i]) await_rows(std::exchange(rows.tickets[i], 0));
}

void LayerPrefill::rows(uint32_t first) {
    const bool embed = layer == 0, ple = layer == s.ple_layer;
    if (!embed && !ple) return;
    auto *h = work(d.layout_.layers[0].h);
    if (!embeddings.tickets.empty()) {
        if (embed) {
            land(embeddings, first);
            STBL_PREFILL_OBSERVE(++trace->tiles; trace->copies += d.columns_ * streams);
            for (uint32_t j = 0; j < d.columns_; ++j)
                for (uint32_t i = 0; i < s.streams; ++i)
                    std::memcpy(h + j * streams + i * vec, work(embeddings.at + (first + j) * vec), vec);
        }
        if (ple) land(ngrams, first);  // bind() has pointed the layer at them
        return;
    }
    auto *ngram = work(d.layout_.layers[s.ple_layer].rows);
    engine::RowRead reads[kForwardWidth * kTokenRows];
    size_t n = 0;
    for (uint32_t j = 0; j < d.columns_; ++j) {
        engine::RowRead plan[kTokenRows];
        if (!plan_token_rows(s, d.sources_, d.history_.data(), d.position_ + j,
                             reinterpret_cast<uint16_t *>(h + j * streams), reinterpret_cast<uint16_t *>(ngram + j * vec),
                             plan, d.ngram_rows_ + j * kNgramRows, why)) throw std::runtime_error("rows: " + why);
        if (embed) reads[n++] = plan[0];
        if (ple) {
            std::copy_n(plan + 1, kNgramRows, reads + n);
            n += kNgramRows;
        }
    }
    // Late reads target the decoder's tile buffer, which survives a failed pass.
    await_rows(d.rows_->submit(reads, n));
    if (embed) {
        STBL_PREFILL_OBSERVE(++trace->tiles; trace->copies += d.columns_ * (s.streams - 1) * vec);
        for (uint32_t j = 0; j < d.columns_; ++j)
            for (uint32_t i = 1; i < s.streams; ++i)
                std::memcpy(h + j * streams + i * vec, h + j * streams, vec);
    }
}

// encode_entry fuses the previous MLP write-back with this layer's norm.
// Retaining the three operands preserves its sum order, including at PLE.
void LayerPrefill::restore(uint32_t previous, uint32_t first) {
    STBL_PREFILL_OBSERVE(trace->copies += d.columns_ * (streams + inj + vec));
    const auto &a = d.layout_.layers[previous];
    std::memcpy(work(a.res), data(res + first * streams), d.columns_ * streams);
    std::memcpy(work(a.mlp.inj), data(coeff + first * inj), d.columns_ * inj);
    std::memcpy(work(a.moe_out), data(out + first * vec), d.columns_ * vec);
}

// A tile up to the router and the shared expert, with the state after it.
bool LayerPrefill::encode_dense(CommandBatch &batch, uint32_t first, bool parallel, ComputeError &err) {
    if (!d.encode_entry(layer, batch, err) || !d.encode_attention(layer, true, true, batch, err, parallel, first != 0) ||
        !d.encode_exit(layer, false, batch, err)) return false;
    if (s.qsa[layer]) return true;
    GdnView v;
    v.position = d.position_;
    v.state = {&d.state_, d.layout_.state[layer]};
    v.scratch = d.at(d.layout_.layers[layer].body);
    v.wide = d.columns_ > kForwardWidth;
    STBL_PREFILL_OBSERVE(trace->mark(batch, "fold"));
    return encode_gdn_fold(d.disp_, batch, s, v, d.columns_, err);
}

void LayerPrefill::dense(uint32_t first) {
    rows(first);
    if (layer && !ahead) restore(layer - 1, first);
    const auto &a = d.layout_.layers[layer];
    const auto width = d.columns_;
    const bool parallel = d.parallel_qsa(layer, d.position_, width);
    const bool split = s.qsa[layer] && qsa_selects(s, d.position_ + width - 1) && !parallel;
    const auto select = [&] {
        ComputeError err;
        const auto start = Clock::now();
        if (!qsa_write_column_blocks(s, d.qsa_view(layer), width, d.qsa_entries_[layer].data(), err))
            throw std::runtime_error("QSA select: " + err.format());
        const auto us = elapsed(start);
        stats.select_us += us;
        STBL_PREFILL_OBSERVE(trace->qsa += us);
    };
    if (s.qsa[layer] && !split && !parallel) select();
    submit([&](CommandBatch &batch, ComputeError &err) {
        if (ahead && layer && !encode_reduce(batch, first, first + width, err)) return false;
        if (!split) return encode_dense(batch, first, parallel, err);
        return d.encode_entry(layer, batch, err) && d.encode_attention(layer, true, false, batch, err, false, first != 0);
    }, false, split ? 1 : 0);
    if (split) {
        select();
        submit([&](CommandBatch &batch, ComputeError &err) {
            return d.encode_attention(layer, false, true, batch, err, false, first != 0) &&
                   d.encode_exit(layer, false, batch, err);
        }, false, 2);
    }
    finish_dense(first, parallel);
    if (ahead) return;  // the device wrote to the span
    const auto field = [&](uint64_t offset) { return work(a.shared + width * offset); };
    const auto &m = d.layout_.moe;
    STBL_PREFILL_OBSERVE(trace->copies += width * (streams + inj + 2 * vec + kSharedGateRows * 2));
    std::memcpy(data(res + first * streams), work(a.res), width * streams);
    std::memcpy(data(coeff + first * inj), work(a.mlp.inj), width * inj);
    std::memcpy(data(x + first * vec), work(a.mlp.x), width * vec);
    std::memcpy(data(shared + first * vec), field(m.shared_down_bf16), width * vec);
    std::memcpy(data(gate + first * kSharedGateRows * 2ull), field(m.shared_gate_bf16), width * kSharedGateRows * 2);
}

// What the host takes from a tile that has completed: the rest of the state, and the routes.
void LayerPrefill::finish_dense(uint32_t first, bool parallel) {
    const auto &a = d.layout_.layers[layer];
    const auto width = d.columns_;
    if (parallel && !d.read_parallel_blocks(layer, width, why)) throw std::runtime_error("QSA select: " + why);
    if (s.qsa[layer]) {
        if (d.config_.kv_trace) d.trace_selection("layer_prefill", layer);
        for (uint32_t i = 0; i < width; i += kForwardWidth) d.commit_kv(layer, d.position_ + i, std::min(kForwardWidth, width - i));
        fold_qsa_columns(s, d.qsa_view(layer), width);
    }
    if (layer == s.ple_layer) {
        PleView v;
        v.position = d.position_;
        v.ring = {&d.state_, d.layout_.ple_ring};
        v.scratch = d.at(a.ple);
        v.history = tile.ple_history;
        fold_ple_columns(s, v, width);
    }
    const auto start = Clock::now();
    const auto *logits = reinterpret_cast<const uint16_t *>(
        ahead ? data(out + first * vec) : work(a.shared + width * d.layout_.moe.logits_bf16));
    ComputeError err;
    for (uint32_t j = 0; j < width; ++j) {
        if (!select_routes(logits + j * s.experts, d.moe_shape().routed, routes[first + j], nullptr, err))
            throw std::runtime_error("route select: " + err.format());
    }
    stats.select_us += elapsed(start);
    routed(first, width);
}

// Whether a tile of kWideWidth positions can go through this layer. The n-gram update takes eight, and without rows
// read ahead so does the first layer. In a QSA layer the tile has to start with an index group and needs a slot: there
// is no wide tile whose key groups the host selects.
bool LayerPrefill::takes_wide(uint32_t first) const {
    if (!wide_area || layer == s.ple_layer) return false;
    if (!s.qsa[layer]) return layer || !embeddings.tickets.empty();
    Tile next;
    next.first = first;
    next.width = kWideWidth;
    return wide_qsa && (origin + first) % s.index_ratio == 0 && tiles_ahead(next);
}

// The next tile of this layer. The encoder of a QSA layer copies the rows of an open index group from what the
// host keeps of the tile before. So the first tile ends with a group, and every later one starts with one.
LayerPrefill::Tile LayerPrefill::next_tile(uint32_t first, uint32_t count) const {
    const auto open = s.qsa[layer] && !first ? static_cast<uint32_t>(origin % s.index_ratio) : 0;
    Tile next;
    next.first = first;
    next.width = count - first >= kWideWidth && takes_wide(first) ? kWideWidth : std::min(kForwardWidth - open, count - first);
    return next;
}

// How many tiles like this one may share a batch while another batch is in flight. None if the host has to take
// part between this tile and the one before or after it.
uint32_t LayerPrefill::tiles_ahead(const Tile &next) const {
    size_t slots = 2 * (next.width > kForwardWidth ? kBatchWideTiles : kBatchTiles);
    const bool ple = layer == s.ple_layer;
    if ((!layer || ple) && embeddings.tickets.empty()) return 0;
    if (ple && !ple_history) return 0;
    if (!layer) slots = std::min(slots, first_streams.size());
    if (s.qsa[layer]) {
        const uint64_t position = origin + next.first;
        if (!d.parallel_qsa(layer, position, next.width) || (next.first && position % s.index_ratio)) return 0;
        // From here on the host moves rows out of the window after each tile.
        if (!d.kv_.empty() && position + next.width >= d.config_.kv.hot + s.index_ratio) return 0;
        slots = std::min(slots, qsa_slots.size());
    }
    return static_cast<uint32_t>(slots / 2);
}

// Points the encoders and the host's part of a tile at its memory.
void LayerPrefill::bind(const Tile &next) {
    d.position_ = origin + next.first;
    d.columns_ = next.width;
    const uint64_t first = next.first;
    auto &a = d.layout_.layers[layer];
    a = next.width > kForwardWidth ? *wide_area : areas[shared_area[s.qsa[layer]]];
    d.layout_.qsa_workspace = qsa_workspace;
    if (next.slot != kNoSlot) {
        if (!layer) a.h = first_streams[next.slot];
        if (s.qsa[layer]) a.body = qsa_slots[next.slot].body, d.layout_.qsa_workspace = qsa_slots[next.slot].workspace;
    }
    const auto row = [&](uint64_t field, uint64_t width) { return DeviceSpan{&span, field + first * width}; };
    tile.res = row(res, streams);
    tile.inj = row(coeff, inj);
    tile.out = row(out, vec);
    tile.x = row(x, vec);
    tile.shared = row(shared, vec);
    tile.gate = row(gate, kSharedGateRows * 2);
    // Once the entry has read the output of the layer before, its rows are free until the reduction.
    tile.logits = tile.out;
    tile.ple_history = {};
    if (layer == s.ple_layer) {
        if (!ngrams.tickets.empty()) a.rows = ngrams.at + first * vec;
        if (ple_history) tile.ple_history = d.at(*ple_history + first * streams);
    }
    d.tile_ = &tile;
}

// The dense tiles of one layer, each batch behind the reduction of its rows in the layer before. So the host
// encodes that while the device works on the rows ahead of them. Until this returns, the ranks of the layer before
// are in use, and the routes of the rows that have no new ones yet.
void LayerPrefill::dense_ahead(uint32_t count) {
    if (layer == s.ple_layer && ple_history) {
        PleView v;
        v.position = origin;
        v.ring = {&d.state_, d.layout_.ple_ring};
        unroll_ple_ring(s, v, d.at(*ple_history));
    }
    for (uint32_t first = 0; first < count;) {
        auto &flight = flights[turn];
        settle(flight);
        Tile next = next_tile(first, count);
        const uint32_t limit = tiles_ahead(next);
        if (!limit) {
            settle();
            bind(next);
            dense(first);
            first += next.width;
            stats.wide_tiles += next.width > kForwardWidth;
            continue;
        }
        do {
            next.slot = turn * limit + flight.count;
            bind(next);
            rows(first);
            flight.tiles[flight.count++] = next;
            first += next.width;
            stats.wide_tiles += next.width > kForwardWidth;
            if (first == count) break;
            next = next_tile(first, count);
        } while (flight.count < limit && tiles_ahead(next));
        commit_ahead([&](CommandBatch &batch, ComputeError &err) {
            if (layer && !encode_reduce(batch, flight.tiles[0].first, first, err)) return false;
            for (uint32_t i = 0; i < flight.count; ++i) {
                bind(flight.tiles[i]);
                if (!encode_dense(batch, flight.tiles[i].first, s.qsa[layer], err)) return false;
            }
            return true;
        });
    }
    settle();
}

// Commits a batch behind the one in flight, if there is one. All are on one queue, and a batch conflicts at most
// with the one before it, because the one before that has completed.
void LayerPrefill::commit_ahead(const Qwen4Decoder::Encode &encode) {
    auto &flight = flights[turn];
    const auto &before = flights[turn ^ 1].batch;
    ComputeError err;
    const auto stop = [&](const char *stage) {
        d.fail(layer, stage, err.format(), why);
        throw std::runtime_error(why);
    };
    const auto start = Clock::now();
    if (!d.disp_.begin_batch(flight.batch, err)) stop("encode");
    STBL_PREFILL_OBSERVE(trace->begin());
    if (!encode(flight.batch, err)) stop("encode");
    STBL_PREFILL_OBSERVE(trace->mark(flight.batch, "end"));
    flight.encode_us = elapsed(start);
    stats.encode_us += flight.encode_us;
    flight.layer = layer;
    flight.position = origin + (flight.count ? flight.tiles[0].first : 0);
    STBL_PREFILL_OBSERVE(trace->commit_start = Clock::now());
    const bool behind = before.in_flight();
    if (behind ? !d.disp_.commit_after(flight.batch, before, err) : !d.disp_.commit(flight.batch, err)) stop("commit");
    stats.batches_ahead += behind;
    STBL_PREFILL_OBSERVE(trace->committed(flight.batch, flight.encode_us));
    turn ^= 1;
}

// Waits for a batch and takes the results of its tiles. Of two batches in flight the older one has to go first.
void LayerPrefill::settle(Flight &flight) {
    if (!flight.batch.in_flight()) return;
    d.position_ = flight.position;
    STBL_PREFILL_OBSERVE(trace->wait_start = Clock::now());
    const auto start = Clock::now();
    GemvTiming timing;
    bool completed;
    try {
        completed = d.complete(flight.batch, flight.layer, timing, why);
    } catch (...) {
        d.end_sequence(true);  // the batch may still run
        throw;
    }
    if (!completed) throw std::runtime_error(why);
    STBL_PREFILL_OBSERVE(trace->completed(flight.batch, timing.dispatches, timing.gpu_seconds * 1e6, timing.end_seconds * 1e6));
    ++stats.batches;
    stats.dispatches += timing.dispatches;
    stats.gpu_us += timing.gpu_seconds * 1e6;
    stats.batch_us += elapsed(start);
    const uint32_t tiles = std::exchange(flight.count, 0);
    for (uint32_t i = 0; i < tiles; ++i) {
        bind(flight.tiles[i]);
        finish_dense(flight.tiles[i].first, s.qsa[layer]);
    }
}

// Positions [first, first + count) of the layer have their routes, in order.
void LayerPrefill::routed(uint32_t first, uint32_t count) {
    // Small reads that a tile waits for would queue behind the large ones of the experts.
    const bool awaits_rows = (layer == 0 || layer == s.ple_layer) && (embeddings.tickets.empty() || !stats.prefill_spans);
    if (!reads_ahead || awaits_rows || d.gather_kv(layer)) return;
    const auto start = Clock::now();
    if (!first) early_reads.begin(layer, routes.size(), retention ? &*retention : nullptr);
    for (uint32_t j = first; j < first + count; ++j)
        for (uint32_t r = 0; r < s.top_k; ++r) stats.demand_misses += early_reads.read(routes[j].expert_ids[r]);
    stats.lookup_us += elapsed(start);
}

// Plan a single rank against its live slot. Only the projections and SwiGLU
// run here. The full weighted sum waits for every lease of this layer.
bool LayerPrefill::prepare(PrefillJob &job, ComputeError &err) {
    const auto &slot = d.slots_[job.slot];
    const auto pair = job.pair;
    RoutedExpertsRequest r;
    r.shape = d.moe_shape().routed;
    r.shape.top_k = 1;
    r.expert_ids[0] = slot.expert_id;
    r.slots = &slot;
    r.slot_count = 1;
    r.input = r.scratch = r.output = &span;
    r.input_slice = span.slice(x + pair.column * vec, vec);
    r.output_slice = span.slice(out + pair.column * vec, vec);
    const uint64_t index = uint64_t{pair.column} * s.top_k + pair.rank;
    r.scratch_slice = span.slice(ranks + index * storage.rank_stride, storage.rank_stride);
    RoutedExpertsPlan plan;
    if (!plan_routed_experts(r, plan, err)) return false;
    job.gate_up = plan.gate_up[0];
    job.swiglu = plan.swiglu;
    job.down = plan.down[0];
    return true;
}

// Encode by stage, as the forward's union does. The encoder is concurrent and
// a hazard puts a barrier before every later dispatch, so chaining each pair's
// three stages would run the experts one after another.
bool LayerPrefill::encode_jobs(CommandBatch &batch, size_t count, ComputeError &err) {
    STBL_PREFILL_OBSERVE(trace->mark(batch, "routed"));
    // The scheduler emits consecutive jobs for one expert, possibly across
    // many tiles. Keep its lease and the original per-rank output slices.
    const auto project = [&](bool down) {
        for (size_t j = 0; j < count;) {
            const auto &slot = d.slots_[jobs[j].slot];
            const auto &p = down ? slot.down : slot.gate_up;
            const ProjectionBuffers buffers{p.weights, p.exceptions, &span, &span, nullptr};
            const ProjectionView *views[kForwardWidth];
            uint32_t n = 0;
            do {
                const auto &job = jobs[j + n];
                views[n++] = down ? &job.down : &job.gate_up;
            } while (d.f11_columns_ && p.layout == WeightLayout::kF11K && n < kForwardWidth &&
                     j + n < count && jobs[j + n].slot == jobs[j].slot);
            if (n > 1) {
                if (!d.disp_.encode_gemv_f11_columns(batch, views, n, buffers, err)) return false;
            } else {
                const auto variant = down ? d.config_.down_variant : d.config_.gate_up_variant;
                if (!d.disp_.encode_gemv(batch, *views[0], buffers, variant, err)) return false;
            }
            j += n;
        }
        return true;
    };
    if (storage.workspace_bytes) {
        if (!plan_prefill_batch(d.moe_shape().routed, routes, d.slots_, jobs, count,
                                span.slice(x, routes.size() * vec), span.slice(workspace, storage.workspace_bytes),
                                span.slice(ranks, routes.size() * s.top_k * storage.rank_stride), err)) return false;
    } else {
        for (size_t j = 0; j < count; ++j)
            if (!prepare(jobs[j], err)) return false;
    }
    if (!project(false)) return false;
    const size_t activations = storage.workspace_bytes ? 1 : count;
    STBL_PREFILL_OBSERVE(trace->mark(batch, storage.workspace_bytes ? "batch_swiglu" : "rank_swiglu"));
    for (size_t j = 0; j < activations; ++j)
        if (!d.disp_.encode_swiglu(batch, jobs[j].swiglu, {&span, &span, nullptr, nullptr}, err)) return false;
    STBL_PREFILL_OBSERVE(trace->mark(batch, "routed"));
    return project(true);
}

// An optional acquire returns false with an empty lease when the cache refuses it.
bool LayerPrefill::acquire(const pf::Group *groups, size_t n, cache::RouteLease &lease, bool optional) {
    cache::ExpertKey keys[kForwardWidth * kMaxRoutedExperts];
    for (size_t i = 0; i < n; ++i) keys[i] = {0, layer, groups[i].id};
    const auto start = Clock::now();
    if (retention) {
        const auto misses = std::count_if(groups, groups + n, [](const auto &g) { return !g.hit; });
        retention->prepare(cache_, static_cast<uint32_t>(misses));
    }
    const bool ok = cache_.acquire(keys, n, lease, why);
    // A failed reservation may have consumed some of the planned victims.
    if (!ok && (!optional || retention)) throw std::runtime_error("acquire: " + why);
    for (const auto &slot : lease.slots()) {
        if (early_reads.join(slot)) continue;  // counted when its read began
        if (!slot.cached) ++stats.demand_misses;
        else if (slot.prefetched) ++stats.prefetch_hits;
        else ++stats.hits;
    }
    stats.lookup_us += elapsed(start);
    return ok;
}

// Encodes the first `count` jobs against d.lease_, which must hold exactly these groups.
bool LayerPrefill::encode_lease(const pf::Group *groups, size_t n, size_t count, CommandBatch &batch, ComputeError &err) {
    const auto &owned = d.lease_.slots();
    const auto matches = [&](const cache::LeasedSlot &slot, const pf::Group &group) {
        return !slot.key.group && slot.key.layer == layer && slot.key.expert == group.id;
    };
    if (d.lease_position_ != d.position_ || d.lease_layer_ != layer || owned.size() != n ||
        !std::equal(owned.begin(), owned.end(), groups, matches)) {
        err.field = "lease";
        err.message = "the current lease does not match the scheduled prefill batch";
        return false;
    }
    if (!d.stream_.ready_slots(d.lease_, d.slots_, why)) {
        err.field = "lease";
        err.message = why;
        return false;
    }
    return encode_jobs(batch, count, err);
}

void LayerPrefill::lease(const pf::Group *groups, size_t n, const pf::Pair *pairs, size_t next) {
    d.lease_position_ = d.position_;
    d.lease_layer_ = layer;
    d.lease_read_ = false;
    auto start = Clock::now();
    const auto waited = cache_.wait(d.lease_, d.config_.slot_wait_ms, why);
    stats.read_wait_us += elapsed(start);
    if (waited != cache::WaitResult::kReady)
        throw std::runtime_error(waited == cache::WaitResult::kTimedOut ? "expert load timed out" : "expert load: " + why);

    // Only d.lease_ can reach the encoder. On abort, release the other
    // lease even if the current batch lost its completion. The cache keeps
    // unfinished reads in their slots until the readers finish.
    struct Pending {
        cache::ExpertCache &cache;
        cache::RouteLease lease;
        ~Pending() { if (!lease.empty()) cache.release(lease); }
    } pending{cache_, {}};
    // Reads left by an earlier failed pass can hold the slots this lease
    // needs. Then the next batch waits until this one has released its own.
    const bool ahead = next && acquire(groups + n, next, pending.lease, true);
    STBL_PREFILL_OBSERVE(if (next) {
        if (ahead) ++trace->ahead_leases;
        else ++trace->deferred_leases;
    });

    // Bound command buffers independently of the lease. Every retry starts
    // with the same pairs and revalidates slot generations before encoding.
    size_t count = 0;
    const auto flush = [&] {
        submit([&](CommandBatch &batch, ComputeError &err) { return encode_lease(groups, n, count, batch, err); }, true);
        STBL_PREFILL_OBSERVE(++trace->routed_batches);
        count = 0;
    };
    for (size_t i = 0; i < n; ++i) {
        const auto &group = groups[i];
        for (size_t j = 0; j < group.count; ++j) {
            jobs[count].slot = i;
            jobs[count++].pair = pairs[group.begin + j];
            if (count == jobs.size()) flush();
        }
    }
    if (count) flush();
    start = Clock::now();
    if (retention) retention->completed(d.lease_);
    if (!d.release_routes(why)) throw std::runtime_error("release: " + why);
    stats.lookup_us += elapsed(start);
    if (ahead) std::swap(d.lease_, pending.lease);
    else if (next) acquire(groups + n, next, d.lease_);
}

// Gives up everything that the overlapping batches use, once they have ended. `lost` says that the wait for
// the oldest one failed without telling whether it still runs.
void LayerPrefill::settle_experts(bool lost) noexcept {
    bool lost_before = false, lost_current = false;
    for (size_t i = 0; i < experts_flying; ++i) {
        auto &[batch, reads_before, encode_us] = expert_batch(i);
        bool unknown = lost && !i;
        try {
            GemvTiming timing;
            ComputeError ignored;
            if (batch.in_flight()) d.disp_.wait(batch, timing, ignored);
        } catch (...) {
        }
        unknown |= batch.in_flight();
        (reads_before ? lost_before : lost_current) |= unknown;
    }
    experts_flying = 0;
    const auto end = [&](cache::RouteLease &lease, bool uncertain) {
        if (lease.empty()) return;
        if (uncertain) cache_.quarantine(lease);
        else cache_.release(lease);
    };
    end(before, lost_before);
    end(next, false);  // no batch has used it yet
    end(d.lease_, lost_current);
    d.uncertain_ |= lost_before || lost_current;
}

void LayerPrefill::stop(const char *stage, const ComputeError &err) {
    settle_experts(false);
    d.fail(layer + 1, stage, err.format(), why, d.uncertain_);
    throw std::runtime_error(why);
}

void LayerPrefill::finish_expert_batch() {
    auto &[batch, reads_before, encode_us] = expert_batch(0);
    GemvTiming timing;
    const auto start = Clock::now();
    STBL_PREFILL_OBSERVE(trace->wait_start = start);
    // complete() gives up d.lease_ on an error, but a later batch may still read it. settle_experts() ends both.
    cache::RouteLease current = std::move(d.lease_);
    bool ok = false;
    try {
        ok = d.complete(batch, layer + 1, timing, why);
    } catch (...) {
        d.lease_ = std::move(current);
        settle_experts(true);
        d.end_sequence(true);
        throw;
    }
    d.lease_ = std::move(current);
    if (!ok) {
        settle_experts(d.uncertain_);
        throw std::runtime_error(why);
    }
    STBL_PREFILL_OBSERVE(trace->completed(batch, timing.dispatches, timing.gpu_seconds * 1e6, timing.end_seconds * 1e6));
    ++stats.batches;
    stats.dispatches += timing.dispatches;
    stats.gpu_us += timing.gpu_seconds * 1e6;
    stats.batch_us += elapsed(start);  // the batch ran beside other work until this wait
    stats.encode_us += encode_us;
    const bool last = reads_before && (experts_flying == 1 || !expert_batch(1).before);
    oldest_batch = (oldest_batch + 1) % expert_ring.size();
    --experts_flying;
    if (last) release_before();
}

// Call once the last batch that reads `before` has ended.
void LayerPrefill::release_before() {
    const auto start = Clock::now();
    if (retention) retention->completed(before);
    cache_.release(before);
    stats.lookup_us += elapsed(start);
}

// Like submit(), without the wait for this batch. Encoding runs beside the batches before it.
void LayerPrefill::commit_jobs(const Qwen4Decoder::Encode &encode) {
    auto &[batch, reads_before, encode_us] = expert_batch(experts_flying);
    reads_before = false;
    encode_us = 0;
    ComputeError err;
    for (uint32_t attempt = 0;; ++attempt) {
        const auto start = Clock::now();
        if (!d.disp_.begin_batch(batch, err)) stop("encode", err);
        STBL_PREFILL_OBSERVE(trace->begin());
        if (!encode(batch, err)) stop("encode", err);
        STBL_PREFILL_OBSERVE(trace->mark(batch, "end"));
        encode_us += elapsed(start);
        while (experts_flying == kExpertBatches) finish_expert_batch();
        if (d.hook_) d.hook_(d.position_, layer, attempt, d.slots_);
        STBL_PREFILL_OBSERVE(trace->commit_start = Clock::now());
        // At most one batch is in flight here. The device finishes it first, which also keeps the packed
        // SwiGLU's workspace apart.
        if (experts_flying ? d.disp_.commit_after(batch, expert_batch(experts_flying - 1).batch, err) : d.disp_.commit(batch, err)) break;
        if (err.field != "f11_binding" || attempt) stop("commit", err);
        ++stats.rebuilt_batches;
    }
    stats.batches_ahead += experts_flying > 0;
    ++experts_flying;
    STBL_PREFILL_OBSERVE(trace->committed(batch, encode_us); ++trace->routed_batches);
}

// All leases of a layer, with batches that follow each other on the device across leases as well. A lease
// ends after its last batch. Only then is the one after the next acquired, as without the overlap, so the
// order of evictions stays and `pinned_routes` still holds.
void LayerPrefill::overlap(const pf::Group *groups, size_t count, const pf::Pair *pairs) try {
    const size_t width = lease_width();
    d.lease_position_ = d.position_;
    d.lease_layer_ = layer;
    for (size_t first = 0; first < count; first += width) {
        const size_t n = std::min(width, count - first), after = first + n;
        // Starts the reads of the next lease, once the one before this has made room for it. If the cache
        // refuses, the next lease waits for its turn.
        bool refused = !pipeline || after == count;
        const auto read_on = [&] {
            if (refused || !before.empty() || !next.empty()) return;
            refused = !acquire(groups + after, std::min(width, count - after), next, true);
            STBL_PREFILL_OBSERVE(++(refused ? trace->deferred_leases : trace->ahead_leases));
        };
        const auto wait = [&](int64_t timeout_ms) {
            const auto start = Clock::now();
            const auto result = cache_.wait(d.lease_, timeout_ms, why);
            stats.read_wait_us += elapsed(start);
            return result;
        };
        if (first) {
            if (next.empty()) finish_expert_batches();
            before = std::move(d.lease_);
            for (size_t i = 0; i < experts_flying; ++i) expert_batch(i).before = true;
            if (!experts_flying) release_before();
            d.lease_ = std::move(next);
        }
        d.lease_read_ = false;
        if (d.lease_.empty()) acquire(groups + first, n, d.lease_);
        auto waited = wait(experts_flying ? 0 : d.config_.slot_wait_ms);
        if (experts_flying && waited == cache::WaitResult::kTimedOut) {
            // The device runs dry in any case. End its batches first, which gives the drive more to read.
            finish_expert_batches();
            read_on();
            waited = wait(d.config_.slot_wait_ms);
        }
        if (waited != cache::WaitResult::kReady)
            throw std::runtime_error(waited == cache::WaitResult::kTimedOut ? "expert load timed out" : "expert load: " + why);
        read_on();
        size_t filled = 0;
        const auto flush = [&] {
            commit_jobs([&](CommandBatch &batch, ComputeError &err) { return encode_lease(groups + first, n, filled, batch, err); });
            filled = 0;
            read_on();
        };
        for (size_t i = 0; i < n; ++i) {
            const auto &group = groups[first + i];
            for (size_t j = 0; j < group.count; ++j) {
                jobs[filled].slot = i;
                jobs[filled++].pair = pairs[group.begin + j];
                if (filled == jobs.size()) flush();
            }
        }
        if (filled) flush();
        // The batches of a short lease can all be in flight while the one before it still holds its slots.
        while (!refused && !before.empty()) finish_expert_batch();
        read_on();
    }
    finish_expert_batches();
    d.lease_read_ = true;
    const auto start = Clock::now();
    if (retention) retention->completed(d.lease_);
    if (!d.release_routes(why)) throw std::runtime_error("release: " + why);
    stats.lookup_us += elapsed(start);
} catch (...) {
    settle_experts(false);
    throw;
}

void LayerPrefill::experts() {
    STBL_PREFILL_OBSERVE(trace->routes(layer, routes.data(), routes.size(), s.experts));
    early_reads.routed();
    if (retention) {
        const auto start = Clock::now();
        retention->observe(layer, d.position_, routes);
        stats.lookup_us += elapsed(start);
    }
    // The reference scheduler needs only membership to order the union.
    // Its scratch slot numbers never name device slots. ExpertCache owns
    // admission, eviction, generations and pins for each actual lease.
    for (uint32_t id = 0; id < s.experts; ++id) {
        auto &r = residents[id];
        r.key = {0, layer, id};
        r.last_use = cache_.find(r.key) != cache::kNoSlot;
        r.late = early_reads.order(id);
    }
    if (experts_ahead) {
        pf::schedule(s, layer, 1, routes, residents, s.experts,
                     [&](const pf::Group *groups, size_t count, const pf::Pair *pairs) { overlap(groups, count, pairs); });
        return;
    }
    // The scratch table has one entry per expert, so the pipeline can see
    // the entire sorted union in one callback. Both real leases together
    // must fit the caller's pool, and each must fit one acquisition.
    const size_t width = lease_width();
    const auto run = [&](const pf::Group *groups, size_t count, const pf::Pair *pairs) {
        acquire(groups, std::min(width, count), d.lease_);
        for (size_t first = 0; first < count; first += width) {
            const auto n = std::min(width, count - first);
            lease(groups + first, n, pairs, std::min(width, count - first - n));
        }
    };
    pf::schedule(s, layer, 1, routes, residents, pipeline ? s.experts : width, run);
}

bool LayerPrefill::encode_reduce(CommandBatch &batch, uint32_t first, uint32_t end, ComputeError &err) {
    STBL_PREFILL_OBSERVE(trace->mark(batch, "reduce"));
    for (uint32_t i = first; i < end; ++i) {
        WeightedSumView sum;
        sum.dim = s.hidden;
        sum.count = s.top_k;
        std::copy_n(routes[i].weights, s.top_k, sum.weights);
        sum.input_stride_elems = storage.rank_stride / 2;
        sum.inputs_bf16 = span.slice(ranks + uint64_t{i} * s.top_k * storage.rank_stride + storage.down_offset,
                                     (s.top_k - 1) * storage.rank_stride + vec);
        // Every expert has consumed x, so its row can hold the routed sum.
        sum.sum_bf16 = span.slice(x + i * vec, vec);
        if (!d.disp_.encode_weighted_sum(batch, sum, {&span, &span, nullptr, nullptr}, err)) return false;
    }
    // All sums are independent. Group the dependent combines after them
    // so the concurrent encoder only needs one inter-stage barrier.
    for (uint32_t i = first; i < end; ++i) {
        CombineView mix;
        mix.dim = s.hidden;
        mix.gate_bf16 = span.slice(gate + i * kSharedGateRows * 2ull, 2);
        mix.shared_bf16 = span.slice(shared + i * vec, vec);
        mix.routed_bf16 = span.slice(x + i * vec, vec);
        mix.out_bf16 = span.slice(out + i * vec, vec);
        if (!d.disp_.encode_combine(batch, mix, {&span, &span, &span, &span, nullptr, nullptr}, err)) return false;
    }
    return true;
}

void LayerPrefill::reduce(uint32_t first, uint32_t end) {
    submit([&](CommandBatch &batch, ComputeError &err) { return encode_reduce(batch, first, end, err); });
}

// Rows are reduced in ascending order here as well, since the outputs of the last ones can share memory with the
// ranks of the first ones.
void LayerPrefill::reduce_ahead(uint32_t count) {
    for (uint32_t start = 0; start < count; start += kBatchReduceRows) {
        settle(flights[turn]);
        commit_ahead([&](CommandBatch &batch, ComputeError &err) {
            const uint32_t stop = std::min(start + kBatchReduceRows, count);
            for (uint32_t first = start; first < stop; first += kPrefillReduceRows)
                if (!encode_reduce(batch, first, std::min(first + kPrefillReduceRows, stop), err)) return false;
            return true;
        });
    }
}

int LayerPrefill::head(const int *tokens, uint32_t count, bool final_span, bool bounded) {
    const uint64_t base = d.position_;
    int next = -1;
    // Flush one tile at a time. Each successor must see exactly the prefix
    // ending at that tile.
    if (d.mtp_) d.history_.resize(base);
    for (uint32_t first = 0; first < count; first += kForwardWidth) {
        d.position_ = base + first;
        d.columns_ = std::min(kForwardWidth, count - first);
        restore(layer - 1, first);
        const bool final_tile = final_span && first + d.columns_ == count;
        const bool defer = bounded && !final_tile;
        // Keep the final streams for every MTP flush. Only a proven finite,
        // unobserved vocabulary projection can be omitted.
        submit([&](CommandBatch &batch, ComputeError &err) { return d.encode_head(batch, err, !defer); });
        const bool skip = defer && d.bounded_head_input(d.columns_);
        if (defer && !skip)
            submit([&](CommandBatch &batch, ComputeError &err) { return d.project_head(batch, err); });
        stats.head_skipped |= skip;
        const auto start = Clock::now();
        const auto *last = d.logits() + size_t{d.columns_ - 1} * s.vocab;
        if (!skip) {
            for (auto p = d.logits(); p < last + s.vocab; ++p)
                if ((*p & 0x7f80u) == 0x7f80u) throw std::runtime_error("nonfinite prompt logit");
        }
        if (final_tile) {
            float best = 0;
            for (uint32_t i = 0; i < s.vocab; ++i) {
                const uint32_t bits = uint32_t{last[i]} << 16;
                float value;
                std::memcpy(&value, &bits, sizeof value);
                if (next < 0 || value > best) {
                    next = static_cast<int>(i);
                    best = value;
                }
            }
            std::memmove(d.logits_.contents(), last, size_t{s.vocab} * 2);
            STBL_PREFILL_OBSERVE(trace->copies += size_t{s.vocab} * 2);
        }
        stats.head_us += elapsed(start);
        d.position_ += d.columns_;
        if (d.mtp_) {
            d.history_.insert(d.history_.end(), tokens + first, tokens + first + d.columns_);
            const auto *h = reinterpret_cast<const uint16_t *>(work(d.layout_.final_h));
            d.mtp_->flush(d.history_, h, d.columns_);
        }
    }
    return next;
}

bool LayerPrefill::run(const int *tokens, uint32_t count, uint64_t budget, int &next) {
    if (d.failed_) throw std::runtime_error("the decoder failed on an earlier token and takes no more");
    if (d.mtp_ && d.mtp_->failed()) throw std::runtime_error("MTP failed on an earlier draft and the decoder takes no more");
    if (!tokens || !count || count > INT32_MAX || count > d.config_.context - d.position_)
        throw std::invalid_argument("invalid layer prefill span");
    for (uint32_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || uint32_t(tokens[i]) >= s.vocab) throw std::invalid_argument("token out of range");
    try {
        if (!reserve(count, budget)) return false;
    } catch (const std::bad_alloc &) {
        return false;
    }
    const auto original = d.position_;
    const auto start = Clock::now();
    stats = {};
    stats.position = original;
    stats.span_capacity = capacity;
    stats.span_bytes = span.bytes();
    try {
        // From this point state can advance independently at each layer.
        // Any failure requires recovery, even if no logits have been returned.
        if (!d.commit(why)) throw std::runtime_error(why);
        d.token_start_ = start;
        const bool bounded = count >= 64 && d.bounded_head();
        if (!embeddings.tickets.empty()) {
            text = d.history_;
            text.insert(text.end(), tokens, tokens + count);
            read_ahead(original, std::min(capacity, count));
        }
        while (count) {
            const auto base = origin = d.position_;
            const auto n = std::min(capacity, count);
            routes.resize(n);
            d.history_.insert(d.history_.end(), tokens, tokens + n);
            for (layer = 0; layer < d.layers_; ++layer) {
                // Before the tiles, which may already read experts of the layer.
                const auto read_before = d.config_.kv_trace ? cache_.stats().read_bytes : 0;
                if (ahead) dense_ahead(n);
                else for (uint32_t first = 0; first < n; first += kForwardWidth) {
                    d.position_ = base + first;
                    d.columns_ = std::min(kForwardWidth, n - first);
                    dense(first);
                }
                // Both tables of rows are free again, and the next span needs them in its first layers.
                if (layer == s.ple_layer && count > n && !embeddings.tickets.empty())
                    read_ahead(base + n, std::min(capacity, count - n));
                d.position_ = base;
                experts();
                if (d.config_.kv_trace)
                    d.config_.kv_trace->experts("layer_prefill_experts", base, read_before, cache_.stats().read_bytes);
                // Reduction reads only span storage, independent of tile state.
                if (!ahead) {
                    for (uint32_t first = 0; first < n; first += kPrefillReduceRows)
                        reduce(first, std::min(first + kPrefillReduceRows, n));
                } else if (layer + 1 == d.layers_) {
                    reduce_ahead(n);
                }
            }
            settle();
            d.position_ = base;
            const auto prediction = head(tokens, n, count == n, bounded);
            if (d.config_.kv_trace) d.config_.kv_trace->event("commit", d.position_, n);
            ++stats.prefill_spans;
            if (count == n) next = prediction;
            tokens += n;
            count -= n;
        }
        d.columns_ = 0;
        if (retention) {
            const auto before = Clock::now();
            stats.handoff_gaps = retention->restore(cache_);
            stats.retention_slots = retention->slots();
            stats.lookup_us += elapsed(before);
        }
        if (d.mtp_) d.mtp_->discard_flush_time();  // part of the prompt, not of the first draft
        stats.wall_us = elapsed(start);
        return true;
    } catch (const std::exception &e) {
        abort_pass(original, e.what());
    } catch (...) {
        abort_pass(original, "unknown exception during layer prefill");
    }
}

void LayerPrefill::abort_pass(uint64_t original, const char *message) {
    // Batches behind the one that failed still use the span, and reads for later tiles the work buffer.
    for (auto &flight : flights) {
        if (!flight.batch.in_flight()) continue;
        GemvTiming timing;
        ComputeError ignored;
        try {
            d.disp_.wait(flight.batch, timing, ignored);
        } catch (...) {
        }
        d.uncertain_ |= flight.batch.in_flight();
    }
    for (const TokenRows *rows : {&embeddings, &ngrams})
        for (const uint64_t ticket : rows->tickets)
            if (ticket) d.abandon_rows(ticket);
    // submit() settles the exposed lease even when a wait throws. Keep the
    // command's other destination alive before formatting any diagnostic.
    if (d.uncertain_) d.uncertain_prefill_ = std::move(span);
    // fail() names the position where the pass stopped, so rewind on the way
    // out. That also covers running out of memory for the message.
    struct Rewind {
        Qwen4Decoder &d;
        const uint64_t position;
        ~Rewind() {
            d.position_ = position;
            d.history_.resize(position);
        }
    } rewind{d, original};
    const bool settled = d.failed_;
    if (!settled) d.fail(layer, "layer prefill", message, why);
    throw std::runtime_error(settled ? message : why.c_str());
}

bool layer_prefill(Qwen4Decoder &decoder, const int *tokens, uint32_t count, uint64_t budget,
                   int &next, DecodeTokenReport &report, uint32_t pool_slots) {
    return LayerPrefill(decoder, report, pool_slots).run(tokens, count, budget, next);
}

}  // namespace stbl::models::qwen4_moe::metal
