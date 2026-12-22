#include "models/qwen4_moe/metal/moe_replay.h"

#include <string.h>

#include <algorithm>
#include <chrono>
#include <utility>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/route_select.h"

namespace stbl::models::qwen4_moe::metal {

namespace {

using namespace stbl::metal::compute;
namespace cache = stbl::metal::cache;
using Clock = std::chrono::steady_clock;

double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

uint64_t align16(uint64_t n) {
    return (n + 15ull) & ~15ull;
}

bool refuse(std::string &error, const std::string &why) {
    error = why;
    return false;
}

}  // namespace

bool MoeReplay::open(const Dispatcher &dispatcher,
                     const stbl::metal::weights::WeightStore &store,
                     ExpertStream &stream,
                     const MoeReplayConfig &config,
                     std::unique_ptr<MoeReplay> &out,
                     std::string &error) {
    out.reset();
    error.clear();
    const RoutedShape &want = config.shape.routed, &have = stream.config().shape;
    if (want.hidden != have.hidden || want.inter != have.inter || want.num_experts != have.num_experts ||
        want.top_k != have.top_k) {
        return refuse(error, "the replay's routed shape is not the stream's");
    }
    std::unique_ptr<MoeReplay> r(new MoeReplay(dispatcher, stream));
    r->config_ = config;
    r->layers_ = stream.catalog().layers();
    if (r->layers_ == 0) return refuse(error, "the store has no main layer");

    if (!config.trace_window || config.trace_window > r->layers_ || config.trace_window > stream.config().pinned_routes) {
        return refuse(error, "trace window must fit the layer count and the stream's pinned route sets");
    }
    if (config.batch_ranks && !dispatcher.has_resident_kernels()) {
        return refuse(error, "batched ranks require throughput.metal");
    }
    if (!config.layers_per_batch || config.layers_per_batch > config.trace_window) {
        return refuse(error, "layers per batch must be positive and fit the trace window");
    }
    if (config.trace_window > 1 && config.prefetch != cache::PrefetchMode::kNone) {
        return refuse(error, "a multi-layer trace window requires prefetch none");
    }

    ComputeError cerr;
    LayerResidentOffsets resident;
    if (!moe_sublayer_layout(config.shape, kMoeTraceNone, r->layout_, cerr) ||
        !layer_resident_offsets(config.shape, resident, cerr)) {
        return refuse(error, cerr.format());
    }
    const uint64_t layers = r->layers_;
    const uint64_t resident_stride = align16(resident.total_bytes);
    r->vector_bytes_ = align16(static_cast<uint64_t>(want.hidden) * 2ull);
    r->scratch_stride_ = align16(r->layout_.total_bytes);
    if (!dispatcher.alloc_shared(layers * resident_stride, r->residents_, cerr) ||
        !dispatcher.alloc_shared(layers * r->vector_bytes_, r->inputs_, cerr) ||
        !dispatcher.alloc_shared(layers * r->scratch_stride_, r->scratch_, cerr) ||
        !dispatcher.alloc_shared(layers * r->vector_bytes_, r->outputs_, cerr)) {
        return refuse(error, "the replay's buffers: " + cerr.format());
    }

    r->routers_.resize(r->layers_);
    r->shareds_.resize(r->layers_);
    uint8_t *staged = static_cast<uint8_t *>(r->residents_.contents());
    uint8_t *inputs = static_cast<uint8_t *>(r->inputs_.contents());
    for (uint32_t layer = 0; layer < r->layers_; ++layer) {
        LayerResidents residents;
        const uint64_t at = layer * resident_stride;
        if (!load_layer_residents(store, layer, config.shape, residents, cerr) ||
            !copy_layer_residents(residents, config.shape, staged + at, resident_stride, cerr) ||
            !describe_layer_residents(r->residents_, at, config.shape, r->routers_[layer], r->shareds_[layer], cerr)) {
            return refuse(error, "the residents of layer " + std::to_string(layer) + ": " + cerr.format());
        }
        const std::vector<uint16_t> x =
            make_dense_bf16_vec(static_cast<size_t>(want.hidden), config.input_seed + layer, config.input_scale);
        memcpy(inputs + layer * r->vector_bytes_, x.data(), x.size() * 2);
    }
    out = std::move(r);
    return true;
}

bool MoeReplay::accepts(const cache::RouteTrace &trace, std::string &error) const {
    const cache::RouteTraceHeader &h = trace.header;
    const RoutedShape &shape = config_.shape.routed;
    if (h.layers != layers_ || h.experts != shape.num_experts || h.top_k != shape.top_k) {
        return refuse(error, "the trace is of " + std::to_string(h.layers) + " layers, " + std::to_string(h.experts) +
                                 " experts and top " + std::to_string(h.top_k) + ", the replay of " + std::to_string(layers_) +
                                 ", " + std::to_string(shape.num_experts) + " and " + std::to_string(shape.top_k));
    }
    switch (config_.prefetch) {
    case cache::PrefetchMode::kNone:
    case cache::PrefetchMode::kOracle:
    case cache::PrefetchMode::kPrevious:
        break;
    case cache::PrefetchMode::kLookahead:
        if (!h.has_lookahead(1)) return refuse(error, "the lookahead prefetch needs L + 1 look-ahead scores, which the trace does not hold");
        if (config_.prefetch_n == 0 || config_.prefetch_n > h.experts) {
            return refuse(error, "the lookahead prefetch takes 1.." + std::to_string(h.experts) + " guesses, not " +
                                     std::to_string(config_.prefetch_n));
        }
        break;
    default:
        return refuse(error, "unknown prefetch mode");
    }
    const uint32_t round = cache::prefetch_round(config_.prefetch, config_.prefetch_n, h.top_k);
    if (stream_.cache().config().prefetch_round < round) {
        return refuse(error, "a " + std::string(cache::prefetch_name(config_.prefetch)) + " prefetch hints up to " +
                                 std::to_string(round) + " keys, the stream's prefetch round holds " +
                                 std::to_string(stream_.cache().config().prefetch_round));
    }
    return true;
}

BufferSlice MoeReplay::input_slice(uint32_t layer) const {
    return inputs_.slice(layer * vector_bytes_, static_cast<uint64_t>(config_.shape.routed.hidden) * 2ull);
}

BufferSlice MoeReplay::scratch_slice(uint32_t layer) const {
    return scratch_.slice(layer * scratch_stride_, layout_.total_bytes);
}

BufferSlice MoeReplay::output_slice(uint32_t layer) const {
    return outputs_.slice(layer * vector_bytes_, static_cast<uint64_t>(config_.shape.routed.hidden) * 2ull);
}

void MoeReplay::poison(uint8_t byte) {
    memset(scratch_.contents(), byte, static_cast<size_t>(scratch_.bytes()));
    memset(outputs_.contents(), byte, static_cast<size_t>(outputs_.bytes()));
}

bool MoeReplay::encode_head(uint32_t layer, CommandBatch &batch, ComputeError &err) const {
    RouterRequest router;
    router.shape = config_.shape;
    router.router = &routers_[layer];
    router.input = &inputs_;
    router.input_slice = input_slice(layer);
    router.scratch = &scratch_;
    router.scratch_slice = scratch_slice(layer);
    RouterPlan router_plan;
    if (!encode_router(disp_, batch, router, router_plan, err)) return false;

    // Grouped layers run shared and routed projections together in the body.
    if (config_.layers_per_batch > 1) return true;
    MoeSublayerRequest req;
    req.shape = config_.shape;
    req.parts = kMoePartShared;
    req.shared = &shareds_[layer];
    req.router = &routers_[layer];
    req.input = &inputs_;
    req.input_slice = input_slice(layer);
    req.scratch = &scratch_;
    req.scratch_slice = scratch_slice(layer);
    MoeSublayerPlan plan;
    return encode_moe_sublayer(disp_, batch, req, plan, err);
}

bool MoeReplay::encode_body(const cache::RouteTrace &trace, uint64_t record, uint32_t layer,
                            const std::vector<ReadyExpertSlot> &slots, CommandBatch &batch, ComputeError &err) const {
    const uint32_t top_k = config_.shape.routed.top_k;
    MoeSublayerRequest req;
    req.shape = config_.shape;
    req.parts = config_.layers_per_batch > 1 ? kMoePartsAll : kMoePartRouted | kMoePartCombine;
    const uint16_t *route = trace.route(record, layer);
    for (uint32_t rank = 0; rank < top_k; ++rank) {
        req.expert_ids[rank] = route[rank];
        req.weights[rank] = config_.rank_weights[rank];
    }
    req.slots = slots.data();
    req.slot_count = slots.size();
    req.gate_up_variant = config_.gate_up_variant;
    req.down_variant = config_.down_variant;
    req.batch_ranks = config_.batch_ranks;
    req.shared = &shareds_[layer];
    req.router = &routers_[layer];
    req.input = &inputs_;
    req.input_slice = input_slice(layer);
    req.scratch = &scratch_;
    req.scratch_slice = scratch_slice(layer);
    req.output = &outputs_;
    req.output_slice = output_slice(layer);
    MoeSublayerPlan plan;
    return encode_moe_sublayer(disp_, batch, req, plan, err);
}

bool MoeReplay::run_token(const cache::RouteTrace &trace, uint64_t record, MoeTokenReport &report, std::string &error) {
    report = MoeTokenReport{};
    report.record = record;
    if (failed_) return refuse(error, "the replay failed on an earlier token and takes no more");
    if (record >= trace.records()) {
        return refuse(error, "record " + std::to_string(record) + " is past the trace's " + std::to_string(trace.records()));
    }
    const RoutedShape &shape = config_.shape.routed;
    const uint32_t top_k = shape.top_k;
    cache::ExpertCache &slots_cache = stream_.cache();

    const Clock::time_point token_start = Clock::now();
    const uint32_t window = config_.trace_window;
    std::vector<cache::RouteLease> leases(window);
    const uint32_t width = config_.layers_per_batch;
    const bool grouped = width > 1;
    std::vector<std::vector<ReadyExpertSlot>> slots(width);
    const auto fail = [&](uint32_t layer, const char *stage, const std::string &why, uint32_t uncertain = 0) {
        // Only the batch that failed to report completion may still read slots.
        // Later leases can include reads still in flight. Drop their waiters too.
        for (uint32_t i = 0; i < window; ++i) {
            if (leases[i].empty()) continue;
            const uint32_t distance = (i + window - layer % window) % window;
            if (distance < uncertain) slots_cache.quarantine(leases[i]);
            else slots_cache.release(leases[i]);
        }
        // No later acquire of this replay retires its guesses, and the stream outlives it.
        slots_cache.drop_prefetch();
        failed_ = true;
        error = "token at position " + std::to_string(trace.position(record)) + " (record " + std::to_string(record) +
                "), layer " + std::to_string(layer) + ", stage " + stage + ": " + why;
        return false;
    };

    const auto acquire = [&](uint32_t layer) {
        cache::ExpertKey keys[kMaxRoutedExperts];
        const uint16_t *route = trace.route(record, layer);
        for (uint32_t rank = 0; rank < top_k; ++rank) keys[rank] = cache::ExpertKey{0, layer, route[rank]};
        std::string why;
        if (!slots_cache.acquire(keys, top_k, leases[layer % window], why)) return fail(layer, "acquire", why);
        return true;
    };
    // An offline trace exposes future routes. Charge priming to this token,
    // including layer zero, and never issue work for the next token.
    if (window > 1) {
        const auto start = Clock::now();
        for (uint32_t layer = 0; layer < window; ++layer)
            if (!acquire(layer)) return false;
        report.lookup_us += us_since(start);
    }
    const auto prepare = [&](uint32_t b) {
        auto t0 = Clock::now();
        auto &lease = leases[b % window];
        std::string why;
        bool stalled = false;
        for (const cache::LeasedSlot &s : lease.slots()) {
            if (!s.cached) ++report.demand_misses;
            else if (s.prefetched) ++report.prefetch_hits;
            else ++report.hits;
            if (s.ready) continue;
            stalled = true;
            if (s.cached) ++(s.prefetched ? report.late_prefetch_hits : report.late_hits);
        }
        if (stalled) ++report.stalled_layers;
        const std::vector<uint32_t> guess = cache::prefetch_guess(trace, config_.prefetch, config_.prefetch_n, record, b);
        if (!guess.empty()) {
            std::vector<cache::ExpertKey> hints;
            hints.reserve(guess.size());
            for (uint32_t expert : guess) hints.push_back(cache::ExpertKey{0, b + 1, expert});
            if (!slots_cache.prefetch(hints.data(), static_cast<uint32_t>(hints.size()), why)) {
                return fail(b, "prefetch", why);
            }
            report.prefetch_guesses += static_cast<uint32_t>(hints.size());
            if (config_.settle_prefetch) slots_cache.drain();
        }
        report.lookup_us += us_since(t0);

        t0 = Clock::now();
        const cache::WaitResult waited = slots_cache.wait(lease, config_.slot_wait_ms, why);
        report.read_wait_us += us_since(t0);
        if (waited != cache::WaitResult::kReady) {
            return fail(b, "load", waited == cache::WaitResult::kTimedOut ? "timed out: " + why : why);
        }
        return true;
    };

    // In the normal schedule batch zero has just a head. The next batches
    // have one body and (except the last) the head of the following layer.
    // In the grouped schedule both ranges cover the same complete layers.
    // Put any short group first to start the GPU while later slots load.
    uint32_t first = 0;
    const uint32_t batches = batches_per_token();
    for (uint32_t index = 0; index < batches; ++index) {
        const uint32_t end = grouped ? layers_ - (batches - index - 1) * width : index;
        const uint32_t head = grouped ? first : index;
        const uint32_t head_end = grouped ? end : std::min(index + 1, layers_);
        CommandBatch batch;
        ComputeError cerr;
        for (uint32_t attempt = 0;; ++attempt) {
            auto start = Clock::now();
            if (!disp_.begin_batch(batch, cerr)) return fail(first, "encode", cerr.format());
            report.encode_us += us_since(start);
            for (uint32_t layer = first; layer < end; ++layer) {
                if (!attempt && !prepare(layer)) return false;
                start = Clock::now();
                auto &ready = slots[layer - first];
                std::string why;
                if (!stream_.ready_slots(leases[layer % window], ready, why)) return fail(layer, "slots", why);
                if ((grouped && !encode_head(layer, batch, cerr)) ||
                    !encode_body(trace, record, layer, ready, batch, cerr)) {
                    return fail(layer, "encode", cerr.format());
                }
                report.encode_us += us_since(start);
            }
            if (!grouped && head < head_end) {
                start = Clock::now();
                if (!encode_head(head, batch, cerr)) return fail(head, "encode", cerr.format());
                report.encode_us += us_since(start);
            }
            if (hook_) {
                for (uint32_t layer = first; layer < end; ++layer)
                    hook_(record, layer, attempt, slots[layer - first]);
            }
            if (disp_.commit(batch, cerr)) break;
            // A replaced binding invalidates the entire submission. Recheck
            // every pinned layer on retry without repeating cache lookups.
            if (cerr.field != "f11_binding" || attempt != 0 || first == end) return fail(first, "commit", cerr.format());
            ++report.rebuilt_batches;
        }
        GemvTiming timing;
        if (!disp_.wait(batch, timing, cerr)) return fail(first, "wait", cerr.format(), end - first);
        ++report.batches;
        report.dispatches += timing.dispatches;
        report.gpu_us += timing.gpu_seconds * 1e6;
        report.batch_us += timing.wall_seconds * 1e6;

        auto start = Clock::now();
        for (uint32_t layer = first; layer < end; ++layer) slots_cache.release(leases[layer % window]);
        report.lookup_us += us_since(start);
        start = Clock::now();
        for (uint32_t layer = head; layer < head_end; ++layer) {
            const uint16_t *logits = reinterpret_cast<const uint16_t *>(
                static_cast<const uint8_t *>(scratch_.contents()) + layer * scratch_stride_ + layout_.logits_bf16);
            RouteSelection discarded;
            if (!select_routes(logits, shape, discarded, nullptr, cerr)) return fail(layer, "select", cerr.format());
        }
        report.select_us += us_since(start);

        start = Clock::now();
        if (window == 1) {
            if (head < head_end && !acquire(head)) return false;
        } else {
            for (uint32_t layer = first; layer < end && layer + window < layers_; ++layer)
                if (!acquire(layer + window)) return false;
        }
        report.lookup_us += us_since(start);
        first = end;
    }
    report.wall_us = us_since(token_start);
    if (report.dispatches != dispatches_per_token()) {
        failed_ = true;
        return refuse(error, "token at position " + std::to_string(trace.position(record)) + " ran " +
                                 std::to_string(report.dispatches) + " dispatches, not " +
                                 std::to_string(dispatches_per_token()));
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
