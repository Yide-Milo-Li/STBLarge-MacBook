#include "models/qwen4_moe/metal/layer_prefill.h"

#include <algorithm>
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
    return limit && context > kForwardWidth ? plan_span(s, routed, context, limit, balance).max_bytes : 0;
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
    for (const char *name : {"STBL_METAL_LAYER_PREFILL", "STBL_METAL_PREFILL_PIPELINE", "STBL_METAL_PREFILL_RETAIN", "STBL_METAL_PREFILL_BATCH_SWIGLU"}) {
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
          vec(uint64_t{s.hidden} * 2), streams(vec * s.streams), inj(uint64_t{s.streams} * 2) {}

    bool run(const int *tokens, uint32_t count, uint64_t budget, int &next);

private:
    Qwen4Decoder &d;
    const ModelShape &s;
    cache::ExpertCache &cache_;
    DecodeTokenReport &stats;
    const uint32_t pool;
    const bool pipeline;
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
    std::vector<uint32_t> lost;
    std::string why;

    // Between two layers no expert is leased, so the cache may gain slots or give some up.
    void safe_point() {
        if (!d.stream_.elastic()) return;
        lost.clear();
        d.stream_.safe_point(lost);
        if (retention) retention->dropped(lost);
    }
    uint8_t *work(uint64_t at) { return static_cast<uint8_t *>(d.work_.contents()) + at; }
    uint8_t *data(uint64_t at) { return static_cast<uint8_t *>(span.contents()) + at; }
    bool reserve(uint32_t count, uint64_t budget);
    void submit(const Qwen4Decoder::Encode &encode, bool leased = false, uint8_t part = 0);
    void rows();
    void restore(uint32_t previous, uint32_t first);
    void dense(uint32_t first);
    void experts();
    bool acquire(const pf::Group *groups, size_t n, cache::RouteLease &lease, bool optional = false);
    uint32_t lease_width() const { return group_width(cache_.config(), pool, pipeline); }
    void lease(const pf::Group *groups, size_t n, const pf::Pair *pairs, size_t next);
    [[noreturn]] void abort_pass(uint64_t original, const char *message);
    bool prepare(PrefillJob &job, ComputeError &err);
    bool encode_jobs(CommandBatch &batch, size_t count, ComputeError &err);
    void reduce(uint32_t first, uint32_t end);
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
        const auto cfg = cache_.config_now();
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
    // submit() waits before reuse. Keeping scratch in the same allocation
    // also retains it with the ranks if completion becomes uncertain.
    workspace = bytes;
    bytes += storage.workspace_bytes;
    if (!d.disp_.alloc_shared(bytes, span, err)) return false;
    routes.reserve(capacity);
    residents.resize(s.experts);
    jobs.resize(size_t{kForwardWidth} * s.top_k);
    d.history_.reserve(d.position_ + count);
    d.late_rows_.reserve(1);
    return true;
}

void LayerPrefill::submit(const Qwen4Decoder::Encode &encode, bool leased, uint8_t part) {
    // The API uses aggregate times only. Bound the trace even on long prompts.
    stats.batch_times.clear();
    if (leased) d.lease_read_ = false;
    if (!d.submit(layer + leased, part, leased, encode, stats, why)) throw std::runtime_error(why);
}

void LayerPrefill::rows() {
    const bool embed = layer == 0, ple = layer == s.ple_layer;
    if (!embed && !ple) return;
    auto *h = work(d.layout_.layers[0].h);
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
    const auto ticket = d.rows_->submit(reads, n);
    const auto start = Clock::now();
    const auto waited = d.rows_->wait(ticket, d.config_.row_wait_ms, why);
    stats.row_wait_us += elapsed(start);
    if (waited == engine::RowWait::kTimedOut) {
        d.abandon_rows(ticket);
        throw std::runtime_error("rows timed out after " + std::to_string(d.config_.row_wait_ms) + " ms");
    }
    if (waited != engine::RowWait::kReady) throw std::runtime_error("rows: " + why);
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

void LayerPrefill::dense(uint32_t first) {
    rows();
    if (layer) restore(layer - 1, first);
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
        if (!d.encode_entry(layer, batch, err) ||
            !d.encode_attention(layer, true, !split, batch, err, parallel, first != 0)) return false;
        if (split) return true;
        if (!d.encode_exit(layer, false, batch, err)) return false;
        if (s.qsa[layer]) return true;
        GdnView v;
        v.position = d.position_;
        v.state = {&d.state_, d.layout_.state[layer]};
        v.scratch = d.at(a.body);
        STBL_PREFILL_OBSERVE(trace->mark(batch, "fold"));
        return encode_gdn_fold(d.disp_, batch, s, v, width, err);
    }, false, split ? 1 : 0);
    if (parallel && !d.read_parallel_blocks(layer, width, why)) throw std::runtime_error("QSA select: " + why);
    if (split) {
        select();
        submit([&](CommandBatch &batch, ComputeError &err) {
            return d.encode_attention(layer, false, true, batch, err, false, first != 0) &&
                   d.encode_exit(layer, false, batch, err);
        }, false, 2);
    }
    if (s.qsa[layer]) {
        if (d.config_.kv_trace) d.trace_selection("layer_prefill", layer);
        d.commit_kv(layer, d.position_, width);
        fold_qsa_columns(s, d.qsa_view(layer), width);
    }
    if (layer == s.ple_layer) {
        PleView v;
        v.position = d.position_;
        v.ring = {&d.state_, d.layout_.ple_ring};
        v.scratch = d.at(a.ple);
        fold_ple_columns(s, v, width);
    }
    const auto start = Clock::now();
    const auto field = [&](uint64_t offset) { return work(a.shared + width * offset); };
    const auto &m = d.layout_.moe;
    const auto *logits = reinterpret_cast<const uint16_t *>(field(m.logits_bf16));
    ComputeError err;
    for (uint32_t j = 0; j < width; ++j) {
        if (!select_routes(logits + j * s.experts, d.moe_shape().routed, routes[first + j], nullptr, err))
            throw std::runtime_error("route select: " + err.format());
    }
    stats.select_us += elapsed(start);
    STBL_PREFILL_OBSERVE(trace->copies += width * (streams + inj + 2 * vec + kSharedGateRows * 2));
    std::memcpy(data(res + first * streams), work(a.res), width * streams);
    std::memcpy(data(coeff + first * inj), work(a.mlp.inj), width * inj);
    std::memcpy(data(x + first * vec), work(a.mlp.x), width * vec);
    std::memcpy(data(shared + first * vec), field(m.shared_down_bf16), width * vec);
    std::memcpy(data(gate + first * kSharedGateRows * 2ull), field(m.shared_gate_bf16), width * kSharedGateRows * 2);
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
        if (!slot.cached) ++stats.demand_misses;
        else if (slot.prefetched) ++stats.prefetch_hits;
        else ++stats.hits;
    }
    stats.lookup_us += elapsed(start);
    return ok;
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
        submit([&](CommandBatch &batch, ComputeError &err) {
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
        }, true);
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

void LayerPrefill::experts() {
    STBL_PREFILL_OBSERVE(trace->routes(layer, routes.data(), routes.size(), s.experts));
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

void LayerPrefill::reduce(uint32_t first, uint32_t end) {
    submit([&](CommandBatch &batch, ComputeError &err) {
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
    });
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
        while (count) {
            const auto base = d.position_;
            const auto n = std::min(capacity, count);
            routes.resize(n);
            d.history_.insert(d.history_.end(), tokens, tokens + n);
            for (layer = 0; layer < d.layers_; ++layer) {
                safe_point();
                for (uint32_t first = 0; first < n; first += kForwardWidth) {
                    d.position_ = base + first;
                    d.columns_ = std::min(kForwardWidth, n - first);
                    dense(first);
                }
                d.position_ = base;
                const auto read_before = d.config_.kv_trace ? cache_.stats().read_bytes : 0;
                experts();
                if (d.config_.kv_trace)
                    d.config_.kv_trace->experts("layer_prefill_experts", base, read_before, cache_.stats().read_bytes);
                // Reduction reads only span storage, independent of tile state.
                for (uint32_t first = 0; first < n; first += kPrefillReduceRows)
                    reduce(first, std::min(first + kPrefillReduceRows, n));
            }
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
