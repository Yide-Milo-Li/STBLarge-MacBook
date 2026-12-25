// GNU ld redirects calls between fixture objects only in the diagnostic DSO.
// The ABI driver runs one model on one thread. Readers never write this log.
#if !defined(__linux__) || !defined(STBL_DECODE_FIXTURE)
#error "mtp_cache_probe requires the Linux CPU fixture"
#endif

#include <sstream>

#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "mtp_cache_symbols.h"

namespace {

using namespace stbl::metal::cache;
using namespace stbl::models::qwen4_moe::metal;
using stbl::metal::compute::ComputeError;
using stbl::metal::engine::VerifyPrice;
using Predictions = std::vector<reference::DraftPrediction>;

thread_local std::ostringstream log_rows;
thread_local size_t sequence = 0;
thread_local ExpertCache *observed = nullptr;

template <typename T>
void write_value(T n) { log_rows << n; }

template <typename T>
void write_value(const std::vector<T> &v) {
    log_rows << '[';
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) log_rows << ',';
        write_value(v[i]);
    }
    log_rows << ']';
}

template <typename... Values>
void event(const char *kind, const Values &...values) {
    log_rows << '[' << ++sequence << ",\"" << kind << '"';
    ((log_rows << ',', write_value(values)), ...);
    log_rows << "]\n";
}

// Sampling after wait avoids interpreting a reader's transient waiter as a
// lost pin. In this sequential fixture every other slot must be idle.
void pins(const char *kind, ExpertCache &cache, const RouteLease &lease) {
    std::vector<std::vector<uint64_t>> live;
    for (uint32_t i = 0; i < cache.config().capacity; ++i) {
        const auto s = cache.slot(i);
        if (s.waiters || s.holds || (s.state != SlotState::kReady && s.state != SlotState::kFree))
            event("busy", i);
        if (s.pins) live.push_back({i, s.generation, s.key, s.pins});
    }
    std::vector<uint64_t> keys(cache.config().capacity);
    keys.resize(cache.manifest(keys.data(), keys.size()));
    event(kind, lease.slots().size(), live, keys);
}

// The returned main columns preserve rank order even when two permutations
// of a later row introduce no new keys into the first-use union.
void result_columns(const Qwen4Decoder &model, const int32_t *next, uint32_t width) {
    std::vector<std::vector<uint32_t>> columns(width);
    for (uint32_t j = 0; j < width; ++j) {
        for (uint32_t i = 0; i < model.shape().qsa.size(); ++i) {
            const auto &r = model.routes(i, j);
            columns[j].insert(columns[j].end(), r.expert_ids, r.expert_ids + r.top_k);
        }
    }
    event("next", model.position(), std::vector<int32_t>(next, next + width), columns);
}

}  // namespace

// Drain at each ABI return, including open and close. Sequence numbers span
// drains, so moving a lease between two calls cannot preserve its offsets.
extern "C" const char *mtp_cache_events() noexcept {
    try {
        static thread_local std::string rows;
        if (!log_rows) return nullptr;
        rows = log_rows.str();
        log_rows.str("");
        return rows.c_str();
    } catch (...) {
        return nullptr;
    }
}

// The Itanium ABI passes 'this' first for these non-virtual methods. Both
// declarations share one signature, including the vector return from draft.
#define INTERCEPT(method, result, ...)                                                  \
    result original_##method(__VA_ARGS__) asm("__real_" TARGET_##method);               \
    result observe_##method(__VA_ARGS__) asm("__wrap_" TARGET_##method);                \
    result observe_##method(__VA_ARGS__)

INTERCEPT(select_routes, bool, const uint16_t *logits, const RoutedShape &shape, RouteSelection &out,
          float *scores, ComputeError &err) {
    if (!original_select_routes(logits, shape, out, scores, err)) return false;
    event("route", std::vector<uint32_t>(out.expert_ids, out.expert_ids + out.top_k));
    return true;
}

INTERCEPT(acquire, bool, ExpertCache *cache, const ExpertKey *keys, uint32_t n, RouteLease &lease,
          std::string &error) {
    if (!observed) {
        observed = cache;
        const auto &c = cache->config();
        event("cache", c.capacity, c.layers, c.mtp_layers, c.experts, c.top_k, c.pinned_routes, c.mtp_pins,
              c.prefetch_round, c.readers, c.verify_crc, c.parallel_crc);
    }
    if (cache != observed) event("other_cache");
    std::vector<uint32_t> victims;
    // ExpertCache records actual replacements, including their order inside
    // the lease. Never leave the cache pointing at a dead vector on failure.
    struct Detach {
        ExpertCache *cache;
        ~Detach() { cache->set_eviction_log(nullptr); }
    } detach{cache};
    cache->set_eviction_log(&victims);
    if (!original_acquire(cache, keys, n, lease, error)) {
        event("failed_acquire");
        return false;
    }
    std::vector<std::vector<uint64_t>> slots;
    for (const auto &s : lease.slots())
        slots.push_back({s.key.group, s.key.layer, s.key.expert, s.slot, s.generation, s.cached, s.prefetched});
    event("acquire", slots, victims);
    return true;
}

INTERCEPT(wait, WaitResult, ExpertCache *cache, const RouteLease &lease, int64_t timeout, std::string &error) {
    auto result = original_wait(cache, lease, timeout, error);
    if (result == WaitResult::kReady) pins("ready", *cache, lease);
    else event("failed_wait");
    return result;
}

INTERCEPT(release, void, ExpertCache *cache, RouteLease &lease) {
    original_release(cache, lease);
    pins("release", *cache, lease);
}

INTERCEPT(flush, void, MtpDecoder *mtp, const std::vector<int64_t> &history, const uint16_t *streams, uint32_t n) {
    original_flush(mtp, history, streams, n);
    event("flush", n, history);
}

INTERCEPT(draft, Predictions, MtpDecoder *mtp, const std::vector<int64_t> &history, int token, const VerifyPrice *price) {
    event("draft", history, token, price != nullptr);
    auto result = original_draft(mtp, history, token, price);
    std::vector<int32_t> ids;
    for (const auto &p : result) ids.push_back(p.token);
    event("proposals", ids);
    return result;
}

INTERCEPT(step, bool, Qwen4Decoder *model, int64_t token, int32_t &next, DecodeTokenReport &report, std::string &error) {
    event("step", model->position(), token);
    if (!original_step(model, token, next, report, error)) return false;
    result_columns(*model, &next, 1);
    return true;
}

INTERCEPT(forward, bool, Qwen4Decoder *model, const int64_t *tokens, uint32_t n, int32_t *next,
          DecodeTokenReport &report, std::string &error) {
    event("forward", model->position(), std::vector<int64_t>(tokens, tokens + n));
    if (!original_forward(model, tokens, n, next, report, error)) return false;
    result_columns(*model, next, n);
    return true;
}

INTERCEPT(rollback, bool, Qwen4Decoder *model, uint32_t keep, std::string &error) {
    if (!original_rollback(model, keep, error)) return false;
    event("rollback", keep, model->history());
    return true;
}
