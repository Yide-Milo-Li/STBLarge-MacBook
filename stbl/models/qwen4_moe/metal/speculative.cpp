#include "models/qwen4_moe/metal/speculative.h"

#include <chrono>
#include <cstring>
#include <utility>

#include "models/qwen4_moe/metal/mtp.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

namespace stbl::models::qwen4_moe::metal {
using namespace stbl::metal::compute;
namespace cache = stbl::metal::cache;
namespace engine = stbl::metal::engine;

bool PairVerifier::open(std::string &error) {
    ready = false;
    const auto &s = d.shape();
    if (s.hidden != 2048 || s.streams != 4 || s.vocab != 248320 || d.stream_.config().pinned_routes < 2 ||
        d.disp_.library_sha256(kSpecLibrary).empty() || d.failed_) {
        error = "paired verification needs the Qwen4 decoder, the auxiliary library and two pinned routes";
        return false;
    }
    Error err;
    if (!d.disp_.alloc_shared(d.work_.bytes(), other_work, err) ||
        !d.disp_.alloc_shared(d.logits_.bytes(), other_logits, err) ||
        !d.disp_.alloc_shared(d.state_.bytes(), saved, err)) {
        error = err.format();
        return false;
    }
    other_routes.resize(d.layers_);
    other_entries.resize(d.layers_);
    ready = true;
    return true;
}

// Encoders capture Metal resources and byte ranges immediately. Switch only
// between encodings, never while a submission or a row read is outstanding.
// State stays shared so both positions run in causal order inside each layer.
void PairVerifier::exchange() {
    std::swap(d.work_, other_work);
    std::swap(d.logits_, other_logits);
    std::swap(d.ngram_rows_, other_rows);
    d.routes_.swap(other_routes);
    d.slots_.swap(other_slots);
    d.qsa_entries_.swap(other_entries);
}

const uint16_t *PairVerifier::first_logits() const {
    return accepted ? static_cast<const uint16_t *>(other_logits.contents()) : d.logits();
}

const uint16_t *PairVerifier::first_hidden() const {
    const auto &work = accepted ? other_work : d.work_;
    return static_cast<const uint16_t *>(work.contents()) + d.layout_.final_h / 2;
}

bool PairVerifier::snapshot(Batch &batch, uint64_t offset, uint64_t bytes, Error &err) {
    const KernelBuffer args[] = {kernel_arg({&d.state_, offset}, bytes, false), kernel_arg({&saved, offset}, bytes, true)};
    const uint32_t count = static_cast<uint32_t>(bytes / 16);
    return d.disp_.encode_kernel(batch, kSpecLibrary, "save_state", args, 2, &count, sizeof count,
                                 {(count + 127) / 128, 128}, err);
}

bool PairVerifier::mixer(Batch &batch, Error &err) {
    const auto &a = d.layout_.layers.back();
    const auto &f = d.layout_.final_site;
    HcCombineNormView v{{d.at(a.res), d.at(a.moe_out), d.at(a.mlp.inj), d.at(d.layout_.final_h)},
                        d.mixer_.norm, d.at(f.n), d.at(f.trace)};
    HcMixView mix{d.mixer_.mix, d.at(f.n), d.at(f.mix), d.at(f.x), {}};
    return encode_hc_combine_norm(d.disp_, batch, d.shape(), v, err) &&
           encode_hc_mix(d.disp_, batch, d.shape(), mix, err);
}

bool PairVerifier::verify(int32_t anchor, int32_t proposal, PairResult &out, std::string &error) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    out = {};
    const auto &s = d.shape();
    const uint64_t p = d.position_;
    if (!ready || d.failed_ || d.hook_ || d.guess_ || p + 2 > d.config_.context ||
        qsa_selects(s, p + 1) || uint32_t(anchor) >= s.vocab || uint32_t(proposal) >= s.vocab) {
        error = "invalid token, decoder, hook or pair outside the dense QSA window";
        return false;
    }
    auto &t = out.time;
    t.position = p;
    const auto &layout = d.layout_;
    const auto &disp = d.disp_;
    auto &cache = d.stream_.cache();
    const uint64_t vec = s.hidden * 2;
    cache::RouteLease leases[2];
    auto release = [&](bool uncertain) {
        for (auto &lease : leases) {
            if (lease.empty()) continue;
            if (uncertain) cache.quarantine(lease);
            else cache.release(lease);
        }
    };
    auto fail = [&](uint32_t l, const char *stage, const std::string &why, bool uncertain = false) {
        release(uncertain);
        return d.fail(l, stage, why, error);
    };

    // Never leave the caller's scratch as the destination of a timed-out read.
    d.history_.push_back(anchor);
    d.history_.push_back(proposal);
    engine::RowRead rows[2 * kTokenRows];
    std::string why;
    for (unsigned i = 0; i < 2; ++i) {
        auto *w = static_cast<uint16_t *>((i ? other_work : d.work_).contents());
        if (!plan_token_rows(s, d.sources_, d.history_.data(), p + i, w + layout.layers[0].h / 2,
                             w + layout.layers[s.ple_layer].rows / 2, rows + i * kTokenRows,
                             i ? other_rows : d.ngram_rows_, why)) {
            d.history_.resize(p);
            error = why;
            return false;
        }
    }
    const auto ticket = d.rows_->submit(rows, 2 * kTokenRows);
    auto status = d.rows_->wait(ticket, d.config_.row_wait_ms, why);
    if (status != engine::RowWait::kReady) {
        if (status == engine::RowWait::kTimedOut) d.rows_->wait(ticket, -1, why);
        return fail(0, "rows", why);
    }
    for (unsigned i = 0; i < 2; ++i) {
        auto *e = rows[i * kTokenRows].dst;
        for (unsigned r = 1; r < s.streams; ++r) std::memcpy(e + r * vec, e, vec);
    }
    Error err;
    for (uint32_t l = 0; l <= d.layers_; ++l) {
        const bool head = l == d.layers_;
        for (unsigned attempt = 0;; ++attempt) {
            Batch batch;
            if (!disp.begin_batch(batch, err)) return fail(l, "begin", err.format());
            for (unsigned i = 0; i < 2; ++i) {
                if (i) {
                    exchange();
                    ++d.position_;
                }
                const bool ok = (!l || d.encode_routed(l - 1, batch, err)) &&
                    (head ? mixer(batch, err) :
                     d.encode_entry(l, batch, err) && d.encode_attention(l, true, true, batch, err) &&
                     d.encode_exit(l, batch, err));
                if (i) {
                    --d.position_;
                    exchange();
                }
                if (!ok) return fail(l, "encode", err.format());
                if (!head && !i) {
                    // QSA appends K/V, index keys and pooled groups. Replaying a
                    // rejected position overwrites those rows before any read.
                    if ((!s.qsa[l] && !snapshot(batch, layout.state[l], layout.gdn_state.total_bytes, err)) ||
                        (l == s.ple_layer && !snapshot(batch, layout.ple_ring, ple_ring_bytes(s), err)))
                        return fail(l, "snapshot", err.format());
                }
            }
            if (head) {
                const auto x = layout.final_site.x;
                const KernelBuffer args[] = {
                    kernel_arg(d.head_, s.vocab * vec, false), kernel_arg(d.at(x), vec, false),
                    kernel_arg({&other_work, x}, vec, false), kernel_arg({&d.logits_, 0}, s.vocab * 2, true),
                    kernel_arg({&other_logits, 0}, s.vocab * 2, true)};
                if (!disp.encode_kernel(batch, kSpecLibrary, "verify_head", args, 5, nullptr, 0, {s.vocab / 4, 128}, err))
                    return fail(l, "head", err.format());
            }
            if (!disp.commit(batch, err)) {
                if (!l || attempt || err.field != "f11_binding") return fail(l, "commit", err.format());
                if (!d.stream_.ready_slots(leases[0], d.slots_, why) || !d.stream_.ready_slots(leases[1], other_slots, why))
                    return fail(l, "rebind", why);
                ++t.rebuilt_batches;
                continue;
            }
            GemvTiming timing;
            if (!disp.wait(batch, timing, err)) return fail(l, "wait", err.format(), true);
            t.gpu_us += timing.gpu_seconds * 1e6;
            t.dispatches += timing.dispatches;
            ++t.batches;
            break;
        }
        release(false);
        if (head) break;

        // Start both sets of demand reads before waiting. Common keys reuse
        // the same load and stay pinned until both consumers have completed.
        for (unsigned i = 0; i < 2; ++i) {
            auto &routes = (i ? other_routes : d.routes_)[l];
            const auto *w = static_cast<const uint16_t *>((i ? other_work : d.work_).contents());
            if (!select_routes(w + (layout.layers[l].moe + layout.moe.logits_bf16) / 2, d.moe_shape().routed,
                               routes, nullptr, err)) return fail(l, "select", err.format());
            cache::ExpertKey keys[kMaxRoutedExperts];
            for (uint32_t r = 0; r < s.top_k; ++r) keys[r] = {0, l, routes.expert_ids[r]};
            if (!cache.acquire(keys, s.top_k, leases[i], why)) return fail(l, "acquire", why);
        }
        const auto wait = Clock::now();
        for (unsigned i = 0; i < 2; ++i) {
            if (cache.wait(leases[i], d.config_.slot_wait_ms, why) != cache::WaitResult::kReady ||
                !d.stream_.ready_slots(leases[i], i ? other_slots : d.slots_, why)) return fail(l, "load", why);
        }
        t.read_wait_us += std::chrono::duration<double, std::micro>(Clock::now() - wait).count();
    }
    out.first = reference::greedy_token(d.logits(), s.vocab);
    if (out.first < 0) return fail(d.layers_, "head", "non-finite anchor logits");
    accepted = out.accepted = out.first == proposal && !end_token(proposal);
    if (accepted) {
        exchange();
        out.next = reference::greedy_token(d.logits(), s.vocab);
        if (out.next < 0) return fail(d.layers_, "head", "non-finite accepted logits");
        d.position_ += 2;
    } else {
        const auto restore = [&](uint64_t offset, uint64_t len) {
            std::memcpy(static_cast<uint8_t *>(d.state_.contents()) + offset,
                        static_cast<const uint8_t *>(saved.contents()) + offset, len);
        };
        for (uint32_t l = 0; l < d.layers_; ++l)
            if (!s.qsa[l]) restore(layout.state[l], layout.gdn_state.total_bytes);
        restore(layout.ple_ring, ple_ring_bytes(s));
        d.history_.pop_back();
        ++d.position_;
        out.next = out.first;
    }
    t.wall_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    return true;
}

bool end_token(int32_t token) {
    return token == 248044 || token == 248046;
}

bool greedy_round(Qwen4Decoder &d, PairVerifier *pair, MtpDraft *draft, int32_t anchor,
                  uint64_t remaining, DecodeRound &out, std::string &error) {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    const auto p = d.position();
    if (!p || !remaining || p >= d.config().context || bool(pair) != bool(draft) ||
        (pair && (!pair->bound_to(d) || !draft->bound_to(d))) ||
        uint32_t(anchor) >= d.shape().vocab || end_token(anchor)) {
        error = "greedy round needs a valid anchor, prompt, remaining budget and matching execution mode";
        return false;
    }
    out = {};
    out.anchor = anchor;
    if (!draft || remaining == 1 || p + 2 > d.config().context || qsa_selects(d.shape(), p + 1)) {
        if (!d.step(anchor, out.next, out.target, error)) return false;
        out.first = out.next;
    } else {
        const auto *hidden = static_cast<const uint16_t *>(d.work().contents()) + d.layout().final_h / 2;
        if (!draft->append(p - 1, hidden, anchor, &out.proposal, error)) return false;
        PairResult result;
        if (!pair->verify(anchor, out.proposal, result, error)) return false;
        out.first = result.first;
        out.next = result.next;
        out.accepted = result.accepted;
        out.target = result.time;
        // The next draft must attend to the true intermediate target stream.
        if (result.accepted && !draft->append(p, pair->first_hidden(), result.first, nullptr, error)) return false;
    }
    out.wall_us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    out.draft_us = out.proposal >= 0 ? out.wall_us - out.target.wall_us : 0;
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
