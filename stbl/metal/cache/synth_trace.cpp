#include "synth_trace.h"

#include <stdio.h>

#include <cmath>
#include <vector>

namespace stbl::metal::cache {

namespace {

constexpr uint64_t kMaxSynthTokens = 1ull << 24;
// The ids are allocated at once, 2 bytes each: at most 2 GiB of them.
constexpr uint64_t kMaxSynthIds = 1ull << 30;
constexpr double kMaxZipfS = 64.0;
// The look-ahead scores are allocated at once, 4 bytes each: at most 1 GiB of them.
constexpr uint64_t kMaxSynthScores = 1ull << 28;

// splitmix64: small, and the same sequence on every platform.
struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    // Uniform in [0, 1).
    double unit() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    // Uniform in [0, n).
    uint64_t below(uint64_t n) { return static_cast<uint64_t>((static_cast<unsigned __int128>(next()) * n) >> 64); }
};

}  // namespace

bool make_synthetic_trace(const SynthOptions &o, RouteTrace &out, std::string &error) {
    out = RouteTrace{};
    if (o.layers < 1 || o.layers > kMaxTraceLayers || o.experts < 1 || o.experts > kMaxTraceExperts || o.top_k < 1 ||
        o.top_k > o.experts) {
        error = "layers " + std::to_string(o.layers) + ", experts " + std::to_string(o.experts) + ", top_k " + std::to_string(o.top_k) +
                ": outside the trace format's limits, or top_k above experts";
        return false;
    }
    if (o.prefill_tokens > kMaxSynthTokens || o.decode_tokens > kMaxSynthTokens || o.prefill_tokens + o.decode_tokens == 0) {
        error = "prefill and decode tokens must be at most " + std::to_string(kMaxSynthTokens) + " each, and not both zero";
        return false;
    }
    // At most 2^25 tokens, 2^10 layers and 2^16 ranks: the product fits in 64 bits.
    const uint64_t ids = (o.prefill_tokens + o.decode_tokens) * o.layers * o.top_k;
    if (ids > kMaxSynthIds) {
        error = std::to_string(ids) + " ids (tokens * layers * top_k) are more than " + std::to_string(kMaxSynthIds);
        return false;
    }
    if (!(o.zipf_s >= 0.0 && o.zipf_s <= kMaxZipfS)) {
        error = "zipf_s must be within 0.." + std::to_string(static_cast<int>(kMaxZipfS));
        return false;
    }
    if (!(o.reuse >= 0.0 && o.reuse <= 1.0)) {
        error = "reuse must be within 0..1";
        return false;
    }
    if (!(o.lookahead >= 0.0 && o.lookahead <= 1.0)) {
        error = "lookahead must be within 0..1";
        return false;
    }
    // At most 2^25 tokens, 2^10 layers and 2^16 experts: the product fits in 64 bits.
    const uint64_t scores = (o.prefill_tokens + o.decode_tokens) * o.layers * o.experts;
    if (o.lookahead > 0.0 && scores > kMaxSynthScores) {
        error = std::to_string(scores) + " look-ahead scores (tokens * layers * experts) are more than " +
                std::to_string(kMaxSynthScores);
        return false;
    }

    const uint32_t L = o.layers, E = o.experts, K = o.top_k;
    Rng rng{o.seed};
    std::vector<double> weight(E);
    for (uint32_t r = 0; r < E; ++r) weight[r] = std::pow(static_cast<double>(r) + 1.0, -o.zipf_s);
    // order[l][r]: the expert at popularity rank r in layer l.
    std::vector<std::vector<uint16_t>> order(L, std::vector<uint16_t>(E));
    for (auto &perm : order) {
        for (uint32_t e = 0; e < E; ++e) perm[e] = static_cast<uint16_t>(e);
        for (uint32_t i = E; i > 1; --i) std::swap(perm[i - 1], perm[rng.below(i)]);
    }

    const uint64_t records = o.prefill_tokens + o.decode_tokens;
    out.ids.resize(records * L * K);
    std::vector<uint8_t> taken_rank(E);   // by popularity rank, for the current route
    std::vector<uint8_t> taken_id(E);     // by id, for the current route
    std::vector<uint16_t> rank_of(E);
    std::vector<uint16_t> candidates;
    for (uint32_t l = 0; l < L; ++l) {
        for (uint32_t r = 0; r < E; ++r) rank_of[order[l][r]] = static_cast<uint16_t>(r);
        for (uint64_t p = 0; p < records; ++p) {
            uint16_t *route = out.ids.data() + (p * L + l) * K;
            const uint16_t *prev = p ? route - static_cast<uint64_t>(L) * K : nullptr;
            std::fill(taken_rank.begin(), taken_rank.end(), 0);
            std::fill(taken_id.begin(), taken_id.end(), 0);
            for (uint32_t k = 0; k < K; ++k) {
                uint16_t pick = 0;
                bool reused = false;
                if (prev && rng.unit() < o.reuse) {
                    candidates.clear();
                    for (uint32_t i = 0; i < K; ++i)
                        if (!taken_id[prev[i]]) candidates.push_back(prev[i]);
                    if (!candidates.empty()) {
                        pick = candidates[rng.below(candidates.size())];
                        reused = true;
                    }
                }
                if (!reused) {
                    double remaining = 0.0;
                    for (uint32_t r = 0; r < E; ++r)
                        if (!taken_rank[r]) remaining += weight[r];
                    const double u = rng.unit() * remaining;
                    double acc = 0.0;
                    // A draw past the sum by rounding, or weights that underflowed to zero, take the
                    // last free rank with weight, else the first free rank.
                    int64_t chosen = -1, last_weighted = -1, first_free = -1;
                    for (uint32_t r = 0; r < E && chosen < 0; ++r) {
                        if (taken_rank[r]) continue;
                        if (first_free < 0) first_free = r;
                        if (weight[r] > 0.0) last_weighted = r;
                        acc += weight[r];
                        if (acc > u && weight[r] > 0.0) chosen = r;
                    }
                    if (chosen < 0) chosen = last_weighted >= 0 ? last_weighted : first_free;
                    pick = order[l][chosen];
                }
                route[k] = pick;
                taken_id[pick] = 1;
                taken_rank[rank_of[pick]] = 1;
            }
        }
    }

    if (o.lookahead > 0.0) {
        // A stream of its own, so the ids are those of the same options without look-ahead.
        Rng noise{o.seed ^ 0x6c6f6f6b61686561ull};
        out.lookahead1.assign(records * L * E, 0.0f);
        for (uint64_t p = 0; p < records; ++p) {
            // The last layer has no next one: its scores stay zero, as the format requires.
            for (uint32_t l = 0; l + 1 < L; ++l) {
                float *row = out.lookahead1.data() + (p * L + l) * E;
                for (uint32_t e = 0; e < E; ++e) row[e] = static_cast<float>(noise.unit());
                const uint16_t *next = out.ids.data() + (p * L + l + 1) * K;
                for (uint32_t k = 0; k < K; ++k)
                    if (noise.unit() < o.lookahead) row[next[k]] += 2.0f;
            }
        }
    }

    RouteTraceHeader &h = out.header;
    h.flags = kTraceSynthetic | (o.lookahead > 0.0 ? kTraceLookahead1 : 0u);
    h.layers = L;
    h.experts = E;
    h.top_k = K;
    h.first_position = 0;
    h.model_revision = "synthetic";
    h.workload = "synthetic";
    char buf[256];
    snprintf(buf, sizeof buf, "stbl synthetic generator v1; zipf_s %.17g; reuse %.17g; seed %llu", o.zipf_s, o.reuse,
             static_cast<unsigned long long>(o.seed));
    h.source = buf;
    if (o.lookahead > 0.0) {
        snprintf(buf, sizeof buf, "; lookahead %.17g", o.lookahead);
        h.source += buf;
    }
    h.bias.assign(static_cast<uint64_t>(L) * E, 0.0f);
    out.prefill_records = o.prefill_tokens;
    out.decode_records = o.decode_tokens;
    return validate_route_trace(out, error);
}

}  // namespace stbl::metal::cache
