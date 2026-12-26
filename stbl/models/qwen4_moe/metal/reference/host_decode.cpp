#pragma STDC FP_CONTRACT OFF

#include "models/qwen4_moe/metal/reference/host_decode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <thread>

#include "metal/compute/reference.h"
#include "metal/engine/session_state.h"
#include "models/qwen4_exp/ngram_hash.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/reference/dense_ref.h"
#include "models/qwen4_moe/metal/reference/prefill.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "safetensors.h"

namespace stbl::models::qwen4_moe::metal::reference {

namespace engine = stbl::metal::engine;

namespace {

using stbl::metal::compute::bf16_is_finite;
using stbl::metal::compute::bf16_to_f32;
using stbl::metal::compute::f32_to_bf16_rne;

inline float word_value(uint16_t w) {
    const uint32_t u = static_cast<uint32_t>(w) << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

// Rows r0 .. r1 - 1 in the order of gemv_bf16_ref: 32 FMA chains by column residue, then the
// lanes paired at distances 16, 8, 4, 2 and 1. The inner loop keeps the chains apart so a
// compiler may vectorize it without reassociating.
void gemv_rows(const uint16_t *w, size_t r0, size_t r1, size_t k, const float *x, uint16_t *out) {
    for (size_t r = r0; r < r1; ++r) {
        const uint16_t *row = w + r * k;
        float acc[32] = {};
        size_t c = 0;
        for (; c + 32 <= k; c += 32) {
            for (size_t j = 0; j < 32; ++j) acc[j] = std::fmaf(x[c + j], word_value(row[c + j]), acc[j]);
        }
        for (; c < k; ++c) acc[c & 31] = std::fmaf(x[c], word_value(row[c]), acc[c & 31]);
        for (int delta : {16, 8, 4, 2, 1}) {
            float next[32];
            for (int l = 0; l < 32; ++l) next[l] = acc[l] + acc[l ^ delta];
            memcpy(acc, next, sizeof acc);
        }
        out[r] = f32_to_bf16_rne(acc[0]);
    }
}

class CheckpointSource final : public WeightSource {
public:
    StDir dir;

    const uint16_t *words(const std::string &name, size_t count, std::string &err) override {
        return static_cast<const uint16_t *>(find(name, count, 2, false, err));
    }
    const int64_t *integers(const std::string &name, size_t count, std::string &err) override {
        return static_cast<const int64_t *>(find(name, count, 8, true, err));
    }

private:
    // Copies of tensors whose data is not aligned for its element type in the mapping.
    std::map<std::string, std::vector<uint64_t>> copies_;

    const void *find(const std::string &name, size_t count, size_t width, bool integer, std::string &err) {
        const StTensor *t = dir.tensor(name);
        if (!t) {
            err = "missing tensor " + name;
            return nullptr;
        }
        if ((integer ? !t->is_i64 : t->type != DT_BF16) || t->nbytes != count * width) {
            err = "wrong type or size for " + name;
            return nullptr;
        }
        const uint8_t *data = dir.data(*t);
        if (reinterpret_cast<uintptr_t>(data) % width == 0) return data;
        auto &copy = copies_[name];
        copy.resize((t->nbytes + 7) / 8);
        memcpy(copy.data(), data, t->nbytes);
        return copy.data();
    }
};

struct GatedResidual {
    const uint16_t *norm = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr;
};

struct LayerWeights {
    GatedResidual attn, mlp;
    // GDN
    const uint16_t *qkv = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *out = nullptr;
    const uint16_t *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
    // QSA
    const uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *index_qk = nullptr;
    const uint16_t *q_norm = nullptr, *k_norm = nullptr, *index_q_norm = nullptr, *index_k_norm = nullptr;
    // MoE
    const uint16_t *router = nullptr, *shared_gate_row = nullptr, *shared_gate = nullptr, *shared_up = nullptr;
    const uint16_t *shared_down = nullptr, *expert_gate_up = nullptr, *expert_down = nullptr;
};

constexpr uint32_t kHistoryRows = kConvHistory + HostDecoder::kMaxPositions;
constexpr uint32_t kPleRows = kPleRing - 1 + HostDecoder::kMaxPositions;

struct LayerState {
    std::vector<float> recurrent;      // GDN [value_heads][linear_dim][linear_dim]
    std::vector<uint16_t> history;     // GDN [kHistoryRows][channels]
    std::vector<GdnInputs> pending;    // inputs of the last forward, trimmed by rollback
    std::vector<uint16_t> keys, values, raw_keys, pooled;  // QSA, one row a position or a group
};

}  // namespace

std::unique_ptr<WeightSource> open_checkpoint(const std::string &dir, std::string &err) {
    auto source = std::make_unique<CheckpointSource>();
    if (!source->dir.open(dir, err)) return nullptr;
    return source;
}

int32_t greedy_token(const uint16_t *logits, size_t vocab) {
    int32_t best = -1;
    float best_value = 0.0f;
    for (size_t i = 0; i < vocab; ++i) {
        if (!bf16_is_finite(logits[i])) return -1;
        const float v = bf16_to_f32(logits[i]);
        if (best < 0 || v > best_value) {
            best = static_cast<int32_t>(i);
            best_value = v;
        }
    }
    return best;
}

void gemv_rounded(const uint16_t *w, size_t rows, size_t k, const uint16_t *x, uint16_t *out, unsigned threads) {
    std::vector<float> xf(k);
    for (size_t c = 0; c < k; ++c) xf[c] = word_value(x[c]);
    const size_t work = rows * k;
    const size_t parts = threads > 1 && work >= (size_t{1} << 20) ? std::min<size_t>(threads, rows) : 1;
    if (parts <= 1) {
        gemv_rows(w, 0, rows, k, xf.data(), out);
        return;
    }
    std::vector<std::thread> pool;
    for (size_t p = 0; p < parts; ++p) {
        const size_t r0 = rows * p / parts, r1 = rows * (p + 1) / parts;
        pool.emplace_back(gemv_rows, w, r0, r1, k, xf.data(), out);
    }
    for (auto &t : pool) t.join();
}

struct HostDecoder::Impl {
    ModelShape s;
    DecodeForms forms;
    unsigned threads = 1;
    std::vector<LayerWeights> layers;
    GatedResidual mixer;
    const uint16_t *embed = nullptr, *head = nullptr;
    // The n-gram layer
    const uint16_t *ple_key = nullptr, *ple_value = nullptr, *ple_norm_key = nullptr, *ple_norm_query = nullptr;
    const uint16_t *ple_norm_conv = nullptr, *ple_conv = nullptr;
    std::vector<const uint16_t *> shards;
    QwNgramHash hash;

    std::vector<LayerState> state;
    std::vector<uint16_t> ple_ring;
    std::vector<int64_t> history;  // the token of every position
    int64_t pos = 0;
    size_t reversible = 0;

    // A single extra QSA layer reuses the same operators, with private weights,
    // scratch position and caches. Only the embedding and output head are shared.
    std::unique_ptr<Impl> mtp;
    RouteSink route_sink;
    const uint16_t *norm_e = nullptr, *norm_h = nullptr, *fc_e = nullptr, *fc_h = nullptr;
    MtpConfig options;
    engine::DraftRule rule;
    engine::DraftRule::Saved rule_words{};
    std::vector<uint16_t> carry;
    std::vector<std::vector<uint16_t>> pending_streams;
    std::vector<float> margins;
    std::vector<int64_t> proposed;
    int64_t round_pos = -1;
    double round_start = 0;

    void resize_qsa(size_t positions) {
        auto &st = state[0];
        st.keys.resize(positions * s.kv_heads * s.head_dim);
        st.values.resize(st.keys.size());
        st.raw_keys.resize(positions * s.index_dim);
        st.pooled.resize((positions / s.index_ratio) * s.index_dim);
    }

    void fold() {
        if (mtp) flush_mtp();
        if (!reversible) return;
        std::vector<uint16_t> unused(size_t{s.value_heads} * s.linear_dim);
        for (auto &st : state) {
            for (const auto &row : st.pending) gdn_recurrence(s, row, st.recurrent.data(), unused.data());
            st.pending.clear();
        }
        reversible = 0;
    }

    uint32_t layout() const { return !mtp ? 2 : mtp->options.norm_per_stream ? 4 : 3; }

    stbl::metal::engine::SessionState session(uint64_t model, size_t positions) {
        engine::SessionState file(layout(), model);
        // Only live rows, in position order. The rest may contain rejected tokens.
        const auto ring = [&](std::vector<uint16_t> &v, size_t rows, size_t live) {
            const size_t words = v.size() / rows;
            for (size_t i = positions - std::min(positions, live); i < positions; ++i)
                file.add(v.data() + (i % rows) * words, words * 2);
        };
        ring(ple_ring, kPleRows, kPleRing - 1);
        for (size_t i = 0; i < state.size(); ++i) {
            auto &st = state[i];
            if (s.qsa[i]) {
                for (auto *v : {&st.keys, &st.values, &st.raw_keys, &st.pooled}) file.add(v->data(), v->size() * 2);
            } else {
                ring(st.history, kHistoryRows, kConvHistory);
                file.add(st.recurrent.data(), st.recurrent.size() * sizeof(float));
            }
        }
        if (mtp) {
            auto &st = mtp->state[0];
            for (auto *v : {&st.keys, &st.values, &st.raw_keys, &st.pooled, &mtp->carry})
                file.add(v->data(), v->size() * 2);
            file.add(mtp->rule_words.data(), mtp->rule_words.size() * sizeof(double));
        }
        return file;
    }

    StageSink *sink = nullptr;

    void put(int layer, const std::string &name, const std::vector<uint16_t> &v) const {
        if (sink) sink->stage(pos, layer, name.c_str(), StageType::kBf16, v.data(), v.size());
    }
    void put(int layer, const std::string &name, const std::vector<float> &v) const {
        if (sink) sink->stage(pos, layer, name.c_str(), StageType::kF32, v.data(), v.size());
    }
    void put(int layer, const std::string &name, const std::vector<int32_t> &v) const {
        if (sink) sink->stage(pos, layer, name.c_str(), StageType::kI32, v.data(), v.size());
    }

    std::vector<uint16_t> project(const uint16_t *w, size_t rows, size_t k, const std::vector<uint16_t> &x) const {
        std::vector<uint16_t> y(rows);
        gemv_rounded(w, rows, k, x.data(), y.data(), threads);
        return y;
    }

    // The mix of one gated-residual site on the norm n: the sublayer input and, with an inject
    // projection, the write-back coefficients.
    void mix(int layer, const std::string &site, const GatedResidual &w, const std::vector<uint16_t> &n,
             const std::vector<float> &rms, std::vector<uint16_t> &x, std::vector<uint16_t> *inj) const {
        const size_t all = s.streams * s.hidden, d = s.hidden;
        put(layer, site + "_rms", rms);
        put(layer, site + "_norm", n);
        const auto down = project(w.down, s.lowrank, all, n);
        put(layer, site + "_down", down);
        std::vector<uint16_t> inject;
        if (inj) {
            inject = project(w.inject, s.streams, all, n);
            put(layer, site + "_inject", inject);
            inj->assign(s.streams, 0);
        }
        std::vector<uint16_t> act(s.lowrank);
        lowrank_act(down.data(), act.size(), act.data());
        put(layer, site + "_act", act);
        const auto gate = project(w.up, all, s.lowrank, act);
        put(layer, site + "_gate", gate);
        x.assign(d, 0);
        hc_mix(s, n.data(), gate.data(), inj ? inject.data() : nullptr, x.data(), inj ? inj->data() : nullptr);
        put(layer, site + "_x", x);
        if (inj) put(layer, site + "_inj", *inj);
    }

    struct Column {
        std::vector<uint16_t> h, n, inj, qkv, z, a, b, q, gate, iq;
        std::vector<uint16_t> res, xn, experts;
        std::vector<float> rms;
    };

    struct PrefillRow {
        std::vector<uint16_t> h, inj, xn, experts;
    };

    void project_gdn(int layer, const std::vector<uint16_t> &x, Column &col) {
        const LayerWeights &w = layers[layer];
        const size_t d = s.hidden, channels = gdn_channels(s), v = static_cast<size_t>(s.value_heads) * s.linear_dim;
        col.qkv = project(w.qkv, channels, d, x);
        col.z = project(w.z, v, d, x);
        col.a = project(w.a, s.value_heads, d, x);
        col.b = project(w.b, s.value_heads, d, x);
        put(layer, "gdn_qkv", col.qkv);
        put(layer, "gdn_z", col.z);
        put(layer, "gdn_a", col.a);
        put(layer, "gdn_b", col.b);
    }

    std::vector<uint16_t> finish_gdn(int layer, const Column &col, float *recurrent, bool defer) {
        const LayerWeights &w = layers[layer];
        LayerState &st = state[layer];
        const size_t d = s.hidden, channels = gdn_channels(s), v = static_cast<size_t>(s.value_heads) * s.linear_dim;
        std::vector<uint16_t> conv(channels);
        gdn_conv(s, col.qkv.data(), w.conv, st.history.data(), pos, conv.data(), kHistoryRows);
        memcpy(st.history.data() + static_cast<size_t>(pos % kHistoryRows) * channels, col.qkv.data(), channels * 2);
        put(layer, "gdn_conv", conv);
        GdnInputs in;
        gdn_prep(s, conv.data(), col.a.data(), col.b.data(), w.a_log, w.dt_bias, in);
        put(layer, "gdn_q", in.q);
        put(layer, "gdn_k", in.k);
        put(layer, "gdn_g", in.g);
        put(layer, "gdn_beta", in.beta);
        std::vector<uint16_t> o(v), gated(v);
        std::vector<float> head_rms(s.value_heads);
        gdn_recurrence(s, in, recurrent, o.data());
        if (defer) st.pending.push_back(std::move(in));
        put(layer, "gdn_o", o);
        gdn_output(s, o.data(), col.z.data(), w.norm, gated.data(), head_rms.data());
        put(layer, "gdn_rms", head_rms);
        put(layer, "gdn_gated", gated);
        return project(w.out, d, v, gated);
    }

    void project_qsa(int layer, const std::vector<uint16_t> &x, Column &col, bool index = true) {
        const LayerWeights &w = layers[layer];
        LayerState &st = state[layer];
        const size_t d = s.hidden, hd = s.head_dim, id = s.index_dim;
        const size_t qrow = static_cast<size_t>(s.heads) * hd, kvrow = static_cast<size_t>(s.kv_heads) * hd;
        const auto qraw = project(w.q, 2 * qrow, d, x);
        const auto kraw = project(w.k, kvrow, d, x);
        const auto vraw = project(w.v, kvrow, d, x);
        put(layer, "qsa_qraw", qraw);
        put(layer, "qsa_kraw", kraw);
        put(layer, "qsa_v", vraw);
        std::vector<uint16_t> q(qrow), gate(qrow), k(kvrow);
        qk_post(s, qraw.data(), kraw.data(), w.q_norm, w.k_norm, pos, q.data(), gate.data(), k.data());
        put(layer, "qsa_q", q);
        put(layer, "qsa_k", k);
        st.keys.insert(st.keys.end(), k.begin(), k.end());
        st.values.insert(st.values.end(), vraw.begin(), vraw.end());
        col.q = std::move(q);
        col.gate = std::move(gate);
        if (!index) return;
        const auto iqk = project(w.index_qk, (s.index_heads + 1) * id, d, x);
        put(layer, "qsa_iqk", iqk);
        std::vector<uint16_t> iq(s.index_heads * id), raw(id);
        idx_post(s, iqk.data(), w.index_q_norm, pos, iq.data(), raw.data());
        put(layer, "qsa_iq", iq);
        st.raw_keys.insert(st.raw_keys.end(), raw.begin(), raw.end());
        const int64_t ratio = s.index_ratio, groups = (pos + 1) / ratio;
        if ((pos + 1) % ratio == 0) {
            std::vector<uint16_t> pooled(id);
            idx_pool(s, st.raw_keys.data() + static_cast<size_t>(groups - 1) * ratio * id, w.index_k_norm, groups - 1, pooled.data());
            put(layer, "qsa_pooled", pooled);
            st.pooled.insert(st.pooled.end(), pooled.begin(), pooled.end());
        }
        col.iq = std::move(iq);
    }

    std::vector<uint16_t> finish_qsa(int layer, const Column &col, std::vector<int32_t> *selection = nullptr) {
        const auto &w = layers[layer];
        const auto &st = state[layer];
        const auto &q = col.q, &gate = col.gate, &iq = col.iq;
        const size_t d = s.hidden, qrow = size_t{s.heads} * s.head_dim;
        // Later columns may already have completed another group.
        const int64_t groups = (pos + 1) / s.index_ratio;
        std::vector<float> scores;
        if (!iq.empty() && groups > static_cast<int64_t>(s.index_budget / s.index_ratio)) {
            scores.resize(static_cast<size_t>(groups));
            idx_scores(s, iq.data(), st.pooled.data(), scores.size(), scores.data());
            put(layer, "qsa_scores", scores);
        }
        std::vector<int32_t> local;
        auto &tokens = selection ? *selection : local;
        if (!iq.empty()) idx_select(s, scores.data(), pos, tokens);
        else tokens.push_back(static_cast<int32_t>(pos));  // extend the anchor, never re-rank speculative keys
        put(layer, "qsa_tokens", tokens);
        std::vector<uint16_t> o(qrow);
        if (forms.eager_attention) {
            qsa_attention_eager(s, q.data(), gate.data(), st.keys.data(), st.values.data(), tokens.data(), tokens.size(), o.data());
        } else {
            AttentionTrace trace;
            qsa_attention(s, q.data(), gate.data(), st.keys.data(), st.values.data(), tokens.data(), tokens.size(), pos, o.data(), &trace);
            put(layer, "qsa_out_f32", trace.out);
            put(layer, "qsa_sum", trace.sum);
        }
        put(layer, "qsa_o", o);
        return project(w.o, d, qrow, o);
    }

    bool route(int layer, const std::vector<uint16_t> &x, RouteSelection &routes, std::string &err) const {
        const LayerWeights &w = layers[layer];
        const size_t d = s.hidden, inter = s.inter;
        const auto logits = project(w.router, s.experts, d, x);
        put(layer, "router_logits", logits);
        RoutedShape routed_shape;
        routed_shape.hidden = static_cast<int32_t>(d);
        routed_shape.inter = static_cast<int32_t>(inter);
        routed_shape.num_experts = s.experts;
        routed_shape.top_k = s.top_k;
        stbl::metal::compute::ComputeError route_err;
        if (!select_routes(logits.data(), routed_shape, routes, nullptr, route_err)) {
            err = "layer " + std::to_string(layer) + " routes: " + route_err.message;
            return false;
        }
        put(layer, "routes", std::vector<int32_t>(routes.expert_ids, routes.expert_ids + s.top_k));
        put(layer, "route_weights", std::vector<float>(routes.weights, routes.weights + s.top_k));
        return true;
    }

    void expert(int layer, size_t e, const uint16_t *x, uint16_t *out) const {
        const LayerWeights &w = layers[layer];
        const size_t d = s.hidden, inter = s.inter;
        std::vector<uint16_t> gate_up(2 * inter), mid(inter);
        gemv_rounded(w.expert_gate_up + e * 2 * inter * d, 2 * inter, d, x, gate_up.data(), threads);
        stbl::metal::compute::swiglu_bf16_ref(gate_up.data(), static_cast<int32_t>(inter), mid.data(), nullptr, nullptr);
        gemv_rounded(w.expert_down + e * d * inter, d, inter, mid.data(), out, threads);
    }

    void combine(int layer, const std::vector<uint16_t> &x, const RouteSelection &routes,
                 const std::vector<uint16_t> &expert_out, std::vector<uint16_t> &out) const {
        const LayerWeights &w = layers[layer];
        const size_t d = s.hidden, shared = s.shared_inter;

        std::vector<uint16_t> gate_up(2 * shared), mid(shared);
        gemv_rounded(w.shared_gate, shared, d, x.data(), gate_up.data(), threads);
        gemv_rounded(w.shared_up, shared, d, x.data(), gate_up.data() + shared, threads);
        stbl::metal::compute::swiglu_bf16_ref(gate_up.data(), static_cast<int32_t>(shared), mid.data(), nullptr, nullptr);
        const auto shared_out = project(w.shared_down, d, shared, mid);
        const auto gate = project(w.shared_gate_row, 1, d, x);
        put(layer, "shared_gate_up", gate_up);
        put(layer, "shared_mid", mid);
        put(layer, "shared_down", shared_out);
        put(layer, "shared_gate", gate);

        put(layer, "expert_out", expert_out);
        std::vector<uint16_t> routed(d);
        if (forms.eager_experts) {
            // Transformers' eager loop: one expert after another by ascending id, each weighted
            // output rounded and added into a BF16 sum.
            std::vector<uint32_t> order(s.top_k);
            for (uint32_t r = 0; r < s.top_k; ++r) order[r] = r;
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return routes.expert_ids[a] < routes.expert_ids[b]; });
            for (size_t c = 0; c < d; ++c) {
                float sum = 0.0f;
                for (uint32_t r : order) {
                    const float weight = bf16_to_f32(f32_to_bf16_rne(routes.weights[r]));
                    const float term = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(expert_out[r * d + c]) * weight));
                    sum = bf16_to_f32(f32_to_bf16_rne(sum + term));
                }
                routed[c] = f32_to_bf16_rne(sum);
            }
        } else {
            stbl::metal::compute::weighted_sum_bf16_ref(expert_out.data(), 0, s.top_k, static_cast<int32_t>(d), routes.weights,
                                                        routed.data(), nullptr, nullptr, 0);
        }
        put(layer, "routed", routed);
        out.assign(d, 0);
        stbl::metal::compute::moe_combine_ref(gate[0], shared_out.data(), routed.data(), static_cast<int32_t>(d), out.data(),
                                              nullptr, nullptr);
        put(layer, "moe_out", out);
    }

    // The hidden projection shares a matrix across streams. Only the variance
    // of the pre-projection norm spans all four streams on the BF16 recipe.
    void feedback(std::vector<uint16_t> &h, int64_t token, Column &col, bool index) {
        const size_t d = s.hidden, all = d * s.streams;
        std::vector<uint16_t> e(d), n(all), x;
        ModelShape flat = s;
        flat.streams = 1;
        hc_norm(flat, embed + token * d, norm_e, NormOrder::kColumns, e.data(), nullptr);
        flat.hidden = all;
        hc_norm(options.norm_per_stream ? s : flat, h.data(), norm_h, NormOrder::kColumns, n.data(), nullptr);
        put(0, "mtp_norm_e", e);
        put(0, "mtp_norm_h", n);
        const auto t = project(fc_e, d, d, e);
        for (size_t i = 0; i < all; i += d) {
            gemv_rounded(fc_h, d, d, n.data() + i, h.data() + i, threads);
            for (size_t j = 0; j < d; ++j)
                h[i + j] = f32_to_bf16_rne(word_value(h[i + j]) + word_value(t[j]));
        }
        put(0, "mtp_feedback", h);
        const auto &w = layers[0].attn;
        std::vector<float> rms(s.streams);
        hc_norm(s, h.data(), w.norm, NormOrder::kColumns, n.data(), rms.data());
        mix(0, "attn", w, n, rms, x, &col.inj);
        project_qsa(0, x, col, index);
    }

    void commit_stream(size_t p, std::vector<uint16_t> &h) {
        auto &a = *mtp;
        // A committed input at p supplies the true next token for H[p-1].
        // The last H has no successor yet and stays in carry.
        if (p) {
            a.pos = p - 1;
            Column col;
            a.feedback(a.carry, history[p], col, true);
            if (a.options.hint) {
                RouteSelection routes;
                std::string ignored;
                if (a.draft_routes(a.carry, col, nullptr, routes, ignored))
                    a.options.hint(a.pos, std::vector<uint32_t>(routes.expert_ids, routes.expert_ids + s.top_k));
            }
        }
        a.carry = std::move(h);
    }

    void flush_mtp() {
        auto &a = *mtp;
        size_t p = history.size() - a.pending_streams.size();
        for (auto &h : a.pending_streams) commit_stream(p++, h);
        a.pending_streams.clear();
    }

    bool draft_routes(const std::vector<uint16_t> &h, Column &col, std::vector<int32_t> *selection,
                      RouteSelection &routes, std::string &err) {
        const auto att = finish_qsa(0, col, selection);
        col.n.resize(h.size());
        col.res.resize(h.size());
        hc_combine(s, h.data(), att.data(), col.inj.data(), col.res.data());
        put(0, "attn_stream", col.res);
        std::vector<float> rms(s.streams);
        const auto &w = layers[0].mlp;
        hc_norm(s, col.res.data(), w.norm, NormOrder::kPacks, col.n.data(), rms.data());
        mix(0, "mlp", w, col.n, rms, col.xn, &col.inj);
        return route(0, col.xn, routes, err);
    }

    bool predict(std::vector<uint16_t> &h, int64_t token, std::vector<int32_t> &selection,
                 size_t rows, DraftPrediction &result, std::string &err) {
        const size_t d = s.hidden;
        Column col;
        feedback(h, token, col, selection.empty());
        RouteSelection routes;
        if (!draft_routes(h, col, &selection, routes, err)) return false;
        if (route_sink) route_sink(1, 0, std::vector<uint32_t>(routes.expert_ids, routes.expert_ids + s.top_k));
        auto &xn = col.xn;
        std::vector<uint16_t> expert_out(s.top_k * d), sub;
        for (uint32_t r = 0; r < s.top_k; ++r) expert(0, routes.expert_ids[r], xn.data(), expert_out.data() + r * d);
        combine(0, xn, routes, expert_out, sub);
        hc_combine(s, col.res.data(), sub.data(), col.inj.data(), h.data());
        put(0, "stream", h);
        std::vector<float> rms(s.streams);
        hc_norm(s, h.data(), mixer.norm, NormOrder::kPacks, col.n.data(), rms.data());
        mix(1, "final", mixer, col.n, rms, xn, nullptr);
        const auto logits = project(head, rows, d, xn);
        put(1, "logits", logits);
        result = draft_top_two(logits);
        if (result.token >= 0) return true;
        err = "invalid draft logits";
        return false;
    }

    void ple(int layer, std::vector<uint16_t> &h) {
        const size_t d = s.hidden, all = s.streams * d, row = d / 16;
        int64_t rows[16];
        hash.rows(history.data(), pos, rows);
        std::vector<uint16_t> e(d);
        for (size_t i = 0; i < 16; ++i) {
            const int64_t part = rows[i] / s.ngram_rows, at = rows[i] % s.ngram_rows;
            memcpy(e.data() + i * row, shards[static_cast<size_t>(part)] + static_cast<size_t>(at) * row, row * 2);
        }
        put(layer, "ple_rows", std::vector<int32_t>(rows, rows + 16));
        put(layer, "ple_e", e);
        const auto key = project(ple_key, all, d, e);
        const auto value = project(ple_value, d, d, e);
        put(layer, "ple_key", key);
        put(layer, "ple_value", value);
        PleTrace trace;
        ple_update(s, h.data(), key.data(), value.data(), ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv,
                   ple_ring.data(), pos, &trace, nullptr, kPleRows);
        put(layer, "ple_dot", std::vector<float>(trace.dot, trace.dot + kStreams));
        put(layer, "ple_gate", std::vector<uint16_t>(trace.gate, trace.gate + kStreams));
        put(layer, "ple_conv_f32", trace.conv);
        put(layer, "ple_stream", h);
    }
};

HostDecoder::HostDecoder() : impl_(std::make_unique<Impl>()) {}
HostDecoder::~HostDecoder() = default;

bool HostDecoder::open(const ModelShape &shape, WeightSource &weights, unsigned threads, std::string &err,
                       const DecodeForms &forms, const MtpConfig *mtp) {
    if (!shape_supported(shape, err)) return false;
    if (mtp && (!mtp->drafts || mtp->drafts >= kMaxPositions || shape.vocab < 2)) {
        err = "expected 1 to 7 drafts and at least two vocabulary rows";
        return false;
    }
    if (shape.experts % 32 != 0 || shape.top_k == 0 || shape.top_k > shape.experts) {
        err = "the router takes experts in multiples of 32";
        return false;
    }
    auto impl = std::make_unique<Impl>();
    Impl &m = *impl;
    m.s = shape;
    m.forms = forms;
    m.threads = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
    const ModelShape &s = shape;
    const size_t d = s.hidden, all = s.streams * d, hd = s.head_dim, id = s.index_dim;
    const size_t channels = gdn_channels(s), v = static_cast<size_t>(s.value_heads) * s.linear_dim;
    bool ok = true;
    const auto get = [&](const std::string &name, size_t count) -> const uint16_t * {
        if (!ok) return nullptr;
        const uint16_t *p = weights.words(name, count, err);
        if (!p) ok = false;
        return p;
    };
    const auto residual = [&](const std::string &prefix, bool inject) {
        GatedResidual r;
        r.norm = get(prefix + "hc_norm.weight", all);
        r.down = get(prefix + "input_mix_weight_down.weight", s.lowrank * all);
        r.up = get(prefix + "input_mix_weight_up.weight", all * s.lowrank);
        if (inject) r.inject = get(prefix + "block_inject_weight.weight", s.streams * all);
        return r;
    };
    const std::string root = "model.language_model.";
    m.embed = get(root + "embed_tokens.weight", static_cast<size_t>(s.vocab) * d);
    m.head = get("lm_head.weight", static_cast<size_t>(s.vocab) * d);
    m.mixer = residual(root + "hyper_connection_mixer.", false);
    m.layers.resize(s.qsa.size());
    if (mtp) {
        m.mtp = std::make_unique<Impl>();
        auto &a = *m.mtp;
        a.s = s;
        a.forms = forms;
        a.threads = m.threads;
        a.embed = m.embed;
        a.head = m.head;
        a.layers.resize(1);
        a.options = *mtp;
        if (!a.options.now) a.options.now = [] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        try {
            a.rule = engine::DraftRule(mtp->rule);
        } catch (const std::invalid_argument &e) {
            err = e.what();
            return false;
        }
        a.norm_e = get("mtp.pre_fc_norm_embedding.weight", d);
        a.norm_h = get("mtp.pre_fc_norm_hidden.weight", all);
        a.fc_e = get("mtp.fc_embedding.weight", d * d);
        a.fc_h = get("mtp.fc_hidden.weight", d * d);
        a.mixer = residual("mtp.hyper_connection_mixer.", false);
    }
    for (size_t i = 0; i < s.qsa.size() + (mtp ? 1 : 0) && ok; ++i) {
        const bool draft = i == s.qsa.size();
        LayerWeights &w = draft ? m.mtp->layers[0] : m.layers[i];
        const std::string base = draft ? "mtp.layers.0." : root + "layers." + std::to_string(i) + ".";
        w.attn = residual(base + "attn_hyper_connection.", true);
        w.mlp = residual(base + "mlp_hyper_connection.", true);
        if (draft || s.qsa[i]) {
            const std::string a = base + "self_attn.";
            w.q = get(a + "q_proj.weight", 2 * s.heads * hd * d);
            w.k = get(a + "k_proj.weight", s.kv_heads * hd * d);
            w.v = get(a + "v_proj.weight", s.kv_heads * hd * d);
            w.o = get(a + "o_proj.weight", d * s.heads * hd);
            w.index_qk = get(a + "indexer.index_qk_proj.weight", (s.index_heads + 1) * id * d);
            w.q_norm = get(a + "q_norm.weight", hd);
            w.k_norm = get(a + "k_norm.weight", hd);
            w.index_q_norm = get(a + "indexer.q_layernorm.weight", id);
            w.index_k_norm = get(a + "indexer.k_layernorm.weight", id);
        } else {
            const std::string a = base + "linear_attn.";
            w.qkv = get(a + "in_proj_qkv.weight", channels * d);
            w.z = get(a + "in_proj_z.weight", v * d);
            w.a = get(a + "in_proj_a.weight", s.value_heads * d);
            w.b = get(a + "in_proj_b.weight", s.value_heads * d);
            w.out = get(a + "out_proj.weight", d * v);
            w.conv = get(a + "conv1d.weight", channels * kConvTaps);
            w.a_log = get(a + "A_log", s.value_heads);
            w.dt_bias = get(a + "dt_bias", s.value_heads);
            w.norm = get(a + "norm.weight", s.linear_dim);
        }
        if (i == s.ple_layer) {
            const std::string p = base + "ple.", e = p + "ple_embedding.";
            m.ple_key = get(p + "key_proj.weight", all * d);
            m.ple_value = get(p + "value_proj.weight", d * d);
            m.ple_norm_key = get(p + "norm_key.weight", all);
            m.ple_norm_query = get(p + "norm_query.weight", all);
            m.ple_norm_conv = get(p + "norm_conv.weight", all);
            m.ple_conv = get(p + "conv1d.weight", all * kConvTaps);
            for (uint32_t j = 0; j < s.ngram_parts; ++j) {
                m.shards.push_back(get(e + "ngram_embedding.shard_" + std::to_string(j) + ".weight", static_cast<size_t>(s.ngram_rows) * (d / 16)));
            }
            if (ok) {
                m.hash.mult = weights.integers(e + "layer_multipliers", 3, err);
                m.hash.off = weights.integers(e + "ngram_heads_offsets", 16, err);
                m.hash.vsz = weights.integers(e + "ngram_heads_vocab_sizes", 16, err);
                m.hash.ngram = 3;
                m.hash.heads = 8;
                m.hash.eos = s.eos;
                ok = m.hash.mult && m.hash.off && m.hash.vsz;
                const int64_t table = static_cast<int64_t>(s.ngram_rows) * s.ngram_parts;
                for (size_t h = 0; ok && h < 16; ++h) {
                    if (m.hash.off[h] < 0 || m.hash.vsz[h] <= 0 || m.hash.off[h] > table - m.hash.vsz[h]) {
                        err = "n-gram head " + std::to_string(h) + " exceeds the table";
                        ok = false;
                    }
                }
            }
        }
        const std::string mlp = base + "mlp.";
        w.router = get(mlp + "gate.weight", s.experts * d);
        w.shared_gate_row = get(mlp + "shared_expert_gate.weight", d);
        w.shared_gate = get(mlp + "shared_expert.gate_proj.weight", s.shared_inter * d);
        w.shared_up = get(mlp + "shared_expert.up_proj.weight", s.shared_inter * d);
        w.shared_down = get(mlp + "shared_expert.down_proj.weight", d * s.shared_inter);
        w.expert_gate_up = get(mlp + "experts.gate_up_proj", static_cast<size_t>(s.experts) * 2 * s.inter * d);
        w.expert_down = get(mlp + "experts.down_proj", static_cast<size_t>(s.experts) * d * s.inter);
    }
    if (!ok) return false;
    impl_ = std::move(impl);
    restart();
    return true;
}

void HostDecoder::restart() {
    Impl &m = *impl_;
    const ModelShape &s = m.s;
    m.pos = 0;
    m.reversible = 0;
    m.history.clear();
    if (m.mtp) {
        auto &a = *m.mtp;
        a.state.assign(1, LayerState{});
        a.carry.clear();
        a.pending_streams.clear();
        a.round_pos = -1;
        a.rule.reset();
    }
    m.state.assign(s.qsa.size(), LayerState{});
    for (size_t i = 0; i < s.qsa.size(); ++i) {
        if (s.qsa[i]) continue;
        m.state[i].recurrent.assign(static_cast<size_t>(s.value_heads) * s.linear_dim * s.linear_dim, 0.0f);
        m.state[i].history.assign(static_cast<size_t>(kHistoryRows) * gdn_channels(s), 0);
    }
    m.ple_ring.assign(static_cast<size_t>(kPleRows) * s.streams * s.hidden, 0);
}

int64_t HostDecoder::position() const { return impl_->pos; }

void HostDecoder::set_route_sink(RouteSink sink) {
    impl_->route_sink = sink;
    if (impl_->mtp) impl_->mtp->route_sink = std::move(sink);
}

engine::DraftRule::Saved HostDecoder::rule_state() const {
    if (!impl_->mtp) throw std::runtime_error("the decoder has no draft head");
    return impl_->mtp->rule.save();
}

bool HostDecoder::step(int64_t token, StepResult &out, StageSink *sink, std::string &err, StepForcing *forcing) {
    Impl &m = *impl_;
    const ModelShape &s = m.s;
    if (m.layers.empty()) {
        err = "the decoder is not open";
        return false;
    }
    if (token < 0 || token >= static_cast<int64_t>(s.vocab)) {
        err = "token " + std::to_string(token) + " is outside the vocabulary";
        return false;
    }
    m.fold();
    m.sink = sink;
    const size_t d = s.hidden, all = s.streams * d;
    const int layers = static_cast<int>(s.qsa.size());
    m.history.push_back(token);
    std::vector<uint16_t> h(all), n(all), res(all), x, xn, inj, sub;
    std::vector<float> rms(s.streams);  // the inverse RMS of the norm in n, per stream
    for (uint32_t st = 0; st < s.streams; ++st) memcpy(h.data() + st * d, m.embed + static_cast<size_t>(token) * d, d * 2);
    m.put(-1, "embed", h);
    bool ok = true;
    for (int il = 0; il < layers && ok; ++il) {
        const LayerWeights &w = m.layers[il];
        const bool ple = static_cast<uint32_t>(il) == s.ple_layer;
        const uint16_t *forced = forcing ? forcing->layer_input(m.pos, il) : nullptr;
        if (forced) h.assign(forced, forced + all);
        if (ple) m.ple(il, h);
        if (il == 0 || ple) hc_norm(s, h.data(), w.attn.norm, NormOrder::kColumns, n.data(), rms.data());
        else if (forced) hc_norm(s, h.data(), w.attn.norm, NormOrder::kPacks, n.data(), rms.data());
        m.mix(il, "attn", w.attn, n, rms, x, &inj);
        Impl::Column col;
        if (s.qsa[il]) m.project_qsa(il, x, col);
        else m.project_gdn(il, x, col);
        const auto att = s.qsa[il] ? m.finish_qsa(il, col) : m.finish_gdn(il, col, m.state[il].recurrent.data(), false);
        m.put(il, "attn_out", att);
        hc_combine(s, h.data(), att.data(), inj.data(), res.data());
        m.put(il, "attn_stream", res);
        hc_norm(s, res.data(), w.mlp.norm, NormOrder::kPacks, n.data(), rms.data());
        m.mix(il, "mlp", w.mlp, n, rms, xn, &inj);
        RouteSelection routes;
        ok = m.route(il, xn, routes, err);
        if (!ok) break;
        if (m.route_sink) m.route_sink(0, il, std::vector<uint32_t>(routes.expert_ids, routes.expert_ids + s.top_k));
        std::vector<uint16_t> expert_out(s.top_k * d);
        for (uint32_t r = 0; r < s.top_k; ++r) m.expert(il, routes.expert_ids[r], xn.data(), expert_out.data() + r * d);
        m.combine(il, xn, routes, expert_out, sub);
        hc_combine(s, res.data(), sub.data(), inj.data(), h.data());
        m.put(il, "stream", h);
        if (il + 1 == layers) hc_norm(s, h.data(), m.mixer.norm, NormOrder::kPacks, n.data(), rms.data());
        else if (static_cast<uint32_t>(il + 1) != s.ple_layer) hc_norm(s, h.data(), m.layers[il + 1].attn.norm, NormOrder::kPacks, n.data(), rms.data());
    }
    if (ok) {
        if (const uint16_t *forced = forcing ? forcing->layer_input(m.pos, layers) : nullptr) {
            h.assign(forced, forced + all);
            hc_norm(s, h.data(), m.mixer.norm, NormOrder::kPacks, n.data(), rms.data());
        }
        m.mix(layers, "final", m.mixer, n, rms, xn, nullptr);
        out.logits.resize(s.vocab);
        gemv_rounded(m.head, s.vocab, d, xn.data(), out.logits.data(), m.threads);
        m.put(layers, "logits", out.logits);
        out.next = greedy_token(out.logits.data(), s.vocab);
        if (out.next < 0) {
            err = "a logit is not finite at position " + std::to_string(m.pos);
            ok = false;
        }
    }
    m.sink = nullptr;
    if (!ok) {
        // A failed step leaves caches half written: the sequence cannot go on.
        m.layers.clear();
        return false;
    }
    if (m.mtp) {
        m.mtp->round_pos = -1;
        m.mtp->pending_streams.push_back(std::move(h));
    }
    ++m.pos;
    return true;
}

bool HostDecoder::forward(const int64_t *tokens, size_t count, std::vector<StepResult> &out, StageSink *sink, std::string &err) {
    Impl &m = *impl_;
    const auto &s = m.s;
    if (m.layers.empty() || !tokens || !count || count > kMaxPositions) {
        err = m.layers.empty() ? "the decoder is not open" : "expected 1 to 8 tokens";
        return false;
    }
    for (size_t j = 0; j < count; ++j) {
        if (tokens[j] < 0 || tokens[j] >= s.vocab) {
            err = "token " + std::to_string(tokens[j]) + " is outside the vocabulary";
            return false;
        }
    }
    m.fold();
    m.sink = sink;
    const int64_t start = m.pos;
    const int layers = static_cast<int>(m.layers.size());
    const size_t d = s.hidden, all = s.streams * d;
    const auto fail = [&] {
        m.sink = nullptr;
        m.layers.clear();
        return false;
    };
    std::vector<Impl::Column> cols(count);
    m.history.insert(m.history.end(), tokens, tokens + count);
    for (size_t j = 0; j < count; ++j) {
        m.pos = start + j;
        auto &c = cols[j];
        c.h.resize(all);
        c.n.resize(all);
        c.rms.resize(s.streams);
        for (size_t i = 0; i < all; i += d) memcpy(c.h.data() + i, m.embed + tokens[j] * d, d * 2);
        m.put(-1, "embed", c.h);
    }
    for (int il = 0; il < layers; ++il) {
        const auto &w = m.layers[il];
        for (size_t j = 0; j < count; ++j) {
            m.pos = start + j;
            auto &c = cols[j];
            const bool ple = static_cast<uint32_t>(il) == s.ple_layer;
            if (ple) m.ple(il, c.h);
            if (il == 0 || ple) hc_norm(s, c.h.data(), w.attn.norm, NormOrder::kColumns, c.n.data(), c.rms.data());
            std::vector<uint16_t> x;
            m.mix(il, "attn", w.attn, c.n, c.rms, x, &c.inj);
            if (s.qsa[il]) m.project_qsa(il, x, c);
            else m.project_gdn(il, x, c);
        }
        // Only one layer's working recurrence is live. Its committed state
        // changes at the next fold, once we know which columns survived.
        auto working = m.state[il].recurrent;
        RouteSelection routes[kForwardWidth];
        for (size_t j = 0; j < count; ++j) {
            m.pos = start + j;
            auto &c = cols[j];
            const auto att = s.qsa[il] ? m.finish_qsa(il, c) : m.finish_gdn(il, c, working.data(), true);
            m.put(il, "attn_out", att);
            c.res.resize(all);
            hc_combine(s, c.h.data(), att.data(), c.inj.data(), c.res.data());
            m.put(il, "attn_stream", c.res);
            hc_norm(s, c.res.data(), w.mlp.norm, NormOrder::kPacks, c.n.data(), c.rms.data());
            m.mix(il, "mlp", w.mlp, c.n, c.rms, c.xn, &c.inj);
            if (!m.route(il, c.xn, routes[j], err)) return fail();
            c.experts.resize(s.top_k * d);
        }
        const auto groups = forward_routes(routes, count);
        if (m.route_sink) {
            std::vector<uint32_t> ids;
            for (const auto &group : groups) ids.push_back(group.id);
            m.route_sink(0, il, ids);
        }
        for (const auto &group : groups) {
            for (auto pair : group.pairs) {
                auto &c = cols[pair.column];
                m.expert(il, group.id, c.xn.data(), c.experts.data() + pair.rank * d);
            }
        }
        for (size_t j = 0; j < count; ++j) {
            m.pos = start + j;
            auto &c = cols[j];
            std::vector<uint16_t> sub;
            m.combine(il, c.xn, routes[j], c.experts, sub);
            hc_combine(s, c.res.data(), sub.data(), c.inj.data(), c.h.data());
            m.put(il, "stream", c.h);
            if (il + 1 == layers || static_cast<uint32_t>(il + 1) != s.ple_layer) {
                const auto *norm = il + 1 == layers ? m.mixer.norm : m.layers[il + 1].attn.norm;
                hc_norm(s, c.h.data(), norm, NormOrder::kPacks, c.n.data(), c.rms.data());
            }
        }
    }
    out.resize(count);
    for (size_t j = 0; j < count; ++j) {
        m.pos = start + j;
        std::vector<uint16_t> xn;
        m.mix(layers, "final", m.mixer, cols[j].n, cols[j].rms, xn, nullptr);
        auto &result = out[j];
        result.logits = m.project(m.head, s.vocab, d, xn);
        m.put(layers, "logits", result.logits);
        result.next = greedy_token(result.logits.data(), s.vocab);
        if (result.next < 0) {
            err = "a logit is not finite at position " + std::to_string(m.pos);
            return fail();
        }
    }
    m.sink = nullptr;
    if (m.mtp) {
        for (auto &c : cols) m.mtp->pending_streams.push_back(std::move(c.h));
    }
    m.pos = start + count;
    m.reversible = count;
    return true;
}

size_t HostDecoder::prefill_scratch(size_t count, const PrefillPlan &plan) const {
    const auto &m = *impl_;
    const auto &s = m.s;
    if (m.layers.empty()) throw std::invalid_argument("the decoder is not open");
    if (!count || count > INT32_MAX || m.history.size() > INT32_MAX - count)
        throw std::invalid_argument("invalid prefill position count");
    if (!plan.dense_width || plan.dense_width > kMaxPositions || !plan.pool_slots ||
        plan.pool_slots > plan.slots.size())
        throw std::invalid_argument("invalid prefill dense width or slot pool");
    if (!s.top_k || s.top_k > kMaxRoutedExperts || s.experts > kMaxRouterExperts || s.qsa.size() > INT32_MAX)
        throw std::invalid_argument("unsupported prefill router or layer count");

    size_t bytes = 0;
    const auto add = [&](size_t rows, size_t stride) {
        if (rows > (SIZE_MAX - bytes) / stride) throw std::overflow_error("prefill scratch overflow");
        bytes += rows * stride;
    };
    const size_t d = s.hidden, all = d * s.streams;
    add(count, sizeof(Impl::PrefillRow) + sizeof(RouteSelection) + s.top_k * sizeof(prefill::Pair));
    add(count, (all + s.streams + d + s.top_k * d) * sizeof(uint16_t));
    add(plan.slots.size(), sizeof(PrefillSlot));
    add(s.experts, sizeof(prefill::Group));
    add(std::min<size_t>(s.experts, plan.pool_slots), sizeof(uint32_t));
    // One norm workspace and one projection tile, reused across layers.
    add(all, sizeof(uint16_t));
    add(s.streams, sizeof(float));
    const size_t gdn = (size_t{s.key_heads} + s.value_heads) * 2 * s.linear_dim + 2 * size_t{s.value_heads};
    const size_t qsa = size_t{s.heads} * 2 * s.head_dim + size_t{s.index_heads} * s.index_dim;
    add(std::min(count, plan.dense_width), sizeof(Impl::Column) + (s.streams + std::max(gdn, qsa)) * sizeof(uint16_t));
    return bytes;
}

bool HostDecoder::prefill(const int64_t *tokens, size_t count, PrefillPlan &plan, std::vector<StepResult> &out,
                          StageSink *sink, std::string &err) {
    auto &m = *impl_;
    const auto &s = m.s;
    uint64_t clock;
    try {
        const size_t bytes = prefill_scratch(count, plan);
        if (bytes > plan.scratch_bytes) throw std::invalid_argument("prefill scratch needs " + std::to_string(bytes) + " bytes");
        if (!tokens) throw std::invalid_argument("missing prefill tokens");
        clock = prefill::start_clock(s, bool(m.mtp), count, plan);
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }
    for (size_t j = 0; j < count; ++j) {
        if (tokens[j] < 0 || tokens[j] >= s.vocab) {
            err = "token " + std::to_string(tokens[j]) + " is outside the vocabulary";
            return false;
        }
    }
    auto slots = plan.slots;
    const size_t start = m.history.size(), d = s.hidden, all = s.streams * d;
    const int layers = static_cast<int>(m.layers.size());
    std::vector<Impl::PrefillRow> rows(count);
    std::vector<RouteSelection> routes(count);
    std::vector<uint16_t> norm(all);
    std::vector<float> rms(s.streams);
    std::vector<StepResult> results(count);
    // Once a ring has advanced there is no reversible suffix. As for a failed
    // step, refuse further decoding until open() replaces the partial state.
    struct Pass {
        Impl &m;
        bool complete = false;
        ~Pass() {
            m.sink = nullptr;
            if (!complete) m.layers.clear();
        }
    } pass{m};
    commit();
    m.sink = sink;
    m.history.insert(m.history.end(), tokens, tokens + count);
    for (size_t j = 0; j < count; ++j) {
        m.pos = start + j;
        auto &h = rows[j].h;
        h.resize(all);
        for (size_t i = 0; i < all; i += d) memcpy(h.data() + i, m.embed + tokens[j] * d, d * 2);
        m.put(-1, "embed", h);
    }
    for (int il = 0; il < layers; ++il) {
        const auto &w = m.layers[il];
        const bool ple = static_cast<uint32_t>(il) == s.ple_layer;
        for (size_t first = 0; first < count; first += plan.dense_width) {
            std::vector<Impl::Column> tile(std::min(plan.dense_width, count - first));
            for (size_t i = 0; i < tile.size(); ++i) {
                m.pos = start + first + i;
                auto &h = rows[first + i].h;
                if (ple) m.ple(il, h);
                const auto order = !il || ple ? NormOrder::kColumns : NormOrder::kPacks;
                hc_norm(s, h.data(), w.attn.norm, order, norm.data(), rms.data());
                std::vector<uint16_t> x;
                m.mix(il, "attn", w.attn, norm, rms, x, &tile[i].inj);
                if (s.qsa[il]) m.project_qsa(il, x, tile[i]);
                else m.project_gdn(il, x, tile[i]);
            }
            for (size_t i = 0; i < tile.size(); ++i) {
                const size_t j = first + i;
                m.pos = start + j;
                auto &row = rows[j];
                const auto &c = tile[i];
                const auto att = s.qsa[il] ? m.finish_qsa(il, c)
                                           : m.finish_gdn(il, c, m.state[il].recurrent.data(), false);
                m.put(il, "attn_out", att);
                hc_combine(s, row.h.data(), att.data(), c.inj.data(), row.h.data());
                m.put(il, "attn_stream", row.h);
                hc_norm(s, row.h.data(), w.mlp.norm, NormOrder::kPacks, norm.data(), rms.data());
                m.mix(il, "mlp", w.mlp, norm, rms, row.xn, &row.inj);
                if (!m.route(il, row.xn, routes[j], err)) return false;
                row.experts.resize(s.top_k * d);
            }
        }
        prefill::schedule(s, il, clock, routes, slots, plan.pool_slots,
                          [&](const prefill::Group *groups, size_t n, const prefill::Pair *pairs) {
            if (m.route_sink) {
                std::vector<uint32_t> ids(n);
                for (size_t i = 0; i < n; ++i) ids[i] = groups[i].id;
                m.route_sink(0, il, ids);
            }
            for (size_t i = 0; i < n; ++i) {
                const auto &g = groups[i];
                for (size_t k = 0; k < g.count; ++k) {
                    const auto pair = pairs[g.begin + k];
                    auto &row = rows[pair.column];
                    m.expert(il, g.id, row.xn.data(), row.experts.data() + pair.rank * d);
                }
            }
        });
        for (size_t j = 0; j < count; ++j) {
            m.pos = start + j;
            auto &row = rows[j];
            std::vector<uint16_t> sub;
            m.combine(il, row.xn, routes[j], row.experts, sub);
            hc_combine(s, row.h.data(), sub.data(), row.inj.data(), row.h.data());
            m.put(il, "stream", row.h);
        }
    }
    for (size_t j = 0; j < count; ++j) {
        m.pos = start + j;
        auto &h = rows[j].h;
        hc_norm(s, h.data(), m.mixer.norm, NormOrder::kPacks, norm.data(), rms.data());
        std::vector<uint16_t> x;
        m.mix(layers, "final", m.mixer, norm, rms, x, nullptr);
        auto &result = results[j];
        result.logits = m.project(m.head, s.vocab, d, x);
        m.put(layers, "logits", result.logits);
        result.next = greedy_token(result.logits.data(), s.vocab);
        if (result.next < 0) {
            err = "a logit is not finite at position " + std::to_string(m.pos);
            return false;
        }
    }
    if (m.mtp)
        for (size_t j = 0; j < count; ++j) m.commit_stream(start + j, rows[j].h);
    m.pos = start + count;
    plan.slots.swap(slots);
    out.swap(results);
    pass.complete = true;
    return true;
}

bool HostDecoder::draft(int64_t token, size_t limit, std::vector<DraftPrediction> &out, std::string &err,
                        const engine::VerifyPrice *price, StageSink *sink) {
    auto &m = *impl_;
    if (!m.mtp || m.layers.empty() || !m.pos || token < 0 || token >= m.s.vocab || limit > m.mtp->options.drafts) {
        err = "draft needs an open MTP decoder, a prefix, a valid token and a limit within the block";
        return false;
    }
    auto &a = *m.mtp;
    a.round_pos = -1;
    a.round_start = a.options.now();
    m.fold();
    const size_t anchor = m.pos - 1;
    // No speculative row survives the call. The next flush uses the verified
    // token and the main streams, even when a proposal happened to be right.
    struct Restore {
        Impl &a;
        size_t anchor;
        ~Restore() { a.resize_qsa(anchor); a.sink = nullptr; }
    } restore{a, anchor};
    a.sink = sink;
    out.clear();
    engine::DraftRule::Round round{};
    if (price) {
        round = a.rule.start(*price, a.options.now() - a.round_start);
        if (!a.rule.try_first(round)) limit = 0;
    }
    const size_t rows = a.options.limit_rows ? draft_rows(m.s, m.history) : m.s.vocab;
    std::vector<int32_t> selection;
    auto h = a.carry;
    a.proposed = {token};
    a.margins.clear();
    for (size_t k = 0; k < limit; ++k) {
        if (price && !a.options.rule.margin && !a.rule.worth(round, 0, 0)) break;
        const double start = a.options.now();
        a.pos = anchor + k;
        DraftPrediction p;
        if (!a.predict(h, a.proposed.back(), selection, rows, p, err)) return false;
        if (price) {
            const double elapsed = a.options.now() - start;
            if (!a.options.rule.margin) a.rule.observe(k, elapsed);
            else if (!a.rule.worth(round, p.margin, elapsed)) break;
        }
        out.push_back(p);
        a.proposed.push_back(p.token);
        a.margins.push_back(p.margin);
        if (round.last) break;
    }
    if (price) a.round_pos = m.pos;
    return true;
}

void HostDecoder::commit() {
    impl_->fold();
    if (impl_->mtp) impl_->mtp->round_pos = -1;
}

bool HostDecoder::rollback(size_t keep, std::string &err, std::optional<size_t> matched) {
    Impl &m = *impl_;
    if (m.layers.empty() || keep > m.reversible) {
        err = "bad rollback";
        return false;
    }
    const auto &s = m.s;
    const size_t pos = m.history.size() - (m.reversible - keep);
    if (m.mtp && m.reversible) {
        auto &a = *m.mtp;
        if (a.round_pos == m.pos - int64_t(m.reversible) && a.proposed.size() == m.reversible &&
            std::equal(a.proposed.begin(), a.proposed.end(), m.history.begin() + a.round_pos)) {
            if (matched && !engine::DraftRule::consistent(a.margins.size(), keep, *matched)) {
                err = "kept positions and matched drafts contradict the verified round";
                return false;
            }
            a.rule.finish(a.margins, keep, a.options.now() - a.round_start, matched);
        }
        a.round_pos = -1;
        a.pending_streams.resize(keep);
    }
    m.history.resize(pos);
    for (size_t i = 0; i < m.state.size(); ++i) {
        auto &st = m.state[i];
        if (!s.qsa[i]) {
            st.pending.resize(keep);
            continue;
        }
        st.keys.resize(pos * s.kv_heads * s.head_dim);
        st.values.resize(st.keys.size());
        st.raw_keys.resize(pos * s.index_dim);
        st.pooled.resize((pos / s.index_ratio) * s.index_dim);
    }
    m.pos = pos;
    m.reversible = keep;
    return true;
}

size_t HostDecoder::state_size() const {
    auto &m = *impl_;
    if (m.layers.empty()) throw std::runtime_error("the decoder is not open");
    size_t bytes = m.session(0, m.pos).bytes(m.pos);
    // A size query cannot commit a forward. Account for the rows a save
    // would flush, including any index groups completed by those rows.
    if (m.mtp && m.pos) {
        const auto &s = m.s;
        const auto &a = *m.mtp;
        const size_t rows = m.pos - 1, old = a.state[0].raw_keys.size() / s.index_dim;
        bytes += 2 * ((rows - old) * (2 * s.kv_heads * s.head_dim + s.index_dim) +
                      (rows / s.index_ratio - old / s.index_ratio) * s.index_dim +
                      (a.carry.empty() ? s.streams * s.hidden : 0));
    }
    return bytes;
}

std::vector<uint8_t> HostDecoder::save_state(uint64_t model) {
    auto &m = *impl_;
    if (m.layers.empty()) throw std::runtime_error("the decoder is not open");
    m.fold();
    if (m.mtp) {
        m.mtp->rule_words = m.mtp->rule.save();
        m.mtp->round_pos = -1;
    }
    auto file = m.session(model, m.pos);
    std::vector<uint8_t> bytes(file.bytes(m.pos));
    file.save(m.history, bytes.data(), bytes.size());
    return bytes;
}

void HostDecoder::load_state(uint64_t model, const std::vector<uint8_t> &bytes, size_t context) {
    auto &m = *impl_;
    if (m.layers.empty()) throw std::runtime_error("the decoder is not open");
    const auto &s = m.s;
    const size_t kv = size_t{s.kv_heads} * s.head_dim;
    const size_t per_row = sizeof(int64_t) + std::count(s.qsa.begin(), s.qsa.end(), true) * (2 * kv + s.index_dim) * 2;
    const size_t pos = engine::SessionState(m.layout(), model).position(bytes.data(), bytes.size(), std::min(context, bytes.size() / per_row));
    // Allocate a candidate sequence, leaving the live decoder untouched on a refusal.
    HostDecoder next;
    auto &candidate = *next.impl_;
    candidate.s = s;
    if (m.mtp) {
        candidate.mtp = std::make_unique<Impl>();
        candidate.mtp->s = s;
        candidate.mtp->options = m.mtp->options;
        candidate.mtp->rule = m.mtp->rule;
    }
    next.restart();
    if (candidate.mtp && pos) {
        candidate.mtp->resize_qsa(pos - 1);
        candidate.mtp->carry.resize(s.hidden * s.streams);
    }
    for (size_t i = 0; i < s.qsa.size(); ++i) {
        if (!s.qsa[i]) continue;
        auto &st = candidate.state[i];
        st.keys.resize(pos * kv);
        st.values.resize(pos * kv);
        st.raw_keys.resize(pos * s.index_dim);
        st.pooled.resize((pos / s.index_ratio) * s.index_dim);
    }
    candidate.session(model, pos).load(bytes.data(), bytes.size(), pos, s.vocab, candidate.history);
    if (m.mtp) {
        auto &a = *candidate.mtp;
        a.rule.load(a.rule_words);
        m.mtp->rule = a.rule;
        m.mtp->state.swap(a.state);
        m.mtp->carry.swap(a.carry);
        m.mtp->pending_streams.clear();
        m.mtp->round_pos = -1;
    }
    m.state.swap(candidate.state);
    m.ple_ring.swap(candidate.ple_ring);
    m.history.swap(candidate.history);
    m.reversible = 0;
    m.pos = pos;
}

struct StageFile::Impl {
    FILE *file = nullptr;
    std::vector<std::string> only;
    bool failed = false;
};

StageFile::StageFile() : impl_(std::make_unique<Impl>()) {}

StageFile::~StageFile() {
    if (impl_->file) fclose(impl_->file);
}

bool StageFile::open(const std::string &path, std::vector<std::string> only, std::string &err) {
    impl_->file = fopen(path.c_str(), "wbx");
    if (!impl_->file) {
        err = "cannot create " + path;
        return false;
    }
    impl_->only = std::move(only);
    impl_->failed = fwrite("STBLSTG1", 1, 8, impl_->file) != 8;
    return !impl_->failed;
}

void StageFile::stage(int64_t pos, int layer, const char *name, StageType type, const void *data, size_t count) {
    Impl &f = *impl_;
    if (!f.file || f.failed) return;
    if (!f.only.empty() && std::find(f.only.begin(), f.only.end(), name) == f.only.end()) return;
    const uint32_t name_len = static_cast<uint32_t>(strlen(name)), kind = static_cast<uint32_t>(type);
    const int32_t layer32 = layer;
    const uint64_t count64 = count, zero = 0;
    const size_t bytes = count * (type == StageType::kBf16 ? 2 : 4);
    const auto write = [&](const void *p, size_t n) { f.failed = f.failed || (n && fwrite(p, 1, n, f.file) != n); };
    write(&pos, 8);
    write(&layer32, 4);
    write(&kind, 4);
    write(&count64, 8);
    write(&name_len, 4);
    write(name, name_len);
    write(&zero, (8 - (4 + name_len) % 8) % 8);
    write(data, bytes);
    write(&zero, (8 - bytes % 8) % 8);
}

bool StageFile::close() {
    Impl &f = *impl_;
    if (!f.file) return false;
    const bool ok = fclose(f.file) == 0 && !f.failed;
    f.file = nullptr;
    return ok;
}

}  // namespace stbl::models::qwen4_moe::metal::reference
