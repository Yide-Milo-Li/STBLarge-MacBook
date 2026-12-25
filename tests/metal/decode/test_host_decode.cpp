// The whole-token host decode on a synthetic five-layer model held in memory: both layer types,
// the n-gram layer, and a context past the indexer's budget. Every recorded stage is computed
// again from the stages it depends on, with the test's own copy of the sequence state, so a
// stage that reads the wrong weights, the wrong input or the wrong history is found where it
// happens.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/reference/dense_ref.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "safetensors.h"

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::models::qwen4_moe::metal::reference;
using namespace stbl::metal::compute;

using Words = std::vector<uint16_t>;

static int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

static ModelShape synthetic() {
    ModelShape s;
    s.hidden = 256, s.vocab = 96, s.experts = 32, s.top_k = 4, s.inter = 64, s.shared_inter = 96;
    s.streams = 4, s.lowrank = 32, s.key_heads = 2, s.value_heads = 4, s.linear_dim = 32;
    s.heads = 4, s.kv_heads = 2, s.head_dim = 32, s.rotary_dim = 16;
    s.index_heads = 2, s.index_dim = 32, s.index_budget = 8, s.index_ratio = 4;
    s.ple_layer = 1, s.ngram_parts = 2, s.ngram_rows = 64, s.eos = 3, s.eps = 1e-6f, s.rope_theta = 1e7f;
    s.qsa = {false, false, true, false, true};
    return s;
}

// Random tensors by name, made on first use. A request for another size than the first is
// refused, as a checkpoint would refuse it.
class MemorySource : public WeightSource {
public:
    std::map<std::string, Words> tensors;
    std::map<std::string, std::vector<int64_t>> ints;

    MemorySource() {
        ints["layer_multipliers"] = {0x5851f42d4c957f2dLL, -0x14057b7ef767814fLL, 0x2545f4914f6cdd1dLL};
        for (int h = 0; h < 16; ++h) {
            ints["ngram_heads_offsets"].push_back(h * 8);
            ints["ngram_heads_vocab_sizes"].push_back(7);
        }
    }

    const uint16_t *words(const std::string &name, size_t count, std::string &err) override {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            const auto ends = [&](const char *tail) { return name.size() >= strlen(tail) && !name.compare(name.size() - strlen(tail), strlen(tail), tail); };
            float scale = 0.08f;
            if (ends("norm.weight") || ends("norm_key.weight") || ends("norm_query.weight") || ends("norm_conv.weight")) scale = 0.25f;
            else if (ends("conv1d.weight") || ends("A_log")) scale = 0.5f;
            else if (ends("dt_bias") || ends("embed_tokens.weight") || name.find("shard_") != std::string::npos) scale = 1.0f;
            it = tensors.emplace(name, make_dense_bf16_vec(count, std::hash<std::string>{}(name), scale)).first;
        }
        if (it->second.size() != count) {
            err = "wrong size for " + name;
            return nullptr;
        }
        return it->second.data();
    }
    const int64_t *integers(const std::string &name, size_t count, std::string &err) override {
        const auto it = ints.find(name.substr(name.rfind('.') + 1));
        if (it == ints.end() || it->second.size() != count) {
            err = "missing integers " + name;
            return nullptr;
        }
        return it->second.data();
    }
    const Words &at(const std::string &name) const { return tensors.at(name); }
};

struct Recorder : StageSink {
    struct Entry {
        StageType type;
        std::vector<uint8_t> bytes;
    };
    std::map<std::string, Entry> stages;

    static std::string key(int64_t pos, int layer, const std::string &name) {
        return std::to_string(pos) + "/" + std::to_string(layer) + "/" + name;
    }
    void stage(int64_t pos, int layer, const char *name, StageType type, const void *data, size_t count) override {
        const size_t bytes = count * (type == StageType::kBf16 ? 2 : 4);
        auto &e = stages[key(pos, layer, name)];
        CHECK(e.bytes.empty());  // each stage once a position
        e.type = type;
        e.bytes.assign(static_cast<const uint8_t *>(data), static_cast<const uint8_t *>(data) + bytes);
    }
    bool has(int64_t pos, int layer, const std::string &name) const { return stages.count(key(pos, layer, name)) != 0; }
    template <typename T>
    std::vector<T> get(int64_t pos, int layer, const std::string &name, StageType type) const {
        const auto it = stages.find(key(pos, layer, name));
        if (it == stages.end() || it->second.type != type) {
            fprintf(stderr, "missing stage %s\n", key(pos, layer, name).c_str());
            ++failures;
            return {};
        }
        std::vector<T> out(it->second.bytes.size() / sizeof(T));
        memcpy(out.data(), it->second.bytes.data(), it->second.bytes.size());
        return out;
    }
    Words w(int64_t pos, int layer, const std::string &name) const { return get<uint16_t>(pos, layer, name, StageType::kBf16); }
    std::vector<float> f(int64_t pos, int layer, const std::string &name) const { return get<float>(pos, layer, name, StageType::kF32); }
    std::vector<int32_t> i(int64_t pos, int layer, const std::string &name) const { return get<int32_t>(pos, layer, name, StageType::kI32); }
};

static Words gemv(const Words &w, size_t rows, size_t k, const Words &x, size_t row0 = 0) {
    Words y(rows);
    if (x.size() != k || w.size() < (row0 + rows) * k) {
        fprintf(stderr, "gemv sizes: %zu rows of %zu from row %zu, matrix %zu, input %zu\n", rows, k, row0, w.size(), x.size());
        ++failures;
        return y;
    }
    gemv_bf16_ref(w.data() + row0 * k, int32_t(rows), int32_t(k), x.data(), nullptr, y.data());
    return y;
}

static bool expect(const Words &got, const Words &want, int64_t pos, int layer, const char *name) {
    if (got == want && !got.empty()) return true;
    fprintf(stderr, "position %lld layer %d: stage %s differs from its recomputation\n", (long long)pos, layer, name);
    ++failures;
    return false;
}

// Python's remainder: the sign of the divisor.
static int64_t floor_mod(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return r != 0 && (r < 0) != (b < 0) ? r + b : r;
}

struct Model {
    ModelShape s = synthetic();
    MemorySource weights;
    std::string root = "model.language_model.";
    std::string layer(int il) const { return root + "layers." + std::to_string(il) + "."; }
};

// The test's own copy of what a sequence carries from one position to the next.
struct Sequence {
    std::vector<int64_t> tokens;
    std::map<int, std::vector<float>> recurrent;
    std::map<int, Words> keys, values, raw_keys, pooled;
    Words ple_ring;
};

// One gated-residual site from its recorded norm.
static void check_site(const Model &m, const Recorder &r, int64_t pos, int layer, const std::string &site, const std::string &prefix, bool inject,
                       const float *rms) {
    const ModelShape &s = m.s;
    const size_t all = s.streams * s.hidden;
    const Words n = r.w(pos, layer, site + "_norm");
    // The sum order of a norm shows in its inverse RMS long before it shows in rounded words.
    CHECK(r.f(pos, layer, site + "_rms") == std::vector<float>(rms, rms + 4));
    const Words down = gemv(m.weights.at(prefix + "input_mix_weight_down.weight"), s.lowrank, all, n);
    expect(r.w(pos, layer, site + "_down"), down, pos, layer, (site + "_down").c_str());
    Words act(s.lowrank), x(s.hidden), inj(s.streams), injl;
    lowrank_act(down.data(), act.size(), act.data());
    expect(r.w(pos, layer, site + "_act"), act, pos, layer, (site + "_act").c_str());
    const Words gate = gemv(m.weights.at(prefix + "input_mix_weight_up.weight"), all, s.lowrank, act);
    expect(r.w(pos, layer, site + "_gate"), gate, pos, layer, (site + "_gate").c_str());
    if (inject) {
        injl = gemv(m.weights.at(prefix + "block_inject_weight.weight"), s.streams, all, n);
        expect(r.w(pos, layer, site + "_inject"), injl, pos, layer, (site + "_inject").c_str());
    }
    hc_mix(s, n.data(), gate.data(), inject ? injl.data() : nullptr, x.data(), inject ? inj.data() : nullptr);
    expect(r.w(pos, layer, site + "_x"), x, pos, layer, (site + "_x").c_str());
    if (inject) expect(r.w(pos, layer, site + "_inj"), inj, pos, layer, (site + "_inj").c_str());
    else CHECK(!r.has(pos, layer, site + "_inj") && !r.has(pos, layer, site + "_inject"));
}

static Words check_gdn(const Model &m, const Recorder &r, Sequence &seq, int64_t pos, int il, const Words &x) {
    const ModelShape &s = m.s;
    const std::string a = m.layer(il) + "linear_attn.";
    const size_t d = s.hidden, channels = gdn_channels(s), v = size_t(s.value_heads) * s.linear_dim;
    const Words qkv = gemv(m.weights.at(a + "in_proj_qkv.weight"), channels, d, x);
    const Words z = gemv(m.weights.at(a + "in_proj_z.weight"), v, d, x);
    const Words pa = gemv(m.weights.at(a + "in_proj_a.weight"), s.value_heads, d, x), pb = gemv(m.weights.at(a + "in_proj_b.weight"), s.value_heads, d, x);
    expect(r.w(pos, il, "gdn_qkv"), qkv, pos, il, "gdn_qkv");
    expect(r.w(pos, il, "gdn_z"), z, pos, il, "gdn_z");
    expect(r.w(pos, il, "gdn_a"), pa, pos, il, "gdn_a");
    expect(r.w(pos, il, "gdn_b"), pb, pos, il, "gdn_b");
    // The history from the inputs recorded at the three positions before.
    Words history(kConvHistory * channels, 0xffff), conv(channels);
    for (int64_t p = std::max<int64_t>(0, pos - 3); p < pos; ++p) {
        const Words before = r.w(p, il, "gdn_qkv");
        memcpy(history.data() + (p % 3) * channels, before.data(), channels * 2);
    }
    gdn_conv(s, qkv.data(), m.weights.at(a + "conv1d.weight").data(), history.data(), pos, conv.data());
    expect(r.w(pos, il, "gdn_conv"), conv, pos, il, "gdn_conv");
    GdnInputs in;
    gdn_prep(s, conv.data(), pa.data(), pb.data(), m.weights.at(a + "A_log").data(), m.weights.at(a + "dt_bias").data(), in);
    CHECK(r.f(pos, il, "gdn_q") == in.q && r.f(pos, il, "gdn_k") == in.k && r.f(pos, il, "gdn_g") == in.g);
    expect(r.w(pos, il, "gdn_beta"), in.beta, pos, il, "gdn_beta");
    auto &state = seq.recurrent[il];
    if (pos == 0) state.assign(size_t(s.value_heads) * s.linear_dim * s.linear_dim, 0.0f);
    Words o(v), gated(v);
    std::vector<float> head_rms(s.value_heads);
    gdn_recurrence(s, in, state.data(), o.data());
    expect(r.w(pos, il, "gdn_o"), o, pos, il, "gdn_o");
    gdn_output(s, o.data(), z.data(), m.weights.at(a + "norm.weight").data(), gated.data(), head_rms.data());
    CHECK(r.f(pos, il, "gdn_rms") == head_rms);
    expect(r.w(pos, il, "gdn_gated"), gated, pos, il, "gdn_gated");
    return gemv(m.weights.at(a + "out_proj.weight"), d, v, gated);
}

static Words check_qsa(const Model &m, const Recorder &r, Sequence &seq, int64_t pos, int il, const Words &x) {
    const ModelShape &s = m.s;
    const std::string a = m.layer(il) + "self_attn.";
    const size_t d = s.hidden, hd = s.head_dim, id = s.index_dim, qrow = size_t(s.heads) * hd, kvrow = size_t(s.kv_heads) * hd;
    const Words qraw = gemv(m.weights.at(a + "q_proj.weight"), 2 * qrow, d, x), kraw = gemv(m.weights.at(a + "k_proj.weight"), kvrow, d, x);
    const Words vraw = gemv(m.weights.at(a + "v_proj.weight"), kvrow, d, x);
    const Words iqk = gemv(m.weights.at(a + "indexer.index_qk_proj.weight"), (s.index_heads + 1) * id, d, x);
    expect(r.w(pos, il, "qsa_qraw"), qraw, pos, il, "qsa_qraw");
    expect(r.w(pos, il, "qsa_kraw"), kraw, pos, il, "qsa_kraw");
    expect(r.w(pos, il, "qsa_v"), vraw, pos, il, "qsa_v");
    expect(r.w(pos, il, "qsa_iqk"), iqk, pos, il, "qsa_iqk");
    Words q(qrow), gate(qrow), k(kvrow), iq(s.index_heads * id), raw(id);
    qk_post(s, qraw.data(), kraw.data(), m.weights.at(a + "q_norm.weight").data(), m.weights.at(a + "k_norm.weight").data(), pos, q.data(), gate.data(), k.data());
    expect(r.w(pos, il, "qsa_q"), q, pos, il, "qsa_q");
    expect(r.w(pos, il, "qsa_k"), k, pos, il, "qsa_k");
    idx_post(s, iqk.data(), m.weights.at(a + "indexer.q_layernorm.weight").data(), pos, iq.data(), raw.data());
    expect(r.w(pos, il, "qsa_iq"), iq, pos, il, "qsa_iq");
    auto &keys = seq.keys[il], &values = seq.values[il], &raws = seq.raw_keys[il], &pooled = seq.pooled[il];
    keys.insert(keys.end(), k.begin(), k.end());
    values.insert(values.end(), vraw.begin(), vraw.end());
    raws.insert(raws.end(), raw.begin(), raw.end());
    const int64_t groups = (pos + 1) / 4;
    if ((pos + 1) % 4 == 0) {
        Words one(id);
        idx_pool(s, raws.data() + (pos - 3) * id, m.weights.at(a + "indexer.k_layernorm.weight").data(), groups - 1, one.data());
        expect(r.w(pos, il, "qsa_pooled"), one, pos, il, "qsa_pooled");
        pooled.insert(pooled.end(), one.begin(), one.end());
    } else {
        CHECK(!r.has(pos, il, "qsa_pooled"));
    }
    std::vector<float> scores;
    if (groups > 2) {  // the budget of 8 keeps two groups
        scores.resize(groups);
        idx_scores(s, iq.data(), pooled.data(), groups, scores.data());
        CHECK(r.f(pos, il, "qsa_scores") == scores);
    } else {
        CHECK(!r.has(pos, il, "qsa_scores"));
    }
    std::vector<int32_t> tokens;
    idx_select(s, scores.data(), pos, tokens);
    CHECK(r.i(pos, il, "qsa_tokens") == tokens);
    CHECK(tokens.size() == size_t(groups > 2 ? 8 + (pos + 1) % 4 : pos + 1));
    Words o(qrow);
    AttentionTrace trace;
    qsa_attention(s, q.data(), gate.data(), keys.data(), values.data(), tokens.data(), tokens.size(), pos, o.data(), &trace);
    CHECK(r.f(pos, il, "qsa_out_f32") == trace.out && r.f(pos, il, "qsa_sum") == trace.sum);
    expect(r.w(pos, il, "qsa_o"), o, pos, il, "qsa_o");
    return gemv(m.weights.at(a + "o_proj.weight"), d, qrow, o);
}

static Words check_moe(const Model &m, const Recorder &r, int64_t pos, int il, const Words &x) {
    const ModelShape &s = m.s;
    const std::string mlp = m.layer(il) + "mlp.";
    const size_t d = s.hidden, inter = s.inter, sh = s.shared_inter;
    const Words logits = gemv(m.weights.at(mlp + "gate.weight"), s.experts, d, x);
    expect(r.w(pos, il, "router_logits"), logits, pos, il, "router_logits");
    // The routes by the definition: softmax, the top_k largest, weights normalized to their sum.
    std::vector<double> p(s.experts);
    double top = -1e300, total = 0;
    for (uint32_t e = 0; e < s.experts; ++e) top = std::max(top, double(bf16_to_f32(logits[e])));
    for (uint32_t e = 0; e < s.experts; ++e) p[e] = std::exp(bf16_to_f32(logits[e]) - top), total += p[e];
    const auto ids = r.i(pos, il, "routes");
    const auto weights = r.f(pos, il, "route_weights");
    CHECK(ids.size() == s.top_k && weights.size() == s.top_k);
    double kept = 0, weight_sum = 0;
    for (uint32_t t = 0; t < s.top_k; ++t) kept += p[ids[t]];
    for (uint32_t t = 0; t < s.top_k; ++t) {
        for (uint32_t e = 0; e < s.experts; ++e) {
            bool chosen = false;
            for (uint32_t u = 0; u < s.top_k; ++u) chosen = chosen || ids[u] == int32_t(e);
            CHECK(chosen || p[e] <= p[ids[t]]);
        }
        CHECK(t == 0 || p[ids[t]] <= p[ids[t - 1]]);
        CHECK(std::fabs(weights[t] - p[ids[t]] / kept) < 1e-5);
        weight_sum += weights[t];
    }
    CHECK(std::fabs(weight_sum - 1) < 1e-5);

    Words gate_up = gemv(m.weights.at(mlp + "shared_expert.gate_proj.weight"), sh, d, x);
    const Words up = gemv(m.weights.at(mlp + "shared_expert.up_proj.weight"), sh, d, x);
    gate_up.insert(gate_up.end(), up.begin(), up.end());
    expect(r.w(pos, il, "shared_gate_up"), gate_up, pos, il, "shared_gate_up");
    Words mid(sh), routed(d), out(d), all_out;
    swiglu_bf16_ref(gate_up.data(), int32_t(sh), mid.data(), nullptr, nullptr);
    expect(r.w(pos, il, "shared_mid"), mid, pos, il, "shared_mid");
    const Words down = gemv(m.weights.at(mlp + "shared_expert.down_proj.weight"), d, sh, mid);
    expect(r.w(pos, il, "shared_down"), down, pos, il, "shared_down");
    const Words gate = gemv(m.weights.at(mlp + "shared_expert_gate.weight"), 1, d, x);
    expect(r.w(pos, il, "shared_gate"), gate, pos, il, "shared_gate");
    for (uint32_t t = 0; t < s.top_k; ++t) {
        const Words gu = gemv(m.weights.at(mlp + "experts.gate_up_proj"), 2 * inter, d, x, size_t(ids[t]) * 2 * inter);
        Words em(inter);
        swiglu_bf16_ref(gu.data(), int32_t(inter), em.data(), nullptr, nullptr);
        const Words eo = gemv(m.weights.at(mlp + "experts.down_proj"), d, inter, em, size_t(ids[t]) * d);
        all_out.insert(all_out.end(), eo.begin(), eo.end());
    }
    expect(r.w(pos, il, "expert_out"), all_out, pos, il, "expert_out");
    weighted_sum_bf16_ref(all_out.data(), 0, s.top_k, int32_t(d), weights.data(), routed.data(), nullptr, nullptr, 0);
    expect(r.w(pos, il, "routed"), routed, pos, il, "routed");
    moe_combine_ref(gate[0], down.data(), routed.data(), int32_t(d), out.data(), nullptr, nullptr);
    expect(r.w(pos, il, "moe_out"), out, pos, il, "moe_out");
    return out;
}

static Words check_ple(const Model &m, const Recorder &r, Sequence &seq, int64_t pos, int il, const Words &h) {
    const ModelShape &s = m.s;
    const std::string p = m.layer(il) + "ple.", e = p + "ple_embedding.";
    const size_t d = s.hidden, all = s.streams * d, row = d / 16;
    // The hash written out: the token, the one before and the one before that, each replaced by
    // the end-of-sequence token when it lies before the sequence or behind such a token.
    const int64_t eos = s.eos, t0 = seq.tokens[pos];
    const bool cut1 = pos < 1 || seq.tokens[pos - 1] == eos, cut2 = cut1 || pos < 2 || seq.tokens[pos - 2] == eos;
    const int64_t t1 = cut1 ? eos : seq.tokens[pos - 1], t2 = cut2 ? eos : seq.tokens[pos - 2];
    const auto &mult = m.weights.ints.at("layer_multipliers");
    const uint64_t mix2 = uint64_t(t0) * uint64_t(mult[0]) ^ uint64_t(t1) * uint64_t(mult[1]), mix3 = mix2 ^ uint64_t(t2) * uint64_t(mult[2]);
    std::vector<int32_t> rows;
    Words emb;
    for (int head = 0; head < 16; ++head) {
        const int64_t global = floor_mod(int64_t(head < 8 ? mix2 : mix3), 7) + head * 8;
        rows.push_back(int32_t(global));
        const Words &shard = m.weights.at(e + "ngram_embedding.shard_" + std::to_string(global / s.ngram_rows) + ".weight");
        emb.insert(emb.end(), shard.begin() + (global % s.ngram_rows) * row, shard.begin() + (global % s.ngram_rows + 1) * row);
    }
    CHECK(r.i(pos, il, "ple_rows") == rows);
    expect(r.w(pos, il, "ple_e"), emb, pos, il, "ple_e");
    const Words key = gemv(m.weights.at(p + "key_proj.weight"), all, d, emb), value = gemv(m.weights.at(p + "value_proj.weight"), d, d, emb);
    expect(r.w(pos, il, "ple_key"), key, pos, il, "ple_key");
    expect(r.w(pos, il, "ple_value"), value, pos, il, "ple_value");
    if (pos == 0) seq.ple_ring.assign(size_t(kPleRing) * all, 0);
    Words out = h;
    PleTrace trace;
    ple_update(s, out.data(), key.data(), value.data(), m.weights.at(p + "norm_key.weight").data(), m.weights.at(p + "norm_query.weight").data(),
               m.weights.at(p + "norm_conv.weight").data(), m.weights.at(p + "conv1d.weight").data(), seq.ple_ring.data(), pos, &trace);
    CHECK(r.f(pos, il, "ple_dot") == std::vector<float>(trace.dot, trace.dot + 4) && r.f(pos, il, "ple_conv_f32") == trace.conv);
    CHECK(r.w(pos, il, "ple_gate") == Words(trace.gate, trace.gate + 4));
    expect(r.w(pos, il, "ple_stream"), out, pos, il, "ple_stream");
    return out;
}

static void check_position(const Model &m, const Recorder &r, Sequence &seq, int64_t pos, const StepResult &result) {
    const ModelShape &s = m.s;
    const size_t d = s.hidden, all = s.streams * d;
    const int layers = int(s.qsa.size());
    Words h;
    const Words &table = m.weights.at(m.root + "embed_tokens.weight");
    for (int st = 0; st < 4; ++st) h.insert(h.end(), table.begin() + seq.tokens[pos] * d, table.begin() + (seq.tokens[pos] + 1) * d);
    expect(r.w(pos, -1, "embed"), h, pos, -1, "embed");
    Words n(all), res(all);
    float rms[4];
    for (int il = 0; il < layers; ++il) {
        const bool ple = uint32_t(il) == s.ple_layer;
        const std::string base = m.layer(il);
        if (ple) h = check_ple(m, r, seq, pos, il, h);
        else CHECK(!r.has(pos, il, "ple_stream"));
        // Layer 0 and the n-gram layer norm their input in the columns order. The others take the
        // norm the layer before computed in the packs order.
        hc_norm(s, h.data(), m.weights.at(base + "attn_hyper_connection.hc_norm.weight").data(), il == 0 || ple ? NormOrder::kColumns : NormOrder::kPacks, n.data(), rms);
        expect(r.w(pos, il, "attn_norm"), n, pos, il, "attn_norm");
        check_site(m, r, pos, il, "attn", base + "attn_hyper_connection.", true, rms);
        const Words x = r.w(pos, il, "attn_x");
        const Words att = s.qsa[il] ? check_qsa(m, r, seq, pos, il, x) : check_gdn(m, r, seq, pos, il, x);
        expect(r.w(pos, il, "attn_out"), att, pos, il, "attn_out");
        hc_combine(s, h.data(), att.data(), r.w(pos, il, "attn_inj").data(), res.data());
        expect(r.w(pos, il, "attn_stream"), res, pos, il, "attn_stream");
        hc_norm(s, res.data(), m.weights.at(base + "mlp_hyper_connection.hc_norm.weight").data(), NormOrder::kPacks, n.data(), rms);
        expect(r.w(pos, il, "mlp_norm"), n, pos, il, "mlp_norm");
        check_site(m, r, pos, il, "mlp", base + "mlp_hyper_connection.", true, rms);
        const Words sub = check_moe(m, r, pos, il, r.w(pos, il, "mlp_x"));
        h.assign(all, 0);
        hc_combine(s, res.data(), sub.data(), r.w(pos, il, "mlp_inj").data(), h.data());
        expect(r.w(pos, il, "stream"), h, pos, il, "stream");
    }
    hc_norm(s, h.data(), m.weights.at(m.root + "hyper_connection_mixer.hc_norm.weight").data(), NormOrder::kPacks, n.data(), rms);
    expect(r.w(pos, layers, "final_norm"), n, pos, layers, "final_norm");
    check_site(m, r, pos, layers, "final", m.root + "hyper_connection_mixer.", false, rms);
    const Words logits = gemv(m.weights.at("lm_head.weight"), s.vocab, d, r.w(pos, layers, "final_x"));
    expect(r.w(pos, layers, "logits"), logits, pos, layers, "logits");
    CHECK(result.logits == logits);
    int32_t best = 0;
    for (uint32_t v = 1; v < s.vocab; ++v) {
        if (bf16_to_f32(logits[v]) > bf16_to_f32(logits[best])) best = int32_t(v);
    }
    CHECK(result.next == best);
}

static void test_gemv() {
    // Above the size that starts threads, with a column count that is not a multiple of 32.
    for (auto [rows, k] : std::initializer_list<std::pair<size_t, size_t>>{{4099, 520}, {7, 100}, {1, 2048}}) {
        const Words w = make_dense_bf16_vec(rows * k, 3 + rows, 1.0f), x = make_dense_bf16_vec(k, 4 + k, 2.0f);
        const Words want = gemv(w, rows, k, x);
        for (unsigned threads : {1u, 3u, 16u}) {
            Words got(rows);
            gemv_rounded(w.data(), rows, k, x.data(), got.data(), threads);
            CHECK(got == want);
        }
    }
    const uint16_t logits[5] = {0x3f80, 0x4000, 0xc000, 0x4000, 0x3f00};
    CHECK(greedy_token(logits, 5) == 1);  // the first of two equal maxima
    const uint16_t bad[3] = {0x3f80, 0x7f80, 0x4000};
    CHECK(greedy_token(bad, 3) == -1);
}

// The synthetic model as a checkpoint directory: one shard whose data starts at an odd offset,
// so no tensor is aligned in the mapping, and a config.json with the sizes of the shape.
static void write_checkpoint(const Model &m, const std::string &dir) {
    const ModelShape &s = m.s;
    std::ostringstream header, index, config;
    std::string data;
    index << "{\"weight_map\": {";
    header << "{";
    bool first = true;
    const auto add = [&](const std::string &name, const char *dtype, const std::string &shape, const void *bytes, size_t size) {
        header << (first ? "" : ",") << "\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[" << shape << "],\"data_offsets\":["
               << data.size() << "," << data.size() + size << "]}";
        index << (first ? "" : ",") << "\"" << name << "\": \"model.safetensors\"";
        data.append(static_cast<const char *>(bytes), size);
        first = false;
    };
    const bool mtp = m.weights.tensors.count("mtp.fc_embedding.weight");
    std::map<std::string, std::string> shapes;
    if (mtp) {
        for (const auto &table : {decode_tensors(s), mtp_tensors(s)}) {
            for (const auto &tensor : table) {
                auto &shape = shapes[tensor.name];
                for (auto dim : tensor.shape) shape += (shape.empty() ? "" : ",") + std::to_string(dim);
            }
        }
    }
    for (const auto &[name, words] : m.weights.tensors) {
        const bool shard = name.find("shard_") != std::string::npos;
        const std::string shape = shard ? std::to_string(s.ngram_rows) + "," + std::to_string(s.hidden / 16) : std::to_string(words.size());
        add(name, "BF16", mtp ? shapes.at(name) : shape, words.data(), words.size() * 2);
    }
    const std::string hash = m.layer(int(s.ple_layer)) + "ple.ple_embedding.";
    for (const auto &[name, values] : m.weights.ints) add(hash + name, "I64", std::to_string(values.size()), values.data(), values.size() * 8);
    header << "}";
    std::string h = header.str();
    if ((8 + h.size()) % 2 == 0) h += ' ';
    const uint64_t hlen = h.size();
    std::ofstream shard(dir + "/model.safetensors", std::ios::binary);
    shard.write(reinterpret_cast<const char *>(&hlen), 8);
    shard << h << data;
    index << "}}";
    std::ofstream(dir + "/model.safetensors.index.json") << index.str();
    config << "{\"model_type\": \"qwen4_moe\", \"architectures\": [\"Qwen4MoeForConditionalGeneration\"], \"text_config\": {"
           << (mtp ? "\"mtp_num_hidden_layers\": 1, " : "")
           << "\"hidden_size\": " << s.hidden << ", \"vocab_size\": " << s.vocab << ", \"num_hidden_layers\": " << s.qsa.size()
           << ", \"num_experts\": " << s.experts << ", \"num_experts_per_tok\": " << s.top_k << ", \"moe_intermediate_size\": " << s.inter
           << ", \"shared_expert_intermediate_size\": " << s.shared_inter << ", \"hc_count\": 4, \"hc_lowrank\": " << s.lowrank
           << ", \"linear_num_key_heads\": " << s.key_heads << ", \"linear_num_value_heads\": " << s.value_heads
           << ", \"linear_key_head_dim\": " << s.linear_dim << ", \"linear_value_head_dim\": " << s.linear_dim
           << ", \"linear_conv_kernel_dim\": 4, \"num_attention_heads\": " << s.heads << ", \"num_key_value_heads\": " << s.kv_heads
           << ", \"head_dim\": " << s.head_dim << ", \"indexer_n_heads\": " << s.index_heads << ", \"indexer_head_dim\": " << s.index_dim
           << ", \"indexer_budget\": " << s.index_budget << ", \"indexer_compress_ratio\": 4, \"indexer_kv_heads\": 1"
           << ", \"output_gate_type\": \"sigmoid\", \"ple_conv_kernel_size\": 4, \"ple_embed_dim\": " << s.hidden
           << ", \"ngram_size\": 3, \"heads_per_ngram\": 8, \"split_ngram_parts\": " << s.ngram_parts << ", \"eos_token_id\": " << s.eos
           << ", \"rms_norm_eps\": 0.000001, \"ple_layer_ids\": [" << s.ple_layer + 1 << "], \"layer_types\": [";
    for (size_t i = 0; i < s.qsa.size(); ++i) config << (i ? ", " : "") << (s.qsa[i] ? "\"full_attention\"" : "\"linear_attention\"");
    config << "], \"rope_parameters\": {\"partial_rotary_factor\": " << double(s.rotary_dim) / s.head_dim << ", \"rope_theta\": 10000000}}}";
    std::ofstream(dir + "/config.json") << config.str();
}

// The stages of a file written by StageFile, by position, layer and name.
static std::map<std::string, Recorder::Entry> read_stage_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::map<std::string, Recorder::Entry> out;
    CHECK(bytes.size() >= 8 && bytes.compare(0, 8, "STBLSTG1") == 0);
    size_t at = 8;
    while (at + 28 <= bytes.size()) {
        int64_t pos;
        int32_t layer;
        uint32_t type, name_len;
        uint64_t count;
        memcpy(&pos, bytes.data() + at, 8), memcpy(&layer, bytes.data() + at + 8, 4), memcpy(&type, bytes.data() + at + 12, 4);
        memcpy(&count, bytes.data() + at + 16, 8), memcpy(&name_len, bytes.data() + at + 24, 4);
        at += 28;
        const std::string name = bytes.substr(at, name_len);
        at += name_len + (8 - (4 + name_len) % 8) % 8;
        const size_t size = count * (type == 0 ? 2 : 4);
        if (type > 2 || at + size > bytes.size()) break;
        auto &e = out[Recorder::key(pos, layer, name)];
        e.type = StageType(type);
        e.bytes.assign(bytes.begin() + at, bytes.begin() + at + size);
        at += size + (8 - size % 8) % 8;
    }
    CHECK(at == bytes.size());
    return out;
}

// The same sequence read back from a checkpoint directory, through the stage file and through
// the command-line tool, and one layer at a time with its input replaced.
static void test_checkpoint(const Model &m, const Recorder &recorder, const Sequence &seq, const std::vector<Words> &all_logits, const char *tool) {
    const ModelShape &s = m.s;
    char pattern[] = "/tmp/stbl_host_decode.XXXXXX";
    const char *made = mkdtemp(pattern);
    CHECK(made != nullptr);
    if (!made) return;
    const std::string dir = made;
    write_checkpoint(m, dir);
    CkptMeta meta;
    std::string err;
    ComputeError shape_err;
    ModelShape parsed;
    CHECK(meta.open(dir, err));
    CHECK(!model_shape(meta, parsed, shape_err) && shape_err.message == "unsupported Qwen4 BF16 decode shape");
    CHECK(config_shape(meta, parsed, shape_err));
    parsed.ngram_rows = s.ngram_rows;
    CHECK(parsed.hidden == s.hidden && parsed.vocab == s.vocab && parsed.experts == s.experts && parsed.top_k == s.top_k && parsed.inter == s.inter &&
          parsed.shared_inter == s.shared_inter && parsed.streams == s.streams && parsed.lowrank == s.lowrank && parsed.key_heads == s.key_heads &&
          parsed.value_heads == s.value_heads && parsed.linear_dim == s.linear_dim && parsed.heads == s.heads && parsed.kv_heads == s.kv_heads &&
          parsed.head_dim == s.head_dim && parsed.rotary_dim == s.rotary_dim && parsed.index_heads == s.index_heads && parsed.index_dim == s.index_dim &&
          parsed.index_budget == s.index_budget && parsed.index_ratio == s.index_ratio && parsed.ple_layer == s.ple_layer &&
          parsed.ngram_parts == s.ngram_parts && parsed.eos == s.eos && parsed.eps == s.eps && parsed.rope_theta == s.rope_theta && parsed.qsa == s.qsa);

    auto source = open_checkpoint(dir, err);
    CHECK(source != nullptr);
    if (!source) return;
    CHECK(!source->words("lm_head.weight", 5, err) && !source->words("absent", 5, err) && !source->integers("lm_head.weight", 3072, err));
    HostDecoder decoder;
    CHECK(decoder.open(parsed, *source, 2, err));
    const int64_t count = 14;
    // qsa_tokens has an odd count at most positions: its data needs padding in the file.
    const std::vector<std::string> kept = {"stream", "routes", "route_weights", "logits", "qsa_tokens"};
    {
        StageFile file;
        CHECK(file.open(dir + "/stages.bin", kept, err));
        CHECK(!StageFile().open(dir + "/stages.bin", kept, err));  // an existing file is kept
        StepResult result;
        for (int64_t pos = 0; pos < count; ++pos) {
            CHECK(decoder.step(seq.tokens[pos], result, &file, err) && result.logits == all_logits[pos]);
        }
        CHECK(file.close());
    }
    const auto check_file = [&](const std::string &path) {
        const auto stages = read_stage_file(path);
        size_t expected = 0;
        for (const auto &[key, entry] : recorder.stages) {
            const std::string name = key.substr(key.rfind('/') + 1);
            if (std::stoll(key) >= count || std::find(kept.begin(), kept.end(), name) == kept.end()) continue;
            ++expected;
            const auto it = stages.find(key);
            CHECK(it != stages.end() && it->second.type == entry.type && it->second.bytes == entry.bytes);
        }
        CHECK(stages.size() == expected && expected == size_t(count) * (3 * s.qsa.size() + 1 + 2));
    };
    check_file(dir + "/stages.bin");

    // Forcing: with every layer's input replaced by the stream this decode recorded, each layer
    // gives the output it gave. With the streams of another position instead, a layer follows
    // its replaced input and not the one the decode computed.
    const size_t all = s.streams * s.hidden, layers = s.qsa.size();
    struct Replay : StepForcing {
        const Recorder *recorder;
        int64_t shift = 0;
        std::vector<Words> held;
        std::vector<int> asked;
        const uint16_t *layer_input(int64_t pos, int layer) override {
            asked.push_back(layer);
            if (layer == 0) return nullptr;
            held.push_back(recorder->w(pos + shift, layer - 1, "stream"));
            return held.back().data();
        }
    } replay;
    replay.recorder = &recorder;
    decoder.restart();
    Recorder forced;
    StepResult result;
    for (int64_t pos = 0; pos < 6; ++pos) {
        replay.asked.clear();
        CHECK(decoder.step(seq.tokens[pos], result, &forced, err, &replay) && result.logits == all_logits[pos]);
        CHECK(replay.asked.size() == layers + 1 && replay.asked.back() == int(layers));
        for (size_t il = 0; il < layers; ++il) CHECK(forced.w(pos, int(il), "stream") == recorder.w(pos, int(il), "stream"));
    }
    decoder.restart();
    replay.shift = 20;
    Recorder shifted;
    for (int64_t pos = 0; pos < 3; ++pos) {
        CHECK(decoder.step(seq.tokens[pos], result, &shifted, err, &replay));
        for (size_t il = 1; il < layers; ++il) {
            // The layer started from the other position's stream: its norm is that stream's.
            Words n(all);
            const bool ple = il == s.ple_layer;
            const Words input = ple ? shifted.w(pos, int(il), "ple_stream") : recorder.w(pos + 20, int(il) - 1, "stream");
            hc_norm(s, input.data(), m.weights.at(m.layer(int(il)) + "attn_hyper_connection.hc_norm.weight").data(),
                    ple ? NormOrder::kColumns : NormOrder::kPacks, n.data());
            CHECK(shifted.w(pos, int(il), "attn_norm") == n && shifted.w(pos, int(il), "stream") != recorder.w(pos, int(il), "stream"));
        }
        Words n(all);
        hc_norm(s, recorder.w(pos + 20, int(layers) - 1, "stream").data(), m.weights.at(m.root + "hyper_connection_mixer.hc_norm.weight").data(), NormOrder::kPacks, n.data());
        CHECK(shifted.w(pos, int(layers), "final_norm") == n);
    }

    if (tool) {
        {
            std::ofstream ids(dir + "/ids.txt");
            for (int64_t pos = 0; pos < count; ++pos) ids << seq.tokens[pos] << '\n';
            std::ofstream force(dir + "/force.bin", std::ios::binary);
            for (int64_t pos = 2; pos < count; ++pos) {
                for (size_t il = 0; il < layers; ++il) {
                    const Words w = recorder.w(pos, int(il), "stream");
                    force.write(reinterpret_cast<const char *>(w.data()), std::streamsize(w.size() * 2));
                }
            }
        }
        const std::string base = std::string(tool) + " --ckpt " + dir + " --ids " + dir + "/ids.txt --any-shape --stages stream,routes,route_weights,logits,qsa_tokens";
        CHECK(system((base + " --threads 2 --out " + dir + "/tool.bin > " + dir + "/tool.log").c_str()) == 0);
        check_file(dir + "/tool.bin");
        CHECK(system((base + " --forward 8 --out " + dir + "/batch.bin > " + dir + "/batch.log").c_str()) == 0);
        check_file(dir + "/batch.bin");
        CHECK(system((base + " --forward 9 --out " + dir + "/bad.bin 2> " + dir + "/width.log").c_str()) != 0);
        CHECK(system((base + " --force " + dir + "/force.bin --force-from 2 --out " + dir + "/forced.bin > " + dir + "/forced.log").c_str()) == 0);
        check_file(dir + "/forced.bin");
        const auto log_has = [&](const std::string &name, const std::string &text) {
            std::ifstream in(dir + "/" + name);
            const std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (all.find(text) == std::string::npos) {
                fprintf(stderr, "%s lacks \"%s\":\n%s\n", name.c_str(), text.c_str(), all.c_str());
                ++failures;
            }
        };
        // The forced file starts at position 2: the first two positions ran on their own streams.
        log_has("forced.log", "layer inputs forced at positions 2 to " + std::to_string(count - 1) + ", the other positions free");

        // Streams of other positions, all layers forced, and the same from position 5 on only for
        // layers 1 and 2: there layer 3 reads what layer 2 computed instead of the file.
        {
            std::ofstream force(dir + "/shifted.bin", std::ios::binary);
            for (int64_t pos = 0; pos < count; ++pos) {
                for (size_t il = 0; il < layers; ++il) {
                    const Words w = recorder.w(pos + 20, int(il), "stream");
                    force.write(reinterpret_cast<const char *>(w.data()), std::streamsize(w.size() * 2));
                }
            }
        }
        const std::string shifted = base + " --force " + dir + "/shifted.bin --force-from 0";
        CHECK(system((shifted + " --out " + dir + "/all.bin > " + dir + "/all.log").c_str()) == 0);
        CHECK(system((shifted + " --force-layers 2 --force-layers-from 5 --out " + dir + "/part.bin > " + dir + "/part.log").c_str()) == 0);
        CHECK(system((shifted + " --force-layers " + std::to_string(layers) + " --out " + dir + "/full.bin > " + dir + "/full.log").c_str()) == 0);
        log_has("all.log", "layer inputs forced at positions 0 to " + std::to_string(count - 1) + "\n");
        // --at adds single positions before --from.
        CHECK(system((base + " --from 11 --at 2,7 --out " + dir + "/at.bin > " + dir + "/at.log").c_str()) == 0);
        {
            const auto tool_stages = read_stage_file(dir + "/tool.bin"), at = read_stage_file(dir + "/at.bin");
            size_t expected = 0;
            for (const auto &[key, entry] : tool_stages) {
                const int64_t pos = std::stoll(key);
                if (pos != 2 && pos != 7 && pos < 11) continue;
                ++expected;
                CHECK(at.count(key) && at.at(key).bytes == entry.bytes);
            }
            CHECK(expected > 0 && at.size() == expected);
        }
        log_has("part.log", "forced at positions 0 to " + std::to_string(count - 1) + " (from position 5 only layers 1 to 2)");
        const auto all_forced = read_stage_file(dir + "/all.bin"), part = read_stage_file(dir + "/part.bin"), full = read_stage_file(dir + "/full.bin");
        // Every layer and the final mixer: the same as without the option.
        CHECK(full.size() == all_forced.size());
        for (const auto &[key, entry] : all_forced) CHECK(full.count(key) && full.at(key).bytes == entry.bytes);
        for (int64_t pos = 0; pos < count; ++pos) {
            for (size_t il = 0; il <= layers; ++il) {
                const std::string name = il == layers ? "logits" : "stream";
                const auto key = Recorder::key(pos, int(il), name);
                CHECK(all_forced.count(key) && part.count(key));
                if (!all_forced.count(key) || !part.count(key)) continue;
                const bool same = all_forced.at(key).bytes == part.at(key).bytes;
                CHECK(same == (pos < 5 || il < 3));
            }
        }
        // Refused: the production shape, an existing output, streams that are not whole positions.
        CHECK(system((std::string(tool) + " --ckpt " + dir + " --ids " + dir + "/ids.txt --out " + dir + "/pin.bin 2> " + dir + "/pin.log").c_str()) != 0);
        CHECK(system((base + " --out " + dir + "/tool.bin 2> " + dir + "/again.log").c_str()) != 0);
        CHECK(system((base + " --force " + dir + "/ids.txt --out " + dir + "/short.bin 2> " + dir + "/short.log").c_str()) != 0);
        CHECK(system((base + " --force-layers 1 --out " + dir + "/alone.bin 2> " + dir + "/alone.log").c_str()) != 0);
        CHECK(system((shifted + " --force-layers-from 3 --out " + dir + "/from.bin 2> " + dir + "/from.log").c_str()) != 0);
        CHECK(system((shifted + " --force-layers " + std::to_string(layers + 1) + " --out " + dir + "/many.bin 2> " + dir + "/many.log").c_str()) != 0);
    }
    std::filesystem::remove_all(dir);
}

static void test_forwards(Model &m, const std::vector<int64_t> &ids, const Recorder &serial, const std::vector<Words> &logits) {
    static_assert(kForwardWidth == HostDecoder::kMaxPositions);
    RouteSelection routes[8];
    for (uint32_t j = 0; j < 8; ++j) {
        routes[j].top_k = 8;
        for (uint32_t r = 0; r < 8; ++r) routes[j].expert_ids[r] = j * 8 + r;
    }
    CHECK(forward_routes(routes, 8).size() == 64);
    routes[7].expert_ids[6] = 3;
    const auto plan = forward_routes(routes, 8);
    CHECK(plan.size() == 63 && plan[3].pairs.size() == 2 && plan[3].pairs.back().column == 7 &&
          plan[3].pairs.back().rank == 6 && plan.back().id == 63);
    HostDecoder decoder;
    std::string err;
    CHECK(decoder.open(m.s, m.weights, 1, err));
    std::vector<StepResult> rows;
    StepResult one;
    std::vector<std::vector<uint8_t>> states;
    states.push_back(decoder.save_state(42));
    for (auto token : ids) {
        CHECK(decoder.step(token, one, nullptr, err));
        states.push_back(decoder.save_state(42));
    }
    decoder.restart();
    CHECK(!decoder.forward(nullptr, 1, rows, nullptr, err));
    CHECK(!decoder.forward(ids.data(), 0, rows, nullptr, err));
    CHECK(!decoder.forward(ids.data(), 9, rows, nullptr, err));
    auto chunk = [&](size_t start, size_t count, Recorder *record) {
        CHECK(decoder.forward(ids.data() + start, count, rows, record, err));
        CHECK(decoder.position() == int64_t(start + count) && rows.size() == count);
        for (size_t j = 0; j < count; ++j) {
            CHECK(rows[j].logits == logits[start + j]);
            CHECK(rows[j].next == greedy_token(logits[start + j].data(), m.s.vocab));
        }
    };
    for (size_t n = 1; n <= 8; ++n) {
        decoder.restart();
        Recorder recorder;
        for (size_t p = 0; p < ids.size(); p += n) chunk(p, std::min(n, ids.size() - p), &recorder);
        CHECK(recorder.stages.size() == serial.stages.size());
        for (const auto &[key, e] : serial.stages) {
            const auto it = recorder.stages.find(key);
            CHECK(it != recorder.stages.end() && it->second.type == e.type && it->second.bytes == e.bytes);
        }
        for (size_t cut = 1; cut < n; ++cut) {
            decoder.restart();
            chunk(0, cut, nullptr);
            chunk(cut, n - cut, nullptr);
            chunk(n, 8, nullptr);
        }
        // Change every discarded input. Replaying the same suffix would hide
        // stale pooled keys and overwritten rows at a ring wrap.
        for (size_t start : {0u, 3u, 7u, 10u, 16u, 19u}) {
            for (size_t keep = 0; keep <= n; ++keep) {
                decoder.restart();
                for (size_t p = 0; p < start; p += 8) chunk(p, std::min<size_t>(8, start - p), nullptr);
                auto trial = ids;
                for (size_t p = start + keep; p < start + n; ++p) trial[p] = (ids[p] + 1) % m.s.vocab;
                CHECK(decoder.forward(trial.data() + start, n, rows, nullptr, err));
                const int64_t bad[] = {0, m.s.vocab};
                CHECK(!decoder.forward(bad, 2, rows, nullptr, err));
                CHECK(!decoder.rollback(n + 1, err));
                CHECK(decoder.rollback(keep, err));
                CHECK(!decoder.rollback(keep + 1, err));
                const size_t pos = start + keep;
                CHECK(decoder.position() == int64_t(pos));
                CHECK(decoder.step(ids[pos], one, nullptr, err));
                CHECK(one.logits == logits[pos]);
                CHECK(!decoder.rollback(1, err));
                chunk(pos + 1, 8, nullptr);
                CHECK(decoder.save_state(42) == states[pos + 9]);
            }
        }
    }
    puts("checked widths 1..8, every split, all 264 rollbacks and their continuations");
    for (size_t prefix : {0u, 7u, 11u, 17u}) {
        decoder.restart();
        for (size_t p = 0; p < prefix; p += 8) chunk(p, std::min<size_t>(8, prefix - p), nullptr);
        chunk(prefix, 8, nullptr);
        CHECK(decoder.rollback(3, err));
        const auto saved = decoder.save_state(42);
        CHECK(!decoder.rollback(1, err));
        chunk(prefix + 3, 8, nullptr);
        const auto after = decoder.save_state(42);
        decoder.restart();
        for (size_t p = 0; p < prefix + 3; ++p) CHECK(decoder.step(ids[p], one, nullptr, err));
        CHECK(decoder.save_state(42) == saved);
        decoder.restart();
        decoder.load_state(42, saved);
        chunk(prefix + 3, 8, nullptr);
        CHECK(decoder.save_state(42) == after);
        // A load ends the forward before it: none of its positions can be kept or dropped.
        decoder.load_state(42, saved);
        chunk(prefix + 3, 8, nullptr);
        decoder.load_state(42, saved);
        CHECK(!decoder.rollback(1, err) && decoder.position() == int64_t(prefix + 3));
        chunk(prefix + 3, 8, nullptr);
        CHECK(decoder.save_state(42) == after);
    }
}

// One gated-residual site from its norm, for rows no recorder saw.
static Words site_x(const Model &m, const std::string &prefix, const Words &n) {
    const ModelShape &s = m.s;
    const size_t all = s.streams * s.hidden;
    const Words down = gemv(m.weights.at(prefix + "input_mix_weight_down.weight"), s.lowrank, all, n);
    Words act(s.lowrank), x(s.hidden), inj(s.streams);
    lowrank_act(down.data(), act.size(), act.data());
    const Words gate = gemv(m.weights.at(prefix + "input_mix_weight_up.weight"), all, s.lowrank, act);
    const Words inject = gemv(m.weights.at(prefix + "block_inject_weight.weight"), s.streams, all, n);
    hc_mix(s, n.data(), gate.data(), inject.data(), x.data(), inj.data());
    return x;
}

// The draft layer's input as mtp.cu defines it: fc_hidden on every normed stream plus
// fc_embedding on the normed embedding of the token that follows. The hidden norm takes one
// variance over all streams, or with per_stream one for each stream and its slice of the weight.
static Words draft_feedback(const Model &m, const Words &embedding, const Words &h, int64_t token, bool per_stream) {
    const ModelShape &s = m.s;
    const size_t d = s.hidden, all = d * s.streams;
    const auto &w = m.weights;
    ModelShape one = s;
    one.streams = 1;
    Words e(d), n(all), x;
    hc_norm(one, embedding.data() + token * d, w.at("mtp.pre_fc_norm_embedding.weight").data(), NormOrder::kColumns, e.data(), nullptr);
    const Words &hidden_norm = w.at("mtp.pre_fc_norm_hidden.weight");
    if (per_stream) {
        for (size_t at = 0; at < all; at += d) hc_norm(one, h.data() + at, hidden_norm.data() + at, NormOrder::kColumns, n.data() + at, nullptr);
    } else {
        one.hidden = all;
        hc_norm(one, h.data(), hidden_norm.data(), NormOrder::kColumns, n.data(), nullptr);
    }
    const Words embed = gemv(w.at("mtp.fc_embedding.weight"), d, d, e);
    for (size_t at = 0; at < all; at += d) {
        const Words stream = gemv(w.at("mtp.fc_hidden.weight"), d, d, Words(n.begin() + at, n.begin() + at + d));
        for (size_t i = 0; i < d; ++i) x.push_back(f32_to_bf16_rne(bf16_to_f32(embed[i]) + bf16_to_f32(stream[i])));
    }
    return x;
}

// One position's K and V of the draft layer and, with `index`, its index key and the pooled
// key of a group it completes. check_qsa's cache writes without a recorder to compare with.
static void draft_cache_row(const Model &m, Sequence &seq, int64_t pos, const Words &x, bool index, Words *q_out = nullptr,
                            Words *gate_out = nullptr) {
    const ModelShape &s = m.s;
    const std::string a = m.layer(0) + "self_attn.";
    const size_t d = s.hidden, id = s.index_dim, qrow = size_t(s.heads) * s.head_dim, kvrow = size_t(s.kv_heads) * s.head_dim;
    const Words qraw = gemv(m.weights.at(a + "q_proj.weight"), 2 * qrow, d, x), kraw = gemv(m.weights.at(a + "k_proj.weight"), kvrow, d, x);
    const Words vraw = gemv(m.weights.at(a + "v_proj.weight"), kvrow, d, x);
    Words q(qrow), gate(qrow), k(kvrow);
    qk_post(s, qraw.data(), kraw.data(), m.weights.at(a + "q_norm.weight").data(), m.weights.at(a + "k_norm.weight").data(), pos, q.data(), gate.data(), k.data());
    seq.keys[0].insert(seq.keys[0].end(), k.begin(), k.end());
    seq.values[0].insert(seq.values[0].end(), vraw.begin(), vraw.end());
    if (q_out) *q_out = q;
    if (gate_out) *gate_out = gate;
    if (!index) return;
    const Words iqk = gemv(m.weights.at(a + "indexer.index_qk_proj.weight"), (s.index_heads + 1) * id, d, x);
    Words iq(s.index_heads * id), raw(id);
    idx_post(s, iqk.data(), m.weights.at(a + "indexer.q_layernorm.weight").data(), pos, iq.data(), raw.data());
    auto &raws = seq.raw_keys[0];
    raws.insert(raws.end(), raw.begin(), raw.end());
    if ((pos + 1) % s.index_ratio) return;
    Words pooled(id);
    idx_pool(s, raws.data() + (pos + 1 - s.index_ratio) * id, m.weights.at(a + "indexer.k_layernorm.weight").data(), (pos + 1) / s.index_ratio - 1, pooled.data());
    seq.pooled[0].insert(seq.pooled[0].end(), pooled.begin(), pooled.end());
}

// Every stage of a draft round from the draft layer's own tensors: the rows a flush wrote for
// the committed positions, the anchor with its selection, the later steps on that selection,
// the routed and shared experts, the draft mixer and the shared head. `fed` holds the tokens
// of positions 0 to the anchor, `main` their recorded streams, `first` the token drafted after.
static void draft_steps(Model &m, const Recorder &main, const Recorder &rec, const std::vector<int64_t> &fed, int64_t first,
                        const std::vector<DraftPrediction> &guesses, bool per_stream) {
    const ModelShape &s = m.s;
    const size_t d = s.hidden, all = d * s.streams, qrow = size_t(s.heads) * s.head_dim;
    const int anchor = int(fed.size()) - 1, last = int(s.qsa.size()) - 1;
    const Words &embedding = m.weights.at(m.root + "embed_tokens.weight");
    // The layer checks name tensors through Model::layer. Point them at the draft layer.
    struct Names {
        Model &m;
        std::string saved;
        explicit Names(Model &model) : m(model), saved(model.root) { m.root = "mtp."; }
        ~Names() { m.root = saved; }
    } names(m);
    const std::string base = m.layer(0), attn = base + "attn_hyper_connection.", mlp = base + "mlp_hyper_connection.";
    const std::string mixer = "mtp.hyper_connection_mixer.";
    Sequence seq;
    Words n(all), res(all);
    float rms[4];
    for (int p = 0; p < anchor; ++p) {
        const Words x0 = draft_feedback(m, embedding, main.w(p, last, "stream"), fed[p + 1], per_stream);
        hc_norm(s, x0.data(), m.weights.at(attn + "hc_norm.weight").data(), NormOrder::kColumns, n.data(), rms);
        draft_cache_row(m, seq, p, site_x(m, attn, n), true);
    }
    Words h = main.w(anchor, last, "stream");
    std::vector<int32_t> selected;
    for (size_t k = 0; k < guesses.size(); ++k) {
        const int pos = anchor + int(k);
        const Words x0 = draft_feedback(m, embedding, h, k ? guesses[k - 1].token : first, per_stream);
        expect(rec.w(pos, 0, "mtp_feedback"), x0, pos, 0, "mtp_feedback");
        hc_norm(s, x0.data(), m.weights.at(attn + "hc_norm.weight").data(), NormOrder::kColumns, n.data(), rms);
        expect(rec.w(pos, 0, "attn_norm"), n, pos, 0, "attn_norm");
        check_site(m, rec, pos, 0, "attn", attn, true, rms);
        const Words x = rec.w(pos, 0, "attn_x");
        Words att;
        if (!k) {
            att = check_qsa(m, rec, seq, pos, 0, x);
            selected = rec.i(pos, 0, "qsa_tokens");
        } else {
            // A later step writes no index key. It attends to the anchor's choice and every
            // draft position up to its own, never to a new ranking of speculative keys.
            CHECK(!rec.has(pos, 0, "qsa_iqk") && !rec.has(pos, 0, "qsa_scores") && !rec.has(pos, 0, "qsa_pooled"));
            selected.push_back(pos);
            CHECK(rec.i(pos, 0, "qsa_tokens") == selected);
            Words q, gate, o(qrow);
            draft_cache_row(m, seq, pos, x, false, &q, &gate);
            expect(rec.w(pos, 0, "qsa_q"), q, pos, 0, "qsa_q");
            AttentionTrace trace;
            qsa_attention(s, q.data(), gate.data(), seq.keys[0].data(), seq.values[0].data(), selected.data(), selected.size(), pos, o.data(), &trace);
            expect(rec.w(pos, 0, "qsa_o"), o, pos, 0, "qsa_o");
            att = gemv(m.weights.at(base + "self_attn.o_proj.weight"), d, qrow, o);
        }
        hc_combine(s, x0.data(), att.data(), rec.w(pos, 0, "attn_inj").data(), res.data());
        expect(rec.w(pos, 0, "attn_stream"), res, pos, 0, "attn_stream");
        hc_norm(s, res.data(), m.weights.at(mlp + "hc_norm.weight").data(), NormOrder::kPacks, n.data(), rms);
        expect(rec.w(pos, 0, "mlp_norm"), n, pos, 0, "mlp_norm");
        check_site(m, rec, pos, 0, "mlp", mlp, true, rms);
        const Words sub = check_moe(m, rec, pos, 0, rec.w(pos, 0, "mlp_x"));
        h.assign(all, 0);
        hc_combine(s, res.data(), sub.data(), rec.w(pos, 0, "mlp_inj").data(), h.data());
        expect(rec.w(pos, 0, "stream"), h, pos, 0, "stream");
        hc_norm(s, h.data(), m.weights.at(mixer + "hc_norm.weight").data(), NormOrder::kPacks, n.data(), rms);
        expect(rec.w(pos, 1, "final_norm"), n, pos, 1, "final_norm");
        check_site(m, rec, pos, 1, "final", mixer, false, rms);
        auto logits = rec.w(pos, 1, "logits");
        CHECK(logits.size() >= 2 && logits.size() <= s.vocab);
        expect(logits, gemv(m.weights.at("lm_head.weight"), logits.size(), d, rec.w(pos, 1, "final_x")), pos, 1, "logits");
        const auto &p = guesses[k];
        CHECK(p.token == greedy_token(logits.data(), logits.size()));
        const float best = bf16_to_f32(logits[p.token]);
        logits[p.token] = 0xff7f;
        CHECK(p.alternate == greedy_token(logits.data(), logits.size()) && p.margin == best - bf16_to_f32(logits[p.alternate]));
    }
}

// The fixture makes a tensor when the decoder first asks for it, so a step that reads another
// layer's tensor in its place leaves the right name missing here.
static void check_draft_steps(Model &m, const Recorder &main, const Recorder &rec, const std::vector<int64_t> &fed, int64_t first,
                              const std::vector<DraftPrediction> &guesses, bool per_stream) {
    try {
        draft_steps(m, main, rec, fed, first, guesses, per_stream);
    } catch (const std::out_of_range &) {
        fprintf(stderr, "FAIL the decoder never loaded a tensor of the draft layer\n");
        ++failures;
    }
}

// The rule of core/spec.cu written out for a serial drafter without a confidence output, so
// that DraftRule is held to the formula and not to itself. Times are given, not measured.
struct SpecRule {
    int mode;          // STBL_CONF_DYN_VER
    bool margin;       // STBL_CONF_MARGIN
    double w1, w2;     // the acceptance curve, fixed while the calibration is off
    double b, hm, m;   // dc_b, dc_hm, dc_m: the round's fixed part, the first step, a later step
    double tok = 3.2, sec = 0.22;

    // A round at the verify price a + s positions: `flush` seconds before the first step,
    // steps[k] seconds for draft k and margins[k] its logit gap. Returns the drafts to verify.
    int round(double a, double s, double draft_s, double flush, const std::vector<double> &steps, const std::vector<float> &margins) {
        b = 0.9 * b + 0.1 * flush;
        const double H = std::max(hm - m, 0.0), rate = tok / sec;
        const auto score = [&](int nv, double tokens) {
            const double draft = mode ? b + (nv ? H + nv * m : 0.0) : draft_s;
            const double seconds = draft + a + s * (nv + 1);
            return mode == 2 ? rate * seconds - tokens : seconds / tokens;
        };
        const auto right = [&](double gap) { return 1 / (1 + std::exp(-(margin ? w1 + w2 * gap : -0.1))); };
        const auto step = [&](int k) { (k ? m : hm) = 0.9 * (k ? m : hm) + 0.1 * steps[k]; };
        double acc = 1, tokens = 1, best = score(0, tokens);
        int nv = 0;
        for (int k = 0; k < int(steps.size()); ++k) {
            // Not worth it even at an optimistic gap of 4: the head is never read.
            if (margin && k == 0 && !(score(1, 1 + right(4.0)) < best)) break;
            if (margin) step(k);
            acc *= right(margin ? margins[k] : 0.0);
            tokens += acc;
            const double v = score(k + 1, tokens);
            if (!(v < best)) break;
            best = v, nv = k + 1;
            if (!margin) step(k);
        }
        return nv;
    }
    void verdict(int keep, double elapsed) { tok = 0.97 * tok + keep, sec = 0.97 * sec + elapsed; }
};

// DraftRule driven as HostDecoder::draft drives it.
static int rule_round(stbl::metal::engine::DraftRule &rule, bool margin, stbl::metal::engine::VerifyPrice price, double flush,
                      const std::vector<double> &steps, const std::vector<float> &margins) {
    auto r = rule.start(price, flush);
    if (!rule.try_first(r)) return 0;
    int n = 0;
    for (size_t k = 0; k < steps.size(); ++k) {
        if (margin) {
            if (!rule.worth(r, margins[k], steps[k])) break;
        } else {
            if (!rule.worth(r, 0, 0)) break;
            rule.observe(k, steps[k]);
        }
        ++n;
        if (r.last) break;
    }
    return n;
}

// Every mode against the written-out rule over prices and step times on both sides of each
// decision, several rounds each so the moving averages and the rate carry over.
static void test_rule_costs() {
    using namespace stbl::metal::engine;
    const std::vector<std::vector<float>> gaps = {{6, 5, 4, 3, 2, 1, 0.5f}, {0.25f, 3, 3, 3, 3, 3, 3}, {8, 8, 8, 0, 0, 0, 0}, {2, 2, 2, 2, 2, 2, 2}};
    std::map<int, int> seen;
    int cases = 0;
    for (int mode = 0; mode < 3; ++mode)
    for (bool margin : {true, false})
    for (double a : {0.02, 0.3})
    for (double s : {0.0005, 0.02})
    for (double prior : {0.0005, 0.03})
    for (double first : {0.001, 0.06})
    for (double later : {0.0002, 0.008})
    for (double flush : {0.0, 0.05}) {
        RuleConfig config;
        config.dynamic = mode;
        config.margin = margin;
        config.calibrate = false;
        config.step_seconds = prior;
        DraftRule rule(config);
        SpecRule spec{mode, margin, config.intercept, config.slope, 0, prior, prior};
        for (size_t i = 0; i < 6; ++i) {
            const auto &gap = gaps[(i + cases) % gaps.size()];
            // Step times drift from round to round so no average sits at its fixed point.
            std::vector<double> steps(7, later * (1 + 0.5 * i));
            steps[0] = first * (1 + 0.25 * i);
            const double draft_s = 0.01 * (i % 3);
            const int want = spec.round(a, s, draft_s, flush * (i + 1), steps, gap);
            const int got = rule_round(rule, margin, {a, s, draft_s}, flush * (i + 1), steps, gap);
            CHECK(got == want);
            ++seen[want];
            const int keep = std::min(want + 1, 1 + int((i * 3 + cases) % 8));
            const double elapsed = flush + first + want * later + a + s * (want + 1);
            spec.verdict(keep, elapsed);
            rule.finish(std::vector<float>(gap.begin(), gap.begin() + want), keep, elapsed);
            const auto words = rule.save();
            CHECK(words[0] == spec.b && words[1] == spec.hm && words[2] == spec.m && words[3] == spec.tok && words[4] == spec.sec);
            // With the calibration off a verdict leaves the curve where the load put it.
            CHECK(words[5 + 3 * DraftCal::kBins] == config.intercept && words[5 + 3 * DraftCal::kBins + 1] == config.slope && words.back() == 0);
        }
        ++cases;
    }
    // The sweep is no check unless it reaches both ends and the counts between.
    CHECK(seen.size() == 8);
    for (int n = 0; n <= 7; ++n) CHECK(seen[n] >= 8);
}

static void test_rule() {
    using namespace stbl::metal::engine;
    RuleConfig config;
    config.dynamic = 0;
    DraftRule rule(config);
    const auto initial = rule.save();
    auto r = rule.start({0.1, 0.01, 0}, 0);
    CHECK(rule.try_first(r));
    CHECK(rule.worth(r, 4, 0.01));
    CHECK(rule.worth(r, 2, 0.01));
    CHECK(!rule.worth(r, 0, 0.01));
    rule.finish({4, 2, 5}, 2, 0.05);
    const auto learned = rule.save();
    DraftCal ref;
    ref.start(config.intercept, config.slope);
    ref.add(4, true);
    ref.add(2, false);
    ref.fit();
    double words[DraftCal::kWords];
    ref.save(words);
    CHECK(learned.back() == 2 && std::equal(words, words + DraftCal::kWords, learned.begin() + 5));
    rule.reset();
    CHECK(rule.save() == initial);
    // Every outcome of three verified drafts and every cut of what it allows. The labels depend
    // on the drafts that matched alone, the rate on the tokens kept alone.
    const std::vector<float> gaps{4, 2, 5};
    for (size_t matched = 0; matched <= gaps.size(); ++matched) {
        ref.start(config.intercept, config.slope);
        for (size_t i = 0; i < matched; ++i) ref.add(gaps[i], true);
        if (matched < gaps.size()) ref.add(gaps[matched], false);
        ref.fit();
        ref.save(words);
        for (size_t keep = 1; keep <= matched + 1; ++keep) {
            rule.reset();
            rule.finish(gaps, keep, 0.05, matched);
            const auto cut = rule.save();
            CHECK(std::equal(words, words + DraftCal::kWords, cut.begin() + 5));
            CHECK(cut[3] == 0.97 * initial[3] + keep && cut[4] == 0.97 * initial[4] + 0.05);
        }
        // With the matches not given, the round counts as kept whole.
        rule.reset();
        rule.finish(gaps, matched + 1, 0.05);
        CHECK(std::equal(words, words + DraftCal::kWords, rule.save().begin() + 5));
    }
    // A block dropped with its anchor teaches nothing.
    rule.reset();
    rule.finish(gaps, 0, 0.05, 2);
    CHECK(rule.save().back() == 0);
    rule.reset();
    for (const auto &[keep, matched] : {std::pair<size_t, size_t>{1, 4}, {3, 1}, {1, SIZE_MAX}, {5, 3}}) {
        try { rule.finish(gaps, keep, 0.05, matched); CHECK(false); } catch (const std::invalid_argument &) {}
        CHECK(rule.save() == initial);
    }
    rule.load(learned);
    CHECK(rule.save() == learned);
    auto bad = learned;
    ++bad.back();
    try { rule.load(bad); CHECK(false); } catch (const std::runtime_error &) {}
    CHECK(rule.save() == learned);
    for (int mode : {1, 2}) {
        config.dynamic = mode;
        config.step_seconds = 0.5;
        DraftRule costly(config);
        CHECK(!costly.try_first(costly.start({0.01, 0.001, 0}, 0)));
        config.step_seconds = 0.0001;
        DraftRule cheap(config);
        CHECK(cheap.try_first(cheap.start({0.01, 0.001, 1}, 0)));
    }
}

// VerifyCost of stbl/run.py as the Metal library sets it up: what a caller hands the rule.
struct VerifyFit {
    double a, s;  // the prior. Only its shape counts once a block is measured.
    double w = 0, n = 0, nn = 0, t = 0, nt = 0;
    void add(double width, double seconds) {
        for (double *sum : {&w, &n, &nn, &t, &nt}) *sum *= 0.97;
        w += 1, n += width, nn += width * width, t += seconds, nt += width * seconds;
    }
    stbl::metal::engine::VerifyPrice price() const {
        if (w <= 0) return {a, s, 0};
        const double width = n / w, level = t / w, prior = s * level / (a + s * width);
        const double fit = std::max((nt - n * level + 4 * prior) / (std::max(nn - n * width, 0.0) + 4), 0.0);
        return {level - fit * width, fit, 0};
    }
};

// A greedy answer on a clock that only the work moves. One position and each further one take the
// averages of the edit-8000 runs in docs/metal/phase5-m5pro-draft-length.json. The draft steps
// average the 7 ms of its faster run with drafts.
struct Answer {
    static constexpr double kSingle = 0.0538, kWider = 0.029, kFirst = 0.010, kLater = 0.007, kFlush = 0.0005;
    struct Guess { bool right; float margin; };
    std::function<Guess(size_t)> text;  // the draft of each token
    int stalled = -1;                   // in the fourth round, the draft step that takes 0.4 s
    std::vector<unsigned> drafts;       // offered in each round
    std::vector<size_t> at;             // the token each round starts at
    double seconds = 0;

    void run(stbl::metal::engine::DraftRule &rule, VerifyFit &fit, size_t tokens) {
        for (size_t token = 0; token < tokens;) {
            auto r = rule.start(fit.price(), kFlush);
            double elapsed = kFlush;
            std::vector<float> margins;
            if (rule.try_first(r)) {
                for (size_t k = 0; k < 7; ++k) {
                    const double step = drafts.size() == 3 && int(k) == stalled ? 0.4 : k ? kLater : kFirst;
                    elapsed += step;
                    const float margin = text(token + k).margin;
                    if (!rule.worth(r, margin, step)) break;
                    margins.push_back(margin);
                    if (r.last) break;
                }
            }
            size_t right = 0;
            while (right < margins.size() && text(token + right).right) ++right;
            const double verify = kSingle + kWider * margins.size();
            fit.add(margins.size() + 1, verify);
            elapsed += verify;
            seconds += elapsed;
            rule.finish(margins, right + 1, elapsed, right);
            drafts.push_back(margins.size());
            at.push_back(token);
            token += right + 1;
        }
    }
    int longest() const {
        int best = 0, streak = 0;
        for (unsigned n : drafts) best = std::max(best, streak = n ? 0 : streak + 1);
        return best;
    }
};

// The gate reads step prices and a fit that only a draft can change. Three ways it shuts for more
// than 100 rounds, and what the retry does about each.
static void test_rule_streak() {
    using namespace stbl::metal::engine;
    const auto play = [](bool retry, bool carried, size_t tokens, auto text, int stalled = -1) {
        RuleConfig config;
        config.step_seconds = 0.0008;
        config.retry = retry;
        DraftRule rule(config);
        VerifyFit fit{0.0163, 0.0061};  // the model's bytes at 230 GB/s
        // The answer before it left its blocks in the fit: 12 single tokens and 40 of six positions.
        if (carried) for (int i = 0; i < 52; ++i) {
            const int drafts = i % 13 < 3 ? 0 : 5;
            fit.add(drafts + 1, Answer::kSingle + Answer::kWider * drafts);
        }
        Answer answer;
        answer.text = text;
        answer.stalled = stalled;
        answer.run(rule, fit, tokens);
        return std::make_pair(answer, rule.save());
    };

    // Two confident first drafts are wrong. All later ones are right, and the rule does not ask.
    const auto early = [](size_t token) { return Answer::Guess{token > 1, token > 1 ? 9.0f : 6.0f}; };
    const auto stuck = play(false, true, 256, early).first, freed = play(true, true, 256, early).first;
    CHECK(stuck.longest() > 100 && freed.longest() <= int(DraftRule::kRetryRounds));
    CHECK(freed.seconds < stuck.seconds);
    // The two decide alike up to the first retry, which offers one draft.
    const size_t same = std::mismatch(freed.drafts.begin(), freed.drafts.end(), stuck.drafts.begin()).first - freed.drafts.begin();
    CHECK(same < freed.drafts.size() && freed.drafts[same] == 1 && !stuck.drafts[same]);
    // It was right, so the next round goes on with the margins it reads.
    CHECK(*std::max_element(freed.drafts.begin() + same, freed.drafts.end()) == 7);

    // One step takes 0.4 s, a first one and a later one. The average keeps it for good.
    const auto right = [](size_t) { return Answer::Guess{true, 9.0f}; };
    for (int stalled : {0, 1}) {
        const auto [shut, frozen] = play(false, false, 1000, right, stalled);
        CHECK(shut.longest() > 900 && frozen[1 + stalled] > 0.04);
        const auto [open, renewed] = play(true, false, 1000, right, stalled);
        CHECK(open.longest() <= int(DraftRule::kRetryRounds) && open.drafts.back() == 7);
        CHECK(renewed[1] < 0.011 && renewed[2] < 0.011);
        // The one retry is enough: no second streak.
        CHECK(std::count(open.drafts.begin(), open.drafts.end(), 0u) == open.longest());
    }

    // The waits bound the cost of the retries, not of the rule at the price they renew. Every draft
    // is wrong here at a small margin. The first retry opens the gate, and each later round pays for
    // a step whose draft it refuses, as the rule does with neither the slow step nor the setting.
    const auto poor = [](size_t) { return Answer::Guess{false, 0.5f}; };
    const auto quiet = play(false, false, 1000, poor, 0).first, failing = play(true, false, 1000, poor, 0).first;
    const auto usual = play(false, false, 1000, poor).first;
    CHECK(std::count(failing.drafts.begin(), failing.drafts.end(), 0u) >= 980);
    CHECK(failing.seconds > 1.15 * quiet.seconds && std::abs(failing.seconds / usual.seconds - 1) < 0.01);

    // Drafts fail for 300 tokens and are right from then on.
    const auto change = [](size_t token) { return Answer::Guess{token >= 300, token >= 300 ? 9.0f : 5.0f}; };
    const auto resumed = [](const Answer &a) {
        for (size_t i = 0; i < a.drafts.size(); ++i) if (a.at[i] >= 300 && a.drafts[i] > 1) return a.at[i];
        return size_t{1000};
    };
    const auto late = play(false, false, 1000, change).first, again = play(true, false, 1000, change).first;
    CHECK(late.longest() > 200 && resumed(again) <= 300 + 4 * size_t(DraftRule::kRetryRounds) && resumed(again) < resumed(late));
}

// The waits between retries at a constant price, where a draft has a chance of 5% and every step
// takes 20 ms. A failed retry costs 30 ms and a round without a draft 40 ms.
static void test_rule_retry() {
    using namespace stbl::metal::engine;
    RuleConfig config;
    config.intercept = -3;
    config.slope = 0;
    config.calibrate = false;
    config.step_seconds = 0.02;
    config.retry = true;
    const VerifyPrice price{0.03, 0.01, 0};
    double step = config.step_seconds;
    const auto go = [&](DraftRule &rule, size_t matched, const VerifyPrice &p, bool margin = true) {
        const int n = rule_round(rule, margin, p, 0, std::vector<double>(7, step), std::vector<float>(7, 4));
        const size_t right = std::min(matched, size_t(n));
        rule.finish(std::vector<float>(n, 4), right + 1, std::max(0.0, step * n + p.fixed + p.slope * (n + 1)), right);
        return n;
    };
    // The rounds without a draft before the next one, whose drafts are then right or wrong.
    const auto wait = [&](DraftRule &rule, size_t matched, const VerifyPrice &p, bool margin = true) {
        for (int n = 0; n < 1000; ++n) if (const int drafts = go(rule, matched, p, margin)) { CHECK(drafts == 1); return n; }
        return 1000;
    };
    // 50 * 30 / 40 rounds, so that the retry costs at most 2% of them, then half and a quarter of that.
    DraftRule rule(config);
    for (int rounds : {38, 76, 152, 152}) CHECK(wait(rule, 0, price) == rounds);
    CHECK(0.03 <= 0.02 * 38 * 0.04 && 0.03 <= 0.01 * 76 * 0.04 && 0.03 <= 0.005 * 152 * 0.04);
    // Two tokens in 70 ms beat two rounds of 40 ms: the next round tries again. The first failure
    // after that waits like any other.
    CHECK(wait(rule, 1, price) == 152 && go(rule, 1, price) == 1 && go(rule, 0, price) == 1);
    CHECK(wait(rule, 0, price) == 76);

    // A right draft that costs more than the round it saves is a failure as well.
    step = 0.04;
    rule.reset();
    for (int rounds : {38, 100, 200, 200}) CHECK(wait(rule, 1, price) == rounds);
    step = config.step_seconds;

    // The step of one retry replaces an average that has stood still, whichever of the two it is.
    for (int average : {1, 2}) {
        rule.reset();
        auto words = rule.save();
        words[average] = 0.4;
        rule.load(words);
        CHECK(wait(rule, 0, price) == 50 && rule.save()[average] < 0.03);
    }
    // At this price the gate opens and a margin of 0 is refused. Those rounds measured their step,
    // so a slow one in the retry counts once.
    RuleConfig usual;
    usual.step_seconds = 0.02;
    usual.retry = true;
    DraftRule open(usual);
    for (int i = 0; i < 26; ++i) CHECK(rule_round(open, true, {0.0395, 0.0005, 0}, 0, {0.02}, {0}) == 0);
    CHECK(rule_round(open, true, {0.0395, 0.0005, 0}, 0, {0.4}, {0}) == 1 && open.save()[1] < 0.06);

    // A new sequence and a loaded one start over, in the middle of a streak, after a failure and
    // after a retry that paid. The session holds nothing about it.
    for (bool load : {false, true}) for (size_t matched : {0, 1}) {
        const auto renew = [&] {
            const auto words = rule.save();
            if (load) rule.load(words);
            else rule.reset();
        };
        renew();
        for (int i = 0; i < 30; ++i) CHECK(!go(rule, 0, price));
        renew();
        CHECK(wait(rule, matched, price) == 38);
        renew();
        CHECK(wait(rule, 0, price) == 38);
    }
    config.retry = false;
    DraftRule off(config);
    rule.reset();
    for (int i = 0; i < 38; ++i) CHECK(!go(rule, 0, price) && !go(off, 0, price) && rule.save() == off.save());
    CHECK(wait(off, 0, price) == 1000);
    config.retry = true;

    // The rounds of a caller that allows no draft pay for the retry too. It stays due.
    rule.reset();
    for (int i = 0; i < 60; ++i) rule.finish({}, (rule.start(price, 0), 1), 0.04);
    CHECK(wait(rule, 0, price) == 0 && wait(rule, 0, price) == 76);
    // A block without a verdict failed. One dropped with its anchor did as well. One cut to the
    // anchor's token was still right.
    const auto offer = [&] {
        rule.reset();
        for (int i = 0; i < 38; ++i) go(rule, 0, price);
        auto r = rule.start(price, 0);
        CHECK(rule.try_first(r) && rule.worth(r, 4, step) && r.last);
    };
    offer();
    CHECK(wait(rule, 0, price) == 76);
    offer();
    rule.finish({4}, 0, 0.07, 1);
    CHECK(wait(rule, 0, price) == 76);
    offer();
    rule.finish({4}, 1, 0.07, 1);
    CHECK(wait(rule, 0, price) == 0);
    // An offer the rule makes by itself ends the back-off.
    rule.reset();
    CHECK(wait(rule, 0, price) == 38 && go(rule, 0, {10, 0, 0}) > 1 && wait(rule, 0, price) == 38);

    // A price above a round, or none at all, waits as long as one round per retry asks for.
    for (const VerifyPrice &p : {VerifyPrice{0, 1, 0}, VerifyPrice{0, 0, 0}, VerifyPrice{-0.02, 0.01, 0}}) {
        rule.reset();
        CHECK(wait(rule, 0, p) == int(DraftRule::kRetryRounds));
    }
    for (int mode : {0, 1, 2}) for (bool margin : {true, false}) {
        config.dynamic = mode;
        config.margin = margin;
        DraftRule other(config);
        // Without margins the chance is 48%, which this price still refuses.
        CHECK(wait(other, 0, {0.02, 0.02, 0}, margin) == 50 && go(other, 0, {0.02, 0.02, 0}, margin) == 0);
    }
    // The callers time a draft with the wall clock. One that was set back gives a negative time, which counts as none.
    config.dynamic = 0;
    DraftRule back(config), zero(config);
    CHECK(back.start({0.03, 0.01, -0.07}, 0).best == zero.start({0.03, 0.01, 0}, 0).best);
}

static void test_draft(Model &m) {
    auto wide = m.s;
    wide.vocab = 66000;
    wide.eos = 65000;
    CHECK(draft_rows(wide, {0, 8191, 65000, 65500}) == 8192);
    CHECK(draft_rows(wide, {8192}) == 16384 && draft_rows(wide, {64999}) == wide.vocab);
    const auto tie = draft_top_two({0xbf80, 0x4000, 0x4000});
    CHECK(tie.token == 1 && tie.alternate == 2 && tie.margin == 0);
    CHECK(draft_top_two({0x3f80, 0x7f80}).token == -1 && draft_top_two({1}).token == -1);
    const auto &s = m.s;
    MtpConfig cfg;
    cfg.now = [] { return 0.0; };
    std::string err;
    HostDecoder serial, spec;
    CHECK(serial.open(s, m.weights, 1, err));
    std::vector<std::vector<uint32_t>> hints;
    cfg.hint = [&](int64_t p, const auto &ids) {
        CHECK(p >= 0 && ids.size() == s.top_k);
        hints.push_back(ids);
    };
    CHECK(spec.open(s, m.weights, 1, err, {}, &cfg));
    cfg.hint = {};
    std::vector<DraftPrediction> guesses;
    CHECK(!spec.draft(1, 7, guesses, err));
    StepResult result;
    Recorder main;
    constexpr int anchor = 15;
    for (int i = 0; i <= anchor; ++i) {
        CHECK(serial.step(i, result, nullptr, err));
        const auto want = result.logits;
        CHECK(spec.step(i, result, &main, err) && result.logits == want);
    }
    const auto prefix = spec.save_state(42);
    CHECK(hints.size() == anchor);
    const int next = result.next;
    CHECK(!spec.draft(-1, 7, guesses, err) && !spec.draft(next, 8, guesses, err));
    CHECK(!serial.draft(next, 7, guesses, err));
    unsigned calls[2] = {};
    spec.set_route_sink([&](uint32_t g, uint32_t layer, const std::vector<uint32_t> &ids) {
        CHECK(g < 2 && layer < (g ? 1 : s.qsa.size()) && ids.size() >= s.top_k);
        ++calls[g];
    });
    Recorder rec;
    CHECK(spec.draft(next, 7, guesses, err, nullptr, &rec));
    CHECK(guesses.size() == 7 && calls[1] == 7 && !calls[0] && spec.save_state(42) == prefix);
    CHECK(rec.i(anchor, 0, "qsa_tokens").size() == s.index_budget && rec.has(anchor, 0, "qsa_scores") && rec.has(anchor, 0, "qsa_pooled"));
    std::vector<int64_t> fed(anchor + 1);
    for (int i = 0; i <= anchor; ++i) fed[i] = i;
    check_draft_steps(m, main, rec, fed, next, guesses, false);
    // Build the correct path independently. Inject the first mismatch at each
    // depth, including no mismatch, and compare every surviving logit and byte.
    std::vector<int64_t> path{next};
    std::vector<StepResult> truth, rows;
    std::vector<std::vector<uint8_t>> states{prefix};
    HostDecoder clean;
    CHECK(clean.open(s, m.weights, 1, err, {}, &cfg));
    clean.load_state(42, prefix);
    std::vector<std::vector<uint32_t>> expected_hints;
    clean.set_route_sink([&](uint32_t g, uint32_t, const auto &ids) {
        if (g == 1) expected_hints.push_back(ids);
    });
    for (int i = 0; i < 9; ++i) {
        CHECK(clean.draft(path.back(), 1, guesses, err));
        CHECK(serial.step(path.back(), result, nullptr, err));
        truth.push_back(result);
        CHECK(clean.step(path.back(), result, nullptr, err) && result.logits == truth.back().logits);
        states.push_back(clean.save_state(42));
        path.push_back(result.next);
    }
    for (size_t keep = 0; keep <= 8; ++keep) {
        spec.load_state(42, prefix);
        hints.clear();
        CHECK(spec.draft(next, 7, guesses, err));
        std::vector<int64_t> ids(path.begin(), path.begin() + 8);
        for (size_t i = keep; i < ids.size(); ++i) ids[i] = (ids[i] + 1) % s.vocab;
        CHECK(spec.forward(ids.data(), ids.size(), rows, nullptr, err));
        for (size_t i = 0; i < keep; ++i) CHECK(rows[i].logits == truth[i].logits && rows[i].next == path[i + 1]);
        if (keep && keep < 8) CHECK(rows[keep - 1].next != ids[keep]);
        CHECK(spec.state_size() == states[8].size());
        CHECK(spec.rollback(keep, err));
        CHECK(spec.state_size() == states[keep].size());
        Recorder after, expected;
        CHECK(spec.draft(path[keep], 2, guesses, err, nullptr, &after));
        CHECK(hints.size() == keep && expected_hints.size() >= keep &&
              std::equal(hints.begin(), hints.end(), expected_hints.begin()));
        CHECK(spec.save_state(42) == states[keep]);
        clean.load_state(42, states[keep]);
        CHECK(clean.draft(path[keep], 2, guesses, err, nullptr, &expected));
        for (int i = 0; i < 2; ++i) CHECK(after.w(anchor + keep + i, 1, "logits") == expected.w(anchor + keep + i, 1, "logits"));
        CHECK(spec.step(path[keep], result, nullptr, err) && result.logits == truth[keep].logits);
    }
    CHECK(calls[0] == 18 * s.qsa.size());
    using stbl::metal::engine::DraftRule;
    using stbl::metal::engine::VerifyPrice;
    // A fixed block is no rule round. Verifying exactly what it proposed teaches the rule nothing.
    spec.load_state(42, prefix);
    CHECK(spec.rule_state() == DraftRule(cfg.rule).save());
    CHECK(spec.draft(next, 7, guesses, err));
    std::vector<int64_t> block{next};
    for (auto g : guesses) block.push_back(g.token);
    CHECK(spec.forward(block.data(), block.size(), rows, nullptr, err) && spec.rollback(1, err));
    CHECK(spec.rule_state() == DraftRule(cfg.rule).save());
    const VerifyPrice cheap{1, 0, 0}, costly{0, 1, 0};
    // A cut keeps the anchor's token alone although two drafts were right. An outcome the kept
    // rows contradict is refused, and the block still takes the right one.
    spec.load_state(42, prefix);
    CHECK(spec.draft(next, 7, guesses, err, &cheap) && guesses.size() == 7);
    CHECK(spec.forward(block.data(), block.size(), rows, nullptr, err));
    CHECK(!spec.rollback(3, err, 1) && !spec.rollback(1, err, 8) && !spec.rollback(1, err, SIZE_MAX));
    CHECK(spec.position() == int64_t(anchor + 1 + block.size()) && spec.rule_state().back() == 0);
    CHECK(spec.rollback(1, err, 2) && spec.position() == anchor + 2);
    const auto cut = spec.rule_state();
    CHECK(cut.back() == 3 && std::accumulate(cut.begin() + 5, cut.begin() + 5 + stbl::metal::engine::DraftCal::kBins, 0.0) == 2);
    // The fixed round above proposed the same tokens but learns nothing, whatever the caller reports.
    spec.load_state(42, prefix);
    CHECK(spec.draft(next, 7, guesses, err) && spec.forward(block.data(), block.size(), rows, nullptr, err));
    CHECK(spec.rollback(1, err, SIZE_MAX) && spec.rule_state() == DraftRule(cfg.rule).save());
    spec.load_state(42, prefix);
    CHECK(spec.draft(next, 7, guesses, err, &costly) && guesses.empty());
    CHECK(spec.draft(next, 7, guesses, err, &cheap) && guesses.size() == 7);
    std::vector<int64_t> ids{next};
    for (auto g : guesses) ids.push_back(g.token);
    CHECK(spec.forward(ids.data(), ids.size(), rows, nullptr, err));
    size_t kept = 1;
    while (kept < ids.size() && rows[kept - 1].next == ids[kept]) ++kept;
    CHECK(spec.rollback(kept, err));
    const auto learned = spec.save_state(42);
    CHECK(learned != states[kept]);
    clean.load_state(42, learned);
    CHECK(clean.save_state(42) == learned);
    for (bool damaged : {false, true}) {
        auto input = learned;
        if (damaged) input.back() ^= 1;
        try {
            clean.load_state(42, input, damaged ? 64 : 1);
            CHECK(false);
        } catch (const std::runtime_error &) {}
        CHECK(clean.save_state(42) == learned);
    }
    CHECK(clean.draft(path[kept], 7, guesses, err, &cheap));
    std::vector<DraftPrediction> resumed;
    CHECK(spec.draft(path[kept], 7, resumed, err, &cheap) && resumed.size() == guesses.size());
    for (size_t i = 0; i < std::min(resumed.size(), guesses.size()); ++i)
        CHECK(guesses[i].token == resumed[i].token && guesses[i].margin == resumed[i].margin);
    // The decoder times the flush, every step and the whole round on its clock. A scripted
    // clock makes each interval distinct, and a rule fed those intervals must end in the same
    // state. At the first price every draft pays, at the second none does.
    for (bool margin : {true, false}) {
        std::vector<double> ticks;
        MtpConfig timed = cfg;
        timed.rule.margin = margin;
        timed.now = [&ticks] {
            ticks.push_back((ticks.empty() ? 0.0 : ticks.back()) + 0.001 * (1 + ticks.size() % 5));
            return ticks.back();
        };
        HostDecoder clocked;
        CHECK(clocked.open(s, m.weights, 1, err, {}, &timed));
        clocked.load_state(42, prefix);
        // The session carries the prices and the fit of the decoder that saved it.
        DraftRule want(timed.rule);
        want.load(clocked.rule_state());
        int64_t token = next;
        for (const auto &[price, count] : {std::pair<VerifyPrice, size_t>{{1000, 0, 0}, 7}, {{0, 1, 0}, 0}}) {
            ticks.clear();
            CHECK(clocked.draft(token, 7, guesses, err, &price) && guesses.size() == count);
            std::vector<int64_t> verify{token};
            std::vector<float> gaps;
            for (auto g : guesses) verify.push_back(g.token), gaps.push_back(g.margin);
            CHECK(clocked.forward(verify.data(), verify.size(), rows, nullptr, err));
            size_t keep = 1;
            while (keep < verify.size() && rows[keep - 1].next == verify[keep]) ++keep;
            CHECK(clocked.rollback(keep, err));
            // Two readings bracket the flush and two each step. The rollback closes the round.
            CHECK(ticks.size() == 3 + 2 * count);
            std::vector<double> seconds;
            for (size_t k = 0; k < gaps.size() && 3 + 2 * k < ticks.size(); ++k) seconds.push_back(ticks[3 + 2 * k] - ticks[2 + 2 * k]);
            CHECK(rule_round(want, margin, price, ticks[1] - ticks[0], seconds, gaps) == int(count));
            want.finish(gaps, keep, ticks.back() - ticks[0]);
            CHECK(clocked.rule_state() == want.save());
            token = rows[keep - 1].next;
        }
    }
    // A new sequence starts from the load's priors. The comparison is with a decoder that never
    // drafted: two that learned the same thing agree whether or not the restart resets the rule.
    CHECK(spec.rule_state() != DraftRule(cfg.rule).save());
    spec.restart();
    HostDecoder fresh;
    CHECK(fresh.open(s, m.weights, 1, err, {}, &cfg));
    CHECK(spec.rule_state() == fresh.rule_state() && spec.save_state(42) == fresh.save_state(42));
    // A size query before the first flush counts the cache rows and the carry a save will add.
    CHECK(fresh.step(7, result, nullptr, err));
    size_t size = fresh.state_size();
    CHECK(size == fresh.save_state(42).size());
    CHECK(spec.step(7, result, nullptr, err) && spec.step(8, result, nullptr, err));
    size = spec.state_size();
    CHECK(size == spec.save_state(42).size());
    cfg.norm_per_stream = true;
    CHECK(clean.open(s, m.weights, 1, err, {}, &cfg));
    try { clean.load_state(42, learned); CHECK(false); } catch (const std::runtime_error &) {}
    CHECK(clean.position() == 0);
    // The per-stream norm through the same whole-step check, with flush rows across a pooled group.
    Recorder streams, steps;
    fed = {5, 9, 14, 2, 31, 8};
    for (int64_t token : fed) CHECK(clean.step(token, result, &streams, err));
    CHECK(clean.draft(result.next, 3, guesses, err, nullptr, &steps) && guesses.size() == 3);
    check_draft_steps(m, streams, steps, fed, result.next, guesses, true);
    const Words &table = m.weights.at(m.root + "embed_tokens.weight");
    const Words last = streams.w(5, int(s.qsa.size()) - 1, "stream");
    CHECK(draft_feedback(m, table, last, 5, true) != draft_feedback(m, table, last, 5, false));
}

// One answer without a draft head, with one, and with one that tries again. Only the rounds may
// differ. The clock stands still, so the price alone sets the waits: 50 * 110 / 1010 rounds.
static void test_retry_rounds(Model &m) {
    using stbl::metal::engine::VerifyPrice;
    const VerifyPrice price{900, 110, 0};
    constexpr size_t kWait = 6, kRule = sizeof(stbl::metal::engine::DraftRule::Saved) + sizeof(uint32_t);
    MtpConfig cfg;
    cfg.now = [] { return 0.0; };
    cfg.rule.intercept = -3;
    cfg.rule.slope = 0;
    cfg.rule.calibrate = false;
    std::string err;
    HostDecoder serial, off, on;
    CHECK(serial.open(m.s, m.weights, 1, err) && off.open(m.s, m.weights, 1, err, {}, &cfg));
    cfg.rule.retry = true;
    CHECK(on.open(m.s, m.weights, 1, err, {}, &cfg));
    size_t projected = 0;  // by the draft layer, group 1
    on.set_route_sink([&](uint32_t group, uint32_t, const std::vector<uint32_t> &) { projected += group; });
    std::vector<DraftPrediction> guesses;
    std::vector<StepResult> rows;
    StepResult result, plain, retried;
    // The state without the rule's words and the CRC. They hold prices, not the sequence.
    const auto sequence = [](HostDecoder &d) {
        auto bytes = d.save_state(42);
        bytes.resize(bytes.size() - kRule);
        return bytes;
    };
    for (int64_t token : {5, 9, 14}) {
        CHECK(serial.step(token, result, nullptr, err) && off.step(token, plain, nullptr, err) && on.step(token, retried, nullptr, err));
        CHECK(result.logits == plain.logits && result.logits == retried.logits);
    }
    const auto start = on.save_state(42);
    // Feeds the next greedy token through all three and returns what the retry offered. `matched`
    // replaces the outcome the caller reports, and `clip` drops the offer before the verification.
    const auto round = [&](std::optional<size_t> matched = {}, bool clip = false, size_t limit = 7) {
        const int64_t token = result.next;
        CHECK(off.draft(token, limit, guesses, err, &price) && guesses.empty());
        projected = 0;
        CHECK(on.draft(token, limit, guesses, err, &price) && projected == guesses.size());
        const size_t offered = guesses.size();
        if (offered) {
            // The same draft as a fixed round gives, scored on the same rows.
            std::vector<DraftPrediction> fixed;
            HostDecoder other;
            CHECK(other.open(m.s, m.weights, 1, err, {}, &cfg));
            other.load_state(42, off.save_state(42));
            CHECK(other.draft(token, 1, fixed, err) && fixed[0].token == guesses[0].token && fixed[0].margin == guesses[0].margin);
        }
        std::vector<int64_t> block{token};
        if (!clip) for (const auto &g : guesses) block.push_back(g.token);
        CHECK(serial.step(token, result, nullptr, err) && off.forward(&token, 1, rows, nullptr, err) && off.rollback(1, err));
        CHECK(rows[0].logits == result.logits);
        CHECK(on.forward(block.data(), block.size(), rows, nullptr, err) && rows[0].logits == result.logits && rows[0].next == result.next);
        // Keep the anchor alone: the other two decoders take one position a round.
        CHECK(on.rollback(1, err, clip ? std::optional<size_t>{} : std::min(matched.value_or(0), offered)));
        return offered;
    };
    const auto wait = [&](std::optional<size_t> matched = {}, bool clip = false) {
        size_t n = 0;
        while (n < 40) {
            const size_t offered = round(matched, clip);
            CHECK(offered < 2);
            if (offered) break;
            ++n;
        }
        CHECK(sequence(on) == sequence(off));
        const auto main = serial.save_state(42), both = off.save_state(42);
        CHECK(std::equal(main.begin() + 32, main.end() - sizeof(uint32_t), both.begin() + 32));
        return n;
    };
    // Every retry fails, then one is right and the next round follows it.
    CHECK(wait() == kWait && wait() == 2 * kWait && wait() == 4 * kWait);
    CHECK(wait(1) == 4 * kWait && round() == 1 && wait({}, true) == 2 * kWait && wait() == 4 * kWait);
    // Fixed drafts neither count nor end the streak. A limit of none leaves the retry due.
    const auto fill = [&](size_t rounds) { for (size_t i = 0; i < rounds; ++i) CHECK(round() == 0); };
    fill(4 * kWait);
    CHECK(on.draft(result.next, 7, guesses, err) && guesses.size() == 7);
    CHECK(round({}, false, 0) == 0 && round({}, false, 0) == 0 && round() == 1);
    // A loaded session starts a new streak, whatever the decoder did before.
    fill(3);
    on.load_state(42, on.save_state(42));
    CHECK(wait(1) == kWait);
    on.load_state(42, on.save_state(42));
    CHECK(wait() == kWait);
    // So does a new sequence.
    fill(3);
    serial.restart(), off.restart(), on.restart();
    CHECK(serial.step(5, result, nullptr, err) && off.step(5, plain, nullptr, err) && on.step(5, retried, nullptr, err));
    CHECK(wait() == kWait);
    // Dropping the anchor with its draft teaches nothing and counts as a failure.
    on.load_state(42, start);
    int64_t token = retried.next;
    for (size_t i = 0; i < kWait; ++i) {
        CHECK(on.draft(token, 7, guesses, err, &price) && guesses.empty() && on.forward(&token, 1, rows, nullptr, err) && on.rollback(0, err));
    }
    CHECK(on.draft(token, 7, guesses, err, &price) && guesses.size() == 1);
    const int64_t block[] = {token, guesses[0].token};
    CHECK(on.forward(block, 2, rows, nullptr, err) && on.rollback(0, err) && on.position() == 3);
    CHECK(on.draft(token, 7, guesses, err, &price) && guesses.empty());
    CHECK(sequence(on) == std::vector<uint8_t>(start.begin(), start.end() - kRule));
}

// A round scores its drafts on a prefix of the shared head that covers every ordinary token
// the sequence holds. The other fixture's vocabulary never limits a round, so this one has
// 2,304 rows with the special tokens from 2,200 on, which makes a block 1,024 rows.
static void test_draft_rows() {
    Model m;
    m.s.vocab = 2304;
    m.s.eos = 2200;
    MtpConfig cfg;
    cfg.now = [] { return 0.0; };
    std::string err;
    HostDecoder limited, whole;
    CHECK(limited.open(m.s, m.weights, 1, err, {}, &cfg));
    cfg.limit_rows = false;
    CHECK(whole.open(m.s, m.weights, 1, err, {}, &cfg));
    StepResult result;
    std::vector<DraftPrediction> part, all;
    // A special token never widens the prefix. An ordinary one in the next block does, and one
    // in the block that reaches the special tokens brings in every row.
    const std::pair<int64_t, size_t> fed[] = {{5, 1024}, {2250, 1024}, {900, 1024}, {1024, 2048}, {2100, 2304}};
    int64_t pos = 0;
    for (const auto &[token, rows] : fed) {
        CHECK(limited.step(token, result, nullptr, err));
        const auto logits = result.logits;
        CHECK(whole.step(token, result, nullptr, err) && result.logits == logits && logits.size() == m.s.vocab);
        Recorder prefix, full;
        CHECK(limited.draft(result.next, 2, part, err, nullptr, &prefix) && whole.draft(result.next, 2, all, err, nullptr, &full));
        const Words scored = prefix.w(pos, 1, "logits"), every = full.w(pos, 1, "logits");
        CHECK(scored.size() == rows && every.size() == m.s.vocab && std::equal(scored.begin(), scored.end(), every.begin()));
        CHECK(part.size() == 2 && part[0].token == greedy_token(scored.data(), scored.size()) && size_t(part[1].token) < rows);
        ++pos;
    }
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--draft")) {
        Model m;
        test_rule();
        test_rule_costs();
        test_rule_streak();
        test_rule_retry();
        test_draft(m);
        test_retry_rounds(m);
        test_draft_rows();
        if (failures) return 1;
        if (argc > 2) write_checkpoint(m, argv[2]);
        puts("PASS every draft stage, limited rows, every rollback depth, the rule in each mode, retries, timing and reload");
        return 0;
    }
    test_gemv();
    Model m;
    HostDecoder decoder;
    std::string err;
    StepResult result;
    CHECK(!decoder.step(1, result, nullptr, err) && err == "the decoder is not open");
    if (!decoder.open(m.s, m.weights, 3, err)) {
        fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    // The token fed next is the greedy choice, with an end-of-sequence token every eleventh
    // position and twice in a row once, so the n-gram context is cut in every way.
    const int64_t count = 40;
    Recorder recorder;
    Sequence seq;
    std::vector<Words> all_logits;
    int64_t token = 17;
    for (int64_t pos = 0; pos < count; ++pos) {
        if (pos % 11 == 5 || pos == 17) token = m.s.eos;
        seq.tokens.push_back(token);
        CHECK(decoder.position() == pos);
        if (!decoder.step(token, result, &recorder, err)) {
            fprintf(stderr, "step %lld: %s\n", (long long)pos, err.c_str());
            return 1;
        }
        check_position(m, recorder, seq, pos, result);
        all_logits.push_back(result.logits);
        token = result.next;
    }
    CHECK(decoder.position() == count);
    test_forwards(m, seq.tokens, recorder, all_logits);
    // The sequence state matters: the same token at two positions gives different logits.
    CHECK(seq.tokens[5] == seq.tokens[16] && all_logits[5] != all_logits[16]);
    // The indexer dropped groups: the last position attends to fewer tokens than it can see.
    CHECK(recorder.i(count - 1, 2, "qsa_tokens").size() == 8 && recorder.i(count - 2, 4, "qsa_tokens").size() == 11);

    // A restart and another thread count give the same logits; no sink is needed.
    HostDecoder second;
    CHECK(second.open(m.s, m.weights, 1, err));
    for (int round = 0; round < 2; ++round) {
        for (int64_t pos = 0; pos < count; ++pos) {
            CHECK(second.step(seq.tokens[pos], result, nullptr, err) && result.logits == all_logits[pos]);
        }
        second.restart();
        CHECK(second.position() == 0);
    }

    test_checkpoint(m, recorder, seq, all_logits, argc > 1 ? argv[1] : nullptr);

    // Transformers' eager forms: the experts' sum and the attention computed again from the
    // stages they read. Everything else is the decode checked above.
    {
        HostDecoder eager;
        DecodeForms forms;
        forms.eager_experts = forms.eager_attention = true;
        CHECK(eager.open(m.s, m.weights, 2, err, forms));
        Recorder r;
        std::map<int, Words> keys, values;
        const size_t d = m.s.hidden, hd = m.s.head_dim, qrow = size_t(m.s.heads) * hd;
        bool differs = false;
        for (int64_t pos = 0; pos < 14; ++pos) {
            CHECK(eager.step(seq.tokens[pos], result, &r, err));
            differs = differs || result.logits != all_logits[pos];
            for (int il = 0; il < int(m.s.qsa.size()); ++il) {
                const Words out = r.w(pos, il, "expert_out");
                const auto ids = r.i(pos, il, "routes");
                const auto weights = r.f(pos, il, "route_weights");
                Words routed(d);
                for (size_t c = 0; c < d; ++c) {
                    float sum = 0.0f;
                    for (uint32_t e = 0; e < m.s.experts; ++e) {  // by ascending expert
                        for (uint32_t t = 0; t < m.s.top_k; ++t) {
                            if (ids[t] != int32_t(e)) continue;
                            const float term = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(out[t * d + c]) * bf16_to_f32(f32_to_bf16_rne(weights[t]))));
                            sum = bf16_to_f32(f32_to_bf16_rne(sum + term));
                        }
                    }
                    routed[c] = f32_to_bf16_rne(sum);
                }
                expect(r.w(pos, il, "routed"), routed, pos, il, "eager routed");
                if (!m.s.qsa[il]) continue;
                const Words k = r.w(pos, il, "qsa_k"), v = r.w(pos, il, "qsa_v"), qraw = r.w(pos, il, "qsa_qraw");
                keys[il].insert(keys[il].end(), k.begin(), k.end());
                values[il].insert(values[il].end(), v.begin(), v.end());
                Words gate(qrow), o(qrow);
                for (uint32_t h = 0; h < m.s.heads; ++h) memcpy(gate.data() + h * hd, qraw.data() + h * 2 * hd + hd, hd * 2);
                const auto tokens = r.i(pos, il, "qsa_tokens");
                qsa_attention_eager(m.s, r.w(pos, il, "qsa_q").data(), gate.data(), keys[il].data(), values[il].data(), tokens.data(), tokens.size(), o.data());
                expect(r.w(pos, il, "qsa_o"), o, pos, il, "eager qsa_o");
                CHECK(!r.has(pos, il, "qsa_sum"));
            }
        }
        CHECK(differs);
    }
    if (const char *keep = getenv("STBL_HOST_DECODE_KEEP")) {
        // For the comparison script's own test: the model and its tokens in an existing directory.
        write_checkpoint(m, keep);
        std::ofstream ids(std::string(keep) + "/ids.txt");
        for (int64_t t : seq.tokens) ids << t << '\n';
    }

    // Refusals: a token outside the vocabulary ends the sequence, a missing tensor and a shape
    // the sum orders do not cover stop the open.
    CHECK(!second.step(m.s.vocab, result, nullptr, err) && err.find("outside the vocabulary") != std::string::npos);
    CHECK(!second.step(-1, result, nullptr, err));
    ModelShape wrong = m.s;
    wrong.lowrank = 48;
    HostDecoder third;
    CHECK(!third.open(wrong, m.weights, 1, err) && err.find("wrong size") != std::string::npos);
    wrong = m.s, wrong.hidden = 300;
    CHECK(!third.open(wrong, m.weights, 1, err) && err.find("hidden") != std::string::npos);
    wrong = m.s, wrong.experts = 40;
    CHECK(!third.open(wrong, m.weights, 1, err));
    m.weights.ints["ngram_heads_offsets"][15] = 122;  // 122 + 7 rows pass the table's 128
    CHECK(!third.open(m.s, m.weights, 1, err) && err.find("exceeds the table") != std::string::npos);

    if (failures) {
        fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    printf("PASS host decode: %lld positions of a %zu-layer synthetic model, every stage recomputed\n", (long long)count, m.s.qsa.size());
    return 0;
}
