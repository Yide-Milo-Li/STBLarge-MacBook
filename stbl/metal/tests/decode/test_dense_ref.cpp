// The ordered dense reference against two other writings of each operation: the sum order as
// the CUDA kernels lay it out over threads and lanes (bit for bit), and the plain mathematical
// form in double precision (within the error the BF16 roundings allow). The attention's
// softmax and output steps come from the CUDA engine's own host-buildable header.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_exp/kq_qsa_sdpa.cuh"
#include "models/qwen4_moe/metal/reference/dense_ref.h"

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::models::qwen4_moe::metal::reference;
using stbl::metal::compute::bf16_to_f32;
using stbl::metal::compute::f32_to_bf16_rne;
using stbl::metal::compute::make_dense_bf16_vec;

static int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

static float val(uint16_t w) { return bf16_to_f32(w); }
static uint32_t f32_bits(float x) { return stbl::metal::compute::f32_bits(x); }
static uint16_t word(float x) { return f32_to_bf16_rne(x); }
static float rnd(float x) { return val(word(x)); }

static bool same(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, const char *what) {
    if (a.size() != b.size()) {
        fprintf(stderr, "%s: %zu words against %zu\n", what, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            fprintf(stderr, "%s: word %zu is 0x%04x, expected 0x%04x\n", what, i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

// |got - want| within the error of `roundings` BF16 roundings (half a unit of nine bits each) of
// terms up to `scale`: a result may be much smaller than the terms it was summed from.
static bool near(const std::vector<uint16_t> &got, const std::vector<double> &want, double scale, int roundings, const char *what) {
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = val(got[i]), tol = roundings * (std::fabs(want[i]) + scale) / 512.0;
        if (!(std::fabs(g - want[i]) <= tol)) {
            fprintf(stderr, "%s: value %zu is %.9g, expected %.9g (tolerance %.3g)\n", what, i, g, want[i], tol);
            return false;
        }
    }
    return true;
}

static ModelShape production() {
    ModelShape s;
    s.hidden = 2048, s.vocab = 248320, s.experts = 256, s.top_k = 8, s.inter = 512, s.shared_inter = 512;
    s.streams = 4, s.lowrank = 256, s.key_heads = 16, s.value_heads = 32, s.linear_dim = 128;
    s.heads = 16, s.kv_heads = 2, s.head_dim = 256, s.rotary_dim = 64;
    s.index_heads = 4, s.index_dim = 128, s.index_budget = 2048, s.index_ratio = 4;
    s.ple_layer = 1, s.ngram_parts = 128, s.eos = 248044, s.eps = 1e-6f, s.rope_theta = 1e7f;
    s.qsa = {false, false, false, true};
    return s;
}

static ModelShape small() {
    ModelShape s = production();
    s.hidden = 512, s.lowrank = 32, s.key_heads = 2, s.value_heads = 4, s.linear_dim = 32;
    s.heads = 4, s.kv_heads = 2, s.head_dim = 64, s.rotary_dim = 16;
    s.index_heads = 2, s.index_dim = 32, s.index_budget = 8;
    return s;
}

// ---- The CUDA kernels' reductions, lane by lane

static void bfly(float *v) {  // every lane ends with the sum: offsets 1, 2, 4, 8, 16
    for (int o = 1; o < 32; o <<= 1) {
        float n[32];
        for (int i = 0; i < 32; ++i) n[i] = v[i] + v[i ^ o];
        memcpy(v, n, sizeof n);
    }
}

static float kernel_block_sum(const float *threads, int count) {
    float shared[32] = {};
    const int warps = count / 32;
    for (int w = 0; w < warps; ++w) {
        float lanes[32];
        memcpy(lanes, threads + 32 * w, sizeof lanes);
        bfly(lanes);
        shared[w] = lanes[0];
    }
    float lanes[32];
    for (int l = 0; l < 32; ++l) lanes[l] = l < warps ? shared[l] : 0.0f;
    bfly(lanes);
    return lanes[17];  // any lane
}

static std::vector<float> random_floats(size_t n, uint64_t seed, float scale) {
    const auto words = make_dense_bf16_vec(2 * n, seed, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = val(words[2 * i]) + val(words[2 * i + 1]) / 257.0f;
    return out;
}

static void test_sums() {
    for (int count : {32, 64, 128, 256, 1024}) {
        const auto v = random_floats(count, 100 + count, 3.0f);
        CHECK(stbl::metal::compute::f32_bits(block_sum(v.data(), count)) == stbl::metal::compute::f32_bits(kernel_block_sum(v.data(), count)));
    }
    const auto v = random_floats(32, 7, 2.0f);
    float lanes[32];
    memcpy(lanes, v.data(), sizeof lanes);
    bfly(lanes);
    CHECK(tree_sum32(v.data()) == lanes[0] && lanes[0] == lanes[31]);
    // The order is not a left-to-right sum: these values separate the two.
    float order[32] = {};
    order[0] = 1.0f, order[1] = 1e-8f, order[2] = 1e-8f, order[3] = 1e-8f;
    CHECK(tree_sum32(order) == 1.0f + (1e-8f + 1e-8f));
    // Zeros in the unused warp lanes turn a -0 total into +0, as the kernel's do.
    std::vector<float> zeros(64, -0.0f);
    CHECK(!std::signbit(block_sum(zeros.data(), 64)));
}

static void test_elementary() {
    CHECK(sigmoid_ref(0.0f) == 0.5f && silu_ref(0.0f) == 0.0f);
    CHECK(exp2_ref(-std::numeric_limits<float>::infinity()) == 0.0f && exp2_ref(3.0f) == 8.0f);
    CHECK(rsqrt_ref(4.0f) == 0.5f && exp_ref(0.0f) == 1.0f && log1p_ref(0.0f) == 0.0f);
    CHECK(cos_ref(0.0f) == 1.0f && sin_ref(0.0f) == 0.0f);
    CHECK(std::fabs(sigmoid_ref(1.0f) - 0.7310585786f) < 1e-7f && std::fabs(silu_ref(-2.0f) + 0.2384058440f) < 1e-7f);
}

// ---- Gated residual

static void test_norm(const ModelShape &s) {
    const uint32_t dim = s.hidden, all = 4 * dim;
    const auto x = make_dense_bf16_vec(all, 11 + dim, 4.0f), w = make_dense_bf16_vec(all, 12, 0.5f);
    for (NormOrder order : {NormOrder::kColumns, NormOrder::kPacks}) {
        std::vector<uint16_t> got(all), want(all);
        float inv[4];
        hc_norm(s, x.data(), w.data(), order, got.data(), inv);
        std::vector<double> math(all);
        for (uint32_t st = 0; st < 4; ++st) {
            // kq_hc_norm<kHf> and kq_hc_combine_norm of kernels_hc.cu: 256 threads a stream.
            float threads[256];
            for (int t = 0; t < 256; ++t) {
                float ss = 0.0f;
                if (order == NormOrder::kColumns) {
                    for (uint32_t i = 0; i < dim / 256; ++i) ss = ss + val(x[st * dim + t + 256 * i]) * val(x[st * dim + t + 256 * i]);
                } else {
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t p = t + 256 * it;
                        float r[8] = {};
                        if (p < dim / 8) for (int e = 0; e < 8; ++e) r[e] = val(x[st * dim + p * 8 + e]);
                        for (int e = 0; e < 8; ++e) ss = ss + r[e] * r[e];
                    }
                }
                threads[t] = ss;
            }
            const float r = rsqrt_ref(kernel_block_sum(threads, 256) * (1.0f / dim) + 1e-6f);
            CHECK(r == inv[st]);
            double sq = 0;
            for (uint32_t c = 0; c < dim; ++c) sq += double(val(x[st * dim + c])) * val(x[st * dim + c]);
            for (uint32_t c = 0; c < dim; ++c) {
                want[st * dim + c] = word((val(x[st * dim + c]) * r) * (1.0f + val(w[st * dim + c])));
                math[st * dim + c] = val(x[st * dim + c]) / std::sqrt(sq / dim + 1e-6) * (1.0 + val(w[st * dim + c]));
            }
        }
        CHECK(same(got, want, "hc_norm"));
        CHECK(near(got, math, 4.0, 1, "hc_norm value"));
    }
    // The two orders are different sums. With 4096 in column 0 and 0.9 in columns 1 to 7, a pack
    // adds seven squares below half a unit of 2^24 one at a time and loses them all, while the
    // columns order adds them to each other first.
    std::vector<uint16_t> a(all), b(all), lost(all, 0);
    lost[0] = word(4096.0f);
    for (int c = 1; c < 8; ++c) lost[c] = word(0.9f);
    float ia[4], ib[4];
    hc_norm(s, lost.data(), w.data(), NormOrder::kColumns, a.data(), ia);
    hc_norm(s, lost.data(), w.data(), NormOrder::kPacks, b.data(), ib);
    CHECK(ib[0] == rsqrt_ref(16777216.0f * (1.0f / dim) + 1e-6f) && ia[0] < ib[0]);
    // Many vectors: a product associated another way differs in one word of some hundred thousand.
    size_t differing = 0;
    for (uint64_t seed = 0; seed < 48; ++seed) {
        const auto xv = make_dense_bf16_vec(all, 1000 + seed, 4.0f), wv = make_dense_bf16_vec(all, 2000 + seed, 0.5f);
        std::vector<uint16_t> got(all);
        float inv[4];
        hc_norm(s, xv.data(), wv.data(), NormOrder::kPacks, got.data(), inv);
        for (uint32_t c = 0; c < all; ++c) differing += got[c] != word((val(xv[c]) * inv[c / dim]) * (1.0f + val(wv[c])));
    }
    CHECK(differing == 0);
    // Ones with a zero weight keep their value.
    std::vector<uint16_t> ones(all, 0x3f80), zero(all, 0), out(all);
    hc_norm(s, ones.data(), zero.data(), NormOrder::kPacks, out.data());
    CHECK(out == ones);
}

static void test_mix(const ModelShape &s) {
    const uint32_t dim = s.hidden, all = 4 * dim;
    const auto n = make_dense_bf16_vec(all, 21, 3.0f), gate = make_dense_bf16_vec(all, 22, 6.0f);
    const auto inject = make_dense_bf16_vec(4, 23, 9.0f), down = make_dense_bf16_vec(s.lowrank, 24, 12.0f);
    std::vector<uint16_t> x(dim), inj(4), act(s.lowrank);
    hc_mix(s, n.data(), gate.data(), inject.data(), x.data(), inj.data());
    lowrank_act(down.data(), act.size(), act.data());
    std::vector<double> want_x(dim), want_act(s.lowrank), want_inj(4);
    for (uint32_t c = 0; c < dim; ++c) {
        double total = 0;
        for (uint32_t st = 0; st < 4; ++st) total += val(n[st * dim + c]) / (1.0 + std::exp(-double(val(gate[st * dim + c]))));
        want_x[c] = total / 4;
    }
    for (uint32_t i = 0; i < s.lowrank; ++i) want_act[i] = val(down[i]) / 4 / (1.0 + std::exp(-double(val(down[i])) / 4));
    for (uint32_t st = 0; st < 4; ++st) want_inj[st] = 2.0 / (1.0 + std::exp(-double(val(inject[st])) / 4));
    CHECK(near(x, want_x, 3.0, 4, "hc_mix"));
    CHECK(near(act, want_act, 3.0, 2, "lowrank_act"));
    CHECK(near(inj, want_inj, 2.0, 2, "inject"));
    // The exact steps of kq_hc_mix for every column and one coefficient.
    for (uint32_t c = 0; c < dim; ++c) {
        float total = 0.0f;
        for (uint32_t st = 0; st < 4; ++st) total = total + rnd(rnd(sigmoid_ref(val(gate[st * dim + c]))) * val(n[st * dim + c]));
        if (x[c] != word(total * 0.25f)) {
            CHECK(x[c] == word(total * 0.25f));
            break;
        }
    }
    CHECK(inj[2] == word(2.0f * rnd(sigmoid_ref(rnd(val(inject[2]) * 0.25f)))));
    CHECK(act[3] == word(silu_ref(rnd(val(down[3]) * 0.25f))));
    // Without an inject projection only x is written.
    std::vector<uint16_t> x2(dim);
    hc_mix(s, n.data(), gate.data(), nullptr, x2.data(), nullptr);
    CHECK(x2 == x);

    const auto streams = make_dense_bf16_vec(all, 25, 5.0f), o = make_dense_bf16_vec(dim, 26, 2.0f);
    std::vector<uint16_t> out(all), in_place = streams;
    hc_combine(s, streams.data(), o.data(), inj.data(), out.data());
    hc_combine(s, in_place.data(), o.data(), inj.data(), in_place.data());
    CHECK(out == in_place);
    for (uint32_t st = 0; st < 4; ++st) {
        for (uint32_t c = 0; c < dim; c += 37) {
            CHECK(out[st * dim + c] == word(val(streams[st * dim + c]) + rnd(val(o[c]) * val(inj[st]))));
        }
    }
}

// ---- Gated DeltaNet

// The steps a device comparison starts from, and the two flushed executions.
static void test_steps(const ModelShape &s) {
    const uint32_t dim = s.hidden, all = 4 * dim;
    const auto x = make_dense_bf16_vec(all, 31, 2.0f), w = make_dense_bf16_vec(all, 32, 0.5f);
    const auto gate = make_dense_bf16_vec(all, 33, 6.0f), inject = make_dense_bf16_vec(4, 34, 9.0f);
    const auto down = make_dense_bf16_vec(s.lowrank, 35, 12.0f);
    for (NormOrder order : {NormOrder::kColumns, NormOrder::kPacks}) {
        std::vector<uint16_t> whole(all), parts(all);
        float sums[4], r[4], whole_r[4];
        hc_norm(s, x.data(), w.data(), order, whole.data(), whole_r);
        hc_square_sums(s, x.data(), order, sums);
        for (int st = 0; st < 4; ++st) r[st] = hc_inv_rms(s, sums[st]);
        hc_scale(s, x.data(), w.data(), r, parts.data());
        CHECK(whole == parts && !memcmp(r, whole_r, sizeof r));
        // Another inverse RMS moves the words: the scaling reads the one it is given.
        r[2] = std::nextafter(r[2], 2.0f * r[2]) * 1.5f;
        hc_scale(s, x.data(), w.data(), r, parts.data());
        CHECK(whole != parts && std::equal(whole.begin(), whole.begin() + 2 * dim, parts.begin()));
    }
    std::vector<float> silu(s.lowrank), sig(all), inj_sig(4);
    std::vector<uint16_t> act(s.lowrank), mix(dim), inj(4), mix2(dim), inj2(4);
    lowrank_silu(down.data(), s.lowrank, silu.data());
    lowrank_act(down.data(), s.lowrank, act.data());
    for (uint32_t i = 0; i < s.lowrank; ++i) CHECK(act[i] == f32_to_bf16_rne(silu[i]));
    hc_mix(s, x.data(), gate.data(), inject.data(), mix.data(), inj.data());
    hc_mix_sigmoids(s, gate.data(), inject.data(), sig.data(), inj_sig.data());
    hc_mix_from(s, x.data(), sig.data(), inj_sig.data(), mix2.data(), inj2.data());
    CHECK(mix == mix2 && inj == inj2);
    for (uint32_t i = 0; i < all; i += 97) CHECK(sig[i] == sigmoid_ref(val(gate[i])));
    for (int st = 0; st < 4; ++st) CHECK(inj_sig[st] == sigmoid_ref(val(f32_to_bf16_rne(val(inject[st]) * 0.25f))));
    hc_mix_from(s, x.data(), sig.data(), nullptr, mix2.data(), nullptr);
    CHECK(mix == mix2);

    // 0x0380 is 2^-120, 0x0040 the subnormal 2^-127, 0x3a80 2^-10 and 0x4080 4.
    const Underflow modes[] = {Underflow::kGradual, Underflow::kFlushResults, Underflow::kFlushAll};
    std::vector<uint16_t> zero(all, 0), o(dim, 0), out(all);
    std::vector<uint16_t> start(all, 0);
    const uint16_t scale[4] = {0x3a80, 0x4080, 0x3a80, 0x3f80};
    o[0] = 0x0380, o[1] = 0x0040, o[2] = 0x8380, o[3] = 0x4000;
    start[2 * dim + 2] = 0x8000, start[3 * dim + 3] = 0x3f80;
    // Stream 0: a subnormal product. Stream 1: a subnormal operand with a normal product.
    // Stream 2: a negative subnormal product added to -0. Stream 3: nothing small.
    const uint16_t want[3][4] = {{0x0008, 0x0100, 0x8008, 0x4040}, {0x0000, 0x0100, 0x8000, 0x4040}, {0x0000, 0x0000, 0x8000, 0x4040}};
    for (int m = 0; m < 3; ++m) {
        hc_combine(s, start.data(), o.data(), scale, out.data(), modes[m]);
        CHECK(out[0] == want[m][0] && out[dim + 1] == want[m][1] && out[2 * dim + 2] == want[m][2] && out[3 * dim + 3] == want[m][3]);
    }
    const float r[4] = {0x1p-10f, 4.0f, 1.0f, 1.0f};
    std::vector<uint16_t> tiny(all, 0);
    tiny[0] = 0x0380, tiny[dim] = 0x0040, tiny[2 * dim] = 0x4000;
    const uint16_t scaled[3][3] = {{0x0008, 0x0100, 0x4000}, {0x0000, 0x0100, 0x4000}, {0x0000, 0x0000, 0x4000}};
    for (int m = 0; m < 3; ++m) {
        hc_scale(s, tiny.data(), zero.data(), r, out.data(), modes[m]);
        CHECK(out[0] == scaled[m][0] && out[dim] == scaled[m][1] && out[2 * dim] == scaled[m][2]);
    }
    // Column 0 mixes 2^-120 * 2^-10, column 1 the subnormal 2^-127 * 0.5 + 2^-124 * 0.5, column 2 ones.
    std::vector<float> s2(all, 0.0f);
    std::vector<uint16_t> n2(all, 0);
    n2[0] = 0x0380, s2[0] = 0x1p-10f;
    n2[1] = 0x0040, s2[1] = 0.5f, n2[dim + 1] = 0x0180, s2[dim + 1] = 0.5f;
    for (int st = 0; st < 4; ++st) n2[st * dim + 2] = 0x3f80, s2[st * dim + 2] = 1.0f;
    const float tiny_sig[4] = {0x1p-130f, 0.5f, 1.0f, 0x1p-126f};
    const uint16_t mixed[3][3] = {{0x0002, 0x0048, 0x3f80}, {0x0000, 0x0000, 0x3f80}, {0x0000, 0x0000, 0x3f80}};
    const uint16_t injected[3][4] = {{0x0010, 0x3f80, 0x4000, 0x0100}, {0x0000, 0x3f80, 0x4000, 0x0100}, {0x0000, 0x3f80, 0x4000, 0x0100}};
    for (int m = 0; m < 3; ++m) {
        hc_mix_from(s, n2.data(), s2.data(), tiny_sig, mix.data(), inj.data(), modes[m]);
        CHECK(mix[0] == mixed[m][0] && mix[1] == mixed[m][1] && mix[2] == mixed[m][2]);
        CHECK(!memcmp(inj.data(), injected[m], sizeof injected[m]));
    }

    // The recurrence and the output norm: head 0 scales 2^-120 by 2^-10, head 1 the subnormal 2^-127 by 4.
    const uint32_t hd = s.linear_dim, vh = s.value_heads;
    GdnInputs in;
    in.q.assign(size_t(s.key_heads) * hd, 0.0f), in.k = in.q;
    in.v.assign(size_t(vh) * hd, 0), in.g.assign(vh, 0.0f), in.beta.assign(vh, 0x3f80);
    std::vector<float> decay(vh, 1.0f);
    decay[0] = 0x1p-10f, decay[1] = 4.0f;
    const uint32_t kept[3][2] = {{0x00080000, 0x01000000}, {0, 0x01000000}, {0, 0}};
    const uint16_t gated[3][2] = {{0x0008, 0x0100}, {0x0000, 0x0100}, {0x0000, 0x0000}};
    for (int m = 0; m < 3; ++m) {
        std::vector<float> state(size_t(vh) * hd * hd, 0.0f);
        std::vector<uint16_t> ro(size_t(vh) * hd, 0xffff), go(size_t(vh) * hd), tiny_o(size_t(vh) * hd, 0);
        state[0] = 0x1p-120f, state[size_t(hd) * hd] = 0x1p-127f;
        gdn_recurrence_from(s, in, decay.data(), state.data(), ro.data(), modes[m]);
        CHECK(f32_bits(state[0]) == kept[m][0] && f32_bits(state[size_t(hd) * hd]) == kept[m][1] && ro[0] == 0 && ro[hd] == 0);
        std::vector<float> one_sig(size_t(vh) * hd, 1.0f);
        const std::vector<uint16_t> unit(hd, 0x3f80);
        tiny_o[0] = 0x0380, tiny_o[hd] = 0x0040;
        gdn_output_from(s, tiny_o.data(), unit.data(), decay.data(), one_sig.data(), go.data(), modes[m]);
        CHECK(go[0] == gated[m][0] && go[hd] == gated[m][1] && go[1] == 0);
    }
}

static void test_gdn(const ModelShape &s) {
    const uint32_t hd = s.linear_dim, kh = s.key_heads, vh = s.value_heads, channels = gdn_channels(s);
    CHECK(channels == (2 * kh + vh) * hd);
    const auto w = make_dense_bf16_vec(channels * 4, 31, 1.0f);
    std::vector<uint16_t> history(3 * channels, 0);
    std::vector<std::vector<uint16_t>> inputs, convs;
    for (int64_t pos = 0; pos < 7; ++pos) {
        inputs.push_back(make_dense_bf16_vec(channels, 40 + pos, 3.0f));
        std::vector<uint16_t> out(channels);
        gdn_conv(s, inputs.back().data(), w.data(), history.data(), pos, out.data());
        memcpy(history.data() + (pos % 3) * channels, inputs.back().data(), channels * 2);
        std::vector<double> want(channels);
        for (uint32_t c = 0; c < channels; ++c) {
            double a = 0;
            for (int t = 0; t < 4; ++t) {
                const int64_t p = pos - 3 + t;
                if (p >= 0) a += double(val(inputs[p][c])) * val(w[c * 4 + t]);
            }
            want[c] = a / (1.0 + std::exp(-a));
            // kq_gdn_conv: the window oldest first, products and sums apart, two roundings.
            float acc = 0.0f;
            for (int t = 0; t < 4; ++t) {
                const int64_t p = pos - 3 + t;
                acc = acc + (p < 0 ? 0.0f : val(inputs[p][c])) * val(w[c * 4 + t]);
            }
            if (out[c] != word(silu_ref(rnd(acc)))) {
                CHECK(out[c] == word(silu_ref(rnd(acc))));
                break;
            }
        }
        CHECK(near(out, want, 3.0, 3, "gdn_conv"));
        convs.push_back(out);
    }
    // Position 0 sees only its own input through the last tap.
    CHECK(convs[0][9] == word(silu_ref(rnd(((0.0f + 0.0f * val(w[36])) + 0.0f * val(w[37]) + 0.0f * val(w[38])) + val(inputs[0][9]) * val(w[39])))));

    const auto a = make_dense_bf16_vec(vh, 51, 4.0f), b = make_dense_bf16_vec(vh, 52, 4.0f);
    auto a_log = make_dense_bf16_vec(vh, 53, 1.0f), dt_bias = make_dense_bf16_vec(vh, 54, 2.0f);
    std::vector<uint16_t> big_a = a;
    big_a[0] = word(30.0f);  // softplus is the identity above 20
    GdnInputs in;
    gdn_prep(s, convs[3].data(), big_a.data(), b.data(), a_log.data(), dt_bias.data(), in);
    CHECK(in.q.size() == size_t(kh) * hd && in.k.size() == in.q.size() && in.v.size() == size_t(vh) * hd);
    if (hd == 128) CHECK(1.0f / std::sqrt(128.0f) == 0.0883883461356163f);
    for (uint32_t h = 0; h < kh; ++h) {
        // kq_gdn_prep: warp 0 the query head, warp 1 the key head; lane l sums columns l + 32 e.
        for (int part = 0; part < 2; ++part) {
            const uint16_t *src = convs[3].data() + (part * kh + h) * hd;
            float lanes[32];
            for (int l = 0; l < 32; ++l) {
                float ss = 0.0f;
                for (uint32_t e = 0; e < hd / 32; ++e) ss = ss + val(src[l + 32 * e]) * val(src[l + 32 * e]);
                lanes[l] = ss;
            }
            bfly(lanes);
            const float inv = rsqrt_ref(lanes[3] + 1e-6f);
            double sq = 0;
            for (uint32_t i = 0; i < hd; ++i) sq += double(val(src[i])) * val(src[i]);
            for (uint32_t i = 0; i < hd; ++i) {
                const float got = part == 0 ? in.q[h * hd + i] : in.k[h * hd + i];
                const float want = part == 0 ? (val(src[i]) * inv) * (1.0f / std::sqrt(float(hd))) : val(src[i]) * inv;
                CHECK(got == want);
                const double math = val(src[i]) / std::sqrt(sq + 1e-6) / (part == 0 ? std::sqrt(double(hd)) : 1.0);
                CHECK(std::fabs(got - math) <= 1e-5 * (std::fabs(math) + 1e-6));
            }
        }
    }
    {
        // A head of small values: the 1e-6 under the root decides its norm.
        std::vector<uint16_t> faint = convs[3];
        for (uint32_t i = 0; i < hd; ++i) faint[i] = word(val(faint[i]) / 65536.0f), faint[kh * hd + i] = word(val(faint[kh * hd + i]) / 65536.0f);
        GdnInputs small;
        gdn_prep(s, faint.data(), big_a.data(), b.data(), a_log.data(), dt_bias.data(), small);
        double sq = 0;
        for (uint32_t i = 0; i < hd; ++i) sq += double(val(faint[kh * hd + i])) * val(faint[kh * hd + i]);
        CHECK(sq < 1e-5 && std::fabs(small.k[7] - val(faint[kh * hd + 7]) / std::sqrt(sq + 1e-6)) < 1e-6 * std::fabs(small.k[7]) + 1e-12);
        CHECK(std::fabs(small.k[7]) < 0.9 * std::fabs(val(faint[kh * hd + 7]) / std::sqrt(sq)));
    }
    for (uint32_t h = 0; h < vh; ++h) {
        CHECK(!memcmp(in.v.data() + h * hd, convs[3].data() + (2 * kh + h) * hd, hd * 2));
        const double x = double(val(big_a[h])) + val(dt_bias[h]);
        const double g = -std::exp(double(val(a_log[h]))) * (x <= 20 ? std::log1p(std::exp(x)) : x);
        CHECK(std::fabs(in.g[h] - g) <= 1e-5 * std::fabs(g));
        CHECK(in.beta[h] == word(sigmoid_ref(val(b[h]))));
    }
    CHECK(in.g[0] == -exp_ref(val(a_log[0])) * (30.0f + val(dt_bias[0])));

    // The recurrence over several positions against the matrix form in double, and one step
    // against the kernel's lanes.
    std::vector<float> state(size_t(vh) * hd * hd, 0.0f);
    std::vector<double> math(state.size(), 0.0);
    for (int64_t pos = 0; pos < 5; ++pos) {
        GdnInputs step;
        const auto sa = make_dense_bf16_vec(vh, 60 + pos, 1.0f), sb = make_dense_bf16_vec(vh, 70 + pos, 3.0f);
        gdn_prep(s, convs[pos].data(), sa.data(), sb.data(), a_log.data(), dt_bias.data(), step);
        const std::vector<float> before = state;
        std::vector<uint16_t> o(size_t(vh) * hd);
        gdn_recurrence(s, step, state.data(), o.data());
        std::vector<double> want(o.size());
        for (uint32_t h = 0; h < vh; ++h) {
            const float *k = step.k.data() + (h / (vh / kh)) * hd, *q = step.q.data() + (h / (vh / kh)) * hd;
            const float decay = exp_ref(step.g[h]), beta = val(step.beta[h]);
            for (uint32_t r = 0; r < hd; ++r) {
                // kq_gdn_rec: eight key lanes, lane kl holding columns kl + 8 e.
                float sr[8][128], m[8], acc[8];
                for (int kl = 0; kl < 8; ++kl) {
                    m[kl] = 0.0f;
                    for (uint32_t e = 0; e < hd / 8; ++e) {
                        sr[kl][e] = before[(size_t(h) * hd + r) * hd + kl + 8 * e] * decay;
                        m[kl] = m[kl] + sr[kl][e] * k[kl + 8 * e];
                    }
                }
                for (int d = 1; d < 8; d <<= 1) {
                    float n[8];
                    for (int kl = 0; kl < 8; ++kl) n[kl] = m[kl] + m[kl ^ d];
                    memcpy(m, n, sizeof n);
                }
                const float delta = (val(step.v[h * hd + r]) - m[5]) * beta;
                for (int kl = 0; kl < 8; ++kl) {
                    acc[kl] = 0.0f;
                    for (uint32_t e = 0; e < hd / 8; ++e) {
                        sr[kl][e] = sr[kl][e] + delta * k[kl + 8 * e];
                        acc[kl] = acc[kl] + sr[kl][e] * q[kl + 8 * e];
                        CHECK(state[(size_t(h) * hd + r) * hd + kl + 8 * e] == sr[kl][e]);
                    }
                }
                for (int d = 1; d < 8; d <<= 1) {
                    float n[8];
                    for (int kl = 0; kl < 8; ++kl) n[kl] = acc[kl] + acc[kl ^ d];
                    memcpy(acc, n, sizeof n);
                }
                CHECK(o[h * hd + r] == word(acc[2]));
                double *mr = math.data() + (size_t(h) * hd + r) * hd, dot = 0, out = 0;
                for (uint32_t i = 0; i < hd; ++i) mr[i] *= double(decay), dot += mr[i] * k[i];
                const double dd = (val(step.v[h * hd + r]) - dot) * beta;
                for (uint32_t i = 0; i < hd; ++i) mr[i] += dd * k[i], out += mr[i] * q[i];
                want[h * hd + r] = out;
            }
        }
        CHECK(near(o, want, 0.3, 1, "gdn_recurrence"));
    }

    const auto o = make_dense_bf16_vec(size_t(vh) * hd, 81, 2.0f), z = make_dense_bf16_vec(size_t(vh) * hd, 82, 5.0f);
    const auto norm_w = make_dense_bf16_vec(hd, 83, 1.5f);
    std::vector<uint16_t> gated(o.size());
    std::vector<float> head_rms(vh);
    gdn_output(s, o.data(), z.data(), norm_w.data(), gated.data(), head_rms.data());
    std::vector<double> want(o.size());
    for (uint32_t h = 0; h < vh; ++h) {
        double sq = 0;
        std::vector<float> squares(hd);
        for (uint32_t i = 0; i < hd; ++i) sq += double(val(o[h * hd + i])) * val(o[h * hd + i]), squares[i] = val(o[h * hd + i]) * val(o[h * hd + i]);
        const float r = rsqrt_ref(kernel_block_sum(squares.data(), hd) * (1.0f / hd) + 1e-6f);
        CHECK(head_rms[h] == r);
        for (uint32_t i = 0; i < hd; ++i) {
            want[h * hd + i] = val(o[h * hd + i]) / std::sqrt(sq / hd + 1e-6) * val(norm_w[i]) / (1.0 + std::exp(-double(val(z[h * hd + i]))));
            CHECK(gated[h * hd + i] == word(rnd(rnd(val(o[h * hd + i]) * r) * val(norm_w[i])) * sigmoid_ref(val(z[h * hd + i]))));
        }
    }
    CHECK(near(gated, want, 2.0, 4, "gdn_output"));
}

// ---- QSA

static double dot(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, uint32_t n) {
    double d = 0;
    for (uint32_t i = 0; i < n; ++i) d += double(val(a[i])) * val(b[i]);
    return d;
}

static void test_rope(const ModelShape &s) {
    const uint32_t hd = s.head_dim, rot = s.rotary_dim, half = rot / 2;
    std::vector<uint16_t> row0(rot), row(rot);
    rope_row(s, 0, row0.data());
    for (uint32_t i = 0; i < half; ++i) CHECK(row0[i] == 0x3f80 && row0[half + i] == 0);
    rope_row(s, 5, row.data());
    CHECK(row[0] == word(float(std::cos(5.0))) && row[half] == word(float(std::sin(5.0))));
    // Pair 1 turns at theta^(-2 / rot): its angle at position 5, by the steps of the table.
    const float angle = 5.0f * (1.0f / float(std::pow(double(s.rope_theta), double(2.0f / float(rot)))));
    CHECK(row[1] == word(cos_ref(angle)) && row[half + 1] == word(sin_ref(angle)) && std::fabs(angle - 5.0 * std::pow(1e7, -2.0 / rot)) < 1e-5);
    const double freq = std::pow(double(s.rope_theta), -double(2 * (half - 1)) / rot);
    CHECK(std::fabs(val(row[half - 1]) - std::cos(5.0 * freq)) < 1e-2 && std::fabs(val(row[rot - 1]) - std::sin(5.0 * freq)) < 1e-2);

    const auto x = make_dense_bf16_vec(hd, 91, 3.0f), y = make_dense_bf16_vec(hd, 92, 3.0f), w = make_dense_bf16_vec(hd, 93, 0.25f);
    std::vector<uint16_t> plain(hd), at0(hd), xa(hd), ya(hd), xb(hd), yb(hd);
    float head_rms = 0.0f;
    norm_rope(s, x.data(), hd, w.data(), nullptr, plain.data(), &head_rms);
    norm_rope(s, x.data(), hd, w.data(), row0.data(), at0.data());
    CHECK(plain == at0);  // position 0 does not rotate
    std::vector<float> squares(hd);
    double sq = 0;
    for (uint32_t d = 0; d < hd; ++d) squares[d] = val(x[d]) * val(x[d]), sq += squares[d];
    const float r = rsqrt_ref(kernel_block_sum(squares.data(), hd) * (1.0f / hd) + 1e-6f);
    CHECK(head_rms == r);
    std::vector<double> math(hd);
    for (uint32_t d = 0; d < hd; ++d) {
        CHECK(plain[d] == word((val(x[d]) * r) * (1.0f + val(w[d]))));
        math[d] = val(x[d]) / std::sqrt(sq / hd + 1e-6) * (1.0 + val(w[d]));
    }
    CHECK(near(plain, math, 3.0, 1, "norm"));
    // One rotated pair, step by step, and the values past the rotary size untouched.
    norm_rope(s, x.data(), hd, w.data(), row.data(), xa.data());
    CHECK(xa[1] == word(rnd(val(plain[1]) * val(row[1])) + rnd(-val(plain[1 + half]) * val(row[half + 1]))));
    CHECK(xa[half + 1] == word(rnd(val(plain[half + 1]) * val(row[1])) + rnd(val(plain[1]) * val(row[half + 1]))));
    CHECK(!memcmp(xa.data() + rot, plain.data() + rot, (hd - rot) * 2));
    // A rotation: the score of two heads depends on the distance of their positions only.
    std::vector<uint16_t> r3(rot), r9(rot), r20(rot), r26(rot);
    rope_row(s, 3, r3.data()), rope_row(s, 9, r9.data()), rope_row(s, 20, r20.data()), rope_row(s, 26, r26.data());
    norm_rope(s, x.data(), hd, w.data(), r3.data(), xa.data());
    norm_rope(s, y.data(), hd, w.data(), r9.data(), ya.data());
    norm_rope(s, x.data(), hd, w.data(), r20.data(), xb.data());
    norm_rope(s, y.data(), hd, w.data(), r26.data(), yb.data());
    CHECK(std::fabs(dot(xa, ya, hd) - dot(xb, yb, hd)) < 0.02 * hd);
    CHECK(std::fabs(dot(xa, ya, rot) - dot(plain, ya, rot)) > 0.02);  // and it does rotate

    // qk_post and idx_post apply it per head with the right weights and copy the rest.
    const auto qraw = make_dense_bf16_vec(size_t(s.heads) * 2 * hd, 94, 2.0f), kraw = make_dense_bf16_vec(size_t(s.kv_heads) * hd, 95, 2.0f);
    const auto kw = make_dense_bf16_vec(hd, 96, 0.25f);
    std::vector<uint16_t> q(size_t(s.heads) * hd), gate(q.size()), k(size_t(s.kv_heads) * hd), one(hd);
    qk_post(s, qraw.data(), kraw.data(), w.data(), kw.data(), 9, q.data(), gate.data(), k.data());
    for (uint32_t h = 0; h < s.heads; ++h) {
        norm_rope(s, qraw.data() + h * 2 * hd, hd, w.data(), r9.data(), one.data());
        CHECK(!memcmp(one.data(), q.data() + h * hd, hd * 2));
        CHECK(!memcmp(gate.data() + h * hd, qraw.data() + h * 2 * hd + hd, hd * 2));
    }
    for (uint32_t h = 0; h < s.kv_heads; ++h) {
        norm_rope(s, kraw.data() + h * hd, hd, kw.data(), r9.data(), one.data());
        CHECK(!memcmp(one.data(), k.data() + h * hd, hd * 2));
    }
}

static void test_indexer(const ModelShape &s) {
    const uint32_t id = s.index_dim, ih = s.index_heads;
    const auto iqk = make_dense_bf16_vec((ih + 1) * id, 101, 2.0f), qw = make_dense_bf16_vec(id, 102, 0.25f), kw = make_dense_bf16_vec(id, 103, 0.25f);
    std::vector<uint16_t> iq(ih * id), raw(id), one(id), row(s.rotary_dim);
    idx_post(s, iqk.data(), qw.data(), 6, iq.data(), raw.data());
    rope_row(s, 6, row.data());
    for (uint32_t h = 0; h < ih; ++h) {
        norm_rope(s, iqk.data() + h * id, id, qw.data(), row.data(), one.data());
        CHECK(!memcmp(one.data(), iq.data() + h * id, id * 2));
    }
    CHECK(!memcmp(raw.data(), iqk.data() + ih * id, id * 2));

    const auto keys = make_dense_bf16_vec(4 * id, 104, 2.0f);
    std::vector<uint16_t> pooled(id), mean(id);
    idx_pool(s, keys.data(), kw.data(), 3, pooled.data());
    for (uint32_t d = 0; d < id; ++d) mean[d] = word((((0.0f + val(keys[d])) + val(keys[id + d])) + val(keys[2 * id + d]) + val(keys[3 * id + d])) * 0.25f);
    rope_row(s, 12, row.data());  // the group's first position
    norm_rope(s, mean.data(), id, kw.data(), row.data(), one.data());
    CHECK(one == pooled);
    {
        // Small keys: the mean's division by four is not hidden by the norm, whose 1e-6 now counts.
        std::vector<uint16_t> faint(keys.size()), faint_mean(id), faint_pooled(id);
        for (size_t i = 0; i < keys.size(); ++i) faint[i] = word(val(keys[i]) / 2048.0f);
        idx_pool(s, faint.data(), kw.data(), 3, faint_pooled.data());
        for (uint32_t d = 0; d < id; ++d) faint_mean[d] = word(val(mean[d]) / 2048.0f);
        norm_rope(s, faint_mean.data(), id, kw.data(), row.data(), one.data());
        CHECK(one == faint_pooled && faint_pooled != pooled);
    }

    const size_t groups = 9;
    const auto pool = make_dense_bf16_vec(groups * id, 105, 1.0f);
    std::vector<float> scores(groups);
    idx_scores(s, iq.data(), pool.data(), groups, scores.data());
    for (size_t g = 0; g < groups; ++g) {
        // kq_idx_score: lane l sums dims l, l + 32, ...; relu; the heads in order.
        float sc = 0.0f;
        double math = 0;
        for (uint32_t h = 0; h < ih; ++h) {
            float lanes[32];
            double d = 0;
            for (int l = 0; l < 32; ++l) {
                float a = 0.0f;
                for (uint32_t e = 0; e < id / 32; ++e) a = a + val(iq[h * id + l + 32 * e]) * val(pool[g * id + l + 32 * e]);
                lanes[l] = a;
            }
            for (uint32_t i = 0; i < id; ++i) d += double(val(iq[h * id + i])) * val(pool[g * id + i]);
            bfly(lanes);
            sc = sc + std::fmax(lanes[9], 0.0f);
            math += std::max(d, 0.0);
        }
        CHECK(scores[g] == sc * (1.0f / std::sqrt(float(id))));
        CHECK(std::fabs(scores[g] - math / std::sqrt(double(id))) <= 1e-4 * (math + 1));
    }
}

static void test_select() {
    ModelShape s = small();  // budget 8, ratio 4: two groups are kept
    std::vector<int32_t> tokens;
    for (int64_t pos : {0, 3, 10}) {  // up to two complete groups: every token
        idx_select(s, nullptr, pos, tokens);
        CHECK(tokens.size() == size_t(pos + 1));
        for (size_t i = 0; i < tokens.size(); ++i) CHECK(tokens[i] == int32_t(i));
    }
    const float scores[5] = {0.5f, 2.0f, 0.25f, 2.0f, 2.0f};
    idx_select(s, scores, 12, tokens);  // three groups and a tail of one
    CHECK((tokens == std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 12}));
    idx_select(s, scores, 18, tokens);  // four groups; equal scores keep the lower groups
    CHECK((tokens == std::vector<int32_t>{4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18}));
    idx_select(s, scores, 19, tokens);  // five groups, no tail
    CHECK((tokens == std::vector<int32_t>{4, 5, 6, 7, 12, 13, 14, 15}));
    const float zeros[5] = {};
    idx_select(s, zeros, 19, tokens);
    CHECK((tokens == std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
    // Regression: NaN scores sort after finite values instead of violating strict weak ordering.
    const float with_nan[3] = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 2.0f};
    idx_select(s, with_nan, 11, tokens);
    CHECK((tokens == std::vector<int32_t>{4, 5, 6, 7, 8, 9, 10, 11}));
    // Against a count of the groups that beat each one, on many random score sets.
    s.index_budget = 64;
    for (uint64_t seed = 0; seed < 40; ++seed) {
        const int64_t pos = 100 + int64_t(seed * 13 % 150), groups = (pos + 1) / 4;
        auto sc = random_floats(size_t(groups), 500 + seed, 4.0f);
        for (auto &v : sc) v = std::fabs(std::round(v * 2) / 2);  // many ties
        idx_select(s, sc.data(), pos, tokens);
        std::vector<int32_t> want;
        for (int64_t g = 0; g < groups; ++g) {
            int ahead = 0;
            for (int64_t o = 0; o < groups; ++o) ahead += sc[o] > sc[g] || (sc[o] == sc[g] && o < g);
            if (ahead < 16) for (int t = 0; t < 4; ++t) want.push_back(int32_t(4 * g + t));
        }
        for (int64_t t = 4 * groups; t <= pos; ++t) want.push_back(int32_t(t));
        CHECK(tokens == want);
    }
}

// kq_qsa_sdpa of kernels_qsa.cu for one query head, with the softmax and output steps of
// kq_qsa_sdpa.cuh and each MMA written as its FMA chain: 128 columns a block, -inf where a key
// is not selected.
static std::vector<float> kernel_attention(const ModelShape &s, const uint16_t *q, const uint16_t *keys, const uint16_t *values,
                                           uint32_t kv, const std::vector<int32_t> &sel, int64_t pos, float &final_sum) {
    const uint32_t hd = s.head_dim;
    const float scale = 1.0f / std::sqrt(float(hd));
    float m = -INFINITY, sum = 0.0f;
    std::vector<float> D(hd, 0.0f);
    const int last = int(pos / qsdpa::kBlock);
    int done = -1;
    size_t i0 = 0;
    float ssum = 0.0f;
    while (i0 < sel.size()) {
        const int T = sel[i0] / qsdpa::kBlock;
        size_t i1 = i0;
        while (i1 < sel.size() && sel[i1] / qsdpa::kBlock == T) ++i1;
        int tok[qsdpa::kBlock];
        std::fill(tok, tok + qsdpa::kBlock, -1);
        for (size_t i = i0; i < i1; ++i) tok[sel[i] - T * qsdpa::kBlock] = sel[i];
        float xs[qsdpa::kBlock];
        for (int col = 0; col < qsdpa::kBlock; ++col) {
            float c = 0.0f;
            if (tok[col] >= 0) {
                const uint16_t *key = keys + (size_t(tok[col]) * s.kv_heads + kv) * hd;
                for (uint32_t d = 0; d < hd; ++d) c = std::fmaf(val(q[d]), val(key[d]), c);
            }
            xs[col] = tok[col] >= 0 ? qsa::add(qsa::mul(c, scale), 0.0f) : -INFINITY;
        }
        float bm = -INFINITY;
        for (int col = 0; col < qsdpa::kBlock; ++col) xs[col] = qsdpa::ylog2(xs[col]), bm = fmaxf(bm, xs[col]);
        float r, mu;
        qsdpa::rise(m, sum, r, mu, bm);
        uint16_t ps[qsdpa::kBlock];
        for (int col = 0; col < qsdpa::kBlock; ++col) xs[col] = qsdpa::pexp(xs[col], mu), ps[col] = word(xs[col]);
        float wb[4];
        for (int b = 0; b < 4; ++b) {
            const float *x = xs + 32 * b;
            wb[b] = qsdpa::quad(qsdpa::lane_sum(x, 0), qsdpa::lane_sum(x, 1), qsdpa::lane_sum(x, 2), qsdpa::lane_sum(x, 3));
        }
        sum = qsdpa::block_total(sum, wb);
        ssum = sum;
        for (uint32_t d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int col = 0; col < qsdpa::kBlock; ++col) {
                // Keys that are not selected have a zero probability and a zero value row.
                const float v = tok[col] >= 0 ? val(values[(size_t(tok[col]) * s.kv_heads + kv) * hd + d]) : 0.0f;
                acc = std::fmaf(val(ps[col]), v, acc);
            }
            D[d] = qsdpa::out_update<0>(acc, D[d], r, ssum, T == 0, T == last);
        }
        done = T;
        i0 = i1;
    }
    if (done < last) for (uint32_t d = 0; d < hd; ++d) D[d] = qsdpa::out_tail<0>(D[d], ssum);
    final_sum = sum;
    return D;
}

static void test_attention(const ModelShape &s) {
    const uint32_t hd = s.head_dim, per_kv = s.heads / s.kv_heads;
    const int64_t ctx = 600;
    const auto keys = make_dense_bf16_vec(size_t(ctx) * s.kv_heads * hd, 111, 1.0f);
    const auto values = make_dense_bf16_vec(size_t(ctx) * s.kv_heads * hd, 112, 2.0f);
    const auto q = make_dense_bf16_vec(size_t(s.heads) * hd, 113, 0.5f), gate = make_dense_bf16_vec(size_t(s.heads) * hd, 114, 4.0f);
    struct Case {
        int64_t pos;
        std::vector<int32_t> tokens;
    };
    std::vector<Case> cases;
    const auto dense = [](int64_t pos) {
        std::vector<int32_t> t;
        for (int64_t i = 0; i <= pos; ++i) t.push_back(int32_t(i));
        return t;
    };
    for (int64_t pos : {0, 1, 31, 127, 128, 129, 300, 511, 599}) cases.push_back({pos, dense(pos)});
    cases.push_back({599, {0, 1, 2, 3, 300, 301, 302, 303, 596, 597, 598, 599}});  // blocks 0, 2 and 4: block 1 and 3 are skipped
    cases.push_back({599, {200, 201, 202, 203, 599}});                             // block 0 holds no token
    cases.push_back({511, {4, 5, 6, 7, 130, 131, 132, 133}});                      // the last block holds none
    cases.push_back({140, {8, 9, 10, 11, 136, 137, 138, 139, 140}});
    for (const Case &c : cases) {
        std::vector<uint16_t> o(size_t(s.heads) * hd), untraced(o.size());
        AttentionTrace trace;
        qsa_attention(s, q.data(), gate.data(), keys.data(), values.data(), c.tokens.data(), c.tokens.size(), c.pos, o.data(), &trace);
        qsa_attention(s, q.data(), gate.data(), keys.data(), values.data(), c.tokens.data(), c.tokens.size(), c.pos, untraced.data());
        CHECK(o == untraced);
        std::vector<uint16_t> eager(o.size());
        qsa_attention_eager(s, q.data(), gate.data(), keys.data(), values.data(), c.tokens.data(), c.tokens.size(), eager.data());
        for (uint32_t h = 0; h < s.heads; ++h) {
            const uint32_t kv = h / per_kv;
            float kernel_sum = 0.0f;
            const auto D = kernel_attention(s, q.data() + h * hd, keys.data(), values.data(), kv, c.tokens, c.pos, kernel_sum);
            // The FP32 output and sum show a changed multiply-add or sum order that BF16 words hide.
            CHECK(!memcmp(D.data(), trace.out.data() + size_t(h) * hd, hd * sizeof(float)) && trace.sum[h] == kernel_sum);
            // The plain form: softmax of q . k / sqrt(head_dim) over the tokens, times the values.
            std::vector<double> logits, math(hd, 0.0);
            double top = -1e300, total = 0;
            for (int32_t t : c.tokens) {
                double d = 0;
                for (uint32_t i = 0; i < hd; ++i) d += double(val(q[h * hd + i])) * val(keys[(size_t(t) * s.kv_heads + kv) * hd + i]);
                logits.push_back(d / std::sqrt(double(hd)));
                top = std::max(top, logits.back());
            }
            for (double &l : logits) l = std::exp(l - top), total += l;
            for (size_t i = 0; i < c.tokens.size(); ++i) {
                for (uint32_t d = 0; d < hd; ++d) math[d] += logits[i] / total * val(values[(size_t(c.tokens[i]) * s.kv_heads + kv) * hd + d]);
            }
            bool exact = true, close = true;
            for (uint32_t d = 0; d < hd; ++d) {
                const float g = rnd(sigmoid_ref(val(gate[h * hd + d])));
                exact = exact && o[h * hd + d] == word(rnd(D[d]) * g);
                close = close && std::fabs(val(o[h * hd + d]) - math[d] * g) <= 0.03 * (std::fabs(math[d] * g) + 0.05);
                // The eager form is the same attention with other rounding points. Its logits are
                // rounded to BF16 before the softmax, which moves a probability by a few percent.
                close = close && std::fabs(val(eager[h * hd + d]) - math[d] * g) <= 0.1 * (std::fabs(math[d] * g) + 0.1);
                // One token has probability one: the output is its value through the gate.
                if (c.tokens.size() == 1) exact = exact && eager[h * hd + d] == word(val(values[(size_t(c.tokens[0]) * s.kv_heads + kv) * hd + d]) * g);
            }
            if (c.tokens.size() == 2) {
                // Two tokens, step by step: rounded logits, an FP32 softmax, rounded probabilities.
                float logit[2], e[2];
                for (int i = 0; i < 2; ++i) {
                    float lanes[32];
                    for (int l = 0; l < 32; ++l) {
                        lanes[l] = 0.0f;
                        for (uint32_t d = l; d < hd; d += 32) lanes[l] = lanes[l] + val(q[h * hd + d]) * val(keys[(size_t(c.tokens[i]) * s.kv_heads + kv) * hd + d]);
                    }
                    bfly(lanes);
                    logit[i] = rnd(rnd(lanes[0]) * (1.0f / std::sqrt(float(hd))));
                }
                const float top = std::fmax(logit[0], logit[1]);
                for (int i = 0; i < 2; ++i) e[i] = exp_ref(logit[i] - top);
                const float total = e[0] + e[1];
                for (uint32_t d = 0; d < hd; ++d) {
                    const float acc = (0.0f + rnd(e[0] / total) * val(values[(size_t(c.tokens[0]) * s.kv_heads + kv) * hd + d])) +
                                      rnd(e[1] / total) * val(values[(size_t(c.tokens[1]) * s.kv_heads + kv) * hd + d]);
                    exact = exact && eager[h * hd + d] == word(rnd(acc) * rnd(sigmoid_ref(val(gate[h * hd + d]))));
                }
            }
            if (!exact || !close) {
                fprintf(stderr, "attention at position %lld with %zu tokens, head %u: %s\n", (long long)c.pos, c.tokens.size(), h,
                        exact ? "far from the plain form" : "differs from the kernel's steps");
                ++failures;
            }
        }
    }
    // The softmax sum's order, on values that separate it from a left-to-right sum.
    // Columns 4 and 6 belong to the third and fourth partial sums: added to each other first
    // they reach half a unit of 1.0, added to it one at a time they are lost.
    float p[128] = {};
    p[0] = 1.0f, p[4] = 4e-8f, p[6] = 4e-8f;
    CHECK(softmax_block_sum(0.0f, p) == std::nextafter(1.0f, 2.0f));
    float later[128] = {};
    later[32] = 3.0f;  // the groups of 32 columns join the running sum in order
    CHECK(softmax_block_sum(std::ldexp(1.0f, 25), later) == std::ldexp(1.0f, 25) + 4.0f && softmax_block_sum(0.5f, later) == 3.5f);
    const auto pr = random_floats(128, 115, 1.0f);
    std::vector<float> pa(128);
    for (int i = 0; i < 128; ++i) pa[i] = std::fabs(pr[i]);
    float wb[4];
    for (int b = 0; b < 4; ++b) wb[b] = qsdpa::quad(qsdpa::lane_sum(pa.data() + 32 * b, 0), qsdpa::lane_sum(pa.data() + 32 * b, 1), qsdpa::lane_sum(pa.data() + 32 * b, 2), qsdpa::lane_sum(pa.data() + 32 * b, 3));
    CHECK(softmax_block_sum(0.75f, pa.data()) == qsdpa::block_total(0.75f, wb));
}

// ---- N-gram update

static void test_ple(const ModelShape &s) {
    const uint32_t dim = s.hidden, all = 4 * dim;
    const auto nk = make_dense_bf16_vec(all, 121, 0.25f), nq = make_dense_bf16_vec(all, 122, 0.25f), nu = make_dense_bf16_vec(all, 123, 0.25f);
    const auto conv_w = make_dense_bf16_vec(all * 4, 124, 0.5f);
    std::vector<uint16_t> ring(size_t(kPleRing) * all, 0);
    std::vector<std::vector<double>> u_math;  // the normed gated values of every position
    std::vector<std::vector<uint16_t>> u_words;
    const float inv = 1.0f / float(std::sqrt(double(dim)));
    for (int64_t pos = 0; pos < 13; ++pos) {
        const auto x0 = make_dense_bf16_vec(all, 130 + pos, 3.0f), key = make_dense_bf16_vec(all, 150 + pos, 2.0f);
        const auto value = make_dense_bf16_vec(dim, 170 + pos, 2.0f);
        std::vector<uint16_t> x = x0, untraced = x0, ring_copy = ring;
        PleTrace trace;
        ple_update(s, x.data(), key.data(), value.data(), nk.data(), nq.data(), nu.data(), conv_w.data(), ring.data(), pos, &trace);
        ple_update(s, untraced.data(), key.data(), value.data(), nk.data(), nq.data(), nu.data(), conv_w.data(), ring_copy.data(), pos);
        CHECK(untraced == x && ring_copy == ring);
        // kq_ple_gate of kernels_ple.cu: 256 threads a stream, thread t the columns t + 256 i.
        std::vector<uint16_t> kernel_x(all), kernel_v(all), kernel_u(all);
        for (uint32_t st = 0; st < 4; ++st) {
            const uint32_t seg = st * dim;
            float sk[256], sq[256], dots[256], su[256];
            for (int t = 0; t < 256; ++t) {
                sk[t] = sq[t] = 0.0f;
                for (uint32_t i = 0; i < dim / 256; ++i) {
                    const float kv = val(key[seg + t + 256 * i]), qv = val(x0[seg + t + 256 * i]);
                    sk[t] = sk[t] + kv * kv, sq[t] = sq[t] + qv * qv;
                }
            }
            const float rk = rsqrt_ref(kernel_block_sum(sk, 256) * (1.0f / dim) + 1e-6f), rq = rsqrt_ref(kernel_block_sum(sq, 256) * (1.0f / dim) + 1e-6f);
            for (int t = 0; t < 256; ++t) {
                dots[t] = 0.0f;
                for (uint32_t i = 0; i < dim / 256; ++i) {
                    const uint32_t c = seg + t + 256 * i;
                    const float kn = rnd((val(key[c]) * rk) * (1.0f + val(nk[c]))), qn = rnd((val(x0[c]) * rq) * (1.0f + val(nq[c])));
                    dots[t] = dots[t] + rnd(kn * qn);
                }
            }
            const float g0 = kernel_block_sum(dots, 256);
            const float g = rnd(rnd(g0) * inv);
            const float sg = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
            const float gate = rnd(sigmoid_ref(rnd(sqrtf(fmaxf(fabsf(g), rnd(1e-6f)))) * sg));
            CHECK(trace.dot[st] == g0 && trace.g[st] == word(g) && trace.gate[st] == word(gate));
            for (int t = 0; t < 256; ++t) {
                su[t] = 0.0f;
                for (uint32_t i = 0; i < dim / 256; ++i) {
                    const uint32_t c = t + 256 * i;
                    kernel_v[seg + c] = word(gate * val(value[c]));
                    su[t] = su[t] + val(kernel_v[seg + c]) * val(kernel_v[seg + c]);
                }
            }
            const float ru = rsqrt_ref(kernel_block_sum(su, 256) * (1.0f / dim) + 1e-6f);
            for (uint32_t c = 0; c < dim; ++c) kernel_u[seg + c] = word((val(kernel_v[seg + c]) * ru) * (1.0f + val(nu[seg + c])));
        }
        u_words.push_back(kernel_u);
        // kq_ple_conv: the taps at pos - 9, - 6, - 3 and pos, one FMA each from zero.
        bool conv_same = true;
        for (uint32_t c = 0; c < all; ++c) {
            float a = 0.0f;
            for (int tap = 0; tap < 4; ++tap) {
                const int64_t q = pos - (3 - tap) * 3;
                a = fmaf(q < 0 ? 0.0f : val(u_words[q][c]), val(conv_w[c * 4 + tap]), a);
            }
            conv_same = conv_same && trace.conv[c] == a;
            const float cv = rnd(a), act = rnd(silu_ref(cv));
            kernel_x[c] = word(val(x0[c]) + rnd(val(kernel_v[c]) + act));
        }
        CHECK(conv_same);
        CHECK(same(x, kernel_x, "ple_update"));
        CHECK(same(std::vector<uint16_t>(ring.begin() + (pos % kPleRing) * all, ring.begin() + (pos % kPleRing + 1) * all), kernel_u, "ple ring"));
        std::vector<double> want(all), u(all), v(all);
        for (uint32_t st = 0; st < 4; ++st) {
            double sk = 0, sq = 0, g = 0, su = 0;
            for (uint32_t c = 0; c < dim; ++c) sk += double(val(key[st * dim + c])) * val(key[st * dim + c]), sq += double(val(x0[st * dim + c])) * val(x0[st * dim + c]);
            for (uint32_t c = 0; c < dim; ++c) {
                g += val(key[st * dim + c]) / std::sqrt(sk / dim + 1e-6) * (1.0 + val(nk[st * dim + c])) * val(x0[st * dim + c]) / std::sqrt(sq / dim + 1e-6) * (1.0 + val(nq[st * dim + c]));
            }
            g /= std::sqrt(double(dim));
            const double gate = 1.0 / (1.0 + std::exp(-std::sqrt(std::max(std::fabs(g), 1e-6)) * (g > 0 ? 1 : -1)));
            for (uint32_t c = 0; c < dim; ++c) v[st * dim + c] = gate * val(value[c]), su += v[st * dim + c] * v[st * dim + c];
            for (uint32_t c = 0; c < dim; ++c) u[st * dim + c] = v[st * dim + c] / std::sqrt(su / dim + 1e-6) * (1.0 + val(nu[st * dim + c]));
        }
        u_math.push_back(u);
        for (uint32_t c = 0; c < all; ++c) {
            double a = 0;
            for (int tap = 0; tap < 4; ++tap) {
                const int64_t p = pos - (3 - tap) * 3;
                if (p >= 0) a += u_math[p][c] * val(conv_w[c * 4 + tap]);
            }
            want[c] = val(x0[c]) + v[c] + a / (1.0 + std::exp(-a));
        }
        // The gate goes through a rounded dot product of 2,048 rounded terms: allow its error.
        CHECK(near(x, want, 4.0, 12, "ple_update"));
        // The ring row of this position holds its normed values.
        std::vector<uint16_t> row(ring.begin() + (pos % kPleRing) * all, ring.begin() + (pos % kPleRing + 1) * all);
        CHECK(near(row, u, 2.0, 8, "ple ring"));
    }
}

int main() {
    std::string why;
    const ModelShape real = production(), tiny = small();
    CHECK(shape_supported(real, why) && shape_supported(tiny, why));
    ModelShape bad = real;
    bad.hidden = 2000;
    CHECK(!shape_supported(bad, why) && !why.empty());
    bad = real, bad.linear_dim = 100;
    CHECK(!shape_supported(bad, why));
    bad = real, bad.index_ratio = 8;
    CHECK(!shape_supported(bad, why));
    bad = real, bad.qsa[1] = true;
    CHECK(!shape_supported(bad, why));
    test_sums();
    test_elementary();
    for (const ModelShape &s : {real, tiny}) {
        test_norm(s);
        test_mix(s);
        test_steps(s);
        test_gdn(s);
        test_rope(s);
        test_indexer(s);
        test_attention(s);
        test_ple(s);
    }
    test_select();
    if (failures) {
        fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    printf("PASS dense reference: sums, gated residual, GDN, QSA, indexer and n-gram update at two shapes\n");
    return 0;
}
