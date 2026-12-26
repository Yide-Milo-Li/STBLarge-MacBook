#pragma once

// Ordered host reference of Qwen4's dense operations for one position: the gated residual around
// every sublayer, Gated DeltaNet, QSA with its indexer, and the n-gram (PLE) update.
//
// Each function keeps the operation order and the rounding points of the CUDA engine's BF16
// checkpoint path (stbl/models/qwen4_exp/kernels_*.cu with the kQwRoundHf table of qround.h),
// so a Metal kernel that follows the same order can be compared with it bit for bit. Where the
// CUDA kernel uses a tensor-core MMA, the reference uses one FMA chain in the same element
// order. Where it calls exp, exp2, log1p, rsqrt, cos or sin, the reference rounds the exact
// value once (the *_ref functions below): a device's own function may differ by a few ULP
// before the next rounding (docs/metal/numerical-contract.md).
//
// Vectors the CUDA engine keeps as FP32 buffers of BF16 values are BF16 words here. Real FP32
// values (the recurrent state, normalized GDN keys and queries, indexer scores, the attention
// output between key blocks) stay FP32. B(x) below means rounding to BF16, ties to even.
//
// The product of two BF16 values is exact in FP32, so a fused and a separate multiply-add give
// the same bits wherever both factors are BF16 words. The comments below say FMA where the
// CUDA kernel does; it changes a result only where a factor is a real FP32 value.
//
// Sum orders are written for the block sizes of the CUDA kernels and depend on the vector
// length only through the counts named at each function. shape_supported lists the limits.

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "models/qwen4_moe/metal/model_shape.h"

namespace stbl::models::qwen4_moe::metal::reference {

constexpr uint32_t kStreams = 4;
constexpr uint32_t kConvTaps = 4;       // GDN and PLE convolution width
constexpr uint32_t kConvHistory = 3;    // GDN: inputs of the three positions before this one
constexpr uint32_t kPleDilation = 3;    // the n-gram size
constexpr uint32_t kPleRing = (kConvTaps - 1) * kPleDilation + 1;
constexpr uint32_t kKeyBlock = 128;     // keys of one attention block
constexpr float kL2Eps = 1e-6f;

// Exact value, rounded once to FP32.
float exp_ref(float x);
float exp2_ref(float x);
float log1p_ref(float x);
float rsqrt_ref(float x);
float cos_ref(float x);
float sin_ref(float x);
// 1 / (1 + exp(-x)) and x / (1 + exp(-x)) with an IEEE add and division after exp_ref.
float sigmoid_ref(float x);
float silu_ref(float x);

// The sum of 32 lanes by pairing neighbours: lanes i and i ^ 1, then i ^ 2, 4, 8 and 16.
float tree_sum32(const float *lanes);
// The sum of `count` per-thread values, 32 threads a warp: each warp by tree_sum32, then the
// warp sums in lanes 0 .. count / 32 - 1 of one more tree_sum32 whose other lanes are +0.
float block_sum(const float *threads, uint32_t count);

// False with a reason when a shape does not fit the sum orders: hidden a multiple of 256 up to
// 4096, four streams, head sizes that are multiples of 32, and the fixed convolution and
// grouping sizes of the model.
bool shape_supported(const ModelShape &s, std::string &why);

// ---- Gated residual

// Which columns a thread of the grouped norm sums, in order. kColumns: thread t takes columns
// t, t + 256, ... (the norm on its own). kPacks: thread t takes columns 8 t .. 8 t + 7, then
// those of pack t + 256 (the norm that follows a write-back).
enum class NormOrder { kColumns, kPacks };

// How an execution treats FP32 subnormals (docs/metal/numerical-contract.md). kGradual keeps
// them and is the reference itself. kFlushResults replaces a subnormal result of an operation
// by the zero of its sign. kFlushAll also reads a subnormal operand as that zero. A device may
// run either of the last two, so a device value that differs from the reference is compared
// with them before it counts as a difference.
enum class Underflow { kGradual, kFlushResults, kFlushAll };

// n[s][c] = B((x[s][c] * r_s) * (1 + w[s][c])), r_s = rsqrt(sum_s * fp32(1 / hidden) + eps).
// x, w and n hold streams * hidden words. inv_rms_opt takes the four r_s.
void hc_norm(const ModelShape &s, const uint16_t *x, const uint16_t *w, NormOrder order,
             uint16_t *n, float *inv_rms_opt = nullptr);

// hc_norm in two steps, for a comparison that starts from a device's own inverse RMS:
// the sum of squares of every stream in `order`, and the scaling by given r_s.
void hc_square_sums(const ModelShape &s, const uint16_t *x, NormOrder order, float *sums);
float hc_inv_rms(const ModelShape &s, float sum);
void hc_scale(const ModelShape &s, const uint16_t *x, const uint16_t *w, const float *inv_rms,
              uint16_t *n, Underflow underflow = Underflow::kGradual);

// act[i] = B(silu(B(down[i] / 4))).
void lowrank_act(const uint16_t *down, size_t count, uint16_t *act);
// The same before the last rounding: silu[i] = silu(B(down[i] / 4)).
void lowrank_silu(const uint16_t *down, size_t count, float *silu);

// x[c] = B((((0 + t0) + t1) + t2 + t3) / 4), t_s = B(B(sigmoid(gate[s][c])) * n[s][c]).
// With inject (streams words, the inject projection's output):
// inj[s] = 2 * B(sigmoid(B(inject[s] / 4))), a BF16 value. Both or neither may be null.
void hc_mix(const ModelShape &s, const uint16_t *n, const uint16_t *gate, const uint16_t *inject_opt,
            uint16_t *x, uint16_t *inj_opt);

// hc_mix in two steps. The FP32 sigmoids before their rounding: sig[s][c] of the gate and,
// with inject, inj_sig[s] = sigmoid(B(inject[s] / 4)). Then the mix from given sigmoids.
void hc_mix_sigmoids(const ModelShape &s, const uint16_t *gate, const uint16_t *inject_opt, float *sig,
                     float *inj_sig_opt);
void hc_mix_from(const ModelShape &s, const uint16_t *n, const float *sig, const float *inj_sig_opt,
                 uint16_t *x, uint16_t *inj_opt, Underflow underflow = Underflow::kGradual);

// out[s][c] = B(x[s][c] + B(o[c] * inj[s])). out may be x.
void hc_combine(const ModelShape &s, const uint16_t *x, const uint16_t *o, const uint16_t *inj,
                uint16_t *out, Underflow underflow = Underflow::kGradual);

// ---- Gated DeltaNet

inline uint32_t gdn_channels(const ModelShape &s) {
    return (2 * s.key_heads + s.value_heads) * s.linear_dim;
}

// The causal convolution over this position's input x and the three before it, then SiLU:
// out[c] = B(silu(B((((0 + h0 w0) + h1 w1) + h2 w2) + x w3))), products and sums in FP32
// without contraction. history holds ring_rows rows of gdn_channels words, the input of
// position p in row p % ring_rows. Rows of positions before 0 read as zero. w is
// [channels][4]. The caller stores x into the history after the call.
void gdn_conv(const ModelShape &s, const uint16_t *x, const uint16_t *w, const uint16_t *history,
              int64_t pos, uint16_t *out, uint32_t ring_rows = kConvHistory);
// The same before the last rounding: silu[c] = silu(B(the sum)).
void gdn_conv_silu(const ModelShape &s, const uint16_t *x, const uint16_t *w, const uint16_t *history,
                   int64_t pos, float *silu, uint32_t ring_rows = kConvHistory);

// What the recurrence reads for one position.
struct GdnInputs {
    std::vector<float> q;        // [key_heads][linear_dim]: l2norm(q) / sqrt(linear_dim)
    std::vector<float> k;        // [key_heads][linear_dim]: l2norm(k)
    std::vector<uint16_t> v;     // [value_heads][linear_dim]
    std::vector<float> g;        // [value_heads]: -exp(A_log) * softplus(a + dt_bias)
    std::vector<uint16_t> beta;  // [value_heads]: B(sigmoid(b))
};

// conv is gdn_conv's output (q of every key head, then k, then v of every value head). The
// l2 norms sum squares with lane l taking elements l, l + 32, ... of a head in order, then
// tree_sum32, and multiply by rsqrt(sum + 1e-6). softplus(x) = log1p(exp(x)) up to 20, x above.
void gdn_prep(const ModelShape &s, const uint16_t *conv, const uint16_t *a, const uint16_t *b,
              const uint16_t *a_log, const uint16_t *dt_bias, GdnInputs &out);

// The values of a GDN step that come from rsqrt, exp and log1p, for a comparison that starts
// from a device's own.
struct GdnFunctions {
    std::vector<float> inv_norm;   // [2 * key_heads]: rsqrt(sum + 1e-6) of every query head, then every key head
    std::vector<float> exp_a_log;  // [value_heads]: exp(A_log)
    std::vector<float> exp_x;      // [value_heads]: exp(a + dt_bias), 0 where the sum is above 20
    std::vector<float> softplus;   // [value_heads]: log1p(exp_x), the sum itself above 20
    std::vector<float> sigmoid;    // [value_heads]: sigmoid(b) before its rounding
    std::vector<float> decay;      // [value_heads]: exp(g), what the recurrence scales the state by
};

// gdn_prep and gdn_recurrence in steps: the reference's own function values, the inputs of the
// recurrence from given ones (decay is not read), and the recurrence with a given decay.
void gdn_functions(const ModelShape &s, const uint16_t *conv, const uint16_t *a, const uint16_t *b,
                   const uint16_t *a_log, const uint16_t *dt_bias, GdnFunctions &out);
void gdn_prep_from(const ModelShape &s, const uint16_t *conv, const GdnFunctions &f, GdnInputs &out);

// One step of every value head h, with the key head h / (value_heads / key_heads). state is
// [value_heads][linear_dim (value row)][linear_dim (key column)] FP32 and is updated in place.
// Per value row r: S *= exp(g); m = S k; delta = (v[r] - m) * beta; S += delta * k; o = B(S q).
// Each dot product runs eight lanes (lane l takes key columns l, l + 8, ... in order from 0),
// then pairs lanes i and i ^ 1, i ^ 2, i ^ 4. Multiplies and adds are separate.
void gdn_recurrence(const ModelShape &s, const GdnInputs &in, float *state, uint16_t *o);
void gdn_recurrence_from(const ModelShape &s, const GdnInputs &in, const float *decay, float *state, uint16_t *o,
                         Underflow underflow = Underflow::kGradual);

// Per value head: nx = B(o * rsqrt(sum(o^2) * fp32(1 / linear_dim) + eps)) with block_sum over
// the head's squares, wx = B(nx * w), out = B(wx * sigmoid(z)). norm_w is [linear_dim].
// inv_rms_opt takes the rsqrt of every head.
void gdn_output(const ModelShape &s, const uint16_t *o, const uint16_t *z, const uint16_t *norm_w,
                uint16_t *out, float *inv_rms_opt = nullptr);
// gdn_output in steps: the sum of squares of every value head, the inverse RMS of a sum, the
// FP32 sigmoids of z, and the output from given inverse RMS values and sigmoids.
void gdn_head_sums(const ModelShape &s, const uint16_t *o, float *sums);
float gdn_inv_rms(const ModelShape &s, float sum);
void gdn_output_sigmoids(const ModelShape &s, const uint16_t *z, float *sig);
void gdn_output_from(const ModelShape &s, const uint16_t *o, const uint16_t *norm_w, const float *inv_rms,
                     const float *sig, uint16_t *out, Underflow underflow = Underflow::kGradual);

// ---- QSA and its indexer

// Row `pos` of the rotary table: rotary_dim words, the cosines of pos * inv_freq[i] then the
// sines, each B(cos_ref / sin_ref of the FP32 product), inv_freq[i] = 1 / powf(theta, 2 i / rot).
void rope_row(const ModelShape &s, int64_t pos, uint16_t *cos_sin);

// (1 + w) RMSNorm of one head of `dim` values, rounded, then the rotary step on its first
// rotary_dim values: with n the rounded norm, i < half: B(B(n_i c_i) + B(-n_{i+half} s_i)),
// else B(B(n_i c) + B(n_{i-half} s)). cos_sin null: no rotation. The squares go through
// block_sum, one value a thread.
void norm_rope(const ModelShape &s, const uint16_t *x, uint32_t dim, const uint16_t *w,
               const uint16_t *cos_sin, uint16_t *out, float *inv_rms_opt = nullptr);
// norm_rope in steps: the inverse RMS of a head, and the norm and rotation from a given one.
float norm_rope_inv_rms(const ModelShape &s, const uint16_t *x, uint32_t dim);
void norm_rope_from(const ModelShape &s, const uint16_t *x, uint32_t dim, const uint16_t *w, const uint16_t *cos_sin,
                    float inv_rms, uint16_t *out, Underflow underflow = Underflow::kGradual);

// qraw is q_proj's output, per head head_dim query values then head_dim gate values. kraw is
// k_proj's output. q [heads][head_dim], gate the same, k [kv_heads][head_dim].
void qk_post(const ModelShape &s, const uint16_t *qraw, const uint16_t *kraw, const uint16_t *q_norm,
             const uint16_t *k_norm, int64_t pos, uint16_t *q, uint16_t *gate, uint16_t *k);

// iqk is index_qk_proj's output: index_heads queries of index_dim, then the raw key. The
// queries are normed and rotated at pos; the raw key is copied.
void idx_post(const ModelShape &s, const uint16_t *iqk, const uint16_t *q_norm, int64_t pos,
              uint16_t *iq, uint16_t *raw_key);

// The pooled key of group g from its index_ratio raw keys in token order:
// norm_rope(B((0 + k0 + k1 + k2 + k3) / 4)) rotated at the group's first position.
void idx_pool(const ModelShape &s, const uint16_t *raw_keys, const uint16_t *k_norm, int64_t group,
              uint16_t *pooled);
// idx_pool's first step: mean[d] = B((0 + k0 + k1 + k2 + k3) / 4) over the group's raw keys.
void idx_mean(const ModelShape &s, const uint16_t *raw_keys, uint16_t *mean);

// score[g] = (sum over heads of max(q_h . key_g, 0)) * fp32(1 / sqrt(index_dim)); each dot runs
// 32 lanes (lane l takes elements l, l + 32, ... in order), then tree_sum32.
void idx_scores(const ModelShape &s, const uint16_t *iq, const uint16_t *pooled, size_t groups,
                float *scores);

// The tokens position pos attends to, ascending. With G = (pos + 1) / index_ratio complete
// groups and T = index_budget / index_ratio: every token up to pos when G <= T, else the T
// groups with the highest scores (equal scores to the lower group) and the tokens after the
// last complete group. scores holds G values and is read only when G > T.
void idx_select(const ModelShape &s, const float *scores, int64_t pos, std::vector<int32_t> &tokens);

// The FP32 values of an attention call that its BF16 output hides.
struct AttentionTrace {
    std::vector<float> out;  // [heads][head_dim]: D before its rounding and the gate
    std::vector<float> sum;  // [heads]: the softmax sum after the last block
};

// The exp2 and sigmoid values of an attention call, for a comparison that starts from a
// device's own. Their arguments are exact, so a device's values are compared with these by
// distance. A block is visited when it holds a selected token; visited blocks are numbered in
// ascending order from 0.
struct AttentionFunctions {
    size_t blocks = 0;            // visited blocks
    std::vector<float> rescale;   // [heads][blocks]: exp2(old maximum - new maximum), 1 when it did not rise
    std::vector<float> p;         // [heads][blocks][kKeyBlock]: exp2(y - maximum), 0 for a slot without a token
    std::vector<float> sigmoid;   // [heads][head_dim]: of the gate
};

// Attention of every query head over the selected tokens, then the output gate. keys and
// values are the caches, [position][kv_heads][head_dim]; `tokens` is idx_select's list. It
// holds pos unless pos completes a group that was not selected. Per query head and per block
// of kKeyBlock cache positions holding a token:
//   S = q . k as one FMA chain over the head from 0; y = (S * scale + 0) * log2e
//   the running maximum m; when it rises, r = exp2(m_old - m) rescales the running sum
//   p = exp2(y - m); the block's sum in the order of softmax_block_sum; P = B(p)
//   O = sum over the block's tokens, ascending, of P * v as one FMA chain from 0
//   D = O in block 0, fma(r, D, O) later, and in the block holding pos
//       a = 1 / sum, D = fma(a, O, (a * r) * D)   (a * O when that block is block 0)
// When the block holding pos has no selected token, that last step runs with O = 0 and r = 1.
// o[h][d] = B(B(D) * B(sigmoid(gate))).
void qsa_attention(const ModelShape &s, const uint16_t *q, const uint16_t *gate, const uint16_t *keys,
                   const uint16_t *values, const int32_t *tokens, size_t count, int64_t pos, uint16_t *o,
                   AttentionTrace *trace = nullptr, AttentionFunctions *own = nullptr,
                   const AttentionFunctions *given = nullptr);

// Transformers' eager attention, as the CUDA engine's kq_qsa_attn computes it: not the form the
// engine decodes with, but the one a CPU capture runs (attn_implementation "eager"). Per head:
//   logit = B(B(q . k) * scale), the dot in 32 lanes (lane l the elements l, l + 32, ...)
//   e = exp(logit - max); the sum with thread t of 256 taking tokens t, t + 256, ... in the
//   list's order, then block_sum; P = B(e / sum)
//   o = B(B(sum over the tokens in order of P * v) * B(sigmoid(gate)))
void qsa_attention_eager(const ModelShape &s, const uint16_t *q, const uint16_t *gate, const uint16_t *keys,
                         const uint16_t *values, const int32_t *tokens, size_t count, uint16_t *o);

// sum + the block's 128 probabilities: per group of 32 columns, four partial sums (partial j
// takes columns 2 j, 2 j + 1, 2 j + 8, 2 j + 9, 2 j + 16, ... in order from 0), combined as
// (t0 + t1) + (t2 + t3); then (((sum + W0) + W1) + W2) + W3 over the four groups.
float softmax_block_sum(float sum, const float *p);

// ---- N-gram (PLE) update

// What an n-gram update computes before its last roundings.
struct PleTrace {
    float dot[kStreams] = {};       // the block_sum of the rounded products, per stream
    uint16_t g[kStreams] = {};      // the scaled dot product
    uint16_t gate[kStreams] = {};
    std::vector<float> conv;        // [streams * hidden]: the convolution before its rounding
    // The values that come from rsqrt, exp: the inverse RMS of the key, of the query (x) and of
    // V per stream, the sigmoid of the gate and the SiLU of the convolution before their roundings.
    float inv_rms_key[kStreams] = {}, inv_rms_query[kStreams] = {}, inv_rms_gated[kStreams] = {};
    float sigmoid[kStreams] = {};
    std::vector<float> silu;        // [streams * hidden]
};

// One position's update of the four streams x, in place.
//   per stream: kn = norm(key), qn = norm(x)   (hc_norm's kColumns order, each rounded)
//   g = B(B(block_sum of B(kn * qn)) * fp32(1 / sqrt(hidden)))
//   gate = B(sigmoid(B(sqrt(max(|g|, B(1e-6)))) * sign(g)))
//   V = B(gate * val); U = norm(V) with the conv norm
//   conv = B(fma chain over taps 0..3 of U(pos - 9 + 3 tap) * w[tap], from 0)
//   x = B(x + B(V + B(silu(conv))))
// key is [streams * hidden] (key_proj's output), val [hidden]. ring holds ring_rows rows of
// streams * hidden words, U of position p in row p % ring_rows. This call writes row pos.
// With `given`, the update starts from its inverse RMS, sigmoid and SiLU values instead of the
// reference's own (a device's are within a few ULP). `trace` then still takes the reference's
// own values of those functions, at the arguments this run gave them.
void ple_update(const ModelShape &s, uint16_t *x, const uint16_t *key, const uint16_t *val,
                const uint16_t *norm_key, const uint16_t *norm_query, const uint16_t *norm_conv,
                const uint16_t *conv_w, uint16_t *ring, int64_t pos, PleTrace *trace = nullptr,
                const PleTrace *given = nullptr, uint32_t ring_rows = kPleRing);

}  // namespace stbl::models::qwen4_moe::metal::reference
