// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano's kernels (models/mistral_large5/kernels_ml5.cu): the C entry points the recipe calls. Every row of values a
// kernel takes or leaves is fp32 holding the value the official computes (BF16 values where the official's tensor is BF16).
// dv: the recipe's device words of the forward (Ml5Work::dv): [0] the first position, [1] the kept positions of the last
// forward still to fold into the GDP states (stbl_model::rec_pend), [2] which record buffer they are in (stbl_model::rec_par).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

struct Ml5F3 {  // three per-stream factors (a reader's, a writer's)
    float v[3];
};
enum { kMl5XMats = 16, kMl5XCols = 8 };  // the routed experts' launches: up to 16 matrices of up to 8 columns (kMxBatch)
struct Ml5XArgs {                         // stbl_ml5_xgemv's matrices: codes, E8M0 scales, columns
    const uint8_t *w[kMl5XMats], *s[kMl5XMats];
    int nc[kMl5XMats];
    const float *x[kMl5XMats * kMl5XCols];
    float *y[kMl5XMats * kMl5XCols];
};
enum { kMl5XpfMax = 64 };  // stbl_ml5_xpf's experts a launch (the layer-wise prefill's groups: up to 64)
struct Ml5XpfArgs {        // stbl_ml5_xpf: expert g's codes, scales, pairs q0[g] .. q0[g] + cnt[g] - 1; pair q's input row
    const uint8_t *w[kMl5XpfMax], *s[kMl5XpfMax];  // x + (xrow ? xrow[q] : q) ldx, its output row y + q ldy
    int q0[kMl5XpfMax], cnt[kMl5XpfMax];
    const float *x;
    const int *xrow;
    int ldx;
    float *y;
    int ldy;
};
enum { kMl5SumMax = 8 * 16 };  // stbl_ml5_xsum's weights: n x K (kMaxPos x top k)
struct Ml5SumW {
    float w[kMl5SumMax];
};

extern "C" {
// A trunk weight with a qscale_weight, in place: bf16(e4m3(clamp(W / s, -448, 448)) * s), s its power-of-two scale per 1 x 32
// ([rows][k / 32] fp32), the value the official serves it as (exact in BF16).
void stbl_ml5_mx_weight(void *w, const float *qs, int rows, int k, cudaStream_t st);
// A wide-residual read and its RMSNorm: out[j] = bf16(x rsqrt(sum x^2 / D + eps) w), x = bf16(sum_s f_s S[j][s]); S [n][3][D].
void stbl_ml5_read(float *out, const float *S, Ml5F3 f, const float *w, float eps, int D, int n, cudaStream_t st);
// A wide-residual write: S[j][s] = bf16(u[j] wr_s + S[j][s] ret_s).
void stbl_ml5_write(float *S, const float *u, Ml5F3 wr, Ml5F3 ret, int D, int n, cudaStream_t st);
// MXFP8 per 32 (E8M0 scale from amax / 448 rounded up, e4m3 RNE), dequantized: dst = qdq(src), count a multiple of 32.
void stbl_ml5_qdq(float *dst, const float *src, int count, cudaStream_t st);
// cnt rows of inter values: dst[c][i] = bf16(relu(16 tanh(src[c][i] / 16))^2), MXFP8-quantized (dequantized) when q; row
// strides ds / ss.
void stbl_ml5_act(float *dst, int ds, const float *src, int ss, int inter, int cnt, int q, cudaStream_t st);
// GDP: the causal depthwise convolution (width 4, SiLU, BF16 out) of the n positions' raw channels g [n][ldg] (the first C)
// with the ring of the last raw inputs (R rows, position p in row p % R), whose rows of these positions it then writes.
void stbl_ml5_gdp_conv(float *out, float *ring, const float *g, int ldg, const float *w, const int *dv, int C, int R, int n,
                       cudaStream_t st);
// GDP: each position's record per head (L2-normed keys, values, decay, betas) into the record buffer of parity dv[2] ^ 1, and
// its L2-normed scaled query into qn [n][H][K].
void stbl_ml5_gdp_prep(float *rec0, float *rec1, float *qn, const float *conv, const float *ab, int ldg, const float *A_log,
                       const float *dt_bias, const int *dv, int n, cudaStream_t st);
// GDP: the recurrence. Folds dv[1] records of parity dv[2] into the state S [H][V][K] and writes it back, then runs the n new
// positions (records of parity dv[2] ^ 1) from it without writing it: o [n][H][V] (BF16).
void stbl_ml5_gdp_rec(float *S, const float *rec0, const float *rec1, const float *qn, float *o, const int *dv, int n,
                      cudaStream_t st);
// The layer-wise prefill's recurrence: folds dv[1] records of parity dv[2] (rec0 / rec1) into S as stbl_ml5_gdp_rec, then
// runs the n positions of the records rnew [n][H][kRec] and writes the state after them back into S (committed).
void stbl_ml5_gdp_rec_pf(float *S, const float *rec0, const float *rec1, const float *rnew, const float *qn, float *o, const int *dv,
                         int n, cudaStream_t st);
// GDP: the output gate and gated RMSNorm per head: y [n][H V] = bf16(x rsqrt(mean x^2 + eps) w), x = o silu(z).
void stbl_ml5_gdp_out(float *y, const float *o, const float *z, int ldz, const float *w, float eps, int n, cudaStream_t st);
// LayerNorm (weight, bias) of n rows of D: BF16 out.
void stbl_ml5_layernorm(float *out, const float *x, const float *w, const float *b, float eps, int D, int n, cudaStream_t st);
// Sparse MQA: the n positions' keys and values (qkv [n][ldq], k at 4096, v at 4352) through the fp8 cache (a power-of-two scale
// per 128), their dequantized BF16 values into row dv[0] + j of kv [ctx][512] (k | v).
void stbl_ml5_kv_write(uint16_t *kv, const float *qkv, int ldq, const int *dv, int n, cudaStream_t st);
// DSA indexer: the key (LayerNorm, fp8 with a power-of-two scale) into row dv[0] + j of ik [ctx][132] (codes, scale), the
// queries' codes iqq [n][4][128] and head weights wq [n][4] (w sQ_h / sqrt(512)).
void stbl_ml5_idx_post(float *ik, float *iqq, float *wq, const float *iq, const float *ikw, const float *knw, const float *knb,
                       const int *dv, int n, cudaStream_t st);
// DSA indexer's top k for the positions with more than topk keys: their scores sc [n][ctx], then sel [n][topk] (ascending keys).
void stbl_ml5_idx_select(int *sel, float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int topk, int ctx,
                         int n, cudaStream_t st);
// The same for the n positions dv[0] + j0 + j (rows j of sel, sc, iqq and wq).
void stbl_ml5_idx_select_at(int *sel, float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int j0, int topk,
                            int ctx, int n, cudaStream_t st);
// Sparse MQA attention (16 heads of 256, one key / value row, scale 1/16): out [n][16 x 256] BF16.
void stbl_ml5_attn(float *out, const float *q, int ldq, const uint16_t *kv, const int *sel, const int *dv, int topk, int n,
                   cudaStream_t st);
// The layer-wise prefill's forms (models/mistral_large5/kernels_ml5_pf.cu), each output bit for bit the one above: stbl_ml5_attn on
// 4 heads a block (each gathered row read once for them), the index scores of stbl_ml5_idx_select_at in tiles of 64 keys x 64
// positions. stbl_ml5_attn and stbl_ml5_idx_select_at take them for 32 positions or more.
void stbl_ml5_attn_mh(float *out, const float *q, int ldq, const uint16_t *kv, const int *sel, const int *dv, int topk, int n,
                      cudaStream_t st);
void stbl_ml5_idx_score_t(float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int j0, int topk, int ctx, int n,
                          cudaStream_t st);
// The layer-wise prefill's routed experts on the tensor cores (models/mistral_large5/kernels_ml5_xtc.cu), each output bit for bit
// stbl_ml5_xpf's: _limbs: the q pairs' inputs (row xrow ? xrow[c] : c of x, MXFP8-quantized values) as three int8 limbs L
// [q][3][k] and their blocks' scale th [q][k / 32] (-1: a block the products take by the FMA chain); flagged (may be null) += the
// flagged blocks. stbl_ml5_xtc: stbl_ml5_xpf's products from them (pair q's limbs at row q - qbase).
void stbl_ml5_xtc_limbs(int8_t *L, float *th, const float *x, const int *xrow, int ldx, int k, int q, unsigned long long *flagged,
                        cudaStream_t st);
void stbl_ml5_xtc(const Ml5XpfArgs &a, int ne, int widest, int rows, int k, const int8_t *L, const float *th, int qbase, cudaStream_t st);
// The routed experts' products: a.nc[j] columns of matrix j (MXFP4 codes [rows][k / 2], E8M0 scales [rows][k / 32]), fp32 out.
void stbl_ml5_xgemv(const Ml5XArgs &a, int nm, int rows, int k, cudaStream_t st);
// out [n][dim] = sum over the K ranks of w[j][r] eo[j][r] (fp32, rank order).
void stbl_ml5_xsum(float *out, const float *eo, const Ml5SumW &w, int n, int K, int dim, cudaStream_t st);
// The layer-wise prefill's products of a BF16 matrix W [rows][k] on n columns x (row stride ldx): y[c] (row stride ldy) =
// bf16(W x[c]), each column bit for bit as stbl_gemv_bf16_n (round_out 1) computes it.
void stbl_ml5_gemm_pf(float *y, const void *w, const float *x, int ldx, int ldy, int rows, int k, int n, cudaStream_t st);
// The MXFP8 trunk weights (models/mistral_large5/kernels_ml5_mx.cu): served values v (BF16 [rows][k], stbl_ml5_mx_weight's) of
// scales qs ([rows][k / 32] fp32 powers of two) as their e4m3 codes [rows][k] and E8M0 exponents [rows][k / 32]; returns how many
// values code x 2^e does not give back bit for bit (load time; synchronizes st).
unsigned stbl_ml5_mx_pack(void *codes, void *exps, const void *v, const float *qs, int rows, int k, cudaStream_t st);
// y [n][rows] = bf16(W x) of such a matrix, x [n][k], n 1..8: each column bit for bit stbl_gemv_bf16_n (round_out 1) on the BF16
// matrix of the same values; _strided: the same outputs by the plain strided kernel (checks).
void stbl_ml5_mx_gemv(float *y, const void *w, const void *exps, const float *x, int rows, int k, int n, cudaStream_t st);
void stbl_ml5_mx_gemv_strided(float *y, const void *w, const void *exps, const float *x, int rows, int k, int n, cudaStream_t st);
// The layer-wise prefill's products of such a matrix on any n columns: each column bit for bit stbl_ml5_gemm_pf on the BF16 matrix.
void stbl_ml5_mx_gemm_pf(float *y, const void *w, const void *exps, const float *x, int ldx, int ldy, int rows, int k, int n,
                         cudaStream_t st);
// The layer-wise prefill's routed experts' products: ne experts' matrices (rows x k, as stbl_ml5_xgemv's) on their pairs' columns,
// each column bit for bit as stbl_ml5_xgemv computes it; widest: the most pairs of one expert.
void stbl_ml5_xpf(const Ml5XpfArgs &a, int ne, int widest, int rows, int k, cudaStream_t st);
// The layer-wise prefill's routed experts: eo[yi[c]] = fl(wts[c] y[c]) for the q pairs c (rows of dim; y [q][dim]); then their
// sum per position out [n][dim] = the K ranks' rows of eo [n][K][dim] added in rank order (fp32): stbl_ml5_xsum's values.
void stbl_ml5_pf_scatter(float *eo, const float *y, const int *yi, const float *wts, int q, int dim, cudaStream_t st);
void stbl_ml5_xsum_pre(float *out, const float *eo, int n, int K, int dim, cudaStream_t st);
// out = a + b (fp32), count values.
void stbl_ml5_add(float *out, const float *a, const float *b, int count, cudaStream_t st);
// The RMSNorm modules (models/mistral_large5/kernels_mtp.cu; the fork's vllm_c ops): the trunk's latent norm (routed_expert_norm)
// and the MTP draft head's norms. rmsn: out (row stride ldo) = bf16(x r w) of the BF16 rows x (stride ldx), r = rsqrt(sum x^2 / D
// + eps); add_rmsn: s = bf16(bf16(a + b) + c) (c may be null),
// res (if given) = s, out = the same norm of s. rin 0: the inputs and sums not rounded first (Inductor's form, a check).
void stbl_ml5_rmsn(float *out, int ldo, const float *x, int ldx, const float *w, float eps, int D, int n, int rin, cudaStream_t st);
void stbl_ml5_add_rmsn(float *out, float *res, const float *a, const float *b, const float *c, const float *w, float eps, int D, int n,
                       int rin, cudaStream_t st);
}
