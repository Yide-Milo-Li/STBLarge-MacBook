// Hy4-flash's own kernels (models/hy_v4_flash/kernels_*.cu, a compile unit each): what only this recipe uses. Activations
// are fp32 device buffers holding BF16 values where the reference has BF16 tensors; each kernel states the reference
// arithmetic it follows (Transformers PR #50903 @ c2ec850 modeling_hy_v4_flash.py, the default eager attention and grouped_mm
// experts; DFly: vLLM PR #68296 @ 8cbb80e as ported in ref/dfly_ref.py). Included by stbl/model.cu after kernels.h.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- norms and elementwise (kernels_misc.cu; the plain RMSNorm, scale, BF16 storage and the iHC pre mix: ops/bf16_small.cu)
// nn.RMSNorm (torch's fused rms_norm, eps None: FLT_EPSILON): out = bf16(x * rsqrt(mean(x^2) + eps) * w) in fp32, one rounding;
// w null: no weight; row r's weight at w + r * ws (ws 0: one weight for all rows).
void stbl_hy_rms_norm_fused(float *out, size_t os, const float *x, size_t xs, const float *w, size_t ws, int rows, int dim, float eps,
                       cudaStream_t st);
// out = bf16(a + b), n values (b_period > 0: b[i % b_period], a bias row); out = bf16(a * b) likewise.
void stbl_hy_add_bf16(float *out, const float *a, const float *b, int b_period, int n, cudaStream_t st);
void stbl_hy_mul_bf16(float *out, const float *a, const float *b, int b_period, int n, cudaStream_t st);
// Fused launches, each value bit for bit the sequence it replaces (1 = fused; 0 = STBL_KOLD=1 or a width past 3072: the
// sequence): stbl_hy_ihc_pre into t0 then stbl_hy_rms_norm of it into out; stbl_hy_rms_norm of x into out then
// stbl_hy_ihc_post of out (S_out may be S_in); stbl_hy_add_bf16 (period 0) into up then stbl_hy_rms_norm of up into out; two
// stbl_hy_rms_norm calls of n rows each.
int stbl_hy_ihc_pre_norm(float *out, float *t0, const float *S, const float *pre, const float *w, int hc, int dim, float eps, int n,
                         cudaStream_t st);
int stbl_hy_norm_post(float *out, float *S_out, const float *S_in, const float *x, const float *w, const float *post, int hc, int dim,
                      float eps, int n, cudaStream_t st);
int stbl_hy_add_norm(float *out, float *up, const float *a, const float *b, const float *w, int dim, float eps, int n, cudaStream_t st);
int stbl_hy_rms_norm2(float *out_a, size_t os_a, const float *x_a, size_t xs_a, const float *w_a, int dim_a, float *out_b, size_t os_b,
                      const float *x_b, size_t xs_b, const float *w_b, int dim_b, int n, float eps, cudaStream_t st);

// The layer-wise prefill's routed experts: q output rows src [q][width] (BF16 values) into eo + yi[q] * width as BF16 (yi on
// the device; the core's sum reads them: ExpertOp::sum_order).
void stbl_hy_scatter_bf16(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st);

// ---- iHC (kernels_ihc.cu): HYV4FlashHyperConnection / HYV4FlashHyperHead on n positions' streams S [n][hc][dim]
// mixes = (fn . flat) * rsqrt(mean(flat^2) + eps), fp32; nmix = 2 hc: pre = sigmoid(mix * scale[0] + base) + hc_eps (first hc),
// post = mag * sigmoid(mix * scale[1] + base) + hc_eps (last hc); nmix = hc (the head): pre only, with scale[0].
void stbl_hy_ihc_mixes(float *pre, float *post, const float *S, const float *fn, const float *scale, const float *base, int nmix, int hc,
                  int dim, float eps, float hc_eps, float mag, int n, cudaStream_t st);
// The same over (nmix + 1) x 8 one-warp blocks (each value bit for bit stbl_hy_ihc_mixes'); scr: stbl_hy_ihc_mix_scratch() floats
// of device memory, zero before the first call, for this stream alone (null, STBL_KOLD=1 or n > 8: stbl_hy_ihc_mixes).
int stbl_hy_ihc_mix_scratch(void);
void stbl_hy_ihc_mixes_s(float *pre, float *post, const float *S, const float *fn, const float *scale, const float *base, int nmix, int hc,
                         int dim, float eps, float hc_eps, float mag, int n, float *scr, cudaStream_t st);
// stbl_hy_ihc_post (S = bf16(post * sub + res), post the previous layer's ffn_hc coefficients) then stbl_hy_ihc_mixes_s on S
// (pre / post rewritten), in one launch; each value bit for bit the two calls'.
void stbl_hy_ihc_post_mixes(float *S, const float *res, const float *sub, float *pre, float *post, const float *fn, const float *scale,
                            const float *base, int nmix, int hc, int dim, float eps, float hc_eps, float mag, int n, float *scr, cudaStream_t st);
// S_out[c] = bf16(post[c] * x + S_in[c]) (fp32 product, then the sum; not fused), x [n][dim].
void stbl_hy_ihc_post(float *S_out, const float *S_in, const float *x, const float *post, int hc, int dim, int n, cudaStream_t st);

// ---- the indexed layers' keys and picks (kernels_index.cu; the absorbed MLA attention is ops/attn_mla.cu, kernels.h)
// An indexed layer's token keys of positions *dpos + j (device) as BF16 into tk [positions][dim] (stbl_hy_to_bf16 at the rows);
// and the indexer's top-k of each position j (stbl_index_topk on its score row j, offset 0, picks + j k): count (*dpos + j) /
// ratio from dense_max on, nothing below.
void stbl_hy_tk_write(uint16_t *tk, const float *x, const int *dpos, int n, int dim, cudaStream_t st);
void stbl_hy_index_topk_dev(int *picks, const float *s, size_t lds, const int *dpos, int dense_max, int ratio, int k, int n, cudaStream_t st);

// ---- Engram (kernels_engram.cu)
// emb [n][heads][hd] from the table rows raw (BF16 [n][heads][hd]): with fp8, _fp8_round_trip in BF16 op by op; then the
// per-head nn.RMSNorm (hnorm [heads][hd], eps FLT_EPSILON).
void stbl_hy_engram_embed(float *emb, const uint16_t *raw, const float *hnorm, int n, int heads, int hd, int fp8, cudaStream_t st);
// Per position j (mask[j] 0: skipped, a padding token) and stream c: gate = sigmoid(signed sqrt(bf16(sum(bf16(keyn[c][j] *
// qn[c][j])) * dim^-0.5))), S[j][c] = bf16(S + bf16(bf16(gate * main[j]) + bf16(scale[c] * main[j]))).
struct HyEngMask {
    int on[8];
};
void stbl_hy_engram_gate(float *S, const float *keyn, const float *qn, const float *main_, const float *scales, HyEngMask mask, int hc,
                    int dim, int n, cudaStream_t st);
// The Engram layer's norms in one launch, each job as its separate calls compute it: x (rows xs apart) plus bias (null: none;
// stbl_hy_add_bf16 with period dim, the sum also stored at xb), then stbl_hy_rms_norm_fused with weight w (null: none, eps
// FLT_EPSILON from the caller) into out, then times gamma (null: none; stbl_hy_mul_bf16). n rows each, dim <= 3072.
struct HyEngNormJob {
    const float *x, *bias, *w, *gamma;
    float *xb, *out;
    size_t xs;
};
struct HyEngNorms {
    int nj;
    HyEngNormJob j[9];
};
int stbl_hy_engram_norms(const HyEngNorms *jobs, int n, int dim, float eps, cudaStream_t st);

// The scout's MXFP4 copies (kernels_q4.cu): codes [rows][k / 2] (value 2i in the low nibble of byte i) and E8M0 scales
// [rows][k / 32] of the BF16 matrix w [rows][k], the engine's MXFP4 rounding (k_quant_mx4: scale 2^ceil(log2(amax / 6)), the
// nearest e2m1 value, ties to even). 0: not queued (k % 32).
int stbl_hy_quant_mx4(void *codes, void *s4, const void *w, int rows, int k, cudaStream_t st);
// stbl_hy_q_absorb on kv_b's MXFP4 copy: qa[j][h][c] the fma chain over d of q[j][h][d] times the decoded value; the rope part
// copied. 0: not queued (rank != 512, nope % 16 or > 256, n > 8).
int stbl_hy_q_absorb_q4(float *qa, const float *q, const void *codes, const void *s4, int n, int heads, int nope, int rope, int vdim,
                        int rank, cudaStream_t st);
// stbl_hy_attn_vup_gate on kv_b's MXFP4 copy: out = bf16(bf16(row . olat) * bf16(sigmoid(gate))), lane l the row's columns
// 16 l .. 16 l + 15 in order, then warp_sum. 0: not queued (rank != 512, vdim % 16, n > 8).
int stbl_hy_vup_gate_q4(float *out, const float *olat, const void *codes, const void *s4, const float *gate, int n, int heads, int nope,
                        int vdim, int rank, cudaStream_t st);


// STBL_PF_XBATCH (stbl/hy4_xbatch.cu, a compile unit of its own; off unless set, Hy4-flash's recipe sets 1): the layer-wise prefill's expert products and the
// wv12 resident products of hy_res2_pf by a batched kernel, each output bit for bit the decode kernels'. An expert batch as
// hy_expert_batch (models/hy_v4_flash/prefill.cu) holds it: host arrays slot / q0 / cnt / xi_h, matrices at slot + at0 / at1,
// the products on gst, SwiGLU and the scatter on st.
typedef struct StblXbHy4 {
    int ne, q;
    const uint8_t *const *slot;
    const int *q0, *cnt, *xi_h;
    uint64_t at0, at1;
    const uint16_t *esc;
    const float *xq;
    const int *xi;
    float *gu, *mid, *dout;
    uint16_t *eo;
    const int *yi;
    int xw, inter;
    float limit;
    cudaStream_t gst, st;
} StblXbHy4;
// 0: not taken (the current path computes); 1: computed (gate_up, SwiGLU, down, the scatter); 2: check mode (the current path
// computes, then stbl_pf_xbatch_hy4x_check).
int stbl_pf_xbatch_hy4x(const StblXbHy4 *a);
void stbl_pf_xbatch_hy4x_check(const StblXbHy4 *a);
// y[c][rows] = W x[c] (c < n; column c reads x + c * ldx, writes y + c * ldy) for a wv12 matrix: 0 not taken, 1 computed, 2 check
// mode (the current path computes, then stbl_pf_xbatch_wv12_check with the same arguments).
int stbl_pf_xbatch_wv12(float *y, const void *dense, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows, int k,
                        int n, int round_out, cudaStream_t st);
void stbl_pf_xbatch_wv12_check(float *y, const void *dense, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows,
                               int k, int n, int round_out, cudaStream_t st);
// Measurements (not called by the engine): the batched kernel with tile 0 auto / 1 32 x 32 / 2 16 x 64, and the decode path's
// products of the same columns (dec 0 F12 expert blocks, 8 columns a matrix entry; dec 1 wv12, 8 columns a launch).
int stbl_hy4xb_gemm(int dec, int tile, int nm, const void *const *w, const int *q0, const int *cnt, const void *rec, const uint16_t *esc,
                    const float *x, const int *xi, int ldx, float *y, int ldy, int rows, int k, int round_out, cudaStream_t st);
int stbl_hy4xb_cur(int dec, int nm, const void *const *w, const int *q0, const int *cnt, const int *xi_h, const void *rec, const uint16_t *esc,
                   const float *x, int ldx, float *y, int ldy, int rows, int k, int round_out, cudaStream_t st);
// STBL_PF_XBATCH_MASK bit 4 (default mask 3; Hy4-flash's recipe sets 7): the attention's resident products of HyResRecipe::pf_front (models/hy_v4_flash/
// res_copy_pf.cu) for a run of groups at once. stbl_pf_xbatch_attn: the mode (0: not batched), a front counted;
// stbl_pf_xbatch_attn_declined: a front the recipe did not take. stbl_pf_xbatch_dense: y[c] = W x[c] (c < n; x + c * ldx,
// y + c * ldy), dec 1 wv12 (w the dense part, rec, esc), 2 BF16 rows; each output the decode path's product of its group of 8
// (=2: those products, then the batched kernel compared); 1 done, 0 the decode path's product refused the shape.
int stbl_pf_xbatch_attn(void);
void stbl_pf_xbatch_attn_declined(void);
int stbl_pf_xbatch_dense(int dec, float *y, const void *w, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows, int k,
                         int n, int round_out, cudaStream_t st);
// Hy4-flash's recipe default (hy_config, LoadStep::kConfig): STBL_PF_XBATCH=1 and STBL_PF_XBATCH_MASK=7, each when not set or empty
// (one line on stderr each); a value set is used as is.
void stbl_pf_hy4_defaults(void);

// ---- images (kernels_mrope.cu): the RoPE rows [rows][rope / 2][cos, sin] of 3-D positions pos3 [rows][3] (device) from a text
// table cs (stbl_rope_table_il's layout); lh, lw: 3 x mrope_section[1], 3 x mrope_section[2]
void stbl_hy_mrope_rows(float *dst, const float *cs, const int *pos3, int rows, int rope, int lh, int lw, cudaStream_t st);

// ---- STBL_PF_FAST=4 (hy4_pftc.cu, linked last; models/hy_v4_flash/prefill_tc.cu): the prefill front's attention of a segment of n
// positions pos0 .. pos0 + n - 1 on BF16 MMAs. Keys of position j (hy_keys' sets): dense_max > 0 an indexed layer (below dense_max
// every token up to q = pos0 + j, else the gng groups picks [j][gng] (4 tokens each) then q's own group up to q); else a sliding
// layer's win tokens up to q. Token t's latent row (la BF16 values): kvs + (t - pos0) la when t >= pos0, else cache + (ring ? t % ring : t) la.
typedef struct StblHyTcKeys {
    const uint16_t *cache, *kvs;
    const int *picks;
    int ring, pos0, la, dense_max, win, gng;
} StblHyTcKeys;
// olat [n][heads][rank] = softmax(bf16(qa . key) * scaling, with the sink) . the keys' latents; qa [n][heads][la] (rounded to BF16 for
// the MMAs); S [n][heads][ld] floats and P [n][heads][ld] BF16 the scratch, ld >= nmax (the most keys a position has) rounded up to
// 16. 0 (nothing queued): a shape it does not take.
int stbl_hy_tc_attn(float *olat, float *S, uint16_t *P, size_t ld, const float *qa, const StblHyTcKeys *K, const float *sinks, int n, int heads,
                    int rank, float scaling, int nmax, cudaStream_t st);
// out[i] = bf16(bf16(vo[i]) * bf16(sigmoid(gate[i]))) (gate null: bf16(vo[i])), i < n.
void stbl_hy_tc_gate(float *out, const float *vo, const float *gate, size_t n, cudaStream_t st);
// Rows j < n of kvs (la BF16 values each) into cache row (pos0 + j) % ring.
void stbl_hy_tc_ring(uint16_t *cache, const uint16_t *kvs, int pos0, int ring, int la, int n, cudaStream_t st);

#ifdef __cplusplus
}
#endif
