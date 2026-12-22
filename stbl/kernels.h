// STBLarge kernels (ops/*.cu, models/*/kernels_*.cu: a compile unit each). Activations are fp32 device buffers.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void stbl_act_quant_fp8(float *x, int n, cudaStream_t st);
// A measurement (ops/bw_probe.cu): microseconds of one cold read of `bytes` at p after a read of `flush`, the median of reps.
double stbl_bw_read_us(const void *p, size_t bytes, const void *flush, size_t flush_bytes, int blocks, int reps, cudaStream_t st);
// dst = act_quant_fp8(src), out of place.
void stbl_act_quant_fp8_to(float *dst, const float *src, int n, cudaStream_t st);
void stbl_act_quant_fp4(float *x, int n, int block, int e4m3_scale, cudaStream_t st);
void stbl_round_bf16(float *x, int n, cudaStream_t st);
void stbl_scale_bf16(float *x, float a, int n, cudaStream_t st);

void stbl_gemv_fp8(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out,
                   cudaStream_t st);
void stbl_gemv_mxfp4(float *y, const void *w, const float *x, int rows, int k, cudaStream_t st);
// n <= kMxBatch matrices of one shape in one launch, each computed as by stbl_gemv_mxfp4.
enum { kMxBatch = 16 };
void stbl_gemv_mxfp4_batch(float *const *y, const void *const *w, const float *const *x, int n, int rows, int k,
                           cudaStream_t st);
// n <= kMxBatch matrices w[j], matrix j with ncol[j] <= 8 columns x[j * 8 + c] -> y[j * 8 + c]; each
// column bit for bit as stbl_gemv_mxfp4.
void stbl_gemv_mxfp4_cols(const void *const *w, const int *ncol, const float *const *x, float *const *y, int n,
                          int rows, int k, cudaStream_t st);
// stbl_gemv_mxfp4_cols on the checkpoint's layout: codes w[j] [rows][k / 2] (all 16-byte aligned, or all 8 past it; byte i
// of a block: value 2i low nibble, 2i + 1 high) and E8M0 scales s[j] [rows][k / 32]; bit for bit the same outputs as on their
// 17-byte blocks.
void stbl_gemv_mxfp4_cols_split(const void *const *w, const void *const *s, const int *ncol, const float *const *x,
                                float *const *y, int n, int rows, int k, cudaStream_t st);
void stbl_gemv_bf16(float *y, const void *w, const float *x, int rows, int k, int round_out, int group_rows,
                    cudaStream_t st);
void stbl_gemv_f32(float *y, const float *w, const float *x, int rows, int k, int round_out, cudaStream_t st);
// n <= 8 positions: x is [n][k] (bf16: column stride xs), y is [n][rows]; each column bit for bit as
// the one-column call.
void stbl_gemv_fp8_n(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out, int n,
                     cudaStream_t st);
void stbl_gemv_bf16_n(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows,
                      int n, cudaStream_t st);
void stbl_gemv_f32_n(float *y, const float *w, const float *x, int rows, int k, int round_out, int n, cudaStream_t st);
// nm = 2 or 3 matrices of one type (fp8: FP8 with scales s[i], x the quantized input; else BF16, column stride xs) and
// one k that read the same x, in one launch: y[i] = W_i x, each matrix bit for bit as its own stbl_gemv_fp8_n /
// stbl_gemv_bf16_n (round_out[i], group_rows 0). Returns 0 and launches nothing for shapes it does not cover.
int stbl_gemv_multi(int fp8, int nm, float *const *y, const void *const *w, const void *const *s, const int *rows,
                    const int *round_out, const float *x, size_t xs, int k, int n, cudaStream_t st);

void stbl_rms_norm(float *out, const float *x, const float *weight, int rows, int dim, float eps, cudaStream_t st);
void stbl_rope(float *x, const float *cos_sin, int heads, int width, int rope, int inverse, cudaStream_t st);
// n consecutive positions: x + j * xstride with cos_sin + j * rope.
void stbl_rope_n(float *x, size_t xstride, const float *cos_sin, int n, int heads, int width, int rope, int inverse,
                 cudaStream_t st);
// as stbl_rope_n with cos_sin = table + *pos0 * rope, *pos0 read on the device.
void stbl_rope_n_at(float *x, size_t xstride, const float *table, const int *pos0, int n, int heads, int width, int rope,
                    int inverse, cudaStream_t st);
void stbl_hc_mixes(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                   const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, cudaStream_t st);
void stbl_hc_pre(float *out, const float *x, const float *pre, int hc, int dim, cudaStream_t st);
void stbl_hc_post(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                  int dim, cudaStream_t st);
void stbl_hc_mixes_n(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                     const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st);
void stbl_hc_pre_n(float *out, const float *x, const float *pre, int hc, int dim, int n_pos, cudaStream_t st);
// STBL_LENS: the pre coefficients of stbl_hc_mixes_n alone (its rows 0 .. hc - 1 and sum of squares, each split over column
// chunks; not bit for bit). hc <= 4, n_pos <= 8; 0 = shape not covered, nothing queued.
int stbl_lens_pre(float *pre, const float *x, const float *fn, const float *scale, const float *base, int hc, int dim,
                  float norm_eps, float hc_eps, int n_pos, cudaStream_t st);
void stbl_hc_post_n(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                    int dim, int n_pos, cudaStream_t st);
void stbl_sparse_attn(float *out, const float *q, const float *kv1, int n1, const float *kv2, const int *idx,
                      int n_idx, const float *sink, int heads, int d, float scale, cudaStream_t st);
// n <= 8 consecutive positions pos0 .. pos0 + n - 1 (pos0 = *pos_dev when given), one launch for all: position j as
// stbl_attn_idx + stbl_sparse_attn give it once the window slots of positions 0..j are written (q, out [n][heads][d];
// picks + j * pstride; nwin = min(w, pos + 1), npick = ratio ? min(ktop, (pos + 1) / ratio) : 0), while the window cache
// win still holds the rows from before them: their own rows are read from kvs [n][d]. n_idx_max >= each nwin + npick.
void stbl_sparse_attn_n(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                        const int *picks, int pstride, int ktop, int ratio, const int *pos_dev, int pos0, int n,
                        int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st);
// kvs row j into window slot (pos0 + j) % w, j < n <= w (pos0 = *pos_dev when given), the slot's old row first to
// undo + j * d (unless undo is null).
void stbl_win_write(float *win, int w, const float *kvs, float *undo, const int *pos_dev, int pos0, int n, int d,
                    cudaStream_t st);
void stbl_sqrt_softplus(float *s, int n, cudaStream_t st);
// sqrt_softplus of s written to h (host-mapped pinned memory, read by the host after an event behind the launch)
// STBL_WAVE: eq[r] (device-visible) = rows r of a and b ([rows][dim]) bitwise equal; dst row d[c] = src row s[c] for
// c < n <= 64 (dim floats each).
void stbl_rows_eq(int *eq, const float *a, const float *b, int rows, int dim, cudaStream_t st);
void stbl_rows_copy(float *dst, const float *src, const int *d, const int *s, int n, int dim, cudaStream_t st);
void stbl_sqrt_softplus_to(float *h, const float *s, int n, cudaStream_t st);
void stbl_swiglu(float *out, const float *g, const float *u, float weight, float limit, int n, cudaStream_t st);
// count <= kMxBatch consecutive n-long segments, segment j scaled by weights[j].
void stbl_swiglu_batch(float *out, const float *g, const float *u, const float *weights, int count, float limit, int n,
                       cudaStream_t st);

// Fused small kernels (STBL_FUSE), bit for bit the sequences they replace; 0 = shape not covered, nothing queued.
// hc_pre into t0, RMSNorm of it into out, and act_quant_fp8 of out into q (if q); n positions, dim % 256 == 0.
int stbl_hc_pre_norm(float *out, float *q, float *t0, const float *x, const float *pre, const float *weight, int hc, int dim,
                     float eps, int n, cudaStream_t st);
// STBL_HC_FUSE: stbl_hc_mixes_n(pre, post, comb, x, fn, scale, base, hc, dim, iters, eps, hc_eps, n) then
// stbl_hc_pre_norm(out, q, t0, x, pre_in, weight, hc, dim, eps, n) in one launch (pre_in must not be pre); hc 4, dim 5120, n <= 8.
int stbl_hc_fused(float *pre, float *post, float *comb, float *out, float *q, float *t0, const float *x, const float *fn,
                  const float *scale, const float *base, const float *pre_in, const float *weight, int hc, int dim, int iters,
                  float eps, float hc_eps, int n, cudaStream_t st);
// STBL_HC_RIDE: stbl_hc_fused's dot products + Sinkhorn (pre / post / comb from x and fn, bit for bit) as 24 + n extra
// blocks in front of a GEMV's grid: stbl_gemv_fp8_n_hc = stbl_gemv_fp8_n, stbl_gemv_multi_hc = stbl_gemv_multi(1, ...)
// (FP8; xs 0), each GEMV bit for bit; stbl_hc_ride_alone: the hc blocks alone. Shapes: stbl_hc_ride_ok (as stbl_hc_fused);
// 0 = not covered, nothing queued.
typedef struct {
    float *pre, *post, *comb;
    const float *scale, *base, *x, *fn;
    int hc, dim, iters;
    float eps, hc_eps;
} StblHcRide;
int stbl_hc_ride_ok(int hc, int dim, const float *x, const float *fn, int n);
int stbl_gemv_fp8_n_hc(const StblHcRide *r, float *y, const void *w, const void *scale, const float *x, int rows, int k,
                       int round_out, int n, cudaStream_t st);
int stbl_gemv_multi_hc(const StblHcRide *r, int nm, float *const *y, const void *const *w, const void *const *s, const int *rows,
                       const int *round_out, const float *x, int k, int n, cudaStream_t st);
int stbl_hc_ride_alone(const StblHcRide *r, int n, cudaStream_t st);
// RMSNorm of rows x into out, then act_quant_fp8 of out into q (if q); with cs: instead RoPE of out's last `rope` columns
// (row y at table cs, position (pos0 ? *pos0 : 0) + y) and act_quant_fp8 in place.
int stbl_norm_q(float *out, float *q, const float *x, const float *weight, int rows, int dim, float eps, const float *cs,
                const int *pos0, int rope, cudaStream_t st);
// stbl_rope_n(_at) then in place act_quant_fp8 (fp4 = 0) or act_quant_fp4 with E8M0 scales per 32 (fp4 = 1).
int stbl_rope_quant_n(float *x, size_t xstride, const float *cs, const int *pos0, int n, int heads, int width, int rope,
                      int inverse, int fp4, cudaStream_t st);
// stbl_swiglu_batch, then act_quant_fp8 of its outputs into q (may be out); out (if given) also gets them unquantized.
int stbl_swiglu_q_batch(float *out, float *q, const float *g, const float *u, const float *weights, int count, float limit,
                        int n, cudaStream_t st);

void stbl_axpy(float *y, const float *x, float a, int n, cudaStream_t st);
// FP8 copy (e4m3 [rows][k], e8m0 scale per 32 x 32 tile) of a BF16 matrix; rows, k multiples of 32.
void stbl_quant_fp8_tiles(void *q, void *scale, const void *w, int rows, int k, cudaStream_t st);
// y = W x for FP8 rows (e4m3, e8m0 per 32 x 32), bit for bit stbl_gemv_bf16_n on the exact BF16 copy.
void stbl_gemv_fp8w_n(float *y, const void *w, const void *scale, const float *x, size_t xs, int rows, int k,
                      int round_out, int group_rows, int n, cudaStream_t st);
// values of the FP8 copy (q, scale) that do not reproduce the BF16 matrix w exactly (load time only)
unsigned stbl_fp8_mismatch(const void *q, const void *scale, const void *w, int rows, int k, cudaStream_t st);
// out = bf16(in) (load time); returns how many values BF16 does not hold exactly
unsigned stbl_f32_to_bf16(void *out, const float *in, size_t n, cudaStream_t st);
// blocks MXFP4 blocks of 17 bytes at dst from the checkpoint's FP4 codes w (16 bytes per block) and E8M0 scales s (one
// per block); w and s may be pinned host memory. Returns the launch's cudaError_t.
int stbl_mxfp4_pack(void *dst, const void *w, const void *s, size_t blocks, cudaStream_t st);
// out[j] = bf16(sum of eo[j][0..K) in order, plus shared[j]), j < n; each [dim].
void stbl_moe_sum(float *out, const float *eo, const float *shared, int n, int K, int dim, cudaStream_t st);
void stbl_embed(float *h, const void *table, int token, int dim, int hc, cudaStream_t st);
// table row of the token at *token (device), one copy.
void stbl_embed_dev(float *h, const void *table, const int *token, int dim, cudaStream_t st);
// *out = argmax of row + bias (lowest index among ties); pv, pi: 256-entry device scratch.
void stbl_argmax_add(int *out, const float *row, const float *bias, int n, float *pv, int *pi, cudaStream_t st);
// The same *out, and vals[0..1] (device) = the largest and the second-largest of row + bias (equal when tied); pv2:
// 256-entry device scratch too.
void stbl_argmax2_add(int *out, float *vals, const float *row, const float *bias, int n, float *pv, int *pi, float *pv2,
                      cudaStream_t st);
void stbl_hc_mean(float *out, const float *h, int hc, int dim, cudaStream_t st);
void stbl_engram_rows(float *out, const void *rows, int n_rows, cudaStream_t st);
void stbl_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                      cudaStream_t st);
void stbl_index_score(float *score, const float *q, const float *k, const float *w, int n, int heads, int d,
                      cudaStream_t st);
void stbl_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, cudaStream_t st);
// picks[0..min(n, k)) = offset + indices of the k largest s (lowest index among ties), ascending; s unread if n <= k.
void stbl_index_topk(int *picks, const float *s, int n, int k, int offset, cudaStream_t st);
// aidx = 0..nwin-1 followed by picks[0..npick).
void stbl_attn_idx(int *aidx, int nwin, const int *picks, int npick, cudaStream_t st);

// ---- layer-wise prefill (ops/prefill_*.cu, models/deepseek_v41/kernels_prefill.cu): many positions per launch, each output bit for bit what the decode
// kernels above give for that position.
// Block-tree GEMM over nmats matrices (mats: device array of stbl_pf_mat_bytes()-sized records {w, s, x, xi, y, yi, n}):
// fmt 0 FP8 rows (e4m3 + e8m0 per 32 x 32), 1 MXFP4 17-byte blocks, 2 MXFP4 in the checkpoint's layout (w codes
// [rows][k / 2], s scales [rows][k / 32]); tr rows per thread (1 or 2); each column as
// stbl_gemv_fp8 / stbl_gemv_mxfp4 computes it. out_bf16: y holds bf16.
void stbl_pf_tree(const void *mats, int nmats, int max_cols, int fmt, int tr, int rows, int k, int ldx, int ldy,
                  int round_out, int out_bf16, cudaStream_t st);
int stbl_pf_mat_bytes(void);
// STBL_PF_TREE_DEC (ops/prefill_tree.cu): 0 off; 1 / 2 the MXFP4 prefill tree's first level as k_gemv_mxfp4_cv<F = true / false>.
int stbl_pf_tree_dec(void);
// Lane-strided GEMM (wtype 0 F32, 1 BF16, 2 FP8 with 32 x 32 scales as stbl_gemv_fp8w_n): each column as
// stbl_gemv_f32 / stbl_gemv_bf16 / stbl_gemv_fp8w_n compute it; column c reads x + c * ldx, writes y + c * ldy.
void stbl_pf_strided(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k,
                     int n, int round_out, int group_rows, cudaStream_t st);
// STBL_PF_STRIDED (prefill_strided.cu; default 0, 1: off): =2 stbl_pf_strided runs k_pf_strided_cp (shared-memory stages, the
// same outputs) for the shapes it takes: stbl_pf_strided_x launches it and returns 2 (0: the existing kernel runs). =3 (check):
// it returns 3, the existing kernel runs, then stbl_pf_strided_x_check runs the new one into scratch and compares every
// output (the counts in a line on stderr at exit). stbl_pf_strided_mode sets the mode (benchmarks).
int stbl_pf_strided_x(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k, int n,
                      int round_out, int group_rows, cudaStream_t st);
void stbl_pf_strided_x_check(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k,
                             int n, int round_out, int group_rows, cudaStream_t st);
void stbl_pf_strided_mode(int mode);
// stbl_hc_mixes_n for any n_pos (part: n_pos * 65 floats of scratch).
void stbl_pf_hc_mixes(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                      const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, float *part,
                      cudaStream_t st);
// stbl_pf_hc_mixes after its hc_fn product: part's first (2 + hc) * hc columns hold it already (STBL_PF_FAST's GEMM).
void stbl_pf_hc_mixes_part(float *pre, float *post, float *comb, const float *x, const float *scale, const float *base, int hc, int dim,
                           int iters, float norm_eps, float hc_eps, int n_pos, float *part, cudaStream_t st);
// stbl_pf_hc_mixes after its hc_fn product and sum of squares: part's first (2 + hc) * hc + 1 columns hold both (STBL_PF_PARTS f).
void stbl_pf_hc_mixes_only(float *pre, float *post, float *comb, const float *part, const float *scale, const float *base, int hc, int dim,
                           int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st);
// STBL_PF_PARTS f (ops/pf_hcfold.cu): part [n_pos][65]'s first 25 columns, the 24 hc_fn products and the sum of squares of each position's
// stream (x [n_pos][hc * dim] with res null; with res, out = hc_post(x [n_pos][dim], res, post, comb) written first, k_hc_post's bits),
// in FP32 in another order than stbl_pf_hc_mixes'; partial: stbl_pf_hcf_bytes of scratch. 0 (nothing queued): a shape it does not take.
size_t stbl_pf_hcf_bytes(int hc, int dim, int n_pos);
int stbl_pf_hcf(float *part, float *partial, float *out, const float *x, const float *res, const float *post, const float *comb, const float *fn, int hc,
                int dim, int n_pos, cudaStream_t st);
// rows n-long segments, segment j scaled by weights[j] (device).
void stbl_pf_swiglu(float *out, const float *g, const float *u, const float *weights, float limit, int n, int rows,
                    cudaStream_t st);
// stbl_moe_sum with eo in bf16.
void stbl_pf_moe_sum(float *out, const void *eo, const float *shared, int n, int K, int dim, cudaStream_t st);
// stbl_compress_pool for `groups` consecutive groups (kv, score: [groups * ratio][width]).
void stbl_pf_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, int groups, cudaStream_t st);
// stbl_engram_gate for n positions.
void stbl_pf_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps, int n,
                         cudaStream_t st);
// stbl_pf_engram_gate skipping positions where skip_mask[y] != 0 (vision tokens; skip_mask may be NULL).
void stbl_pf_engram_gate_masked(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                                int n, const uint8_t *skip_mask, cudaStream_t st);
// stbl_index_score for nq queries (d = 128): query y has n[y] (device) keys, scores at score + y * lds.
void stbl_pf_index_score(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n,
                         int heads, int nq, cudaStream_t st);
// The same scores, each key read once for all nq queries (decode forwards; STBL_IDX_SHARE).
void stbl_pf_index_score_q(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n,
                           int heads, int nq, cudaStream_t st);
// The layer-wise prefill's: stbl_pf_index_score_q when max_n keys make blocks enough for the device's SMs, else stbl_pf_index_score.
void stbl_pf_index_score_pass(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n,
                              int heads, int nq, cudaStream_t st);
// stbl_index_topk for nq queries.
void stbl_pf_index_topk(int *picks, int pstride, const float *s, size_t lds, const int *n, int nq, int k, int offset,
                        cudaStream_t st);
// Its scratch (the segment picks of long rows, kept across calls) freed: when no model is open (DeepSeek's load registers it).
void stbl_pf_topk_forget(void);
// The official select_candidate_blocks for nq queries (scores s + y * lds, n[y] of them): blocks of `block` scored by
// their maximum (the newest pinned), the top `blocks` kept: keep + y * ldk (bytes per block); bs, nb, cpicks: scratch
// [nq][ldb], [nq], [nq][blocks]. stbl_pf_cand_mask sets the scores outside kept blocks to -inf (n[y] = 0: untouched).
void stbl_pf_cand(uint8_t *keep, size_t ldk, float *bs, size_t ldb, int *nb, int *cpicks, const float *s, size_t lds,
                  const int *n, int max_n, int nq, int block, int blocks, cudaStream_t st);
void stbl_pf_cand_mask(float *s, size_t lds, const uint8_t *keep, size_t ldk, const int *n, int max_n, int nq, int block,
                       cudaStream_t st);
// STBL_IDX_CAND: stbl_pf_index_score + stbl_pf_cand_mask + stbl_pf_index_topk of a layer after the candidate layer, with
// only the keys of the kept blocks scored: query y with m[y] > 0 scores the keys of the blocks kept in keep + y * ldk (in
// key order, compacted at score + y * lds) and picks among them, mapped back to keys; m[y] = 0 scores all its n[y] keys.
// The picks are the same, bit for bit. blist, bcnt: scratch [nq][blocks], [nq]; max_l: the most keys a query scores
// (min(n, blocks * block) with m > 0, n without).
void stbl_pf_index_cand(int *picks, int pstride, float *score, size_t lds, const float *q, const float *k, const float *w,
                        const int *n, const int *m, const uint8_t *keep, size_t ldk, int *blist, int *bcnt, int max_l, int nq,
                        int block, int blocks, int heads, int topk, int offset, cudaStream_t st);
// stbl_sparse_attn_n for queries z0 .. z0 + nq - 1 of a chunk at positions first, ...: kvs holds the window rows of the
// whole chunk, win the rows from before it; sc: nq * stbl_pf_attn_scores_per_query() floats of scratch.
void stbl_pf_sparse_attn(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                         const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max,
                         const float *sink, int heads, int d, float scale, float *sc, cudaStream_t st);
size_t stbl_pf_attn_scores_per_query(void);
// STBL_PF_FAST=4 (ops/pf_tc.cu): stbl_pf_sparse_attn on BF16 MMAs, the same arguments; 0 (nothing queued) for a shape it does not take.
int stbl_pf_tc_attn(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs, const int *picks, int pstride,
                    int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, float *sc,
                    cudaStream_t st);
// STBL_PF_PARTS c / o (ops/pf_attn32.cu): stbl_pf_tc_attn16's attention, 32 heads a block, the scores kept on the chip: online 0 k's
// bits, 1 an online softmax. 0 (nothing queued): a shape it does not take (said once).
int stbl_pf_attn32(int online, float *out, const float *q, const void *win, int w, const void *kv2, const void *kvs, const int *picks, int pstride,
                   int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st);
// STBL_PF_PARTS k (ops/pf_tc.cu): stbl_pf_tc_attn with win, kv2, kvs BF16 copies of the rows (the same bits).
int stbl_pf_tc_attn16(float *out, const float *q, const void *win, int w, const void *kv2, const void *kvs, const int *picks, int pstride, int ktop,
                      int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, float *sc, cudaStream_t st);
// STBL_PF_PARTS i (ops/pf_tc.cu): the indexer's scores with each head's q . key on BF16 MMAs: stbl_pf_index_score's (0: heads it does not
// take), stbl_pf_index_cand's (models/deepseek_v41/kernels_prefill.cu stbl_pf_index_cand_tc; 0 likewise) and its list scores.
int stbl_pf_index_tc_ok(int heads);
// STBL_PF_PARTS n (models/deepseek_v41/kernels_pftcx.cu): an FP8 linear (E4M3 [rows][k], an E8M0 byte per 32 x 32 tile) on x, the model's
// FP8 quantization [n] (rows ldx floats apart; group_rows > 0: row r reads the k inputs at (r / group_rows) * k), into y [n][rows] on
// block-scaled FP8 MMAs; xc [n][ldx], xs [n][ldx / 32]: scratch for the inputs' codes. 0 (nothing queued): a shape it does not take.
int stbl_pf_fp8n(float *y, const void *w, const void *s, const float *x, int ldx, int rows, int k, int n, int round_out, int group_rows, uint8_t *xc,
                 uint8_t *xs, cudaStream_t st);
int stbl_pf_index_score_tc(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n, int heads, int nq,
                           cudaStream_t st);
void stbl_pf_index_score_list_tc(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, const int *m,
                                 const int *blist, const int *bcnt, int block, int blocks, int heads, int max_l, int nq, cudaStream_t st);
int stbl_pf_index_cand_tc(int *picks, int pstride, float *score, size_t lds, const float *q, const float *k, const float *w, const int *n,
                          const int *m, const uint8_t *keep, size_t ldk, int *blist, int *bcnt, int max_l, int nq, int block, int blocks, int heads,
                          int topk, int offset, cudaStream_t st);
// STBL_PF_FAST=4, DeepSeek-V4.1's routed experts on block-scaled FP8 MMAs (models/deepseek_v41/kernels_pftcx.cu): the buffers' bytes for
// passes of N positions and `pairs` pairs, and where they are (pf_alloc; base null: nothing); the experts' input rows j0 .. j0 + sn - 1
// (xq: p.xq + j0 * dim) into its codes; a group (ExpertBatch, at: the slot offsets of gate, up, down codes and scales) into eo, or 0
// (nothing queued) for a shape it does not take.
size_t stbl_pf_tcx_bytes(int N, int pairs, int dim, int inter);
void stbl_pf_tcx_bufs(void *base, int N, int pairs, int dim, int inter);
void stbl_pf_tcx_in(const float *xq, int j0, int sn, int dim, cudaStream_t st);
int stbl_pf_tcx_experts(const uint8_t *const *slot, const int *q0, const int *cnt, int ne, int widest, int q, const uint64_t *at, const int *xi,
                        const int *yi, const float *wts, void *eo, int dim, int inter, float limit, cudaStream_t st);
// stbl_rope_n with row y at table position p0 + y * pstep.
void stbl_pf_rope(float *x, size_t xstride, const float *table, int p0, int pstep, int n, int heads, int width, int rope,
                  int inverse, cudaStream_t st);
// Output-head screening: cb[r] bounds |y_r - z_r| / |x| for the BF16 rows w and their FP8 copy q (stbl_quant_fp8_tiles).
void stbl_head_bound(float *cb, const void *w, const void *q, const void *scale, int rows, int k, cudaStream_t st);
// From the FP8 scores z [n][rows] (stbl_gemv_fp8w_n on x [n][k]) and cb: out [n][4] = {argmax of W x by stbl_gemv_bf16's
// values (the lowest row on ties), candidate rows, the top value (float bits), 0}, exact, computing only the rows that can
// be the top one; a position with more than cap candidates gets only its count.
void stbl_head_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n,
                      int cap, void *scratch, cudaStream_t st);
size_t stbl_head_screen_scratch(int n, int cap);
// STBL_HEAD_ROWS (core/head_rows.cpp): stbl_head_screen in two parts. _sel: its candidates into the scratch (where count [n],
// cand [n][cap] and val [n][cap] are); _fin: their values from rows w[cand_w[j][i]] and out as stbl_head_screen's (row numbers
// from cand), the same kernels and launches.
void stbl_head_screen_sel(const float *z, const float *cb, const float *x, int rows, int k, int n, int cap, void *scratch,
                          cudaStream_t st, int **count, int **cand, float **val);
void stbl_head_screen_fin(int *out, float *val, const void *w, const float *x, int k, const int *cand_w, const int *cand,
                          const int *count, int n, int cap, cudaStream_t st);
// STBL_HEAD_MX6: an MXFP6 (E2M3, E8M0 scale per 32 values) copy of BF16 rows w (rows x k, k % 32 == 0) in
// stbl_mx6_bytes(rows, k) bytes (layout at k_quant_mx6); cb[r] bounds |y_r - z_r| / |x| for y_r stbl_gemv_bf16's value
// of row r and z_r stbl_gemv_mx6_n's (as stbl_head_bound for the FP8 copy, so stbl_head_screen takes z and cb as they are).
size_t stbl_mx6_bytes(int rows, int k);
void stbl_quant_mx6(void *q6, const void *w, int rows, int k, cudaStream_t st);
void stbl_head_bound_mx6(float *cb, const void *w, const void *q6, int rows, int k, cudaStream_t st);
// z [n][rows] = the MXFP6 rows times x [n][k] (stride xs), n <= 8; 0 (nothing queued) unless k % 512 == 0, x 16-byte
// aligned and xs % 4 == 0. _r: r rows per warp (1, 2, 4; 0: 4), for measuring.
int stbl_gemv_mx6_n(float *y, const void *q6, const float *x, size_t xs, int rows, int k, int n, cudaStream_t st);
int stbl_gemv_mx6_r(float *y, const void *q6, const float *x, size_t xs, int rows, int k, int n, int r, cudaStream_t st);
// y [rows] = the first rows rows of an MXFP6 copy of `all` rows (its planes laid out for all) times one column x [k], each row's
// value bit for bit stbl_gemv_mx6_n's; rows == all: stbl_gemv_mx6_n; otherwise 0 (nothing queued) unless rows % 32 == 0.
int stbl_gemv_mx6_v(float *y, const void *q6, const float *x, int rows, int all, int k, cudaStream_t st);
// Draft output head screening (STBL_DS_SCREEN): the FP8 copy (q, tile scales) as MXFP4 codes [rows][k / 2] and E8M0
// scales [rows][k / 32]; cb[r] bounds |L_r - A_r| / |x| for their computed values (before A's BF16 rounding).
// scale null (STBL_HEAD_MX6=2): q is an MXFP6 copy (stbl_quant_mx6) in place of the FP8 copy, here and in stbl_ds_screen
// (w, scale), whose exact rows are then stbl_gemv_mx6_n's values.
void stbl_quant_mx4(void *codes, void *s4, const void *q, const void *scale, int rows, int k, cudaStream_t st);
void stbl_ds_bound(float *cb, const void *q, const void *scale, const void *codes, const void *s4, int rows, int k,
                   cudaStream_t st);
// out[j] >= |x_j| (n rows of k).
void stbl_norm_ru(float *out, const float *x, int n, int k, cudaStream_t st);
// One draft position: from the MXFP4 scores a [rows] (of x, the FP8-quantized input, norm *xnorm) and the bias, *out and
// vals[0..1] as stbl_argmax2_add on the FP8 copy's logits (w, scale) + bias, over the rows within c cb |x| of the top two
// (exact values; not a proof: the full head's pick can lie outside); *count = the candidates (more than cap: undefined).
void stbl_ds_screen(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *w,
                    const void *scale, const float *x, const float *xnorm, float c, int rows, int k, int cap, void *scratch,
                    cudaStream_t st);
size_t stbl_ds_screen_scratch(int cap);
// stbl_ds_screen on the MXFP6 copy q6 of `all` rows over its first rows rows (a, bias, cb: those rows; the copy's planes
// laid out for all of them).
void stbl_ds_screen_v(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *q6,
                      const float *x, const float *xnorm, float c, int rows, int all, int k, int cap, void *scratch,
                      cudaStream_t st);
// bf16 copies of fp32 values that are bf16 values, and back (exact).
void stbl_f32_to_bf16_async(void *out, const float *in, size_t n, cudaStream_t st);
void stbl_bf16_to_f32_async(float *out, const void *in, size_t n, cudaStream_t st);
// ---- operators first written for Hy4-flash / GLM-5.3-Flash and shared by the recipes; each states the reference arithmetic
// it follows.
// Router scores s = sigmoid(logit) in fp32 (core/router.h kSigmoid); _to: into pinned host memory h.
void stbl_sigmoid(float *s, int n, cudaStream_t st);
void stbl_sigmoid_to(float *h, const float *s, int n, cudaStream_t st);
// n <= kMxBatch BF16 matrices w[j] (rows x k), matrix j with nc[j] <= 8 columns x[j * 8 + c] -> y[j * 8 + c]; each column bit
// for bit stbl_gemv_bf16(y, w, x, rows, k, round_out, 0). 0 = shape not covered (rows % 4, k % 512, 16-byte alignment).
int stbl_gemv_bf16_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                        int round_out, cudaStream_t st);
// The same on f12 blocks (STBL_F12; core/f12_format.h) w[j] with the escape list esc: each column bit for bit
// stbl_gemv_bf16_cols on the decoded matrix. 0 = shape not covered (rows % 4, k % 512, k > 2040, 16-byte alignment).
int stbl_gemv_f12_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                       const uint16_t *esc, int round_out, cudaStream_t st);
// STBL_F12_RES: y[n][rows] = W x[n][k] with W in its wv12 form (core/wv12_format.h: dense, then the row records, then the
// escapes); bit for bit stbl_gemv_bf16_n on the decoded matrix. 0 = not covered (ops/gemv_wv_f12.cu).
int stbl_gemv_wv_f12(float *y, const void *dense, const void *rec, const uint16_t *esc, const float *x, size_t xs, int rows, int k,
                     int round_out, int n, cudaStream_t st);
// F11 (core/f11_format.h; ops/gemv_f11.cu), each output bit for bit the BF16 kernel's on the decoded matrix; 0 = not covered.
// stbl_f11_cols: K-layout blocks w[j] (experts) with the exception list esc, columns as stbl_gemv_bf16_cols (x / y [j * 8 + c]).
int stbl_f11_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, const uint8_t *esc,
                  int round_out, cudaStream_t st);
// stbl_gemv_f11: y[n][rows] = W x[n][k], W a resident F11 block (dense, records, its exceptions), n 1..8: stbl_gemv_bf16_n's outputs.
int stbl_gemv_f11(float *y, const void *blk, int rows, int k, const float *x, size_t xs, int round_out, int n, cudaStream_t st);
// stbl_f11_decode: the block's matrix as BF16 into out [rows][k] (esc: nullptr for a resident block's own list).
int stbl_f11_decode(uint16_t *out, const void *blk, int rows, int k, const uint8_t *esc, cudaStream_t st);
// stbl_f11_decode_k: the same for an expert's block (K layout at every k), its exceptions in the list esc.
int stbl_f11_decode_k(uint16_t *out, const void *blk, int rows, int k, const uint8_t *esc, cudaStream_t st);
// stbl_gemv_f11w_il: the W kernel on a block whose codes are lane-interleaved 4-byte words (a measurement arm of the probe).
int stbl_gemv_f11w_il(float *y, const void *blk, int rows, int k, const float *x, size_t xs, int round_out, int n, cudaStream_t st);
// cnt pairs of merged gate / up rows gu [cnt][2 inter] -> mid [cnt][inter] = bf16(bf16(silu(gate')) * up'), gate' = min(gate,
// limit), up' = up clamped to +-limit (limit <= 0: no clamp).
void stbl_swiglu2_bf16(float *mid, const float *gu, int cnt, int inter, float limit, cudaStream_t st);
// out = bf16(bf16(silu(g)) * u), n values.
void stbl_silu_mul_bf16(float *out, const float *g, const float *u, int n, cudaStream_t st);
// out[j] = bf16(sum over t of eo[j][r[j][t]] * w[j][t] in fp32, in `lanes` accumulators (term t into t % lanes, then the lanes
// in order; 1: in t order) (+ shared[j] last when given)); w, r host [n][K], any n, K <= 256 (ops/moe_sum_w.cu).
void stbl_moe_sum_w(float *out, const float *eo, const float *shared, const float *w, const int *r, int n, int K, int dim,
                    int lanes, cudaStream_t st);
// The same with eo16 (BF16 storage; else eo) and flags: 1 BF16 terms bf16(eo * bf16(w)); 2 the sum rounded to BF16 before
// shared is added (GLM-5.3-Flash: 3). The core's sum for ExpertOp::sum_order kTorchTopk (core/moe_sched.cu op_sum).
void stbl_moe_sum_wx(float *out, const float *eo, const uint16_t *eo16, const float *shared, const float *w, const int *r, int n,
                     int K, int dim, int lanes, int flags, cudaStream_t st);
// Interleaved RoPE: table [ctx][rope / 2][cos, sin] (BF16 values) from inv_freq [rope / 2] (device); stbl_rope_il rotates,
// in rows x + j * xstride of n positions pos0 + j, `heads` heads of `width` floats, the rope floats from `off`, BF16 results.
void stbl_rope_table_il(float *table, const float *inv_freq, int rope, int ctx, cudaStream_t st);
void stbl_rope_il(float *x, size_t xstride, int n, int heads, int width, int off, int rope, const float *table, int pos0,
                  cudaStream_t st);
void stbl_rope_il_dev(float *x, size_t xstride, int n, int heads, int width, int off, int rope, const float *table, const int *dpos,
                      cudaStream_t st);
// 4-token groups g0 .. g0 + count - 1 of BF16 index keys tk [positions][128] pooled (gated softmax over the slots, key norm,
// RoPE at the group's first position) into out [g][128] (BF16 values); and nq <= 8 queries' group scores (sum over heads of
// w * relu(q . key)) of groups 0 .. n[y] - 1 into score + y * lds.
void stbl_pool4_keys(float *out, const void *tk, int g0, int count, const float *wkv, const float *wg, const float *ape,
                     const float *kw, float eps, const float *table, int rope, cudaStream_t st);
void stbl_group_score(float *score, size_t lds, const float *q, const float *w, const float *keys, const int *n, int max_n, int nq,
                      int heads, cudaStream_t st);
// The same with the positions from the device (a CUDA graph's replay): the groups completed by positions *dpos .. *dpos + npos -
// 1; query y's count (*dpos + y) / 4 from dense_max on, else 0, max_n bounding them.
void stbl_pool4_keys_dev(float *out, const void *tk, const int *dpos, int npos, const float *wkv, const float *wg, const float *ape,
                         const float *kw, float eps, const float *table, int rope, cudaStream_t st);
void stbl_group_score_dev(float *score, size_t lds, const float *q, const float *w, const float *keys, const int *dpos, int dense_max,
                          int max_n, int nq, int heads, cudaStream_t st);
// stbl_group_score with each dot product times qk_scale (fp32) before the relu (GLM-5.3-Flash's k-pool indexer).
void stbl_group_score_s(float *score, size_t lds, const float *q, const float *w, const float *keys, const int *n, int max_n,
                        int nq, int heads, float qk_scale, cudaStream_t st);
// ---- small BF16-model operators (ops/bf16_small.cu; first for Hy4-flash, also GLM-5.3-Flash's: the stbl_hy_ names are kept)
// The reference's RMSNorm on BF16 rows: out = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))), the mean as torch's (fp32 sum times
// fp32(1 / dim)); row r at x + r * xs, out + r * os.
void stbl_hy_rms_norm(float *out, size_t os, const float *x, size_t xs, const float *w, int rows, int dim, float eps, cudaStream_t st);
// x = fp32(x * a), n values (no rounding).
void stbl_hy_scale(float *x, float a, int n, cudaStream_t st);
// fp32 BF16 values [n] to BF16 storage, and back.
void stbl_hy_to_bf16(uint16_t *out, const float *x, int n, cudaStream_t st);
void stbl_hy_from_bf16(float *out, const uint16_t *x, int n, cudaStream_t st);
// The hyper-connection's pre mix on n positions' streams S [n][hc][dim]: out [n][dim] = bf16(sum over c of pre[c] * S[c]) (fp32
// products, added in stream order).
void stbl_hy_ihc_pre(float *out, const float *S, const float *pre, int hc, int dim, int n, cudaStream_t st);
// ---- absorbed MLA attention (ops/attn_mla.cu; first for Hy4-flash, also GLM-5.3-Flash's: the stbl_hy_ names are kept): latent
// KV rows [rank + rope] (Hy4-flash: [kv_a_layernorm(kv_pass) 512 | roped k_rot 64]), BF16
// The keys of up to 8 query positions: position j's keys are tokens lo[j] .. lo[j] + nk[j] - 1 (ng[j] 0), or the tokens of
// the ng[j] groups grp[j][..] (4 each, in that order) then own[j] .. own[j] + nk[j] - 4 ng[j] - 1. Token t reads row
// kvs[t - pos0] when t >= pos0 (this forward's own rows), else cache[ring ? t % ring : t].
// dpos (device, a CUDA graph's replay): the keys from the position q = *dpos + j as hy_keys makes them (lo, ng, own, grp and
// pos0 unused; nk[0] / nk[1]: the host's hints of the key count the scores' / the weighted sum's form is chosen by): dense_max 0, a sliding layer's window of win keys up to q; dense_max > 0, an indexed layer's: below
// dense_max every key up to q, from it the gng groups at picks + j gng, then q's own group up to q.
struct HyKeys {
    int nk[8], lo[8], ng[8], own[8];
    const int *grp[8];
    const int *dpos;
    int win;
    int dense_max, gng;
    const int *picks;
};
// RoPE (stbl_rope_il's arithmetic) at positions p0 + j, p0 = dpos ? *dpos : pos0, on the rope columns past `rank` of the absorbed
// query qa [n][heads][rank + rope] and of the latent rows kv [n][rank + rope], the rows then as BF16 into kvs: what
// hy_attn_rope does in three launches, in one.
void stbl_hy_attn_rope(float *qa, float *kv, uint16_t *kvs, const float *table, const int *dpos, int pos0, int n, int heads, int rank,
                       int rope, cudaStream_t st);
// The scores' and the weighted sum's heads per thread (register-blocked forms: 2 or 4; 0: one chain a thread); for bench_hy4.py.
void stbl_hy_attn_tune(int scores_hpt, int value_hpt);
// qa [n][heads][rank + rope]: W_UK^T q_nope (fp32, the kv_b rows h (nope + vdim) .. + nope) then q_rot as it is.
void stbl_hy_q_absorb(float *qa, const float *q, const void *kvb, int n, int heads, int nope, int rope, int vdim, int rank, cudaStream_t st);
// S[j][h][i] = bf16(qa[j][h] . key_i) * scaling (the reference's BF16 matmul output times scaling); hy_attn_softmax: the
// softmax over the keys and the sink (fp32: x - max, exp, / sum), the probabilities rounded to BF16, in place; sinks null
// (GLM-5.3-Flash): no sink.
void stbl_hy_attn_scores(float *S, size_t lds, const float *qa, const uint16_t *cache, int ring, const uint16_t *kvs, int pos0,
                    const HyKeys *keys, int n, int heads, int rank, int rope, float scaling, cudaStream_t st);
void stbl_hy_attn_softmax(float *S, size_t lds, const float *sinks, const HyKeys *keys, int n, int heads, cudaStream_t st);
// olat [n][heads][rank] = sum over keys (in order) of S * the key's latent (fp32).
void stbl_hy_attn_value(float *olat, const float *S, size_t lds, const uint16_t *cache, int ring, const uint16_t *kvs, int pos0,
                   const HyKeys *keys, int n, int heads, int rank, int rope, cudaStream_t st);
// out [n][heads][vdim] = bf16(bf16(W_UV olat) * bf16(sigmoid(gate))): the attention output times the output gate; gate null
// (GLM-5.3-Flash): bf16(W_UV olat).
// STBL_HY_EAGER (diagnostic): the reference's unabsorbed eager attention, scores and the value side with the gate.
void stbl_hy_eager_scores(float *S, size_t lds, const float *q, const float *qa, const void *kvb, const uint16_t *cache, int ring,
                          const uint16_t *kvs, int pos0, const HyKeys *keys, int n, int heads, int nope, int rope, int vdim, int rank,
                          float scaling, cudaStream_t st);
void stbl_hy_eager_value_gate(float *out, const float *S, size_t lds, const void *kvb, const float *gate, const uint16_t *cache,
                              int ring, const uint16_t *kvs, int pos0, const HyKeys *keys, int n, int heads, int nope, int rope,
                              int vdim, int rank, cudaStream_t st);
void stbl_hy_attn_vup_gate(float *out, const float *olat, const void *kvb, const float *gate, int n, int heads, int nope, int vdim,
                      int rank, cudaStream_t st);

// ---- FP8 128 x 128 block-scaled linear layers with dynamic per-128 activation quantization (ops/gemv_fp8_b128.cu; GLM-5.3-Flash).
// QA128: a k-vector's e4m3 codes (k bytes), then its k / 128 fp32 scales at byte offset k; stbl_qa128_floats(k) floats.
size_t stbl_qa128_floats(int k);
// The dot-1 decode kernels (up to 8 columns) for measuring (STBL_FP8B_DEC): 0 one warp per 8 rows over all K, 1 the K-split
// kernel with scattered fragment loads, 2 (default) with staged 16-byte loads; all bit for bit the same values.
void stbl_fp8b_set_dec(int v);
// n columns x + j * xs (floats) quantized into dst + j * ds (floats; ds >= stbl_qa128_floats(k)); k % 128 == 0.
void stbl_act_quant_b128(float *dst, size_t ds, const float *x, size_t xs, int k, int n, cudaStream_t st);
// y + j * ys = W (codes [rows][k], block scales ws [ceil(rows / 128)][k / 128]) times QA128 column xq + j * xs, n columns
// (any n); each column bit for bit the one-column call's. dot: the 128 block's dot product, 1 the official Triton kernel's
// chain of four m16n8k32 e4m3 MMAs (GLM-5.3-Flash), 0 an fp32 adder tree (ops/gemv_fp8_b128.cu).
void stbl_gemv_fp8b_n(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k,
                      int round_out, int n, int dot, cudaStream_t st);
// n matrices w[j] (codes [rows][k], their block scales right after at w[j] + rows * k), matrix j with nc[j] <= 8 QA128 columns
// x[j * 8 + c] -> y[j * 8 + c]; each column bit for bit stbl_gemv_fp8b_n's. 0 (nothing queued): rows or k not multiples of 128.
int stbl_gemv_fp8b_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                        int round_out, int dot, cudaStream_t st);
// h[j] = hc copies of table row tokens[j] (tokens null: row j), n positions.
void stbl_pf_embed(float *h, const void *table, const int *tokens, int dim, int hc, int n, cudaStream_t st);
// measurement only: e4m3 block sums by MMA and by the tree; FP8 MMA (mma 1) or FP32 FMA throughput.
void stbl_pf_mma_blocksum(float *mma, float *tree, const void *a, const void *b, int tiles, cudaStream_t st);
void stbl_pf_rate(float *out, int mma, int blocks, int iters, cudaStream_t st);
// STBL_PF_XSUM (ops/prefill_xsum.cu; default 0: off): the layer-wise prefill's routed-expert GEMMs of MXFP4 weights on the
// tensor cores, every output bit for bit the tree GEMM's (=2: both run, the new path into scratch, compared). The mode (read
// once); the device bytes its buffers take in a prefill of passes of N positions (sub-chunks of S, `pairs` pair rows) and
// their place (base null: counting); the inputs' quantization of rows j0.. (with its limbs), gate / up of a group, the
// SwiGLU output's quantization and its =2 comparison, down of a group (the tree GEMM's records and shape; tr for a fallback to
// the tree GEMM when the shape is not one the GEMM takes); a group's expert items; the pass's line on stderr.
int stbl_pf_xsum_mode(void);
size_t stbl_pf_xsum_bytes(int N, int S, int pairs, int dim, int inter);
void stbl_pf_xsum_bufs(void *base, int N, int S, int pairs, int dim, int inter, const float *g, const float *u);
void stbl_pf_xsum_in(float *xq, const float *xn, int j0, int sn, int dim, cudaStream_t st);
void stbl_pf_xsum_gu(const void *mats, int nmats, int max_cols, int rows, int k, int tr, const float *xq, int q, cudaStream_t st);
void stbl_pf_xsum_mid(float *mid, int count, cudaStream_t st);
void stbl_pf_xsum_mid_cmp(const float *mid, int count, cudaStream_t st);
void stbl_pf_xsum_dn(const void *mats, int nmats, int max_cols, int rows, int k, int tr, const float *mid, const int *yi, int q, void *eo,
                     cudaStream_t st);
void stbl_pf_xsum_items(const int *cnt, int ne);
void stbl_pf_xsum_report(cudaStream_t st);
// The tensor-core GEMM's grid order (STBL_PF_XSUM_ORDER: 0 row tiles fastest, the default; 1 column tiles fastest): set 0 / 1 sets it
// (benchmarks), returns it.
int stbl_pf_xsum_order(int set);
// DeepSeek-V4.1-Flash's recipe defaults (ops/prefill_xsum.cu; DsRecipe::load at kConfig): STBL_PF_XSUM_FP8=1, STBL_PF_XSUM=1 and
// STBL_PF_STRIDED=2 when not set (into the environment and the switches, a line each); a value set is used as is.
void stbl_pf_ds_defaults(void);
// STBL_PF_FP8GEMM (pf_fp8gemm.cu; default off): the layer-wise prefill's FP8 128-block linear layers (dot 1) on a tiled tensor-core
// GEMM. The mode (read once; 0 off, 1 on, 2 check against the current kernel); y + c * ys = W x QA128 column xq + c * xs (floats), n
// columns, each output bit for bit stbl_gemv_fp8b_n's (dot 1): 1 when this call's outputs are in y, 0 when the caller is to run
// stbl_gemv_fp8b_n (off, or a shape left to it); measuring: tile v (0 .. 3) on its own (0: does not take the shape) and its shape.
int stbl_pf_fp8gemm_mode(void);
int stbl_pf_fp8gemm(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out, int n,
                    cudaStream_t st);
int stbl_pf_fp8gemm_tile(int v, float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out,
                         int n, cudaStream_t st);
int stbl_pf_fp8gemm_tile_shape(int v, int *cols, int *rows);

// ---- Qwen4Exp's router softmax and BF16 output head (ops/router_softmax.cu, ops/head_bf16.cu: compile units of their own with
// their state, linked last). Both off until the recipe sets them; then the hooks at the top of stbl_sigmoid / stbl_sigmoid_to,
// stbl_head_screen and stbl_gemv_bf16_n take the calls (each hook: 0 = nothing done).
// stbl_router_softmax_set's variant: 0 off; else STBL_RS_EPL(l) | STBL_RS_EXP(e) | STBL_RS_NORM(k) [| STBL_RS_GROUPED]
// (ops/router_softmax.cu has the arithmetic).
#define STBL_RS_EPL(l) ((l) + 1)    // a lane's values in runs of 1 << l columns (l 0 .. 3)
#define STBL_RS_EXP(e) ((e) << 4)   // 0 expf; 1 __expf; 2 ex2.approx.f32(x * log2 e)
#define STBL_RS_NORM(k) ((k) << 6)  // 0 e / sum (IEEE); 1 e * (1 / sum) (IEEE); 2 e * rcp.approx.ftz(sum); 3 div.full.f32
#define STBL_RS_GROUPED 256         // the sum by run first (each over the lanes), then the runs' sums by halving
#define STBL_RS_TORCH STBL_RS_EPL(0)                                                           // Transformers
#define STBL_RS_VLLM_TRITON (STBL_RS_EPL(2) | STBL_RS_EXP(2) | STBL_RS_NORM(3) | STBL_RS_GROUPED)  // vLLM, <= 128 rows
#define STBL_RS_VLLM_CUDA (STBL_RS_EPL(3) | STBL_RS_NORM(1))                                    // vLLM, more rows
// From now on the router's scores of E experts by row (E = 512) queued on stream st (a model's own): softmax(bf16(logit)) instead of
// the sigmoid; other streams keep the sigmoid. Variant 0: st's off again. Throws on other E.
void stbl_router_softmax_set(cudaStream_t st, int E, int variant);
// The hook of stbl_sigmoid (h = s) and stbl_sigmoid_to: n values, rows of E.
int stbl_rs_take(float *h, const float *s, int n, cudaStream_t st);
// From now on head (rows x k BF16) has its logits rounded to BF16 before the argmax, ties to the lowest row; throws with
// STBL_HEAD_ROWS (stbl_hr_owns(head)). Each head its own entry; stbl_hb_close(head): that head's off again.
void stbl_hb_open(const void *head, int rows, int k);
// The same with order 1 (every value as torch's BF16 F.linear takes one position: ops/head_mma.cuh; k a multiple of 16) and,
// with order 1, softcap > 0: the logits softcap tanh(bf16(value) / softcap) (ops/head_bf16.cu). Order 0, softcap 0: stbl_hb_open.
void stbl_hb_open_order(const void *head, int rows, int k, int order, float softcap);
// On a head of order 1: from now on its screen certifies with its own copy of cb (the caller's, per row) whose row part is widened
// to the tensor-core chain's bound (ops/head_bf16.cu); the screen then takes that cb only. Freed at stbl_hb_close.
void stbl_hb_bound(const void *head, const float *cb);
void stbl_hb_close(const void *head);
int stbl_hb_owns(const void *w);
// The opened head's order (0 when w is not opened). stbl_hb_rows: on a head of order 1, val [n][cap] = the logits of rows
// cand [n][cap] (count [n] each) as its full head gives them, returns 1; otherwise 0, nothing queued.
int stbl_hb_order(const void *w);
int stbl_hb_rows(float *val, const void *w, const float *x, int k, const int *cand, const int *count, int n, int cap, cudaStream_t st);
// The hooks of stbl_head_screen and stbl_gemv_bf16_n (same arguments): 0 unless w is the opened head.
int stbl_hb_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n, int cap,
                   void *scratch, cudaStream_t st);
int stbl_hb_gemv(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows, int n,
                 cudaStream_t st);
// Qwen4Exp's STBL_QW_HEAD_PIPE (models/qwen4_exp/kernels_q4pipe.cu, linked last): from stbl_qw_q4_open on, the hook at the top of
// stbl_gemv_mxfp4_cols_split takes its one-matrix, one-column calls on that copy (w codes [rows][k / 2], s scale bytes [rows][k / 32])
// with the same outputs (0 = not taken: anything else).
void stbl_qw_q4_open(const void *w, const void *s, int rows, int k);
int stbl_qw_q4_take(const void *w, const void *s, const float *x, float *y, int rows, int k, cudaStream_t st);
// The probe's entry: cfg null derived, else {P blocks a stage (4 or 8), stages (2 .. 6), CTAs a SM (> 0) or -CTAs in all}; 0 if declined.
int stbl_qw_q4_pipe(const void *w, const void *s, const float *x, float *y, int rows, int k, const int *cfg, cudaStream_t st);
// STBL_PF_FAST=4 (pf_gather16.cu, linked last): d [q][k] BF16 = x's rows xi[r] (xi null: row r; rows ldx floats apart) rounded to BF16.
void stbl_pf_gather16(uint16_t *d, const float *x, const int *xi, int ldx, int k, int q, cudaStream_t st);
// The same unit: ne (<= 64) f12 blocks (core/f12_format.h, format 1) w, whose escapes are in esc, into d [ne][rows][k], their BF16 bits.
// 0 (nothing queued): a shape or an alignment it does not take.
int stbl_pf_f12_bf16(uint16_t *d, const uint8_t *const *w, int ne, const uint16_t *esc, int rows, int k, cudaStream_t st);
// The layer-wise prefill's absorbed-MLA attention for a run of n positions (pf_attnb.cu, linked last), each output bit for bit the decode
// kernels'. stbl_pf_kvb_ok: whether the two kv_b products take the shape. stbl_pf_qab_xb: stbl_hy_q_absorb's outputs (qa, q 16-byte
// aligned). stbl_pf_vup_xb: stbl_hy_attn_vup_gate's (gate null: none), position j's olat rows [heads][rank] at olat + (j / 8) * ogs +
// (j % 8) * ors. stbl_pf_topk_xb: stbl_index_topk(picks + b * ldp, s + b * lds, n, k, 0) of the queries at pos0 + b (b < nq), n =
// (pos0 + b) / ratio, none below qmin.
int stbl_pf_kvb_ok(const void *kvb, int nope, int rope, int vdim, int rank);
void stbl_pf_qab_xb(float *qa, const float *q, const void *kvb, int n, int heads, int nope, int rope, int vdim, int rank, cudaStream_t st);
void stbl_pf_vup_xb(float *out, const float *olat, size_t ogs, size_t ors, const void *kvb, const float *gate, int n, int heads, int nope, int vdim,
                    cudaStream_t st);
void stbl_pf_topk_xb(int *picks, int ldp, const float *s, size_t lds, int pos0, int nq, int ratio, int qmin, int k, cudaStream_t st);
// STBL_PF_PARTS u (pf_fuse.cu, linked last): hooks of the DeepSeek-V4.1 recipe's layer-wise prefill, each the sequence named, bit for bit.
// stbl_bf16_to_f32_async(res, hb) + stbl_hc_post_n(h, x, res, post, comb) + stbl_f32_to_bf16_async(hb, h) over n positions (hb in place,
// res and h not written; keep_h: the sequence).
void stbl_pff_back(void *hb, float *res, float *h, const float *x, const float *post, const float *comb, int hc, int dim, int n, int keep_h,
                   cudaStream_t st);
// stbl_hc_post_n(out, ...) that also writes bf16(out) into hb, and the later stbl_f32_to_bf16_async(hb, res, count) (then left out).
void stbl_pff_post(float *out, void *hb, const float *x, const float *res, const float *post, const float *comb, int hc, int dim, int n,
                   cudaStream_t st);
void stbl_pff_res_hb(void *hb, const float *res, size_t count, cudaStream_t st);
// stbl_hc_pre_n(t0, x, pre) + stbl_rms_norm(out, t0, weight), with q also act_quant_fp8 of out into q; returns 1 when q holds it.
int stbl_pff_pre_norm(float *out, float *q, float *t0, const float *x, const float *pre, const float *weight, int hc, int dim, float eps, int n,
                      cudaStream_t st);
// stbl_rope_n(o, stride, cs, n, heads, width, rope, inverse 1) + stbl_act_quant_fp8(o, n * stride).
void stbl_pff_attn_rq(float *o, size_t stride, const float *cs, int n, int heads, int width, int rope, cudaStream_t st);
// STBL_PF_PARTS w (pf_scores3.cu, linked last): stbl_pf_sparse_attn (same arguments) with its scores by a kernel taking two queries a
// block, every bit the same; 0 (nothing queued): a shape or setting it does not take.
int stbl_pf_sparse_attn3(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs, const int *picks, int pstride,
                         int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, float *sc,
                         cudaStream_t st);
// STBL_PF_PARTS S (pf_attn32s.cu, linked last): stbl_pf_attn32's online attention (o: the same bits) with each block's rows staged once in
// shared memory for both products, three stages of 16 rows ahead of use.
int stbl_pf_attn32s(float *out, const float *q, const void *win, int w, const void *kv2, const void *kvs, const int *picks, int pstride, int ktop,
                    int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st);
// STBL_PF_PARTS h, j (models/deepseek_v41/kernels_pfmx8.cu): whether stbl_pf_fp8n takes the shape; stbl_pf_fp8n on inputs already in codes (xc,
// xs as it leaves them); the codes and bytes of stbl_rope_quant_n(x, heads * width, cs, nullptr, n, heads, width, rope, 1, 0) without writing x.
int stbl_pf_fp8n_ok(const void *w, const void *xc, int ldx, int rows, int k, int n, int group_rows);
int stbl_pf_fp8n_codes(float *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int round_out,
                       int group_rows, cudaStream_t st);
int stbl_pf_rq_codes(const float *x, const float *cs, int n, int heads, int width, int rope, uint8_t *xc, uint8_t *xs, cudaStream_t st);
// STBL_PF_PARTS t (pf_hbfold.cu, linked last): stbl_pf_hcf with res that also writes hb = bf16(out).
int stbl_pf_hcf_hb(float *part, float *partial, float *out, void *hb, const float *x, const float *res, const float *post, const float *comb,
                   const float *fn, int hc, int dim, int n_pos, cudaStream_t st);
// STBL_PF_PARTS r / s (models/deepseek_v41/kernels_pftcx2.cu): stbl_pf_tcx_* with every output bit the same; flags 1 r (E2M1 weights through
// ldmatrix into the mixed MMA), 2 s (tiles by width). stbl_pf_tcx2_check: STBL_PF_TCX2_CHECK=1 (each group through stbl_pf_tcx_experts too,
// compared and timed: its buffers and input codes are wanted as well).
size_t stbl_pf_tcx2_bytes(int N, int pairs, int dim, int inter);
void stbl_pf_tcx2_bufs(void *base, int N, int pairs, int dim, int inter);
int stbl_pf_tcx2_check(void);
void stbl_pf_tcx2_in(const float *xq, int j0, int sn, int dim, cudaStream_t st);
int stbl_pf_tcx2_experts(const uint8_t *const *slot, const int *q0, const int *cnt, int ne, int widest, int q, const uint64_t *at, const int *xi,
                         const int *yi, const float *wts, void *eo, int dim, int inter, float limit, int flags, cudaStream_t st);
// STBL_PF_PARTS X (models/deepseek_v41/kernels_pfkxr.cu): stbl_pf_tcx_experts with every output bit the same on a persistent tensor-copy kernel,
// the weights read from the expert arena (nslots slots of slot_bytes); flags 2 order 1, 4 every tile 128 columns, 16 order 0 rotated.
// stbl_pf_kxr_codes: the input codes stbl_pf_kxr_in wrote for rows j0 .. j0 + sn - 1.
size_t stbl_pf_kxr_bytes(int N, int pairs, int dim, int inter, int xt);
void stbl_pf_kxr_bufs(void *base, int N, int pairs, int dim, int inter, int xt);
void stbl_pf_kxr_in(const float *xq, int j0, int sn, int dim, cudaStream_t st);
int stbl_pf_kxr_codes(int j0, int sn, int dim, const uint8_t **xc, const uint8_t **xs);
int stbl_pf_kxr_experts(const uint8_t *arena, uint64_t slot_bytes, int nslots, const uint8_t *const *slot, const int *q0, const int *cnt, int ne, int widest,
                        int q, const uint64_t *at, const int *xi, const int *yi, const float *wts, void *eo, int dim, int inter, float limit, int flags,
                        cudaStream_t st);
// STBL_PF_PARTS B / R (pf_hbin.cu): the folds and stbl_hc_pre_norm with the stream read as BF16 (the same values); stbl_pf_hcf16: x BF16, copy
// (not null) its rows as they are; stbl_pf_hbf16: stbl_pf_hcf_hb with the residual from res16 (BF16) or res, out only when not null.
int stbl_pf_hcf16(float *part, float *partial, void *copy, const void *x, const float *fn, int hc, int dim, int n_pos, cudaStream_t st);
int stbl_pf_hbf16(float *part, float *partial, float *out, void *hb, const float *x, const void *res16, const float *res, const float *post,
                  const float *comb, const float *fn, int hc, int dim, int n_pos, cudaStream_t st);
int stbl_pf_pre_norm16(float *out, float *q, float *t0, const void *x, const float *pre, const float *weight, int hc, int dim, float eps, int n,
                       cudaStream_t st);
// STBL_PF_PARTS W (models/deepseek_v41/kernels_pfmx8w.cu): stbl_pf_fp8n_codes / stbl_pf_fp8n with every output bit the same on the hand-written
// 128 x 128 x 128 GEMM (K and ldx multiples of 128; 0: a shape it does not take, nothing written). stbl_pf_mx8w_codes16: stbl_pf_mx8w_codes
// with round_out and the output in BF16 (each the BF16 value of the FP32 one).
int stbl_pf_mx8w_codes(float *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int round_out,
                       int group_rows, cudaStream_t st);
int stbl_pf_mx8w_codes16(void *y16, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n,
                         int group_rows, cudaStream_t st);
int stbl_pf_mx8w(float *y, const void *w, const void *s, const float *x, int ldx, int rows, int k, int n, int round_out, int group_rows, uint8_t *xc,
                 uint8_t *xs, cudaStream_t st);
// STBL_PF_PARTS 1 (pf_drop.cu, linked last): rows rows [cnt] (device) of eo [.][width] BF16 to zeros.
void stbl_pf_zero_rows(uint16_t *eo, const int *rows, int cnt, int width, cudaStream_t st);
// STBL_PF_PARTS D (models/deepseek_v41/kernels_pfw16.cu): the readers of BF16 linear outputs, every bit of their FP32 readers'. stbl_pf_w16_enc
// mx8_enc's codes; stbl_pf_w16_rq stbl_pf_rq_codes's (rope 0) from BF16 rows; stbl_pf_w16_swiglu stbl_swiglu's (weight 1) from BF16 gate and
// up; stbl_pf_w16_attn stbl_pf_attn32s's online attention from BF16 q before its RoPE (0: a shape it does not take; nq 0: only the check).
int stbl_pf_w16_enc(const float *x, uint8_t *xc, uint8_t *xs, int nblocks, cudaStream_t st);
int stbl_pf_w16_rq(const void *x16, int n, int k, uint8_t *xc, uint8_t *xs, cudaStream_t st);
void stbl_pf_w16_swiglu(float *out, const void *g16, const void *u16, float limit, int n, cudaStream_t st);
// STBL_PF_PARTS E: stbl_pf_w16_swiglu, then stbl_pf_rq_codes (rope 0) on its values, in one pass (0: k not a multiple of 32, nothing queued).
int stbl_pf_w16_swiglu_rq(const void *g16, const void *u16, float limit, int n, int k, uint8_t *xc, uint8_t *xs, cudaStream_t st);
int stbl_pf_w16_attn(float *out, const void *q16, const float *cs, int rope, const void *win, int w, const void *kv2, const void *kvs,
                     const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d,
                     float scale, cudaStream_t st);
// STBL_PF_PARTS T (models/deepseek_v41/kernels_pfmx8d.cu, linked last): W's GEMMs with every output bit the same on a persistent tensor-copy GEMM;
// stbl_pf_mx8d_codes: stbl_pf_mx8w_codes (b16 0) or stbl_pf_mx8w_codes16 (b16 1), stbl_pf_mx8d: stbl_pf_mx8w (0: a shape it does not take,
// nothing written).
int stbl_pf_mx8d_codes(void *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int round_out,
                       int group_rows, int b16, cudaStream_t st);
int stbl_pf_mx8d_rq(uint8_t *yc, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int group_rows,
                    cudaStream_t st);  // STBL_PF_PARTS E: b16 1's rows as stbl_pf_w16_rq's codes [n][rows], then its scale bytes [n][rows / 32]
int stbl_pf_mx8d(float *y, const void *w, const void *s, const float *x, int ldx, int rows, int k, int n, int round_out, int group_rows, uint8_t *xc,
                 uint8_t *xs, cudaStream_t st);
// STBL_PF_PARTS K (models/deepseek_v41/kernels_pfattn2.cu, linked last): stbl_pf_w16_attn with flags (1 K, 2 Y: the output in BF16, 8 T, 16 E;
// every output bit the same; 0: a shape or flags it does not take, nothing queued); stbl_pf_rq_codes16: stbl_pf_rq_codes on that BF16 output.
int stbl_pf_attn2(void *out, int flags, const void *q16, const float *cs, int rope, const void *win, int w, const void *kv2, const void *kvs,
                  const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d,
                  float scale, const void *rwin, const void *rkvs, const void *rkv2, cudaStream_t st);
int stbl_pf_rq_codes16(const void *x16, const float *cs, int n, int heads, int width, int rope, uint8_t *xc, uint8_t *xs, cudaStream_t st);
// STBL_PF_PARTS 4 (models/deepseek_v41/kernels_pfidx4.cu, linked last): stbl_pf_index_score_tc's scores on block-scaled FP4 MMAs, from
// stbl_pf_f4_enc's codes [rows][64 bytes] and scales [rows][4] of the queries' nq * heads rows and of the keys (stbl_pf_index_f4_ok: whether
// it takes the shape on this build).
int stbl_pf_index_f4_ok(int heads, int d);
void stbl_pf_f4_enc(const float *x, void *codes, void *scales, int rows, cudaStream_t st);
void stbl_pf_index_score_f4(float *score, size_t lds, const void *qc, const void *qs, const void *kc, const void *ks, const float *w, const int *n, int max_n,
                            int heads, int nq, cudaStream_t st);
// STBL_PF_PARTS G / U (pf_fold2.cu, linked last): the folds of stbl_pf_hcf16 / stbl_pf_hcf / stbl_pf_hbf16 into partial with their reads
// rewritten (variant v; 0: a shape or variant it does not take, nothing queued), stbl_pf_bif_fin's part with stbl_pf_hc_mixes_only's mixes in
// one kernel, and stbl_pf_moe_sum with stbl_pff_back in one pass over hb (sub_out not written); every output bit the same.
int stbl_pf_fold2(int side, int in16, int v, float *partial, const void *x, const void *res, void *copy, void *hb, const float *post, const float *comb,
                  const float *fn, int hc, int dim, int n_pos, cudaStream_t st);
int stbl_pf_fold2_mix(float *pre, float *post, float *comb, float *part, const float *partial, int chunks, const float *scale, const float *base, int hc,
                      int dim, int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st);
int stbl_pf_sum_back(void *hb, const void *eo, const float *shared, const float *post, const float *comb, int K, int hc, int dim, int n, cudaStream_t st);
// STBL_PF_PARTS Z (pf_attnz.cu, linked last): stbl_pf_sparse_attn (the same rows and arithmetic) with the window rows before position floor
// left out; 1 queued, 0 (nothing queued) for a shape it does not take.
int stbl_pf_attn_floor(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs, const int *picks, int pstride, int ktop,
                       int ratio, int first, int z0, int nq, int n_idx_max, int floor, const float *sink, int heads, int d, float scale, float *sc,
                       cudaStream_t st);
// STBL_PF_PARTS A (models/deepseek_v41/kernels_pfattn3.cu, linked last): stbl_pf_attn2's arguments, the output in BF16, with that file's
// flags (every output bit of stbl_pf_attn2's flags 27; 0: a shape or flags it does not take, nothing queued).
int stbl_pf_attn3(void *out, int flags, const void *q16, const float *cs, int rope, const void *win, int w, const void *kv2, const void *kvs,
                  const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d,
                  float scale, const void *rwin, const void *rkvs, const void *rkv2, cudaStream_t st);
// STBL_PF_PARTS N (pf_resid3.cu, linked last): stbl_pf_pre_norm16 without t0 (the other outputs' bits the same; the same shapes).
int stbl_pf_pre_norm16n(float *out, float *q, const void *x, const float *pre, const float *weight, int hc, int dim, float eps, int n, cudaStream_t st);
// STBL_PF_PARTS Y (pf_resid3.cu): stbl_pf_sum_back's stream into copy (res left as it was) and stbl_pf_fold2's attention side's partial of it in
// one pass (n_pos 0: whether it takes the shape); every output bit the same.
int stbl_pf_fold2_post(float *partial, const void *eo, const float *shared, const void *res, void *copy, const float *post, const float *comb,
                       const float *fn, int K, int hc, int dim, int n_pos, cudaStream_t st);
// STBL_PF_PARTS L (models/deepseek_v41/kernels_pfattn4.cu, linked last): stbl_pf_rq_codes16's codes and scale bytes of stbl_pf_attn3's output
// (flags 12) into xc / xs (row z for query z0 + z), that output not written; every bit the same. 0: a shape it does not take, nothing queued.
int stbl_pf_attn4(uint8_t *xc, uint8_t *xs, const void *q16, const float *cs, int rope, const void *win, int w, const void *kv2, const void *kvs,
                  const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d,
                  float scale, cudaStream_t st);

#ifdef __cplusplus
}
#endif
