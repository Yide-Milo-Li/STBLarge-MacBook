// Qwen3.8-Flash-Next's 4-bit checkpoint kernels (models/qwen4_exp/kernels_nvfp4.cu, kernels_mxfp8.cu, kernels_w4a16.cu,
// kernels_ngq.cu; a compile unit each, linked last): the routed experts (NVFP4 W4A4, the draft head's W4A16), the MXFP8 dense
// projections and the NVFP4 n-gram rows, in the arithmetic of the vLLM build the checkpoint is served with (b12x 1.3.0). Activations
// are fp32 device buffers holding BF16 values. Every entry only queues work on st. Included by stbl/model.cu at file scope
// (core/parts.h STBL_PART_GLOBAL).
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

// An expert's cache slot (byte offsets; experts_nvfp4.cu's segment table): gate codes [640][1280], up codes, gate block scales
// [640][160] (E4M3), up block scales, down codes [2560][320], down block scales [2560][40], then the companion scalars (4 fp32,
// in a 256-byte tail). The block scales of a matrix follow its codes.
enum {
    kQwSlotGate = 0,
    kQwSlotUp = 819200,
    kQwSlotGateS = 1638400,
    kQwSlotUpS = 1740800,
    kQwSlotFc2 = 1843200,
    kQwSlotDownS = 2662400,
    kQwSlotScalars = 2764800,
    kQwSlotBytes = 2765056,
};

// stbl_qw_nvfp4_gemv_x / stbl_qw_w4a16_gemv_x flags.
enum { kQwXPre = 1, kQwXSwiglu = 2 };
// The official experts' kernels (kernels_xpipe.cu): rules 3, 4, 6 of the official reference each put back to the b12x kernels' value.
// kQwXOldQuant: the inputs quantized as the b12x kernels do (by a_gs, the fast form; FC1's once for gate and up); kQwXOldAlpha:
// alpha = weight_scale_2 / a_gs, FC2 by its 5 slices; kQwXOldTail: FC1's outputs fp32 unrounded, the b12x SwiGLU.
enum { kQwXOldQuant = 1, kQwXOldAlpha = 2, kQwXOldTail = 4 };
// The companion scalars a slot holds at kQwSlotScalars (floats): {a1_gs, alpha1, a2_gs, alpha2} (the kernels above), then the official
// {is_g, alpha_g, is_u, alpha_u, is_d, alpha_d} (kernels_xpipe.cu: input_scale and input_scale * weight_scale_2 per projection).
#define KQ_QW_X_SCALARS 10  // (a macro too: host tools test for it)
enum { kQwXScalars = KQ_QW_X_SCALARS };

#ifdef __cplusplus
// STBL_QW_L2_ROLL (load.cu qw_x_switches): the streamed kernels that prefetch their own weight bytes into L2 a few stages ahead
// (kq_stream.cuh ks_pf_rows; the arithmetic is not touched): 1 the MXFP8 projections (kernels_mxpipe.cu), 2 the draft head's W4A16
// experts (kernels_w4pipe.cu), 4 the BF16 matrices (kernels_bfpipe.cu), 8 the shared expert's one launch (kernels_shpipe.cu).
// kq_l2_roll_d: the stages ahead (0: from L2's size, kq_stream.cuh ks_roll_d; the kernel probe sets it).
enum { kQwRollMx = 1, kQwRollW4 = 2, kQwRollBf = 4, kQwRollSh = 8 };
inline int kq_l2_roll = 0, kq_l2_roll_d = 0;

extern "C" {
#endif

// ---- routed experts (kernels_nvfp4.cu): ExpertOp::gemv's shape. nm matrices, matrix j at w[j] with nc[j] <= 8 columns x[j * 8 + c]
// -> y[j * 8 + c] (host arrays). The slot layout is the enum above: FC1 (rows 1280:
// gate then up, k 2560) has w at the slot's start; FC2 (rows 2560, k 640) at kQwSlotFc2, so its slot starts kQwSlotFc2 bytes
// before w; the companion scalars {a1_gs, alpha1, a2_gs, alpha2} at kQwSlotScalars. Per column: NVFP4 fast quantization of the
// input by the expert's a_gs (FC1 a1_gs, FC2 a2_gs), the block-scaled MMA (fp32 accumulation) times alpha; FC1's outputs fp32
// unrounded; FC2's per slice of 128 intermediate columns (5 slices) bf16(alpha2 * partial), the slices added in slice order in
// BF16 (one [2560] output per column).
void stbl_qw_nvfp4_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k,
                        cudaStream_t st);
// stbl_qw_nvfp4_gemv with flags (kQwX*): kQwXPre, each warp prefetches the first line of its weight rows and block scales before it
// waits for the kernel before it (weights only, the arithmetic unchanged); kQwXSwiglu (FC2 only), x[j * 8 + c] is the pair's FC1
// output row [2 * 640] (gate, then up) and the kernel takes the SwiGLU of stbl_qw_nvfp4_act2 (the same device function) in front of
// FC2's quantization: every output bit for bit act2 then stbl_qw_nvfp4_gemv on act2's rows.
void stbl_qw_nvfp4_gemv_x(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k,
                          int flags, cudaStream_t st);
// The experts' SwiGLU on cnt pairs' merged FC1 rows gu [cnt][2 inter] (gate, then up; fp32, alpha applied): mid [cnt][inter] =
// bf16(g * rcp.approx(1 + exp_fast(-g)) * u).
void stbl_qw_nvfp4_act2(float *mid, const float *gu, int cnt, int inter, cudaStream_t st);
// The draft head's experts (W4A16: the input stays BF16, the codes decoded to BF16 in the kernel, times weight_scale_2), same
// shape and slot layout as stbl_qw_nvfp4_gemv (the companion scalars hold weight_scale_2 only).
void stbl_qw_w4a16_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k,
                        cudaStream_t st);
// stbl_qw_w4a16_gemv with flags: kQwXPre as stbl_qw_nvfp4_gemv_x (kQwXSwiglu not taken).
void stbl_qw_w4a16_gemv_x(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k,
                          int flags, cudaStream_t st);
// The layer-wise prefill's routed experts (ExpertOp::batch): q rows src [q][width] (fp32 BF16 values) into the BF16 rows yi[q] of
// eo (device yi).
void stbl_qw_nvfp4_scatter(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st);

// ---- dense MXFP8 projections (kernels_mxfp8.cu): w E4M3 [rows][k], s E8M0 [rows][k / 32] (the checkpoint's layout and values);
// x [n][k] rows xs floats apart; y [n][rows] BF16 values.
// A16 (n <= 8: every decode, verify and short prefill position): the weights decoded to BF16, BF16 MMA with fp32 accumulation,
// N blocks of 128, K blocks of 64, K split in 4 parts whose fp32 partial sums (ws: [4][n][rows]) are added in part order 0 .. 3
// and rounded to BF16. pre (STBL_QW_PREREAD): each warp reads its first weight tile before it waits for the previous kernel (the
// same outputs).
void stbl_qw_mxfp8_a16(float *y, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int n, float *ws,
                       int pre, cudaStream_t st);
// A16 of nm <= 4 matrices that read the same x (one k) in one launch, the K split's parts added inside the kernel (STBL_QW_MERGE; no
// scratch): matrix j w[j], s[j] with rows[j] rows into y[j] [n][rows[j]] (host arrays), each output bit for bit stbl_qw_mxfp8_a16's.
// epi, a step of kq_dense.h on the outputs in the same launch (STBL_QW_FUSE), bit for bit the separate launch: kQwA16Plain none;
// kQwA16ActVllm / kQwA16ActHf (nm 2 of equal rows: the shared expert's gate, up): y[0] = stbl_qw_shared_act's mid in that form
// (QwRound::shared_act; y[1] unused); kQwA16Gate (nm 1, the shared expert's down): y[0] = stbl_qw_shared_gate's output with sg [n].
enum { kQwA16Plain = 0, kQwA16ActVllm = 1, kQwA16ActHf = 2, kQwA16Gate = 3 };
void stbl_qw_mxfp8_a16_multi(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x,
                             size_t xs, int k, int n, int epi, const float *sg, int pre, cudaStream_t st);
// W8A8 (a prefill pass of more than 8 positions): the activations quantized per 32 as mxfp8_rows (pow2_ceil scale, min_amax 0)
// into xq ([n][k] codes then [n][k / 32] scales), MXFP8 x MXFP8 with fp32 accumulation, no K split.
void stbl_qw_mxfp8_w8a8(float *y, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int n,
                        uint8_t *xq, cudaStream_t st);
// Bytes stbl_qw_mxfp8_w8a8's xq takes for n rows of k.
size_t stbl_qw_mxfp8_xq_bytes(int n, int k);

// ---- n-gram rows (kernels_ngq.cu): n positions' 16 rows (rows [n][16][90], device: 80 bytes of E2M1 codes then their 10 E4M3
// scales, a RowTable row and its companion) into e [n][2560] = bf16(fp32(e2m1 * fp32(e4m3)) * scale2).
void stbl_qw_ngram_nvfp4(float *e, const uint8_t *rows, float scale2, int n, cudaStream_t st);

// Unit tests only: nblk blocks of 16 values x quantized as the expert kernels quantize their input (global scale gs) into codes
// [nblk][8] and scales [nblk]; returns the build's e2m1 conversion: 1 the hardware instruction, 2 the software rounding, -1 an error
// (0: not built).
int stbl_qw_nvfp4_quant_test(uint8_t *codes, uint8_t *scales, const float *x, float gs, int nblk, cudaStream_t st);

// ---- a held layer's routed experts in one launch (kernels_xpipe.cu; STBL_QW_X_PIPE). A matrix as experts_nvfp4.cu holds it (its
// QwXRec, the same layout): w, nc <= 8 columns, their input rows x[c] and output rows y[c].
struct QwXMat {
    const void *w;
    int nc;
    const float *x[8];
    float *y[8];
};
// The layer's n1 FC1 matrices and their n2 FC2 matrices (fc2[i] the expert of fc1[i], its input rows fc1[i]'s output rows) in one
// launch, in the official arithmetic (kernels_xpipe.cu: modelopt's NVFP4 input quantization with the slot's official scalars, FP32
// accumulation, alpha = input_scale * weight_scale_2, one BF16 rounding per output; FC1's rows BF16, then bf16(bf16(silu(gate)) * up)):
// fc1[i].y the pair's FC1 output row [1280] (BF16 values), fc2[i].y its FC2 output row [2560] (BF16 values, before the routing weight).
// mode 1 the engine's sum-order variant, 2 .. 9 variant mode - 1 (stbl_qw_xpipe_vars). Returns 1 when it queued the layer, 0 when it
// declines (another layout, over 96 experts or pairs, an unaligned slot, a stream being captured): the caller then launches the
// matrices with stbl_qw_xpipe_mats (the same outputs). flags is not used; rules: kQwXOld* bits.
int stbl_qw_xpipe_flush(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int mode, int flags, int rules, cudaStream_t st);
// ExpertOp::gemv's shape (as stbl_qw_nvfp4_gemv_x: nm matrices of nc <= 8 columns, FC1 or FC2) in the units of the layer's launch and
// their arithmetic (mode and rules as stbl_qw_xpipe_flush): every output the same bits as that launch gives the same column. FC1: y
// the pair's FC1 row [1280]; FC2: x the pair's FC1 row with kQwXSwiglu, else its SwiGLU row [640] as stbl_qw_xpipe_act2 writes it.
// The matrices go in launches of at most 96 matrices and 96 columns. Returns 1 when it queued the call, 0 when it declines (another
// shape or flag, nc outside 1 .. 8, an unaligned slot or input row, a captured stream without its scratch yet): nothing queued.
int stbl_qw_xpipe_mats(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, int flags,
                       int mode, int rules, cudaStream_t st);
// The official FC1 tail on cnt pairs' FC1 rows gu [cnt][2 inter]: mid [cnt][inter] = bf16(bf16(silu(gate)) * up), the same function
// as the launches above (with kQwXOldTail use stbl_qw_nvfp4_act2).
void stbl_qw_xpipe_act2(float *mid, const float *gu, int cnt, int inter, cudaStream_t st);
// STBL_QW_X_TAB (load.cu): the order of the units in stbl_qw_xpipe_flush's and stbl_qw_xpipe_mats's launches from now on, 0 .. 9
// (kernels_xpipe.cu xp_tab_cfg; kQwXTabDef the default); every order gives the same bits. Prints the order the first time and at
// each change. Returns 0 (nothing changed) for another value.
constexpr int kQwXTabDef = 7;  // of orders 2, 5, 7 and 9 timed in the engine, the lowest experts' time per position
int stbl_qw_xpipe_set_tab(int tab);
// Unit tests and the kernel probe: variant var (0 .. stbl_qw_xpipe_vars() - 1) with ns stages (2 .. 4; 0 the derived choice), pre
// bytes of L2 prefetch a unit (-1 the default) and ctas CTAs (0: the resident grid). Returns 1000 ns + CTAs, 0 when it declines.
int stbl_qw_xpipe_test(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, cudaStream_t st);
// stbl_qw_w4a16_gemv's matrices and outputs (the same bits) with the weight rows streamed through shared memory in ns stages a warp
// (2 .. 4; else 4) (kernels_w4pipe.cu; STBL_QW_W4A16_PIPE). Returns 1 when it queued the call, 0 when it declines (another shape, a
// column count outside 1 .. 8, an unaligned slot): the caller then calls stbl_qw_w4a16_gemv_x.
int stbl_qw_w4a16_pipe(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, int ns,
                       cudaStream_t st);
// The same with rf (1: a waiting warp runs units whose inputs are ready; 0 not; -1 the engine's) and stat (null, or 4 counters the
// launch adds to: cycles warps waited, cycles warps ran, units run while waiting, warps).
int stbl_qw_xpipe_test2(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, int rf,
                        unsigned long long *stat, cudaStream_t st);
#ifdef XP_ABLATE
// The kernel probe only (a build with -DXP_ABLATE): stbl_qw_xpipe_test2 with one part taken away (abl: kernels_xpipe.cu kXpAbl*) and
// ns up to 6 for variant 0; the resident CTAs a SM for variant var with ns stages (0: does not fit).
int stbl_qw_xpipe_test3(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, int rf, int abl,
                        unsigned long long *stat, cudaStream_t st);
int stbl_qw_xpipe_occ(int var, int ns);
// The kernel probe only: one expert (slot) and its np <= 96 pairs (FC1 input rows x[p], 16-byte aligned; FC1 rows g[p] [1280]; FC2 rows
// y[p] [2560]) through FC1 (fc2 0) or FC1, its SwiGLU and FC2 (fc2 1): mode 0 the decode path's units (stbl_qw_xpipe_mats in matrices of
// 8 columns: the weights read once a matrix), mode 1 the prefill organization (kernels_xpipe.cu xp_unit_pf: each stage's weights once for
// up to 64 pairs, 16 a MMA on rows g and g + 8), ns stages (2 .. 4). The same outputs where the MMA's rows are independent. 0: declined.
int stbl_qw_xpipe_pftest(const void *slot, const float *const *x, float *const *g, float *const *y, int np, int fc2, int mode, int ns,
                         cudaStream_t st);
#endif
// The variants (at most max): 8-row MMA tiles a unit, weights on the MMA's M side (1) or N side (0), FC1's K parts. Returns their count.
int stbl_qw_xpipe_vars(int *rt, int *sw, int *sp, int max);

// ---- stbl_qw_mxfp8_a16_multi's shapes and epilogues in the official arithmetic, the weight rows streamed into shared memory
// (kernels_mxpipe.cu; STBL_QW_A16_PIPE): the inputs quantized to MXFP8 as modelopt does (kq_official.cuh), the block-scaled FP8 MMA,
// FP32 accumulation (4 K parts added in part order), one BF16 rounding. The same arguments (pre implied), ns stages a warp (2 .. 4;
// else from the shape); mode > 0 counts the call for the exit line, 0 (tests) does not. Returns 1 when it queued the call, 0 when it
// declines (k over 16384, an unaligned matrix): the caller then calls stbl_qw_mxfp8_a16_multi.
int stbl_qw_mxfp8_a16_pipe(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x, size_t xs,
                           int k, int n, int epi, const float *sg, int ns, int mode, cudaStream_t st);
// The same with the inputs already quantized (xq: codes [n][k], 4-byte aligned; xsc: scale bytes [n][k / 32]), as
// stbl_qw_mxfp8_quant_act writes them: the same outputs bit for bit.
int stbl_qw_mxfp8_a16_pipe_pq(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const uint8_t *xq,
                              const uint8_t *xsc, int k, int n, int epi, const float *sg, int ns, cudaStream_t st);
// n rows of k inputs (row stride xs floats) quantized to MXFP8 as stbl_qw_mxfp8_a16_pipe quantizes them, into xq / xsc. 0 if declined.
int stbl_qw_mxfp8_quant_act(const float *x, size_t xs, int k, int n, uint8_t *xq, uint8_t *xsc, cudaStream_t st);
// The MXFP8 projections in the official arithmetic at any row count n (kernels_mxpipe.cu): x (BF16 values in fp32, [n][xs]) quantized
// once to MXFP8 as modelopt does into scratch (stbl_qw_mxfp8_xq_bytes(n, k) bytes, 4-byte aligned), then nm <= 4 matrices of that k
// (rows % 8) read it: the block-scaled FP8 MMA, FP32 accumulation in min(4, k / 64) K parts added in part order, one BF16 rounding,
// the epilogue epi (kQwA16*; sg the gate inputs for kQwA16Gate). Every output depends on its own position's inputs and its row
// only: the same bits at any n and in any of the nm (16 positions a block on the MMA's M, rows g and g + 8). Returns 0 (nothing
// queued) for k % 64, more than 4 matrices, an unaligned matrix or scratch: under the official rules the caller has no other form.
int stbl_qw_mxfp8_w8a8_multi(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x, size_t xs,
                             int k, int n, int epi, const float *sg, uint8_t *scratch, cudaStream_t st);
// A layer's shared expert in one launch (kernels_shpipe.cu; STBL_QW_SH_PIPE): w / s [3] the MXFP8 gate_proj [I][D], up_proj [I][D],
// down_proj [D][I] (codes 16-byte aligned, scale bytes), wg the BF16 shared_expert_gate [D], x [n][xs] (n <= 8); out [n][D] =
// stbl_qw_mxfp8_w8a8_multi(gate, up) -> stbl_qw_shared_act (act kQwA16ActVllm / kQwA16ActHf: QwRound::shared_act) -> mid [n][I] ->
// stbl_qw_mxfp8_w8a8_multi(down) -> stbl_qw_shared_gate with sg [n] = the core's BF16 GEMV of wg (BF16 rounded), every output bit for
// bit. cls >= 0 counts the call for the exit line; cfg null: derived, else {L2 prefetch 0 / 1 down_proj / 2 all, CTAs a SM (> 0) or
// -CTAs in all}. Returns 0 (nothing queued) when it declines (shapes, alignment, a first call on a capturing stream), else 1.
int stbl_qw_shared_pipe(const uint8_t *const *w, const uint8_t *const *s, const void *wg, const float *x, size_t xs, int D, int I, int n,
                        int act, float *mid, float *sg, float *out, int cls, const int *cfg, cudaStream_t st);
// stbl_close with no model open (models/qwen4_exp/load.cu qw_pipes_idle): the per-stream scratch of the two pipes freed; each
// returns the streams' sets it freed.
__attribute__((visibility("hidden"))) int stbl_qw_xpipe_forget(void);
__attribute__((visibility("hidden"))) int stbl_qw_shpipe_forget(void);

// STBL_QW_DRAFT_SPECIAL (kernels_vspec.cu): rows ids [n] (ascending) of the draft head's MXFP6 copy q6 (all rows x k) times one
// FP8-quantized input xq [k] (stbl_gemv_mx6_v's arithmetic) into scratch [n], merged into a draft's pick: *out its id, vals its top
// two values (core/spec.cu's top2 of the draft). k % 512 == 0, xq 16-byte aligned.
void stbl_qw_dspec(int *out, float *vals, const void *q6, const float *xq, const int *ids, int n, int all, int k, float *scratch,
                   cudaStream_t st);

// ---- STBL_PF_FAST=4 (stbl/qw_pftc.cu, linked last; models/qwen4_exp/prefill_tc.cu): the layer-wise prefill's routed experts of the
// 4-bit checkpoint as BF16 GEMM operands, and QSA's attention of n positions a launch.
// A run's experts: item e's slot, its pairs q0[e] .. q0[e + 1] - 1 of the run's (at most 64 items).
#define KQ_QWTC_ITEMS 64
typedef struct {
    const uint8_t *slot[KQ_QWTC_ITEMS];
    int q0[KQ_QWTC_ITEMS + 1];
    int ne;
} QwTcItems;
// NVFP4 weights [rows][k] (codes [rows][k / 2], 8-byte aligned; scales [rows][k / 16]) as BF16 into d (16-byte aligned): exact.
void stbl_qwtc_nv_weights(uint16_t *d, const uint8_t *codes, const uint8_t *scales, int rows, int k, cudaStream_t st);
// Pair q's input row x + (xi ? xi[q] : q) ldx quantized as the official rule does with its expert's input_scale of projection proj (0
// gate, 1 up, 2 down), code times block scale as BF16 (exact) into d [q][k].
void stbl_qwtc_nv_inputs(uint16_t *d, const float *x, const int *xi, int ldx, int k, int q, const QwTcItems *t, int proj, cudaStream_t st);
// y [q][rows] times each pair's alpha (fc2 0: the gate's on the first half of the rows, the up's on the second; 1: the down's), to BF16.
void stbl_qwtc_nv_finish(float *y, int rows, int q, const QwTcItems *t, int fc2, cudaStream_t st);
// o [n][qh][256] of n positions over their selections sel [n][KQ_SEL_CAP] / nsel (ascending), as stbl_qw_qsa_attn's sdpa form on BF16
// caches but for the order of the additions.
void stbl_qwtc_qsa(float *o, const float *q, const float *gate, const void *kc, const void *vc, const int *sel, const int *nsel, int n, int qh,
                   cudaStream_t st);

#ifdef __cplusplus
}
#endif
