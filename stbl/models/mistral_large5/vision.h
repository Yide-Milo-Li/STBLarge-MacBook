// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// Follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project),
// Apache License 2.0: the Pixtral vision encoder's arithmetic as MistralLarge5ForConditionalGeneration serves it, rewritten in CUDA
// for this engine; this file is distributed under AGPL-3.0 with the rest of the repository.
// NemoChonk-Nano's vision tower (params.json vision_encoder; the checkpoint's vision_encoder.*, pre_mm_projector_norm,
// patch_merger.merging_layer, vision_language_adapter.w_in / w_out, BF16 as stored): the fork's
// PixtralForConditionalGeneration._process_image_input (vllm/model_executor/models/pixtral.py): VisionTransformer (patch_conv as a
// linear map of each 14 x 14 patch's (channel, py, px) values, ln_pre, 30 TransformerBlocks with the 2-D RoPE), then
// pre_mm_projector_norm (the text config's rms_norm_eps: ML5/nvidia/model.py MistralLarge5ForConditionalGeneration.__init__),
// PatchMerger (2 x 2 blocks, channel-major as F.unfold), VisionLanguageAdapter (w_in, GELU tanh, w_out; no biases).
// As the fork runs it (compilation off, custom ops on): BF16 between ops, fp32 inside an op, an op's output rounded once:
//   RMSNorm      vllm_c rms_norm: bf16(x r w), r = rsqrtf(sum x^2 / D + eps) (fp32 products, one rounding)
//   linear       F.linear (cuBLAS): fp32 sums of the BF16 products, rounded to BF16 (no biases anywhere)
//   RoPE         _apply_rotary_emb_vit_complex: q / k pairs (2p, 2p + 1) times the fp32 complex freqs_cis, back to BF16
//   attention    TORCH_SDPA per image (--mm-encoder-attn-backend TORCH_SDPA in the recipe's serve): softmax(q k^T / sqrt(128)) v
//   residual     h = bf16(x + r)
//   SiluAndMul   vllm_c: bf16(bf16(silu(gate)) up), silu = x / (1 + expf(-x)) in fp32
//   GELU tanh    torch's: bf16(0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))) in fp32
// The steps (kernels_vision.cu): a tiled BF16 tensor-core GEMM (models/inkling2/kernels_vision.cu iv_gemm, itself the GLM tower's
// kg_gemm_tiled: its arithmetic copied, larger tiles through a cp.async pipeline) with this tower's epilogues (the RoPE into the attention's pack, SiluAndMul, the residual add, the GELU), a
// FlashAttention-2-form attention for head dim 128 (this file's own: the GLM / Hy4 towers' kernels take head dims up to 80), the
// RMSNorm, the patches' and the merger's gathers. Opened on the first image (a text-only run never reads it), closed with
// everything it allocated given back.
#pragma once
#include <stdint.h>

#include <cuda_runtime.h>

#include "models/qwen4_exp/vision.h"  // the sequence's image set (stbl_qv_mm_*: vision_mm.cpp)

struct MvTower;

extern "C" {
// ---- kernels_vision.cu (every activation BF16 bits; st the stream)
// pixels BF16 [3][H][W] -> x [P][kc] (P = (H / patch) (W / patch) in raster order; a row the patch's (channel, py, px) values as
// pack_image_patches lays them out, zeros from 3 patch^2 to kc).
void stbl_mv_patches(uint16_t *x, const uint16_t *pixels, int H, int W, int patch, int kc, cudaStream_t st);
// y [n][dim] = vllm_c rms_norm of x [n][dim] with weight w (BF16) and eps.
void stbl_mv_rmsnorm(uint16_t *y, const uint16_t *x, const uint16_t *w, int n, int dim, float eps, cudaStream_t st);
// The GEMM of xb [n][k] by w [rows][k] (BF16, k % 8 == 0, rows % 16 == 0), the fp32 sum over k in chunks of 16 in order, then by
// kind:
//   kMvBits   y = bf16(acc)
//   kMvRes    y (the stream, in place) = bf16(y + bf16(acc))
//   kMvGelu   y = bf16(GELU tanh of bf16(acc))
//   kMvSwiglu w's rows are gate and up interleaved by 8 (rows 16 i .. 16 i + 7 gate rows 8 i .., the next 8 up rows 8 i ..):
//             y [n][rows / 2] = bf16(bf16(silu(bf16(acc_gate))) bf16(acc_up))
//   kMvQkv    rows [q | k | v] of heads x hd: v = bf16(acc); q and k rotated pairwise by the 2-D RoPE (pair p of a head at the
//             patch's (row, col) = rc[m]: cos / sin from cs [side][hd / 2][2] at row for p < hd / 4, at col after), into the
//             attention's pack y [3][heads][n][hd]
enum { kMvBits = 0, kMvRes = 1, kMvGelu = 2, kMvSwiglu = 3, kMvQkv = 4 };
void stbl_mv_linear(int kind, uint16_t *y, const uint16_t *xb, const uint16_t *w, int rows, int k, int n, const int *rc, const float *cs,
                    int heads, int hd, cudaStream_t st);
// Non-causal attention over one image's n rows (head dim 128): o [n][heads 128] (BF16 bits) from the pack [3][heads][n][128].
void stbl_mv_attention(uint16_t *o, const uint16_t *pack, int n, int heads, cudaStream_t st);
// The patch merger's input: x [hp][wp][dim] (the patch grid, raster) -> y [(hp / m) (wp / m)][dim m^2], block (by, bx)'s row
// channel-major: y[d m^2 + ky m + kx] = x[(m by + ky) wp + m bx + kx][d] (_merge_patches_by_index / F.unfold's order).
void stbl_mv_merge(uint16_t *y, const uint16_t *x, int hp, int wp, int dim, int m, cudaStream_t st);

// ---- vision_tower.cpp
// Opens the tower of the checkpoint directory dir (params.json's vision_encoder and norm_eps; the tensors above uploaded): null with
// err when it has none or a tensor is off.
MvTower *stbl_mv_open(const char *dir, char *err, int errlen);
// Frees every byte the tower holds (null: nothing).
void stbl_mv_close(MvTower *t);
// pixels BF16 bits [3][H][W] of one image (H, W positive multiples of patch x merge = 28, at most image_size = 1540) -> out BF16
// [(H / 28) (W / 28)][text dim] in raster order of the merged grid. dump (tests, optional): BF16 rows of every stage in this order
// (P = (H / 14) (W / 14) patches, T = P / 4 tokens): patch_conv [P][dim], ln_pre [P][dim], layer 0 .. depth - 1 [P][dim],
// pre_mm_projector_norm [P][dim], patch_merger [T][dim], w_in + GELU [T][text dim], out [T][text dim]. 0, or -1 with err.
int stbl_mv_encode(MvTower *t, const uint16_t *pixels, int H, int W, uint16_t *out, uint16_t *dump, char *err, int errlen);
// Bytes for dir's tower: out[0] its weights on the device, out[1] the device workspace of one encode of `tokens` merged tokens
// (what stbl_mv_encode allocates for any image of that many tokens), out[2] that encode's host tables, out[3] the dump's BF16
// values of that encode. 0, or -1 with err.
int stbl_mv_need_bytes(const char *dir, long tokens, long long *out, char *err, int errlen);
// The last encode's device workspace in bytes (tests check stbl_mv_need_bytes against it).
long long stbl_mv_last_ws(const MvTower *t);
// The towers' ledger, every tower of the process: out[0] device bytes held (weights, tables, workspaces), out[1] live cudaMalloc
// blocks, out[2] live streams, out[3] towers open. All 0 once every tower is closed and no encode runs.
void stbl_mv_live(long long *out);
// Tests: the attention against a plain fp32 reference on random BF16 q, k, v of n rows and `heads` heads (seed): out[0] the largest
// |difference| in units of 1e-6, out[1] the kernel's microseconds. 0, or -1 with err.
int stbl_mv_attn_check(int n, int heads, uint32_t seed, long long *out, char *err, int errlen);

// ---- the language model's side (vision_tower.cpp; the image set is models/qwen4_exp/vision_mm.cpp's)
// e [n][dim] fp32 rows holding the token embeddings of slots slot0 .. slot0 + n - 1 (one copy, the draft head's rows): the rows of
// image tokens replaced by their features (stbl_qv_mm_embed through a three-copy scratch of the model's own). Nothing without a set.
void stbl_ml5_img_rows(const void *m, float *e, int slot0, int n, int dim, cudaStream_t st);
// The model's close: its image set (stbl_qv_mm_forget) and stbl_ml5_img_rows' scratch given back.
void stbl_ml5_img_forget(const void *m);
}
