// Hy4-flash's vision tower (the checkpoint's vit.*): HYV4FlashVisionTransformer (modeling_hy_v4_flash.py 1086-1345, Transformers
// c2ec850). The tower is an object of its own, opened on the first image (a text-only run never reads or uploads it) and closed
// with every byte it allocated given back (stbl_hv_live counts what is open). Sizes from config.json's vision_config and the
// tensor headers; nothing written for this checkpoint's sizes but the forms the official module has (Conv2d patches, a learned
// position grid interpolated per image, pre-LayerNorm blocks without RoPE, RMSNorm + 2 x 2 Conv2d + GELU + 1 x 1 Conv2d merger,
// a newline vector after each merged row).
#pragma once
#include <stdint.h>

#include <cuda_runtime.h>

#include "models/qwen4_exp/vision.h"  // QvLinear and the Qwen tower's device steps (stbl_qv_*), reused as they are

// vision_config (attribute_map: attention_heads = num_attention_heads, layer_norm_eps = rms_norm_eps)
struct HvCfg {
    int depth = 0, dim = 0, heads = 0, hd = 0, inter = 0, in_ch = 0, patch = 0, merge = 0, out = 0, edge = 0;
    float eps = 0.f;
    int patch_k() const { return in_ch * patch * patch; }
};

struct HvBlock {
    const uint16_t *n1w = nullptr, *n1b = nullptr, *n2w = nullptr, *n2b = nullptr;
    QvLinear qkv, o, fc1, fc2;  // qkv: q_proj, k_proj, v_proj rows stacked (each output value the same sum as its own layer's)
};

// Switches (read at the open). STBL_HV_POS: the position grid's arithmetic (torch upsample_bilinear2d with scale_factor,
// align_corners False, fp32; which contractions nvcc made of its two expressions cannot be read from the source): bit 0 the
// source index scale (dst + 0.5) - 0.5 as one fused multiply-add; bits 1-2 the interpolation: 0 every product and sum rounded,
// 1 a x b + c x d as fma(a, b, c x d), 2 as fma(c, d, a x b), 3 the top row as 2 and the bottom row and the outer sum as 1 (the
// default 7 with bit 0: torch 2.14's NHWC kernel on sm_121, bit for bit on every grid measured); bit 3 off: a grid the same size as the table both ways is
// copied (the CUDA kernel's special case, UpSampleBilinear2d.cu), on: interpolated like the rest. STBL_HV_LN_FMA / _THREADS / _SWAP: the LayerNorm's (as the Qwen
// tower's STBL_QV_LN_*). STBL_HV_ATTN: stbl_qv_attention_tiled's mode (1: the fp32 online softmax by key tiles; 3, the default:
// FlashAttention-2's order and forms, bit for bit the official sdpa's on the blocks measured). STBL_HV_GEMM: the GEMMs (0:
// stbl_qv_linear; g >= 1 stbl_hv_linear, the same sums by 128 x 128 tiles, g M tiles a raster group; 1 the default: bit for bit 0 on
// the 10 test images, 2.1 / 3.9 x faster on the big / screenshot ones, faster than 8). STBL_HV_TIMES=1:
// each encode's stages timed (the stream synchronized after each) into one stderr line. STBL_HV_FATTN (3, the default: the kernel kept
// to two blocks an SM, 128 registers, with the full key tiles' softmax free of bounds checks: bit for bit 2 on the 10 test images, big
// 1.005 -> 0.988 s; 2 without that; 1 the compiler's choice, one block an SM; 0 stbl_qv_attention_tiled by STBL_HV_ATTN): the attention by stbl_hv_attention (mode 3's arithmetic per row, 128 queries a block,
// packed BF16 inputs). STBL_HV_FUSE (1, the default; with STBL_HV_GEMM >= 1): the GELUs folded into the GEMMs before them (kinds
// 3 / 4). Both bit for bit the default before them on the 10 test images; together big 2.79 -> 1.12 s, screenshot 0.276 -> 0.188 s.
// STBL_HV_ATTNX (off by default; with STBL_HV_FATTN >= 1) the attention by stbl_hv_attention_x's form (1 two warp groups a tile apart
// in phase, 2 q . k by chunk pairs outer, 3 both, 6 2 with q read from global memory each tile): each bit for bit the default, none
// faster (big +1.0 / -0.7 / +1.5 / +13.5 %). On by default, the three together bit for bit the defaults before them on the 10 test
// images, big 0.988 -> 0.881 s, screenshot 0.177 -> 0.148 s: STBL_HV_POSGPU=1 the position grid computed on the device
// (stbl_hv_pos_grid_add, the host grid's arithmetic) and added in place, with the table on the device from the open;
// STBL_HV_WSKEEP=1 encode's device buffers cut from one workspace the tower keeps (grown to the largest encode, given back by close);
// STBL_HV_PINOUT=1 the features copied out through a pinned host buffer the tower keeps. 0 each: the host grid, a call's own
// allocations, the copy into the caller's array.
struct HvSwitch {
    int pos = 7, ln_fma = 1, ln_threads = 128, ln_swap = 1, attn = 3, attn_pbf = 1, gemm = 1, times = 0, fattn = 3, fuse = 1;
    int attnx = 24, posgpu = 1, wskeep = 1, pinout = 1;
    int qkvpack = 1;  // STBL_HV_QKVPACK=1 (with STBL_HV_GEMM >= 1 and STBL_HV_FATTN >= 1): the q / k / v GEMM writes the attention's
                      // BF16 pack itself (stbl_hv_linear_pack: kind 1's values), no fp32 QKV and no packing pass
    // the defaults attnx 24 and qkvpack 1 (together bit for bit the defaults before them on the 10 test images, big 0.873 -> 0.786 s,
    // screenshot 0.147 -> 0.134 s) fall back to 0 where they do not apply (a head dim not 16 k - 8; STBL_HV_GEMM=0 or STBL_HV_FATTN=0)
    int abf = 1;  // STBL_HV_ABF=1 (with STBL_HV_QKVPACK=1, STBL_HV_ATTNX=24 and STBL_HV_FUSE=1): the blocks' activations kept as BF16 bits
                  // between the kernels (the stream, the LayerNorms' outputs, the attention's, fc1's GELU), every one a BF16 value
                  // already, so the same operands and the same bits as 0 (fp32 of those values) with half the bytes written and read;
                  // the GEMMs read them by the BF16 fetch. Falls back to 0 where it does not apply
};

struct HvTower {
    HvCfg c;
    const uint16_t *patch_w = nullptr, *patch_b = nullptr;  // Conv2d [dim][in_ch patch patch], bias [dim]
    const uint16_t *pos_host = nullptr;                     // position_embedding rows 1 .. edge^2 on the host [edge^2][dim]
    HvBlock *blk = nullptr;
    const float *rms_w = nullptr;                           // patch_merger.before_rms (BF16 values in fp32) [dim]
    QvLinear conv, proj;                                    // proj_conv [4 dim][dim 2 2] as [4 dim][dim x 4], proj_out [out][4 dim]
    const uint16_t *newline = nullptr;                      // image_newline [out] (device)
    HvSwitch sw;
    void *owned = nullptr;
    const uint16_t *pos_dev = nullptr;                      // STBL_HV_POSGPU: pos_host's rows on the device
};

extern "C" {
// The position grid of one image of h x w patches: fp32 [h w][dim] (rows raster) from the table [edge^2][dim] BF16, mode as
// STBL_HV_POS. Host only (the tests call it on the official table).
void stbl_hv_pos_table(const uint16_t *table, int edge, int dim, int h, int w, int mode, float *out);
// The merger's plan of an encode (host only, the tests): rows [nm][merge^2] (the patch rows of each merged block, (kh, kw)
// order), src [tokens] (each output token's merged block, -1 the newline), nm_tokens {nm, tokens}. 0, or -1 (a bad grid).
int stbl_hv_plan(const int *grid, int images, int merge, int *rows, int *src, int *nm_tokens);
// open: null with err when the directory has no vision tower or a tensor is off; close gives back everything open took.
HvTower *stbl_hv_open(const char *dir, char *err, int errlen);
void stbl_hv_close(HvTower *t);
// encode: patches BF16 [n][in_ch patch patch] (the processor's pixel_values in BF16, raster order per image), grid
// [images][3] (t, h, w in patches; t 1); out BF16 [sum of (h / 2)(w / 2 + 1)][out]. dump (optional): BF16 [n][dim] after the
// patch Conv2d, after the position grid, after each block; then out once more. 0, or -1 with err.
int stbl_hv_encode(HvTower *t, const uint16_t *patches, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen);
// One block / the merger alone (the block-local checks): x BF16 [n][dim] in, y BF16 [n][dim] / out as encode's.
int stbl_hv_block(HvTower *t, int i, const uint16_t *x, const int *grid, int images, uint16_t *y, char *err, int errlen);
int stbl_hv_merger(HvTower *t, const uint16_t *x, const int *grid, int images, uint16_t *out, char *err, int errlen);
// What a tower of dir takes, without opening it (the load's reservation for images): out[0] the bytes stbl_hv_open keeps (the
// weights on the device as it uploads them, the position table on the host: this machine's memory is one pool), out[1] the most
// one encode of at most patches patches in all takes, one image or several (device workspace plus host temporaries, every count
// at its largest: images one merged block wide reach it), under the switches the environment gives a tower opened now. 0, or -1.
int stbl_hv_need_bytes(const char *dir, long patches, long long *out, char *err, int errlen);
// The last encode's workspace: out2[0] its device allocations (checked equal to the plan inside encode), out2[1] its host temporaries.
void stbl_hv_last_ws(const HvTower *t, long long *out2);
// The towers' ledger: device bytes, host bytes, towers open, live cudaMalloc blocks, streams (all 0 after every close).
void stbl_hv_live(long long *out5);
// kernels_hvision.cu
void stbl_hv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int fma, int threads,
                       int swap, cudaStream_t st);
void stbl_hv_pos_add(float *h, const uint16_t *pos, size_t count, cudaStream_t st);
void stbl_hv_im2col(float *m, const float *x, const int *rows, int nm, int dim, int merge, cudaStream_t st);
// stbl_qv_linear's BF16 path (kinds 0 .. 2, l->wd and l->bias given) by 128 x 128 tiles: its output bit for bit; group >= 1 the raster
void stbl_hv_linear(float *y, const QvLinear *l, const float *x, const float *res, int n, int kind, int group, cudaStream_t st);
// kinds 3 / 4: kind 1 / 0, then stbl_qv_gelu's erf GELU (stbl_qv_gelu(.., 1, 0, ..)) on the value.
// stbl_qv_attention_tiled mode 3's output (pbf 1) bit for bit: pack (stbl_hv_attn_pack_count BF16 values) the packed q, k, v
size_t stbl_hv_attn_pack_count(int n, int heads, int hd);
// minb 2: the instance kept to two blocks an SM (__launch_bounds__(256, 2)); 3 that with the full tiles' own softmax; else the compiler's choice
void stbl_hv_attention(float *o, uint16_t *pack, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int minb, cudaStream_t st);
void stbl_hv_newline(uint16_t *out, const float *o, const uint16_t *nl, const int *src, int tokens, int dim, cudaStream_t st);
// stbl_hv_attention with minb 3's bits by hv_attn_x<kC, form> (STBL_HV_ATTNX: form 1, 2, 3, 6, 8 or 24), or by that kernel itself (form
// 0); + 32: pack holds q, k, v already (qkv unused)
void stbl_hv_attention_x(float *o, uint16_t *pack, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int form, cudaStream_t st);
// the q / k / v GEMM (l: rows 3 heads hd) with kind 1's values written as BF16 into pack [3][heads][n][16 ceil(hd / 16)] (the dims past hd
// left as they are: zero them once)
void stbl_hv_linear_pack(uint16_t *pack, const QvLinear *l, const float *x, int n, int heads, int hd, int group, cudaStream_t st);
// h [hh ww][dim] += one image's position grid (stbl_hv_pos_table's values in mode, rh / rw its (float)(1 / scale)), BF16 as encode's
void stbl_hv_pos_grid_add(float *h, const uint16_t *table, int edge, int dim, int hh, int ww, float rh, float rw, int mode, cudaStream_t st);
// STBL_HV_ABF's forms, every array BF16 bits: stbl_hv_layernorm on x [n][dim] into y; the tiled GEMM on xb [n][k] with kind 2 (yb the
// residual stream, in place), 3 (yb the GELU's values) or 5 (yb the pack, as stbl_hv_linear_pack); stbl_hv_attention_x form 24 on a
// pack the GEMM wrote, into ob [n][heads hd]
void stbl_hv_layernorm_b(uint16_t *y, const uint16_t *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int fma, int threads,
                         int swap, cudaStream_t st);
void stbl_hv_linear_b(uint16_t *yb, const QvLinear *l, const uint16_t *xb, int n, int kind, int heads, int hd, int group, cudaStream_t st);
void stbl_hv_attention_xb(uint16_t *ob, const uint16_t *pack, const int *cu, int segs, int n, int heads, int hd, cudaStream_t st);
}
