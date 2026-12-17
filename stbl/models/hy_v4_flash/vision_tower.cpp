// Hy4-flash's vision tower as an object of its own (vision.h): config.json's vision_config and vit.* read from the checkpoint
// directory by a StDir of its own (nothing of the engine's model is touched), every weight uploaded as stored (BF16), then the
// forward of HYV4FlashVisionTransformer.forward (modeling_hy_v4_flash.py 1308-1345) step by step:
//   patch embedding  Conv2d(in_ch, dim, patch, patch) as a GEMM over a patch's (c, y, x) values: bf16(bf16(acc) + bias) (torch adds
//                    a convolution's bias after it: the Qwen tower's kind 0)
//   positions        interpolate_pos_encoding (1107-1126): rows 1 .. edge^2 of position_embedding as an edge x edge grid, fp32,
//                    bilinear, align_corners False, scale_factor ((h + 0.1) / edge, (w + 0.1) / edge); .to(BF16); + the embedding
//   blocks           x + o_proj(sdpa(q, k, v)) and x + fc2(gelu(fc1(LN2(x)))) (1243-1274): LayerNorm (eps rms_norm_eps), the
//                    linear layers bf16(acc + bias), the residual a BF16 add (kind 2), non-causal attention within each image, no RoPE;
//                    GELU erf (hidden_act "gelu")
//   merger           before_rms (HYV4FlashRMSNorm: stbl_hy_rms_norm), the image as h x w (raster), proj_conv 2 x 2 stride 2 as a GEMM
//                    (kind 0), GELU erf, proj_out 1 x 1 (kind 0), the newline vector after each merged row (961-983)
// Every allocation goes through the tower's ledger (stbl_hv_live): open's are given back by close, encode's before it returns.
// A host compile unit (stbl/Makefile HY_VISION_LAST).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "safetensors.h"
#include "../../kernels.h"  // stbl/kernels.h (not this directory's kernels.h): stbl_hy_rms_norm
#include "models/hy_v4_flash/vision.h"

namespace {

std::atomic<long long> g_dev{0}, g_host{0}, g_open{0}, g_blocks{0}, g_streams{0};

struct HvOwned {
    StDir f;
    std::vector<std::pair<void *, size_t>> dev;
    std::vector<HvBlock> blk;
    std::vector<uint16_t> pos;  // position_embedding rows 1 .. edge^2 (host)
    cudaStream_t st = nullptr;
    long long ws_dev = 0, ws_host = 0;  // the last encode's device workspace (its own allocations) and host temporaries
    std::vector<std::pair<void *, size_t>> arena;  // STBL_HV_WSKEEP: the kept workspace (one block, grown to the largest encode)
    void *pin = nullptr;                           // STBL_HV_PINOUT: the pinned host buffer of the copy out
    size_t pin_cap = 0;
};

void hv_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision tower: ") + what + ": " + cudaGetErrorString(e));
}

void *hv_dev(std::vector<std::pair<void *, size_t>> &own, size_t bytes) {
    void *d = nullptr;
    hv_ck(cudaMalloc(&d, bytes), "cudaMalloc");
    own.push_back({d, bytes});
    g_dev += (long long)bytes;
    g_blocks++;
    return d;
}

void hv_free(std::vector<std::pair<void *, size_t>> &own) {
    for (auto &p : own) {
        cudaFree(p.first);
        g_dev -= (long long)p.second;
        g_blocks--;
    }
    own.clear();
}

void *hv_up(HvOwned &o, const void *src, size_t bytes) {
    void *d = hv_dev(o.dev, bytes);
    hv_ck(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "upload");
    return d;
}

const StTensor &hv_need(const StDir &f, const std::string &name, uint64_t bytes) {
    const StTensor *t = f.tensor(name);
    if (!t) throw std::runtime_error("vision tower: no tensor " + name);
    if (t->type != DT_BF16 || t->nbytes != bytes) throw std::runtime_error("vision tower: " + name + " is not BF16 of " + std::to_string(bytes / 2));
    return *t;
}

const uint16_t *hv_bf16_up(HvOwned &o, const std::string &name, size_t count) {
    const StTensor &t = hv_need(o.f, name, (uint64_t)count * 2);
    return (const uint16_t *)hv_up(o, o.f.data(t), t.nbytes);
}

// a linear layer (or a convolution as one) from one or more stored [rows_i][k] weights stacked, with their biases
QvLinear hv_stack(HvOwned &o, const std::vector<std::string> &names, int rows_each, int k) {
    QvLinear l;
    l.rows = rows_each * (int)names.size(), l.k = k;
    std::vector<uint16_t> w((size_t)l.rows * k), b((size_t)l.rows);
    for (size_t i = 0; i < names.size(); i++) {
        const StTensor &tw = hv_need(o.f, names[i] + ".weight", (uint64_t)rows_each * k * 2);
        const StTensor &tb = hv_need(o.f, names[i] + ".bias", (uint64_t)rows_each * 2);
        memcpy(w.data() + i * (size_t)rows_each * k, o.f.data(tw), tw.nbytes);
        memcpy(b.data() + i * (size_t)rows_each, o.f.data(tb), tb.nbytes);
    }
    l.wd = (const uint16_t *)hv_up(o, w.data(), w.size() * 2);
    l.bias = (const uint16_t *)hv_up(o, b.data(), b.size() * 2);
    return l;
}

int hv_env_int(const char *name, int def) {
    const char *e = getenv(name);
    return e && e[0] ? atoi(e) : def;
}

void hv_put_err(char *err, int len, const std::string &s) {
    if (err && len > 0) snprintf(err, (size_t)len, "%s", s.c_str());
}

float hv_bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// fp32 products and sums each rounded once, whatever the host compiler would contract (GCC fuses a b + c by default)
float hv_mul_rn(float a, float b) {
    volatile float r = a * b;
    return r;
}
float hv_add_rn(float a, float b) {
    volatile float r = a + b;
    return r;
}

// per encode: the images' segments, merged blocks and output tokens
struct HvPlanT {
    int n = 0, nm = 0, tokens = 0;
    std::vector<int> cu{0}, rows, src;  // cu_seqlens; im2col rows [nm][merge^2]; output token -> merged row or -1 (newline)
};

HvPlanT hv_plan(const HvCfg &c, const int *grid, int images) {
    HvPlanT p;
    const int mg = c.merge;
    for (int i = 0; i < images; i++) {
        const int T = grid[3 * i], H = grid[3 * i + 1], W = grid[3 * i + 2];
        if (T != 1 || H < mg || W < mg || H % mg || W % mg) throw std::runtime_error("vision tower: grid " + std::to_string(i) + " is not one frame of whole merge blocks");
        const int base = p.n, mbase = p.nm;
        for (int r = 0; r < H / mg; r++) {
            for (int q = 0; q < W / mg; q++) {
                for (int kh = 0; kh < mg; kh++)
                    for (int kw = 0; kw < mg; kw++) p.rows.push_back(base + (r * mg + kh) * W + q * mg + kw);
                p.src.push_back(mbase + r * (W / mg) + q);
            }
            p.src.push_back(-1);
        }
        p.n += H * W, p.nm += (H / mg) * (W / mg);
        p.cu.push_back(p.n);
    }
    p.tokens = (int)p.src.size();
    if (p.n <= 0 || p.n > 65535L * 16) throw std::runtime_error("vision tower: " + std::to_string(p.n) + " patches in one encode");
    return p;
}

// the buffers of one call: its own cudaMalloc blocks (given back before it returns), or, with base (STBL_HV_WSKEEP), pieces cut in
// order from the tower's kept workspace, each rounded up to 256 B (the plan rounds the same); used: the bytes the call took
struct HvBufs {
    std::vector<std::pair<void *, size_t>> own;
    char *base = nullptr;
    size_t cap = 0, off = 0;
    long long used = 0;
    void *get(size_t bytes) {
        if (!base) {
            used += (long long)bytes;
            return hv_dev(own, bytes);
        }
        const size_t b = (bytes + 255) / 256 * 256;
        if (off + b > cap) throw std::runtime_error("vision tower: the kept workspace is smaller than the encode's plan");
        void *p = base + off;
        off += b, used += (long long)b;
        return p;
    }
    float *f(size_t count) { return (float *)get(count * 4); }
    ~HvBufs() { hv_free(own); }
};

// a GEMM by the switch: stbl_qv_linear (0) or its tiled form
void hv_lin(const HvTower *t, float *y, const QvLinear *l, const float *x, const float *res, int n, int kind, cudaStream_t st) {
    if (t->sw.gemm) stbl_hv_linear(y, l, x, res, n, kind, t->sw.gemm, st);
    else stbl_qv_linear(y, l, x, res, n, kind, nullptr, st);
}

// HB (STBL_HV_ABF): the stream as BF16 bits in place of H, and XN, A, F1 holding BF16 bits
void hv_block_fwd(const HvTower *t, const HvBlock &b, float *H, uint16_t *HB, float *XN, float *QKV, float *A, float *F1, uint16_t *PK, const int *dcu,
                  int segs, int n, cudaStream_t st) {
    const HvCfg &c = t->c;
    const HvSwitch &s = t->sw;
    if (HB) {
        uint16_t *xb = (uint16_t *)XN, *ab = (uint16_t *)A, *fb = (uint16_t *)F1;
        stbl_hv_layernorm_b(xb, HB, b.n1w, b.n1b, n, c.dim, c.eps, s.ln_fma, s.ln_threads, s.ln_swap, st);
        stbl_hv_linear_b(PK, &b.qkv, xb, n, 5, c.heads, c.hd, s.gemm, st);
        stbl_hv_attention_xb(ab, PK, dcu, segs, n, c.heads, c.hd, st);
        stbl_hv_linear_b(HB, &b.o, ab, n, 2, c.heads, c.hd, s.gemm, st);
        stbl_hv_layernorm_b(xb, HB, b.n2w, b.n2b, n, c.dim, c.eps, s.ln_fma, s.ln_threads, s.ln_swap, st);
        stbl_hv_linear_b(fb, &b.fc1, xb, n, 3, c.heads, c.hd, s.gemm, st);
        stbl_hv_linear_b(HB, &b.fc2, fb, n, 2, c.heads, c.hd, s.gemm, st);
        return;
    }
    stbl_hv_layernorm(XN, H, b.n1w, b.n1b, n, c.dim, c.eps, s.ln_fma, s.ln_threads, s.ln_swap, st);
    if (s.qkvpack) stbl_hv_linear_pack(PK, &b.qkv, XN, n, c.heads, c.hd, s.gemm, st);
    else hv_lin(t, QKV, &b.qkv, XN, nullptr, n, 1, st);
    if (s.qkvpack) stbl_hv_attention_x(A, PK, nullptr, dcu, segs, n, c.heads, c.hd, s.attnx | 32, st);  // the GEMM above packed them
    else if (s.attnx) stbl_hv_attention_x(A, PK, QKV, dcu, segs, n, c.heads, c.hd, s.attnx, st);
    else if (s.fattn) stbl_hv_attention(A, PK, QKV, dcu, segs, n, c.heads, c.hd, s.fattn, st);
    else stbl_qv_attention_tiled(A, QKV, dcu, segs, n, c.heads, c.hd, s.attn_pbf, s.attn, st);
    hv_lin(t, H, &b.o, A, H, n, 2, st);
    stbl_hv_layernorm(XN, H, b.n2w, b.n2b, n, c.dim, c.eps, s.ln_fma, s.ln_threads, s.ln_swap, st);
    if (s.fuse) {
        hv_lin(t, F1, &b.fc1, XN, nullptr, n, 3, st);
    } else {
        hv_lin(t, F1, &b.fc1, XN, nullptr, n, 1, st);
        stbl_qv_gelu(F1, (size_t)n * c.inter, 1, 0, st);
    }
    hv_lin(t, H, &b.fc2, F1, H, n, 2, st);
}

// H [n][dim] -> out BF16 [tokens][out] on the host
void hv_merger_fwd(const HvTower *t, const HvPlanT &p, float *H, HvBufs &B, uint16_t *out, cudaStream_t st) {
    const HvCfg &c = t->c;
    const int md = c.dim * c.merge * c.merge;
    float *XN = B.f((size_t)p.n * c.dim), *M = B.f((size_t)p.nm * md), *M2 = B.f((size_t)p.nm * md), *O = B.f((size_t)p.nm * c.out);
    int *drows = (int *)B.get(p.rows.size() * 4), *dsrc = (int *)B.get(p.src.size() * 4);
    uint16_t *ob = (uint16_t *)B.get((size_t)p.tokens * c.out * 2);
    hv_ck(cudaMemcpyAsync(drows, p.rows.data(), p.rows.size() * 4, cudaMemcpyHostToDevice, st), "copy");
    hv_ck(cudaMemcpyAsync(dsrc, p.src.data(), p.src.size() * 4, cudaMemcpyHostToDevice, st), "copy");
    stbl_hy_rms_norm(XN, c.dim, H, c.dim, t->rms_w, p.n, c.dim, c.eps, st);
    stbl_hv_im2col(M, XN, drows, p.nm, c.dim, c.merge, st);
    if (t->sw.fuse) {
        hv_lin(t, M2, &t->conv, M, nullptr, p.nm, 4, st);
    } else {
        hv_lin(t, M2, &t->conv, M, nullptr, p.nm, 0, st);
        stbl_qv_gelu(M2, (size_t)p.nm * md, 1, 0, st);
    }
    hv_lin(t, O, &t->proj, M2, nullptr, p.nm, 0, st);
    stbl_hv_newline(ob, O, t->newline, dsrc, p.tokens, c.out, st);
    const size_t ob_bytes = (size_t)p.tokens * c.out * 2;
    HvOwned *own = (HvOwned *)t->owned;
    if (t->sw.pinout && own->pin_cap < ob_bytes) {  // the pinned buffer grown to this encode's features (given back by close)
        hv_ck(cudaStreamSynchronize(st), "merger");
        if (own->pin) {
            cudaFreeHost(own->pin);
            g_host -= (long long)own->pin_cap, g_blocks--;
            own->pin = nullptr, own->pin_cap = 0;
        }
        hv_ck(cudaMallocHost(&own->pin, ob_bytes), "cudaMallocHost");
        own->pin_cap = ob_bytes;
        g_host += (long long)ob_bytes, g_blocks++;
    }
    hv_ck(cudaMemcpyAsync(t->sw.pinout ? own->pin : out, ob, ob_bytes, cudaMemcpyDeviceToHost, st), "out");
    hv_ck(cudaStreamSynchronize(st), "merger");
    hv_ck(cudaGetLastError(), "merger");
    if (t->sw.pinout) memcpy(out, own->pin, ob_bytes);
}

float *hv_in_bf16(HvBufs &B, const uint16_t *x, size_t count, cudaStream_t st) {
    uint16_t *d = (uint16_t *)B.get(count * 2);
    hv_ck(cudaMemcpyAsync(d, x, count * 2, cudaMemcpyHostToDevice, st), "copy");
    float *f = B.f(count);
    stbl_qv_bf16_in(f, d, count, st);
    return f;
}

void hv_out_bf16(HvBufs &B, uint16_t *dst, const float *src, size_t count, cudaStream_t st) {
    uint16_t *d = (uint16_t *)hv_dev(B.own, count * 2);
    stbl_qv_bf16_out(d, src, count, st);
    hv_ck(cudaMemcpyAsync(dst, d, count * 2, cudaMemcpyDeviceToHost, st), "copy");
    hv_ck(cudaStreamSynchronize(st), "copy");
}

// config.json's vision_config into c, with the checks the kernels need (stbl_hv_open, stbl_hv_need_bytes)
void hv_read_cfg(const char *dir, HvCfg &c) {
    CkptMeta g;
    g.add_json(std::string(dir) + "/config.json", "vision_config", "v.");
    if (!g.kv.count("v.num_hidden_layers")) throw std::runtime_error("vision tower: config.json has no vision_config");
    c.depth = (int)g.u32("v.num_hidden_layers"), c.dim = (int)g.u32("v.hidden_size"), c.heads = (int)g.u32("v.num_attention_heads");
    c.inter = (int)g.u32("v.intermediate_size"), c.in_ch = (int)g.u32("v.num_channels"), c.patch = (int)g.u32("v.patch_size");
    c.merge = (int)g.u32("v.spatial_merge_size"), c.out = (int)g.u32("v.out_hidden_size"), c.eps = g.f32("v.rms_norm_eps");
    c.edge = (int)g.u32("v.max_image_size") / c.patch, c.hd = c.dim / c.heads;
    if (g.strs("v.hidden_act").empty() || g.strs("v.hidden_act")[0] != "gelu") throw std::runtime_error("vision tower: hidden_act is not gelu");
    if (g.strs("v.interpolate_mode").empty() || g.strs("v.interpolate_mode")[0] != "bilinear")
        throw std::runtime_error("vision tower: interpolate_mode is not bilinear");
    if (g.kv.count("v.temporal_patch_size") && g.u32("v.temporal_patch_size") != 1) throw std::runtime_error("vision tower: temporal_patch_size is not 1");
    if (c.dim % c.heads || c.hd % 4 || c.hd > 96 || c.dim % 16 || c.out % 8 || c.inter % 16 || c.merge < 1)
        throw std::runtime_error("vision tower: sizes this tower is not written for");
}

// the switches from the environment, checked against c (stbl_hv_open, stbl_hv_need_bytes: the workspace depends on them)
void hv_switches(HvSwitch &s, const HvCfg &c) {
    const HvSwitch d;
    s.pos = hv_env_int("STBL_HV_POS", d.pos), s.ln_fma = hv_env_int("STBL_HV_LN_FMA", d.ln_fma);
    s.ln_threads = hv_env_int("STBL_HV_LN_THREADS", d.ln_threads), s.ln_swap = hv_env_int("STBL_HV_LN_SWAP", d.ln_swap);
    s.attn = hv_env_int("STBL_HV_ATTN", d.attn), s.attn_pbf = hv_env_int("STBL_HV_ATTN_PBF", d.attn_pbf);
    s.gemm = hv_env_int("STBL_HV_GEMM", d.gemm), s.times = hv_env_int("STBL_HV_TIMES", d.times);
    s.fattn = hv_env_int("STBL_HV_FATTN", d.fattn), s.fuse = hv_env_int("STBL_HV_FUSE", d.fuse);
    if (s.gemm < 0 || s.gemm > 64) throw std::runtime_error("vision tower: STBL_HV_GEMM 0-64");
    if (s.fattn < 0 || s.fattn > 3 || s.fuse < 0 || s.fuse > 1 || (s.fuse && !s.gemm && hv_env_int("STBL_HV_FUSE", -1) == 1)) throw std::runtime_error("vision tower: STBL_HV_FATTN 0-3, STBL_HV_FUSE 0-1 (with STBL_HV_GEMM >= 1)");
    if (s.fuse && !s.gemm) s.fuse = 0;  // the default fuse with STBL_HV_GEMM=0: the separate GELU (kinds 3 / 4 are the tiled GEMM's)
    if (s.fattn && hv_env_int("STBL_HV_FATTN", -1) < 1 && (c.hd % 8 || (c.hd + 15) / 16 < 4 || (c.hd + 15) / 16 > 5)) s.fattn = 0;  // a head dim it does not take: mode 3
    if (s.fattn && (c.hd % 8 || (c.hd + 15) / 16 < 4 || (c.hd + 15) / 16 > 5)) throw std::runtime_error("vision tower: STBL_HV_FATTN takes head dims 49-80 (8 | hd)");
    if (s.pos < 0 || s.pos > 15 || s.attn < 1 || s.attn > 4) throw std::runtime_error("vision tower: STBL_HV_POS 0-15, STBL_HV_ATTN 1-4");
    s.attnx = hv_env_int("STBL_HV_ATTNX", d.attnx), s.posgpu = hv_env_int("STBL_HV_POSGPU", d.posgpu);
    if (hv_env_int("STBL_HV_ATTNX", -1) < 0 && (!s.fattn || ((s.attnx & 8) && c.hd != 16 * ((c.hd + 15) / 16) - 8))) s.attnx = 0;  // the default where it does not apply
    s.wskeep = hv_env_int("STBL_HV_WSKEEP", d.wskeep), s.pinout = hv_env_int("STBL_HV_PINOUT", d.pinout);
    if ((s.attnx != 0 && s.attnx != 1 && s.attnx != 2 && s.attnx != 3 && s.attnx != 6 && s.attnx != 8 && s.attnx != 24) || (s.attnx && !s.fattn))
        throw std::runtime_error("vision tower: STBL_HV_ATTNX 0, 1, 2, 3, 6, 8 or 24 (with STBL_HV_FATTN >= 1)");
    if (s.posgpu < 0 || s.posgpu > 1 || s.wskeep < 0 || s.wskeep > 1 || s.pinout < 0 || s.pinout > 1)
        throw std::runtime_error("vision tower: STBL_HV_POSGPU, STBL_HV_WSKEEP, STBL_HV_PINOUT 0-1");
    s.qkvpack = hv_env_int("STBL_HV_QKVPACK", d.qkvpack);
    if (hv_env_int("STBL_HV_QKVPACK", -1) < 0 && (!s.gemm || !s.fattn)) s.qkvpack = 0;  // the default where it does not apply
    if (s.qkvpack < 0 || s.qkvpack > 1 || (s.qkvpack && (!s.gemm || !s.fattn)))
        throw std::runtime_error("vision tower: STBL_HV_QKVPACK 0-1 (with STBL_HV_GEMM >= 1 and STBL_HV_FATTN >= 1)");
    if ((s.attnx == 8 || s.attnx == 24) && c.hd != 16 * ((c.hd + 15) / 16) - 8)
        throw std::runtime_error("vision tower: STBL_HV_ATTNX 8 / 24 take a head dim of 16 k - 8");
    s.abf = hv_env_int("STBL_HV_ABF", d.abf);
    const bool abf_ok = s.qkvpack && s.attnx == 24 && s.fuse;
    if (hv_env_int("STBL_HV_ABF", -1) < 0 && !abf_ok) s.abf = 0;  // the default where it does not apply
    if (s.abf < 0 || s.abf > 1 || (s.abf && !abf_ok))
        throw std::runtime_error("vision tower: STBL_HV_ABF 0-1 (with STBL_HV_QKVPACK=1, STBL_HV_ATTNX=24 and STBL_HV_FUSE=1)");
}

// What one encode of images (grid [images][3]) allocates: dev the device bytes (HvBufs, in encode's order; each rounded up to 256 B
// with STBL_HV_WSKEEP, as HvBufs cuts them), host the host temporaries (the grid's fp32 rows of the largest image and the BF16 rows of
// all, none with STBL_HV_POSGPU; the pinned buffer of the features with STBL_HV_PINOUT). stbl_hv_encode records what it allocated
// (stbl_hv_last_ws) and checks it against this (any difference throws: the plan cannot drift from the code).
void hv_ws_plan(const HvCfg &c, const HvSwitch &s, const HvPlanT &p, const int *grid, int images, long long &dev, long long &host) {
    const long long N = p.n, pk = c.patch_k(), md = (long long)c.dim * c.merge * c.merge;
    long long maxhw = 0;
    for (int i = 0; i < images; i++) maxhw = std::max(maxhw, (long long)grid[3 * i + 1] * grid[3 * i + 2]);
    host = (s.posgpu ? 0 : maxhw * c.dim * 4 + N * c.dim * 2) + (s.pinout ? (long long)p.tokens * c.out * 2 : 0);
    dev = 0;
    auto add = [&](long long b) { dev += s.wskeep ? (b + 255) / 256 * 256 : b; };
    add(N * pk * 2), add(N * pk * 4);  // the patches: BF16 in, fp32
    if (!s.posgpu) add(N * c.dim * 2);  // the position rows
    add((long long)p.cu.size() * 4);   // the segments
    const long long ab = s.abf ? 2 : 4;  // XN, A, F1: BF16 bits with STBL_HV_ABF
    add(N * c.dim * 4), add(N * c.dim * ab);  // H, XN
    if (!s.qkvpack) add(N * 3 * c.dim * 4);  // QKV (none when the GEMM writes the pack)
    add(N * c.dim * ab), add(N * c.inter * ab);  // A, F1
    if (s.abf) add(N * c.dim * 2);  // HB: the stream through the blocks
    if (s.fattn) add((long long)stbl_hv_attn_pack_count(p.n, c.heads, c.hd) * 2);
    add(N * c.dim * 4), add((long long)p.nm * md * 4), add((long long)p.nm * md * 4), add((long long)p.nm * c.out * 4);  // the merger: XN, M, M2, O
    add((long long)p.rows.size() * 4), add((long long)p.src.size() * 4), add((long long)p.tokens * c.out * 2);  // rows, src, out
}

}  // namespace

extern "C" void stbl_hv_pos_table(const uint16_t *table, int edge, int dim, int h, int w, int mode, float *out) {
    // torch upsample_bilinear2d (UpSample.cuh area_pixel_compute_scale / _source_index, UpSampleBilinear2d.cu): with a scale
    // factor the step is (float)(1.0 / scale) and the size floor(edge x scale) (= h, w here); source index scale (d + 0.5) - 0.5,
    // negative to 0; i0 = (int)src, i1 = i0 + (i0 < edge - 1), l1 = src - i0, l0 = 1 - l1;
    // value = l0h (l0w v00 + l1w v01) + l1h (l0w v10 + l1w v11)
    const double sh = ((double)h + 0.1) / (double)edge, sw = ((double)w + 0.1) / (double)edge;
    const float rh = (float)(1.0 / sh), rw = (float)(1.0 / sw);
    const int lerp = (mode >> 1) & 3;
    if (h == edge && w == edge && !(mode & 8)) {  // the CUDA kernel's special case: same size both ways, a copy (scale ignored)
        for (size_t i = 0; i < (size_t)h * w * dim; i++) out[i] = hv_bf2f(table[i]);
        return;
    }
    auto src = [&](float r, int d) {
        const float x = (mode & 1) ? fmaf(r, hv_add_rn((float)d, 0.5f), -0.5f) : hv_add_rn(hv_mul_rn(r, hv_add_rn((float)d, 0.5f)), -0.5f);
        return x < 0.f ? 0.f : x;
    };
    auto two = [&](float a, float b, float c, float d, int m) {  // a b + c d
        if (m == 1) return fmaf(a, b, hv_mul_rn(c, d));
        if (m == 2) return fmaf(c, d, hv_mul_rn(a, b));
        return hv_add_rn(hv_mul_rn(a, b), hv_mul_rn(c, d));
    };
    const int mt = lerp == 3 ? 2 : lerp, mb = lerp == 3 ? 1 : lerp;  // the top row's form; the bottom row's and the outer sum's
    auto val = [&](int r, int q, int k) { return hv_bf2f(table[((size_t)r * edge + q) * dim + k]); };
    for (int y = 0; y < h; y++) {
        const float hy = src(rh, y);
        const int y0 = (int)hy, y1 = y0 + (y0 < edge - 1 ? 1 : 0);
        const float l1h = hv_add_rn(hy, -(float)y0), l0h = hv_add_rn(1.f, -l1h);
        for (int x = 0; x < w; x++) {
            const float wx = src(rw, x);
            const int x0 = (int)wx, x1 = x0 + (x0 < edge - 1 ? 1 : 0);
            const float l1w = hv_add_rn(wx, -(float)x0), l0w = hv_add_rn(1.f, -l1w);
            float *o = out + ((size_t)y * w + x) * dim;
            for (int k = 0; k < dim; k++) {
                const float top = two(l0w, val(y0, x0, k), l1w, val(y0, x1, k), mt), bot = two(l0w, val(y1, x0, k), l1w, val(y1, x1, k), mb);
                o[k] = two(l0h, top, l1h, bot, mb);
            }
        }
    }
}

extern "C" int stbl_hv_plan(const int *grid, int images, int merge, int *rows, int *src, int *nm_tokens) {
    try {
        HvCfg c;
        c.merge = merge;
        const HvPlanT p = hv_plan(c, grid, images);
        if (rows) std::copy(p.rows.begin(), p.rows.end(), rows);
        if (src) std::copy(p.src.begin(), p.src.end(), src);
        nm_tokens[0] = p.nm, nm_tokens[1] = p.tokens;
    } catch (const std::exception &) {
        return -1;
    }
    return 0;
}

extern "C" HvTower *stbl_hv_open(const char *dir, char *err, int errlen) {
    std::unique_ptr<HvTower> t(new HvTower);
    std::unique_ptr<HvOwned> o(new HvOwned);
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const long long b0 = g_blocks.load(), d0 = g_dev.load();
        HvCfg &c = t->c;
        hv_read_cfg(dir, c);
        std::string e;
        if (!o->f.open(dir, e)) throw std::runtime_error("vision tower: " + e);
        const auto t1 = std::chrono::steady_clock::now();
        const int pk = c.patch_k(), md = c.dim * c.merge * c.merge;
        t->patch_w = hv_bf16_up(*o, "vit.embeddings.patch_embedding.weight", (size_t)c.dim * pk);
        t->patch_b = hv_bf16_up(*o, "vit.embeddings.patch_embedding.bias", c.dim);
        const size_t np = (size_t)c.edge * c.edge;
        const StTensor &pt = hv_need(o->f, "vit.embeddings.position_embedding.weight", (np + 1) * c.dim * 2);
        o->pos.resize(np * c.dim);  // row 0 is the class token the tower does not use (1110-1112)
        memcpy(o->pos.data(), o->f.data(pt) + (size_t)c.dim * 2, o->pos.size() * 2);
        g_host += (long long)o->pos.size() * 2;
        t->pos_host = o->pos.data();
        o->blk.resize(c.depth);
        for (int i = 0; i < c.depth; i++) {
            const std::string b = "vit.layers." + std::to_string(i) + ".";
            HvBlock &k = o->blk[i];
            k.n1w = hv_bf16_up(*o, b + "input_layernorm.weight", c.dim), k.n1b = hv_bf16_up(*o, b + "input_layernorm.bias", c.dim);
            k.n2w = hv_bf16_up(*o, b + "post_attention_layernorm.weight", c.dim), k.n2b = hv_bf16_up(*o, b + "post_attention_layernorm.bias", c.dim);
            k.qkv = hv_stack(*o, {b + "self_attn.q_proj", b + "self_attn.k_proj", b + "self_attn.v_proj"}, c.dim, c.dim);
            k.o = hv_stack(*o, {b + "self_attn.o_proj"}, c.dim, c.dim);
            k.fc1 = hv_stack(*o, {b + "mlp.dense_h_to_4h"}, c.inter, c.dim), k.fc2 = hv_stack(*o, {b + "mlp.dense_4h_to_h"}, c.dim, c.inter);
        }
        t->blk = o->blk.data();
        {
            const StTensor &rw = hv_need(o->f, "vit.perceive.norm.weight", (uint64_t)c.dim * 2);
            std::vector<float> wf(c.dim);
            for (int i = 0; i < c.dim; i++) wf[i] = hv_bf2f(((const uint16_t *)o->f.data(rw))[i]);
            t->rms_w = (const float *)hv_up(*o, wf.data(), wf.size() * 4);
        }
        t->conv = hv_stack(*o, {"vit.perceive.proj.0"}, md, md);       // [4 dim][dim][2][2] = [4 dim][dim x 4]
        t->proj = hv_stack(*o, {"vit.perceive.proj.2"}, c.out, md);    // [out][4 dim][1][1]
        t->newline = hv_bf16_up(*o, "vit.perceive.image_newline", c.out);
        const auto t2 = std::chrono::steady_clock::now();
        HvSwitch &s = t->sw;
        hv_switches(s, c);
        if (s.posgpu) t->pos_dev = (const uint16_t *)hv_up(*o, o->pos.data(), o->pos.size() * 2);
        hv_ck(cudaStreamCreateWithFlags(&o->st, cudaStreamNonBlocking), "stream");
        g_streams++;
        fprintf(stderr, "stbl: vision tower: %d blocks of %d (%d heads), patch %d, grid %d, merge %d -> %d, eps %g; pos %d ln_fma %d ln_threads %d ln_swap %d attn %d\n",
                c.depth, c.dim, c.heads, c.patch, c.edge, c.merge, c.out, c.eps, s.pos, s.ln_fma, s.ln_threads, s.ln_swap, s.attn);
        fprintf(stderr, "stbl: vision tower: gemm %d fattn %d fuse %d times %d\n", s.gemm, s.fattn, s.fuse, s.times);
        if (s.attnx || s.posgpu || s.wskeep || s.pinout)
            fprintf(stderr, "stbl: vision tower: attnx %d posgpu %d wskeep %d pinout %d qkvpack %d abf %d\n", s.attnx, s.posgpu, s.wskeep, s.pinout, s.qkvpack, s.abf);
        if (s.times) {  // where the open's time goes (the tower is opened on the first image, with the engine already running)
            const auto t3 = std::chrono::steady_clock::now();
            auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            fprintf(stderr, "stbl: vision tower open ms: config and maps %.2f, weights %.2f (%lld blocks, %lld B), the rest %.2f\n", ms(t0, t1), ms(t1, t2),
                    g_blocks.load() - b0, g_dev.load() - d0, ms(t2, t3));
        }
    } catch (const std::exception &x) {
        hv_put_err(err, errlen, x.what());
        hv_free(o->dev);
        g_host -= (long long)o->pos.size() * 2;
        return nullptr;
    }
    t->owned = o.release();
    g_open++;
    return t.release();
}

extern "C" void stbl_hv_close(HvTower *t) {
    if (!t) return;
    HvOwned *o = (HvOwned *)t->owned;
    if (o) {
        if (o->st) {
            cudaStreamDestroy(o->st);
            g_streams--;
        }
        hv_free(o->arena);
        if (o->pin) {
            cudaFreeHost(o->pin);
            g_host -= (long long)o->pin_cap, g_blocks--;
        }
        hv_free(o->dev);
        g_host -= (long long)o->pos.size() * 2;
        delete o;  // the StDir's maps and descriptors with it
    }
    delete t;
    g_open--;
}

extern "C" void stbl_hv_live(long long *out5) {
    out5[0] = g_dev.load(), out5[1] = g_host.load(), out5[2] = g_open.load(), out5[3] = g_blocks.load(), out5[4] = g_streams.load();
}

extern "C" int stbl_hv_encode(HvTower *t, const uint16_t *patches, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen) {
    try {
        HvOwned *o = (HvOwned *)t->owned;
        const HvCfg &c = t->c;
        const cudaStream_t st = o->st;
        double tm[6] = {0, 0, 0, 0, 0, 0};
        auto mark = [&](int i, std::chrono::steady_clock::time_point &t0) {
            if (!t->sw.times) return;
            hv_ck(cudaStreamSynchronize(st), "times");
            const auto t1 = std::chrono::steady_clock::now();
            tm[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            t0 = t1;
        };
        auto t0 = std::chrono::steady_clock::now();
        const HvPlanT p = hv_plan(c, grid, images);
        const int N = p.n, pk = c.patch_k();
        long long plan_dev = 0, plan_host = 0;
        hv_ws_plan(c, t->sw, p, grid, images, plan_dev, plan_host);
        // the position grid of every image (host fp32, BF16 once: .to(embeddings.dtype)); STBL_HV_POSGPU: on the device below
        std::vector<uint16_t> posb(t->sw.posgpu ? 0 : (size_t)N * c.dim);
        if (!t->sw.posgpu) {
            std::vector<float> pf;
            size_t at = 0;
            for (int i = 0; i < images; i++) {
                const int H = grid[3 * i + 1], W = grid[3 * i + 2];
                pf.resize((size_t)H * W * c.dim);
                stbl_hv_pos_table(t->pos_host, c.edge, c.dim, H, W, t->sw.pos, pf.data());
                for (float v : pf) {
                    uint32_t u;
                    memcpy(&u, &v, 4);
                    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even (no NaN in the table)
                    posb[at++] = (uint16_t)(u >> 16);
                }
            }
        }
        mark(0, t0);
        HvBufs B;
        if (t->sw.wskeep) {  // the kept workspace, grown to this encode's plan when smaller (the old one given back first)
            if (o->arena.empty() || (long long)o->arena[0].second < plan_dev) {
                hv_ck(cudaStreamSynchronize(st), "workspace");
                hv_free(o->arena);
                hv_dev(o->arena, (size_t)plan_dev);
            }
            B.base = (char *)o->arena[0].first, B.cap = o->arena[0].second;
        }
        float *X0 = hv_in_bf16(B, patches, (size_t)N * pk, st);
        uint16_t *dpos = nullptr;
        if (!t->sw.posgpu) {
            dpos = (uint16_t *)B.get(posb.size() * 2);
            hv_ck(cudaMemcpyAsync(dpos, posb.data(), posb.size() * 2, cudaMemcpyHostToDevice, st), "copy");
        }
        int *dcu = (int *)B.get(p.cu.size() * 4);
        hv_ck(cudaMemcpyAsync(dcu, p.cu.data(), p.cu.size() * 4, cudaMemcpyHostToDevice, st), "copy");
        const size_t ab = t->sw.abf ? 2 : 4;  // XN, A, F1: BF16 bits with STBL_HV_ABF (hv_ws_plan's order)
        float *H = B.f((size_t)N * c.dim), *XN = (float *)B.get((size_t)N * c.dim * ab);
        float *QKV = t->sw.qkvpack ? nullptr : B.f((size_t)N * 3 * c.dim), *A = (float *)B.get((size_t)N * c.dim * ab);
        float *F1 = (float *)B.get((size_t)N * c.inter * ab);
        uint16_t *HB = t->sw.abf ? (uint16_t *)B.get((size_t)N * c.dim * 2) : nullptr;
        uint16_t *PK = t->sw.fattn ? (uint16_t *)B.get(stbl_hv_attn_pack_count(N, c.heads, c.hd) * 2) : nullptr;
        if (t->sw.qkvpack)  // the dims past hd: zero once (the GEMM writes only the first hd of each row)
            hv_ck(cudaMemsetAsync(PK, 0, stbl_hv_attn_pack_count(N, c.heads, c.hd) * 2, st), "memset");
        mark(1, t0);
        size_t at = 0;
        auto rec = [&](const float *src) {
            if (!dump) return;
            hv_out_bf16(B, dump + at, src, (size_t)N * c.dim, st);
            at += (size_t)N * c.dim;
        };
        {
            QvLinear pl;
            pl.rows = c.dim, pl.k = pk, pl.wd = t->patch_w, pl.bias = t->patch_b;
            hv_lin(t, H, &pl, X0, nullptr, N, 0, st);  // stbl_qv_patch's linear
        }
        rec(H);
        if (t->sw.posgpu) {
            size_t row = 0;
            for (int i = 0; i < images; i++) {  // stbl_hv_pos_table's scales, the same expressions
                const int Hh = grid[3 * i + 1], Ww = grid[3 * i + 2];
                const double sh = ((double)Hh + 0.1) / (double)c.edge, sw = ((double)Ww + 0.1) / (double)c.edge;
                stbl_hv_pos_grid_add(H + row * c.dim, t->pos_dev, c.edge, c.dim, Hh, Ww, (float)(1.0 / sh), (float)(1.0 / sw), t->sw.pos, st);
                row += (size_t)Hh * Ww;
            }
        } else {
            stbl_hv_pos_add(H, dpos, (size_t)N * c.dim, st);
        }
        rec(H);
        mark(2, t0);
        if (HB) stbl_qv_bf16_out(HB, H, (size_t)N * c.dim, st);  // the stream's BF16 values as their bits
        for (int i = 0; i < c.depth; i++) {
            hv_block_fwd(t, t->blk[i], H, HB, XN, QKV, A, F1, PK, dcu, (int)p.cu.size() - 1, N, st);
            if (HB && dump) {
                hv_ck(cudaMemcpyAsync(dump + at, HB, (size_t)N * c.dim * 2, cudaMemcpyDeviceToHost, st), "copy");
                hv_ck(cudaStreamSynchronize(st), "copy");
                at += (size_t)N * c.dim;
            } else if (!HB) {
                rec(H);
            }
        }
        if (HB) stbl_qv_bf16_in(H, HB, (size_t)N * c.dim, st);
        mark(3, t0);
        hv_merger_fwd(t, p, H, B, out, st);
        o->ws_dev = B.used, o->ws_host = plan_host;  // (the dump's copies, the tests' own, are not taken through B.get)
        if (o->ws_dev != plan_dev)
            throw std::runtime_error("vision tower: the encode allocated " + std::to_string(o->ws_dev) + " B, its plan " + std::to_string(plan_dev));
        if (dump) memcpy(dump + at, out, (size_t)p.tokens * c.out * 2);
        mark(4, t0);
        if (t->sw.times)
            fprintf(stderr, "stbl: vision tower times ms: %d patches; plan and host grid %.2f, buffers and copies %.2f, patch and positions %.2f, "
                    "%d blocks %.2f, merger and the copy out %.2f\n", N, tm[0], tm[1], tm[2], c.depth, tm[3], tm[4]);
    } catch (const std::exception &x) {
        hv_put_err(err, errlen, x.what());
        return -1;
    }
    return 0;
}

extern "C" int stbl_hv_block(HvTower *t, int i, const uint16_t *x, const int *grid, int images, uint16_t *y, char *err, int errlen) {
    try {
        HvOwned *o = (HvOwned *)t->owned;
        const HvCfg &c = t->c;
        if (i < 0 || i >= c.depth) throw std::runtime_error("vision tower: block " + std::to_string(i));
        const HvPlanT p = hv_plan(c, grid, images);
        HvBufs B;
        float *H = hv_in_bf16(B, x, (size_t)p.n * c.dim, o->st);
        int *dcu = (int *)hv_dev(B.own, p.cu.size() * 4);
        hv_ck(cudaMemcpyAsync(dcu, p.cu.data(), p.cu.size() * 4, cudaMemcpyHostToDevice, o->st), "copy");
        float *XN = B.f((size_t)p.n * c.dim), *QKV = B.f((size_t)p.n * 3 * c.dim), *A = B.f((size_t)p.n * c.dim), *F1 = B.f((size_t)p.n * c.inter);
        uint16_t *PK = t->sw.fattn ? (uint16_t *)hv_dev(B.own, stbl_hv_attn_pack_count(p.n, c.heads, c.hd) * 2) : nullptr;
        if (t->sw.qkvpack) hv_ck(cudaMemsetAsync(PK, 0, stbl_hv_attn_pack_count(p.n, c.heads, c.hd) * 2, o->st), "memset");
        uint16_t *HB = t->sw.abf ? (uint16_t *)hv_dev(B.own, (size_t)p.n * c.dim * 2) : nullptr;  // STBL_HV_ABF: x's bits as they are
        if (HB) hv_ck(cudaMemcpyAsync(HB, x, (size_t)p.n * c.dim * 2, cudaMemcpyHostToDevice, o->st), "copy");
        hv_block_fwd(t, t->blk[i], H, HB, XN, QKV, A, F1, PK, dcu, (int)p.cu.size() - 1, p.n, o->st);
        if (HB) {
            hv_ck(cudaMemcpyAsync(y, HB, (size_t)p.n * c.dim * 2, cudaMemcpyDeviceToHost, o->st), "copy");
            hv_ck(cudaStreamSynchronize(o->st), "copy");
        } else {
            hv_out_bf16(B, y, H, (size_t)p.n * c.dim, o->st);
        }
    } catch (const std::exception &x) {
        hv_put_err(err, errlen, x.what());
        return -1;
    }
    return 0;
}

extern "C" int stbl_hv_merger(HvTower *t, const uint16_t *x, const int *grid, int images, uint16_t *out, char *err, int errlen) {
    try {
        HvOwned *o = (HvOwned *)t->owned;
        const HvPlanT p = hv_plan(t->c, grid, images);
        HvBufs B;
        float *H = hv_in_bf16(B, x, (size_t)p.n * t->c.dim, o->st);
        hv_merger_fwd(t, p, H, B, out, o->st);
    } catch (const std::exception &x) {
        hv_put_err(err, errlen, x.what());
        return -1;
    }
    return 0;
}

extern "C" int stbl_hv_need_bytes(const char *dir, long patches, long long *out, char *err, int errlen) {
    try {
        HvCfg c;
        hv_read_cfg(dir, c);
        HvSwitch s;
        hv_switches(s, c);
        const long long dim = c.dim, pk = c.patch_k(), md = dim * c.merge * c.merge;
        const long long per = 4 * dim * 2 + (3 * dim * dim + 3 * dim) * 2 + (dim * dim + dim) * 2 + ((long long)c.inter * dim + c.inter) * 2 +
                              (dim * c.inter + dim) * 2;  // a block as stbl_hv_open uploads it (BF16 as stored, q / k / v stacked)
        out[0] = (dim * pk + dim) * 2 + c.depth * per + dim * 4 + (md * md + md) * 2 + ((long long)c.out * md + c.out) * 2 + (long long)c.out * 2 +
                 (long long)c.edge * c.edge * dim * 2 * (s.posgpu ? 2 : 1);  // + the merger's RMSNorm weight in fp32, its convolutions, the newline,
                                                                              // the host position table (and its device copy: STBL_HV_POSGPU)
        // an upper bound for any one encode of at most patches patches in all, however many images it has: every count at its
        // largest (the merged blocks rounded up; a newline token for each merged row, and a row holds at least one merged block, so at
        // most one a block; a segment for each image, and an image holds at least one merged block, so at most one a block; the fp32
        // grid of all patches); images of one merged block's width each reach it
        const long mg2 = (long)c.merge * c.merge;
        if (patches < mg2) throw std::runtime_error("vision tower: " + std::to_string(patches) + " patches make no image");
        HvPlanT p;
        p.n = (int)patches, p.nm = (int)((patches + mg2 - 1) / mg2), p.tokens = 2 * p.nm;
        p.cu.assign((size_t)p.nm + 1, 0);
        p.rows.resize((size_t)p.nm * mg2), p.src.resize((size_t)p.tokens);
        const int grid[3] = {1, 1, (int)patches};
        long long dev = 0, host = 0;
        hv_ws_plan(c, s, p, grid, 1, dev, host);
        out[1] = dev + host;
        return 0;
    } catch (const std::exception &x) {
        hv_put_err(err, errlen, x.what());
        return -1;
    }
}

extern "C" void stbl_hv_last_ws(const HvTower *t, long long *out2) {
    const HvOwned *o = t ? (const HvOwned *)t->owned : nullptr;
    out2[0] = o ? o->ws_dev : -1, out2[1] = o ? o->ws_host : -1;
}
