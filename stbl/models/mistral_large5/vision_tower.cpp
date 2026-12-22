// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// Follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project),
// Apache License 2.0: PixtralForConditionalGeneration._process_image_input with the VisionTransformer, PatchMerger and
// VisionLanguageAdapter of vllm/model_executor/models/pixtral.py, as MistralLarge5ForConditionalGeneration (ML5/nvidia/model.py)
// configures them, rewritten for this engine; this file is distributed under AGPL-3.0 with the rest of the repository.
// NemoChonk-Nano's vision tower as an object of its own (vision.h): params.json's vision_encoder record and the checkpoint's vision
// tensors read by a StDir of its own (nothing of the engine's model is touched; the mappings closed once the weights are up), BF16
// weights uploaded as stored (wq / wk / wv stacked into one matrix, w1 / w3 interleaved by 8 rows: row for row the same products;
// patch_conv's [dim][3][14][14] as [dim][588] with zero columns to 592), then per image, every step on BF16 rows:
//   x = patch_conv(patches); x = ln_pre(x)                                    VisionTransformer.forward_packed
//   30 x: h = x + wo(attn(rope(wqkv(attention_norm(x))))); x = h + w2(silu(w1 f) w3 f), f = ffn_norm(h)
//   y = pre_mm_projector_norm(x) (eps: params.json norm_eps, the text config's rms_norm_eps the fork sets)
//   y = merging_layer(the 2 x 2 blocks of y, channel-major)                   PatchMerger
//   out = w_out(GELU tanh(w_in(y)))                                           VisionLanguageAdapter (approximate "tanh")
// The 2-D RoPE's table as the fork's precompute_freqs_cis_2d builds it on the CPU (fp32 frequencies 1 / theta^(2 i / 128), angle
// pos x freq in fp32, cos / sin of the fp32 angle), indexed by each patch's (row, col). One encode's buffers are one allocation; the
// tower's own ledger (stbl_mv_live) counts every block it holds. Also the language model's side of the draft head's image rows
// (stbl_ml5_img_rows). A host compile unit.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/mistral_large5/vision.h"
#include "safetensors.h"

namespace {

struct MvCfg {
    int depth = 0, dim = 0, heads = 0, hd = 0, inter = 0, patch = 0, merge = 0, image = 0, out = 0, kc = 0;
    float eps = 1e-5f, eps_pre = 0.f;  // the encoder's RMSNorms (1e-5 in pixtral.py); pre_mm_projector_norm's (the text norm_eps)
    double theta = 0;
    int side() const { return image / patch; }     // patches a side at most (the freqs_cis table's)
    int cell() const { return patch * merge; }     // pixels a side of one merged token
};

std::atomic<long long> g_bytes{0}, g_blocks{0}, g_streams{0}, g_towers{0};

void mv_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision tower: ") + what + ": " + cudaGetErrorString(e));
}

void *mv_alloc(size_t bytes) {
    void *d = nullptr;
    mv_ck(cudaMalloc(&d, bytes), "cudaMalloc");
    g_bytes += (long long)bytes, g_blocks++;
    return d;
}
void mv_release(void *d, size_t bytes) {
    if (!d) return;
    cudaFree(d);
    g_bytes -= (long long)bytes, g_blocks--;
}

void put_err(char *err, int len, const std::string &s) {
    if (err && len > 0) snprintf(err, (size_t)len, "%s", s.c_str());
}

// params.json: vision_encoder (VisionEncoderArgs' names) and the text model's dim / norm_eps, with the checks the steps need
void mv_cfg(const char *dir, MvCfg &c) {
    CkptMeta g;
    const std::string pj = std::string(dir) + "/params.json";
    g.add_json(pj, "vision_encoder", "v.");
    if (!g.kv.count("v.hidden_size")) throw std::runtime_error("vision tower: params.json has no vision_encoder");
    g.add_json(pj, "", "t.");
    auto u = [&](const std::string &k) {
        if (!g.kv.count(k)) throw std::runtime_error("vision tower: params.json has no " + k.substr(2));
        return (int)g.u32(k);
    };
    auto flag = [&](const std::string &k) { return g.kv.count(k) && !g.strs(k).empty() && g.strs(k)[0] == "1"; };  // JSON true is "1"
    c.dim = u("v.hidden_size"), c.depth = u("v.num_hidden_layers"), c.heads = u("v.num_attention_heads");
    c.inter = u("v.intermediate_size"), c.patch = u("v.patch_size"), c.image = u("v.image_size");
    c.merge = g.kv.count("v.spatial_merge_size") ? u("v.spatial_merge_size") : 1;
    c.theta = g.kv.count("v.rope_theta") ? (double)g.f32("v.rope_theta") : 10000.0;
    c.out = u("t.dim");
    c.eps_pre = g.kv.count("t.norm_eps") ? g.f32("t.norm_eps") : 1e-5f;
    c.hd = c.heads ? c.dim / c.heads : 0;
    c.kc = (3 * c.patch * c.patch + 7) / 8 * 8;
    if (g.kv.count("v.num_channels") && u("v.num_channels") != 3) throw std::runtime_error("vision tower: num_channels is not 3");
    if (!g.kv.count("v.mm_projector_id") || g.strs("v.mm_projector_id").empty() || g.strs("v.mm_projector_id")[0] != "patch_merge")
        throw std::runtime_error("vision tower: mm_projector_id is not patch_merge (this tower is written for the patch merger)");
    if (!flag("v.add_pre_mm_projector_layer_norm")) throw std::runtime_error("vision tower: no pre_mm_projector_norm (written for one)");
    if (flag("v.adapter_bias")) throw std::runtime_error("vision tower: adapter_bias true (this tower is written for none)");
    if (!flag("v.projector_gelu_tanh_approximate")) throw std::runtime_error("vision tower: the adapter's GELU is not the tanh form");
    if (!c.heads || c.dim % c.heads || c.hd != 128 || c.dim % 128 || c.inter % 64 || c.merge != 2 || c.patch <= 0 || c.side() < 1 ||
        c.out % 16)
        throw std::runtime_error("vision tower: sizes this tower is not written for");
}

// one encode of P patches (T = P / 4 tokens): the device buffers in encode's order (bytes, each rounded up to 256 in the allocation)
std::vector<size_t> mv_plan(const MvCfg &c, long P) {
    const size_t p = (size_t)P, T = p / (c.merge * c.merge), D = c.dim, b = 2;
    const size_t pack = std::max({3 * p * D, p * (size_t)c.inter, T * c.merge * c.merge * D});  // the pack, then SiluAndMul's, the merge
    return {3 * p * c.patch * c.patch * b,  // 0 pixels
            p * c.kc * b,                   // 1 patches
            p * D * b,                      // 2 the stream
            p * D * b,                      // 3 a norm's output, the attention's output
            pack * b,                       // 4 q / k / v pack, SiluAndMul's output, the merger's input
            T * D * b,                      // 5 the merger's output
            T * c.out * b,                  // 6 w_in + GELU
            T * c.out * b,                  // 7 out
            p * 2 * 4};                     // 8 the patches' (row, col)
}
long long mv_ws(const std::vector<size_t> &v) {
    long long ws = 0;
    for (size_t b : v) ws += (long long)(b + 255) / 256 * 256;
    return ws;
}

long long mv_weight_bytes(const MvCfg &c) {
    const long long D = c.dim;
    long long n = D * c.kc + D;                                        // patch_conv (padded), ln_pre
    n += c.depth * (2 * D + 3 * D * D + D * D + 2LL * c.inter * D + D * (long long)c.inter);
    n += D + D * 4 * D + (long long)c.out * D + (long long)c.out * c.out;  // pre norm, merging_layer, w_in, w_out
    return 2 * n + (long long)c.side() * (c.hd / 2) * 2 * 4;          // + the RoPE table
}

struct MvLayer {
    const uint16_t *an, *fn, *qkv, *wo, *w13, *w2;
};

}  // namespace

struct MvTower {
    MvCfg c;
    std::vector<std::pair<void *, size_t>> dev;  // the weights' blocks
    std::vector<MvLayer> layer;
    const uint16_t *patch_w = nullptr, *ln_pre = nullptr, *pre = nullptr, *merge_w = nullptr, *w_in = nullptr, *w_out = nullptr;
    const float *cs = nullptr;  // the RoPE table [side][hd / 2][2]
    cudaStream_t st = nullptr;
    long long last_ws = 0;
};

namespace {

void *mv_up(MvTower &t, const void *src, size_t bytes) {
    void *d = mv_alloc(bytes);
    t.dev.push_back({d, bytes});
    mv_ck(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "upload");
    return d;
}

const uint8_t *mv_raw(const StDir &f, const std::string &name, size_t count) {
    const StTensor *x = f.tensor(name);
    if (!x) throw std::runtime_error("vision tower: no tensor " + name);
    if (x->type != DT_BF16 || x->nbytes != count * 2)
        throw std::runtime_error("vision tower: " + name + " is not BF16 of " + std::to_string(count) + " values");
    return f.data(*x);
}
const uint16_t *mv_bf16(MvTower &t, const StDir &f, const std::string &name, size_t count) {
    return (const uint16_t *)mv_up(t, mv_raw(f, name, count), count * 2);
}

void mv_free(MvTower *t) {
    if (t->st) cudaStreamSynchronize(t->st);
    for (auto &d : t->dev) mv_release(d.first, d.second);
    t->dev.clear();
    if (t->st) cudaStreamDestroy(t->st), t->st = nullptr, g_streams--;
}

}  // namespace

extern "C" MvTower *stbl_mv_open(const char *dir, char *err, int errlen) {
    std::unique_ptr<MvTower> t(new MvTower);
    try {
        MvCfg &c = t->c;
        mv_cfg(dir, c);
        StDir f;
        std::string e;
        if (!f.open(dir, e)) throw std::runtime_error("vision tower: " + e);
        const size_t D = c.dim, I = c.inter, pk = 3 * (size_t)c.patch * c.patch;
        {  // patch_conv [dim][3][p][p] -> [dim][kc] with zeros past 3 p^2
            const uint16_t *w = (const uint16_t *)mv_raw(f, "vision_encoder.patch_conv.weight", D * pk);
            std::vector<uint16_t> h(D * c.kc, 0);
            for (size_t r = 0; r < D; r++) memcpy(&h[r * c.kc], w + r * pk, pk * 2);
            t->patch_w = (const uint16_t *)mv_up(*t, h.data(), h.size() * 2);
        }
        t->ln_pre = mv_bf16(*t, f, "vision_encoder.ln_pre.weight", D);
        t->layer.resize(c.depth);
        std::vector<uint16_t> h;
        for (int i = 0; i < c.depth; i++) {
            const std::string b = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
            MvLayer &l = t->layer[i];
            l.an = mv_bf16(*t, f, b + "attention_norm.weight", D);
            l.fn = mv_bf16(*t, f, b + "ffn_norm.weight", D);
            h.resize(3 * D * D);
            const char *qkv[3] = {"attention.wq.weight", "attention.wk.weight", "attention.wv.weight"};
            for (int j = 0; j < 3; j++) memcpy(&h[j * D * D], mv_raw(f, b + qkv[j], D * D), D * D * 2);
            l.qkv = (const uint16_t *)mv_up(*t, h.data(), h.size() * 2);
            l.wo = mv_bf16(*t, f, b + "attention.wo.weight", D * D);
            // w1 (gate) and w3 (up) [inter][dim]: rows 16 i .. 16 i + 7 the gate's rows 8 i .., the next 8 the up's (stbl_mv_linear kMvSwiglu)
            const uint16_t *w1 = (const uint16_t *)mv_raw(f, b + "feed_forward.w1.weight", I * D);
            const uint16_t *w3 = (const uint16_t *)mv_raw(f, b + "feed_forward.w3.weight", I * D);
            h.resize(2 * I * D);
            for (size_t g = 0; g < I / 8; g++) {
                memcpy(&h[(16 * g) * D], w1 + 8 * g * D, 8 * D * 2);
                memcpy(&h[(16 * g + 8) * D], w3 + 8 * g * D, 8 * D * 2);
            }
            l.w13 = (const uint16_t *)mv_up(*t, h.data(), h.size() * 2);
            l.w2 = mv_bf16(*t, f, b + "feed_forward.w2.weight", D * I);
        }
        t->pre = mv_bf16(*t, f, "pre_mm_projector_norm.weight", D);
        t->merge_w = mv_bf16(*t, f, "patch_merger.merging_layer.weight", D * c.merge * c.merge * D);
        t->w_in = mv_bf16(*t, f, "vision_language_adapter.w_in.weight", (size_t)c.out * D);
        t->w_out = mv_bf16(*t, f, "vision_language_adapter.w_out.weight", (size_t)c.out * c.out);
        for (const char *nm : {"vision_language_adapter.w_in.bias", "vision_language_adapter.w_out.bias", "patch_merger.merging_layer.bias"})
            if (f.tensor(nm)) throw std::runtime_error(std::string("vision tower: ") + nm + " (this tower is written for no biases)");
        {  // precompute_freqs_cis_2d (pixtral.py): freqs = 1 / theta^(arange(0, hd, 2) / hd) in fp32; rows take freqs[::2], columns
           // freqs[1::2]; angle = fp32(pos) x freq (torch.outer in fp32), cos / sin of it (torch.polar on the CPU)
            const int half = c.hd / 2, side = c.side();
            std::vector<float> fr(half), tab((size_t)side * half * 2);
            for (int i = 0; i < half; i++) fr[i] = 1.0f / powf((float)c.theta, (float)(2 * i) / (float)c.hd);
            for (int pos = 0; pos < side; pos++)
                for (int p = 0; p < half; p++) {
                    const float f0 = p < half / 2 ? fr[2 * p] : fr[2 * (p - half / 2) + 1];
                    const float a = (float)pos * f0;
                    tab[((size_t)pos * half + p) * 2] = cosf(a), tab[((size_t)pos * half + p) * 2 + 1] = sinf(a);
                }
            t->cs = (const float *)mv_up(*t, tab.data(), tab.size() * 4);
        }
        mv_ck(cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking), "stream");
        g_streams++;
        g_towers++;
        fprintf(stderr, "stbl: mistral_large5: vision tower: %d layers of %d (%d heads of %d), patch %d, merge %d -> %d, image %d, %.2f GiB\n",
                c.depth, c.dim, c.heads, c.hd, c.patch, c.merge, c.out, c.image, mv_weight_bytes(c) / 1073741824.0);
    } catch (const std::exception &x) {
        put_err(err, errlen, x.what());
        mv_free(t.get());
        return nullptr;
    }
    return t.release();
}

extern "C" void stbl_mv_close(MvTower *t) {
    if (!t) return;
    mv_free(t);
    g_towers--;
    delete t;
}

extern "C" long long stbl_mv_last_ws(const MvTower *t) { return t ? t->last_ws : 0; }

extern "C" void stbl_mv_live(long long *out) { out[0] = g_bytes, out[1] = g_blocks, out[2] = g_streams, out[3] = g_towers; }

extern "C" int stbl_mv_need_bytes(const char *dir, long tokens, long long *out, char *err, int errlen) {
    try {
        MvCfg c;
        mv_cfg(dir, c);
        if (tokens <= 0) throw std::runtime_error("vision tower: tokens " + std::to_string(tokens));
        const long P = tokens * c.merge * c.merge;
        out[0] = mv_weight_bytes(c), out[1] = mv_ws(mv_plan(c, P)), out[2] = (long long)P * 2 * 4;
        out[3] = (long long)P * c.dim * (3 + c.depth) + (long long)tokens * (c.dim + 2LL * c.out);
    } catch (const std::exception &x) {
        put_err(err, errlen, x.what());
        return -1;
    }
    return 0;
}

extern "C" int stbl_mv_encode(MvTower *t, const uint16_t *pixels, int H, int W, uint16_t *out, uint16_t *dump, char *err, int errlen) {
    void *base = nullptr;
    long long ws = 0;
    try {
        if (!t) throw std::runtime_error("vision tower: not open");
        const MvCfg &c = t->c;
        const cudaStream_t st = t->st;
        const int cell = c.cell();
        if (H <= 0 || W <= 0 || H % cell || W % cell || H > c.image || W > c.image)
            throw std::runtime_error("vision tower: image " + std::to_string(W) + " x " + std::to_string(H) + " (sides multiples of " +
                                     std::to_string(cell) + ", at most " + std::to_string(c.image) + ")");
        const int hp = H / c.patch, wp = W / c.patch, P = hp * wp, T = P / (c.merge * c.merge), D = c.dim;
        const std::vector<size_t> plan = mv_plan(c, P);
        ws = mv_ws(plan);
        base = mv_alloc((size_t)ws);
        t->last_ws = ws;
        std::vector<uint8_t *> b(plan.size());
        for (size_t i = 0, off = 0; i < plan.size(); i++) b[i] = (uint8_t *)base + off, off += (plan[i] + 255) / 256 * 256;
        uint16_t *px = (uint16_t *)b[0], *X = (uint16_t *)b[1], *Hs = (uint16_t *)b[2], *XN = (uint16_t *)b[3], *PK = (uint16_t *)b[4];
        uint16_t *MO = (uint16_t *)b[5], *G = (uint16_t *)b[6], *O = (uint16_t *)b[7];
        int *rc = (int *)b[8];
        std::vector<int> rch((size_t)P * 2);
        for (int p = 0; p < P; p++) rch[2 * p] = p / wp, rch[2 * p + 1] = p % wp;  // _patch_grid_positions: np.indices((h, w)), raster
        mv_ck(cudaMemcpyAsync(px, pixels, (size_t)3 * H * W * 2, cudaMemcpyHostToDevice, st), "pixels");
        mv_ck(cudaMemcpyAsync(rc, rch.data(), rch.size() * 4, cudaMemcpyHostToDevice, st), "positions");
        size_t at = 0;
        auto rec = [&](const uint16_t *bits, size_t count) {
            if (!dump) return;
            mv_ck(cudaMemcpyAsync(dump + at, bits, count * 2, cudaMemcpyDeviceToHost, st), "dump");
            mv_ck(cudaStreamSynchronize(st), "dump");
            at += count;
        };
        auto lin = [&](int kind, uint16_t *y, const uint16_t *x, const uint16_t *w, int rows, int k, int n) {
            stbl_mv_linear(kind, y, x, w, rows, k, n, rc, t->cs, c.heads, c.hd, st);
        };
        stbl_mv_patches(X, px, H, W, c.patch, c.kc, st);
        lin(kMvBits, Hs, X, t->patch_w, D, c.kc, P);  // F.linear(patches, patch_conv.weight.reshape(dim, -1))
        rec(Hs, (size_t)P * D);
        stbl_mv_rmsnorm(Hs, Hs, t->ln_pre, P, D, c.eps, st);
        rec(Hs, (size_t)P * D);
        for (int i = 0; i < c.depth; i++) {
            const MvLayer &l = t->layer[i];
            stbl_mv_rmsnorm(XN, Hs, l.an, P, D, c.eps, st);
            lin(kMvQkv, PK, XN, l.qkv, 3 * D, D, P);
            stbl_mv_attention(XN, PK, P, c.heads, st);
            lin(kMvRes, Hs, XN, l.wo, D, D, P);
            stbl_mv_rmsnorm(XN, Hs, l.fn, P, D, c.eps, st);
            lin(kMvSwiglu, PK, XN, l.w13, 2 * c.inter, D, P);
            lin(kMvRes, Hs, PK, l.w2, D, c.inter, P);
            rec(Hs, (size_t)P * D);
        }
        stbl_mv_rmsnorm(XN, Hs, t->pre, P, D, c.eps_pre, st);
        rec(XN, (size_t)P * D);
        stbl_mv_merge(PK, XN, hp, wp, D, c.merge, st);
        lin(kMvBits, MO, PK, t->merge_w, D, c.merge * c.merge * D, T);
        rec(MO, (size_t)T * D);
        lin(kMvGelu, G, MO, t->w_in, c.out, D, T);
        rec(G, (size_t)T * c.out);
        lin(kMvBits, O, G, t->w_out, c.out, c.out, T);
        rec(O, (size_t)T * c.out);
        mv_ck(cudaMemcpyAsync(out, O, (size_t)T * c.out * 2, cudaMemcpyDeviceToHost, st), "out");
        mv_ck(cudaStreamSynchronize(st), "encode");
        mv_ck(cudaGetLastError(), "encode");
    } catch (const std::exception &x) {
        put_err(err, errlen, x.what());
        if (t && t->st) cudaStreamSynchronize(t->st);
        mv_release(base, (size_t)ws);
        return -1;
    }
    mv_release(base, (size_t)ws);
    return 0;
}

// ---------------------------------------------------------------------------------------------------- the language model's side
namespace {
struct ImgScratch {
    float *buf = nullptr;
    size_t cap = 0;  // floats
};
std::mutex g_img_mu;
std::map<const void *, ImgScratch> g_img;
}  // namespace

extern "C" void stbl_ml5_img_rows(const void *m, float *e, int slot0, int n, int dim, cudaStream_t st) {
    QvMm *mm = stbl_qv_mm_find(m);
    if (!mm || n <= 0 || stbl_qv_mm_count(m) == 0) return;
    float *s = nullptr;
    {
        std::lock_guard<std::mutex> g(g_img_mu);
        ImgScratch &x = g_img[m];
        const size_t need = (size_t)n * 3 * dim;
        if (need > x.cap) {
            if (x.buf) {
                mv_ck(cudaStreamSynchronize(st), "image rows");
                cudaFree(x.buf);
            }
            x.buf = nullptr, x.cap = 0;
            mv_ck(cudaMalloc(&x.buf, need * 4), "cudaMalloc");
            x.cap = need;
        }
        s = x.buf;
    }
    // the rows into copy 0 of a [n][3][dim] scratch, the set's features over the image rows (every copy), copy 0 back
    const size_t row = (size_t)dim * 4;
    mv_ck(cudaMemcpy2DAsync(s, 3 * row, e, row, row, (size_t)n, cudaMemcpyDeviceToDevice, st), "image rows");
    stbl_qv_mm_embed(mm, s, slot0, n, dim, 3, st);
    mv_ck(cudaMemcpy2DAsync(e, row, s, 3 * row, row, (size_t)n, cudaMemcpyDeviceToDevice, st), "image rows");
}

extern "C" void stbl_ml5_img_forget(const void *m) {
    stbl_qv_mm_forget(m);
    std::lock_guard<std::mutex> g(g_img_mu);
    auto it = g_img.find(m);
    if (it == g_img.end()) return;
    if (it->second.buf) cudaFree(it->second.buf);
    g_img.erase(it);
}
