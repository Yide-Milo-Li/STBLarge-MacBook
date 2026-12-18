// STBL_PF_PARTS u (core/pf_fast.cu kPfpFuse): the DeepSeek-V4.1 recipe's layer-wise prefill (models/deepseek_v41/prefill_dense.cu)
// with fewer passes over the residual stream, every value bit for bit the sequence each hook stands for. A compile unit of its own,
// linked after everything else (Makefile: PF_PARTS_LAST), so that the code before keeps its place in the library; prefill_dense.cu
// calls a hook only where the part is on and runs the sequence itself otherwise.
//
// STBL_PF_FUSE=2 (read once): check: each hook runs both, the fused results into scratch compared value by value (bit patterns) with
// the sequence's, whose results are used; a line per hook at exit. Otherwise the hooks run fused.
//  - stbl_pff_back (pf_back): stbl_bf16_to_f32_async + stbl_hc_post_n + stbl_f32_to_bf16_async as one kernel over hb in place
//    (k_pff_back: a thread per (position, d) reads the hc copies, computes the hc outputs with k_hc_post's expressions, writes them
//    back as bf16). The f32 res / h it leaves are not written: nothing reads them after pf_back (the next layer's pf_input and
//    pf_final refill h from hb, pf_front writes res before reading it); with STBL_PF_DUMP (keep_h) the sequence runs.
//  - stbl_pff_post + stbl_pff_res_hb (pf_front, the attention's hc_post and the stream into hb at its end): k_hc_post that also
//    stores bf16(out) into hb (k_pff_post), and the later stbl_f32_to_bf16_async of the same values left out.
//  - stbl_pff_pre_norm (pf_front, both mHC sides): stbl_hc_pre_n + stbl_rms_norm as stbl_hc_pre_norm (the decode path's fused
//    kernel, one block per position), with q also act_quant_fp8 of out into q (the attention side: wq_a's FP8 input; the caller
//    then gives pf_linear q, quantized).
//  - stbl_pff_attn_rq (pf_front, the attention output): stbl_rope_n (inverse) + stbl_act_quant_fp8 as stbl_rope_quant_n.
// Shapes a fused kernel does not cover (hc > 8; stbl_hc_pre_norm's and stbl_rope_quant_n's own limits) run the sequence. Every value
// is computed by the same expressions in the same order as in the kernels it replaces (__fmul_rn / __fadd_rn, bf16r, the bf16 <-> f32
// conversions: exact for the bf16 values hc_post writes; the quantization's amax a max), so the stream, the caches and the logits are
// bit for bit those of the sequence.
#include "ops/common.cuh"

#include <stdio.h>
#include <string.h>

#include <algorithm>

extern "C" __attribute__((visibility("hidden"))) void stbl_ledger_on_idle(void (*fn)(void));  // core/close_ledger.h

namespace {

constexpr int kMaxHc = 8;

// stbl_bf16_to_f32_async(res, hb) + stbl_hc_post_n(h, x, res, post, comb) + stbl_f32_to_bf16_async(hb, h) of position blockIdx.y,
// column d, all hc copies (k_hc_post's expressions per output), hb in place: this thread alone reads and writes hb[p][*][d].
__global__ void k_pff_back(__nv_bfloat16 *hb, const float *x, const float *post, const float *comb, int hc, int dim) {
    pdl_wait();
    const size_t p = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    hb += p * hc * dim, x += p * dim, post += p * hc, comb += p * hc * hc;
    float res[kMaxHc];
#pragma unroll
    for (int a = 0; a < kMaxHc; a++)
        if (a < hc) res[a] = __bfloat162float(hb[(size_t)a * dim + d]);  // k_pf_from_bf16
    const float xv = x[d];
#pragma unroll
    for (int j = 0; j < kMaxHc; j++) {
        if (j >= hc) break;
        float s = 0.f;
#pragma unroll
        for (int a = 0; a < kMaxHc; a++)
            if (a < hc) s = __fadd_rn(s, __fmul_rn(comb[a * hc + j], res[a]));
        const float o = bf16r(__fadd_rn(__fmul_rn(post[j], xv), s));  // k_hc_post's out[i]
        hb[(size_t)j * dim + d] = __float2bfloat16_rn(o);              // k_pf_to_bf16
    }
}

// k_hc_post (ops/hc_mhc.cu), which also stores bf16(out[i]) into hb[i] (k_pf_to_bf16 of the same value).
__global__ void k_pff_post(float *out, __nv_bfloat16 *hb, const float *x, const float *res, const float *post, const float *comb, int hc, int dim) {
    pdl_wait();
    const size_t p = blockIdx.y;
    out += p * hc * dim, hb += p * hc * dim, x += p * dim, res += p * hc * dim, post += p * hc, comb += p * hc * hc;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * dim) return;
    const int j = i / dim, d = i % dim;
    float s = 0.f;
    for (int a = 0; a < hc; a++) s = __fadd_rn(s, __fmul_rn(comb[a * hc + j], res[(size_t)a * dim + d]));
    const float o = bf16r(__fadd_rn(__fmul_rn(post[j], x[d]), s));
    out[i] = o;
    hb[i] = __float2bfloat16_rn(o);
}

// check mode: the elements of a and b whose bit patterns differ, added to *cnt
template <class T>
__global__ void k_pff_cmp(const T *a, const T *b, size_t n, unsigned long long *cnt) {
    unsigned long long k = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) k += a[i] != b[i];
    if (k) atomicAdd(cnt, k);
}

int g_mode = -1;         // 1 fused, 2 check (STBL_PF_FUSE=2), read at the first hook
bool g_post_hb = false;  // the last stbl_pff_post wrote hb (fused): stbl_pff_res_hb leaves it

enum Site { kBack, kPost, kResHb, kPreNorm, kAttnRq, kSites };
const char *const kSiteName[kSites] = {"back", "post", "res_hb", "pre_norm", "attn_rq"};
struct Count {
    unsigned long long fused = 0, seq = 0;                 // launches fused / run as the sequence
    unsigned long long checked = 0, values = 0, diff = 0;  // check mode: launches compared, values compared, differing
};
Count g_count[kSites];

void exit_line() {
    if (g_mode == 1) {
        fprintf(stderr, "stbl: STBL_PF_PARTS u: fused / sequence:");
        for (int s = 0; s < kSites; s++) fprintf(stderr, " %s %llu/%llu", kSiteName[s], g_count[s].fused, g_count[s].seq);
        fprintf(stderr, "\n");
        return;
    }
    unsigned long long diff = 0, checked = 0;
    for (int s = 0; s < kSites; s++) {
        const Count &c = g_count[s];
        fprintf(stderr, "stbl: STBL_PF_FUSE check: %s %llu launches, %llu values, %llu differ (%llu not covered)\n", kSiteName[s], c.checked, c.values,
                c.diff, c.seq);
        diff += c.diff, checked += c.checked;
    }
    fprintf(stderr, "stbl: STBL_PF_FUSE check: %s (%llu launches compared)\n", diff ? "DIFFER" : "same", checked);
}

int mode() {
    if (g_mode < 0) {
        const char *e = getenv("STBL_PF_FUSE");
        g_mode = e && !strcmp(e, "2") ? 2 : 1;
        atexit(exit_line);
    }
    return g_mode;
}

// check mode's scratch: one device arena, the difference counter at its start, then region A (stbl_pff_post's hb, kept until
// stbl_pff_res_hb compares it: copied over when the arena grows) and region B (transient). Freed when no model is open.
struct Scratch {
    char *p = nullptr;
    size_t a = 0, b = 0;
} g_sc;
void scratch_idle() {
    if (g_sc.p) cudaFree(g_sc.p);
    g_sc = Scratch();
}
void grow(size_t a, size_t b, cudaStream_t st) {
    if (g_sc.p && a <= g_sc.a && b <= g_sc.b) return;
    cudaStreamSynchronize(st);
    const size_t na = std::max(a, g_sc.a), nb = std::max(b, g_sc.b);
    char *q = nullptr;
    if (cudaMalloc((void **)&q, 256 + na + nb) != cudaSuccess) throw std::runtime_error("STBL_PF_FUSE=2: no scratch memory");
    if (g_sc.p) {
        cudaMemcpy(q + 256, g_sc.p + 256, g_sc.a, cudaMemcpyDeviceToDevice);
        cudaFree(g_sc.p);
    }
    g_sc.p = q, g_sc.a = na, g_sc.b = nb;
    stbl_ledger_on_idle(scratch_idle);
}
char *reg_a() { return g_sc.p + 256; }
char *reg_b() { return g_sc.p + 256 + g_sc.a; }

// check mode: compares n elements of a and b (as T), counted for site s
template <class T>
void compare(int s, const void *a, const void *b, size_t n, cudaStream_t st) {
    unsigned long long *cnt = (unsigned long long *)g_sc.p, h = 0;
    cudaMemsetAsync(cnt, 0, sizeof h, st);
    k_pff_cmp<T><<<(unsigned)std::min<size_t>(GRID(n, 256), 1024), 256, 0, st>>>((const T *)a, (const T *)b, n, cnt);
    if (cudaMemcpyAsync(&h, cnt, sizeof h, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("STBL_PF_FUSE=2: compare failed");
    g_count[s].values += n, g_count[s].diff += h;
}

}  // namespace

extern "C" {

void stbl_pff_back(void *hb, float *res, float *h, const float *x, const float *post, const float *comb, int hc, int dim, int n, int keep_h,
                   cudaStream_t st) {
    const int m = mode();
    const size_t H = (size_t)hc * dim;
    if (keep_h || hc > kMaxHc) {
        stbl_bf16_to_f32_async(res, hb, (size_t)n * H, st);
        stbl_hc_post_n(h, x, res, post, comb, hc, dim, n, st);
        stbl_f32_to_bf16_async(hb, h, (size_t)n * H, st);
        g_count[kBack].seq++;
        return;
    }
    if (m == 1) {
        launch(k_pff_back, dim3(GRID(dim, 256), n), 256, 0, st, (__nv_bfloat16 *)hb, x, post, comb, hc, dim);
        g_count[kBack].fused++;
        return;
    }
    // check: the fused kernel on a copy of hb, then the sequence on hb
    grow(0, n * H * 2, st);
    __nv_bfloat16 *f = (__nv_bfloat16 *)reg_b();
    cudaMemcpyAsync(f, hb, n * H * 2, cudaMemcpyDeviceToDevice, st);
    launch(k_pff_back, dim3(GRID(dim, 256), n), 256, 0, st, f, x, post, comb, hc, dim);
    stbl_bf16_to_f32_async(res, hb, (size_t)n * H, st);
    stbl_hc_post_n(h, x, res, post, comb, hc, dim, n, st);
    stbl_f32_to_bf16_async(hb, h, (size_t)n * H, st);
    compare<uint16_t>(kBack, f, hb, n * H, st);
    g_count[kBack].checked++;
}

void stbl_pff_post(float *out, void *hb, const float *x, const float *res, const float *post, const float *comb, int hc, int dim, int n,
                   cudaStream_t st) {
    const int m = mode();
    const size_t H = (size_t)hc * dim;
    g_post_hb = false;
    if (m == 1) {
        launch(k_pff_post, dim3(GRID(hc * dim, 256), n), 256, 0, st, out, (__nv_bfloat16 *)hb, x, res, post, comb, hc, dim);
        g_post_hb = true;
        g_count[kPost].fused++;
        return;
    }
    stbl_hc_post_n(out, x, res, post, comb, hc, dim, n, st);
    // check: the fused kernel into scratch (out in B, hb in A, kept for stbl_pff_res_hb)
    grow(n * H * 2, n * H * 4, st);
    __nv_bfloat16 *fh = (__nv_bfloat16 *)reg_a();
    float *fo = (float *)reg_b();
    launch(k_pff_post, dim3(GRID(hc * dim, 256), n), 256, 0, st, fo, fh, x, res, post, comb, hc, dim);
    compare<uint32_t>(kPost, fo, out, n * H, st);
    g_count[kPost].checked++;
    g_post_hb = true;
}

void stbl_pff_res_hb(void *hb, const float *res, size_t count, cudaStream_t st) {
    const int m = mode();
    if (m == 1 && g_post_hb) {
        g_post_hb = false;
        g_count[kResHb].fused++;
        return;
    }
    stbl_f32_to_bf16_async(hb, res, count, st);
    if (m == 2 && g_post_hb) {  // stbl_pff_post's hb (region A) against this
        compare<uint16_t>(kResHb, reg_a(), hb, count, st);
        g_count[kResHb].checked++;
    } else {
        g_count[kResHb].seq++;
    }
    g_post_hb = false;
}

int stbl_pff_pre_norm(float *out, float *q, float *t0, const float *x, const float *pre, const float *weight, int hc, int dim, float eps, int n,
                      cudaStream_t st) {
    const int m = mode();
    if (m == 1 && stbl_hc_pre_norm(out, q, t0, x, pre, weight, hc, dim, eps, n, st)) {
        g_count[kPreNorm].fused++;
        return q ? 1 : 0;
    }
    if (m == 2) {  // check: the fused kernel into scratch, then the sequence, then act_quant_fp8 of its out (when q)
        const size_t N = (size_t)n * dim;
        grow(0, N * 4 * 4, st);
        float *fo = (float *)reg_b(), *fq = fo + N, *ft = fq + N, *rq = ft + N;
        if (stbl_hc_pre_norm(fo, q ? fq : nullptr, ft, x, pre, weight, hc, dim, eps, n, st)) {
            stbl_hc_pre_n(t0, x, pre, hc, dim, n, st);
            stbl_rms_norm(out, t0, weight, n, dim, eps, st);
            compare<uint32_t>(kPreNorm, ft, t0, N, st);
            compare<uint32_t>(kPreNorm, fo, out, N, st);
            if (q) {
                stbl_act_quant_fp8_to(rq, out, (int)N, st);
                compare<uint32_t>(kPreNorm, fq, rq, N, st);
            }
            g_count[kPreNorm].checked++;
            return 0;
        }
    }
    stbl_hc_pre_n(t0, x, pre, hc, dim, n, st);
    stbl_rms_norm(out, t0, weight, n, dim, eps, st);
    g_count[kPreNorm].seq++;
    return 0;
}

void stbl_pff_attn_rq(float *o, size_t stride, const float *cs, int n, int heads, int width, int rope, cudaStream_t st) {
    const int m = mode();
    const bool fits = stride == (size_t)heads * width;
    if (m == 1 && fits && stbl_rope_quant_n(o, stride, cs, nullptr, n, heads, width, rope, 1, 0, st)) {
        g_count[kAttnRq].fused++;
        return;
    }
    float *f = nullptr;
    if (m == 2 && fits) {  // check: k_rope_quant on a copy, then the sequence
        grow(0, (size_t)n * stride * 4, st);
        f = (float *)reg_b();
        cudaMemcpyAsync(f, o, (size_t)n * stride * 4, cudaMemcpyDeviceToDevice, st);
        if (!stbl_rope_quant_n(f, stride, cs, nullptr, n, heads, width, rope, 1, 0, st)) f = nullptr;
    }
    stbl_rope_n(o, stride, cs, n, heads, width, rope, 1, st);
    stbl_act_quant_fp8(o, n * (int)stride, st);
    if (f) {
        compare<uint32_t>(kAttnRq, f, o, (size_t)n * stride, st);
        g_count[kAttnRq].checked++;
    } else {
        g_count[kAttnRq].seq++;
    }
}

}  // extern "C"
