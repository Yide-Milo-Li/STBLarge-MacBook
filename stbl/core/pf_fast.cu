// STBL_PF_FAST, the layer-wise prefill's dense linears through cuBLAS GEMMs on the tensor
// cores. NOT bit for bit the decode path: the terms of each sum are the same values, added in another order.
// prefill.cuh includes it before core/prefill.cu, inside the anonymous namespace.
//
// STBL_PF_FAST=1: the FP8 linears (e4m3 weights with a power-of-two scale per 32 x 32 block; their inputs are FP8-quantized
// by the model's own rule before the product). Both operands are exact in BF16, so the GEMM (BF16 in, FP32 accumulation and
// output) multiplies the same numbers as the exact kernels and differs only in the order of the additions.
// STBL_PF_FAST=2: also the BF16 / F32 linears, as an FP32 GEMM on the weights widened to F32 (exact) and the F32 inputs.
// STBL_PF_FAST=3: as 2, but a matrix of BF16 values (BF16, wv12, F11) goes in as BF16 (not widened: a BF16 matrix is used where it
// is, a wv12 / F11 one decoded to BF16 in the arena) and its inputs rounded to BF16, a BF16 GEMM with FP32 accumulation. The same
// numbers as 2's where the inputs hold BF16 values; STBL_PF_FAST_XCHECK=1 gives, for each product, how many do not.
// STBL_PF_FAST=4: as 3, and the parts a recipe moves onto the tensor cores when pff_tc() says so (DeepSeek-V4.1: the sparse
// attention, ops/pf_tc.cu; Hy4: the routed experts): their inputs rounded to BF16, BF16 MMAs or GEMMs with FP32 accumulation.
// A layer's converted weights live in an arena (STBL_PF_FAST_GIB, default 2) that is emptied at each layer; a linear that
// does not fit, or a pass of fewer than 32 positions, takes the exact kernels.

#ifdef STBL_HAVE_CUBLAS
struct PfFast {
    int mode = -1;
    cublasHandle_t h = nullptr;
    uint8_t *arena = nullptr;
    size_t cap = 0, used = 0;
    uint16_t *x16 = nullptr;
    size_t x16_cap = 0;
    std::unordered_map<const void *, void *> w;
    uint64_t fast = 0, exact = 0;
    unsigned long long *nz = nullptr;  // STBL_PF_FAST_XCHECK's count
    uint8_t *scr = nullptr;  // pff_scratch
    size_t scr_cap = 0;
};
PfFast g_pff;

// When no model is open (stbl_ledger_on_idle): the cuBLAS handle, the arena and the converted input freed, the mode kept (the next
// pass's pff_layer makes them again). They belong to the process, not to a model: allocated around the ledger.
void pff_idle() {
    if (g_pff.h) cublasDestroy(g_pff.h);
    if (g_pff.arena) (cudaFree)(g_pff.arena);
    if (g_pff.x16) (cudaFree)(g_pff.x16);
    if (g_pff.nz) (cudaFree)(g_pff.nz);
    if (g_pff.scr) (cudaFree)(g_pff.scr);
    const int mode = g_pff.mode;
    g_pff = PfFast();
    g_pff.mode = mode;
}

__global__ void k_pff_fp8_bf16(__nv_bfloat16 *d, const uint8_t *w, const uint8_t *s, int rows, int k) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * k) return;
    const int r = (int)(i / k), c = (int)(i % k);
    const uint8_t x = w[i];
    const int ex = (x >> 3) & 15, man = x & 7;
    float v = ex ? ldexpf(1.f + man / 8.f, ex - 7) : ldexpf(man / 8.f, -6);
    v = ldexpf(x & 0x80 ? -v : v, (int)s[(size_t)(r / 32) * (k / 32) + c / 32] - 127);
    d[i] = __float2bfloat16_rn(v);  // exact: every e4m3 * 2^s is a BF16 value
}
__global__ void k_pff_f32_bf16(__nv_bfloat16 *d, const float *x, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __float2bfloat16_rn(x[i]);
}
__global__ void k_pff_bf16_f32(float *d, const __nv_bfloat16 *w, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __bfloat162float(w[i]);
}
__global__ void k_pff_round(float *y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(__float2bfloat16_rn(y[i]));
}
// x [n / k][k] (rows ldx floats apart) into d packed, as BF16 (round to nearest even; d nullptr: not written). nz (not nullptr): += how
// many of the x are not BF16 values (rounding to BF16 and back changes their bits).
__global__ void k_pff_x16(__nv_bfloat16 *d, const float *x, int ldx, int k, size_t n, unsigned long long *nz) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool odd = false;
    if (i < n) {
        const float v = x[i / k * ldx + i % k];
        const __nv_bfloat16 b = __float2bfloat16_rn(v);
        if (d) d[i] = b;
        odd = __float_as_uint(__bfloat162float(b)) != __float_as_uint(v);
    }
    if (nz) {
        const unsigned b = __ballot_sync(0xffffffffu, odd);
        if (b && (threadIdx.x & 31) == 0) atomicAdd(nz, (unsigned long long)__popc(b));
    }
}

// A mode other than 0, 1, 2, 3, 4 is refused (STBL_PF_FAST, stbl_prefill_fast, a split prefill's peer).
void pff_valid(int mode) {
    if (mode < 0 || mode > 4)
        throw std::runtime_error("STBL_PF_FAST=" + std::to_string(mode) + ": not a mode (0 exact, 1 the FP8 linears, 2 every dense linear, 3 as 2 "
                                 "with the BF16 matrices as BF16 GEMMs, 4 as 3 with the attention and the experts on the tensor cores)");
}

// mode: 0 the exact kernels, 1 / 2 as above; sets up cuBLAS and the arena the first time a fast mode is asked for. A fast mode
// that cannot start stops with the reason (the mode stays as it was): it does not fall back to the exact kernels.
void pff_set(int mode) {
    pff_valid(mode);
    if (mode && !g_pff.h) {
        const char *g = getenv("STBL_PF_FAST_GIB");
        const size_t cap = (size_t)((g && g[0] ? atof(g) : 2.0) * (1 << 30));
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS did not start");
        if ((cudaMalloc)(&g_pff.arena, cap) != cudaSuccess) {  // (the process's, not a model's: not the ledger's; pff_idle frees it)
            cudaGetLastError();
            char why[160];
            snprintf(why, sizeof why, "STBL_PF_FAST: no device memory for its %.1f GiB arena (STBL_PF_FAST_GIB)", cap / (double)(1 << 30));
            throw std::runtime_error(why);
        }
        g_pff.h = h, g_pff.cap = cap;
        stbl_ledger_on_idle(pff_idle);
        fprintf(stderr, "stbl: STBL_PF_FAST=%d: the prefill's dense linears through tensor-core GEMMs (not bit for bit the decode "
                "path; arena %.1f GiB)\n", mode, g_pff.cap / (double)(1 << 30));
    }
    g_pff.mode = mode;
}

// What a fast mode asked for at the load (STBL_PF_FAST=1|2|3) holds besides the expert cache: the arena (STBL_PF_FAST_GIB) and
// 1.75 GiB more for cuBLAS and the input buffer (on a 128 GB DGX Spark with DeepSeek-V4.1-Flash, without it the fast prefill
// took 2.3 GiB of free memory and 0.9 to 1.3 GiB of the engine was swapped out). The load keeps it out of the cache; 0 otherwise.
double pff_load_reserve_gib() {
    const char *e = getenv("STBL_PF_FAST");
    const int mode = e && e[0] ? atoi(e) : 0;
    if (mode < 1 || mode > 4) return 0;
    const char *g = getenv("STBL_PF_FAST_GIB");
    return (g && g[0] ? atof(g) : 2.0) + 1.75;
}

int pff_mode() {
    if (g_pff.mode < 0) {
        const char *e = getenv("STBL_PF_FAST");
        pff_set(e && e[0] ? atoi(e) : 0);
    }
    return g_pff.mode;
}

// STBL_PF_FAST=4: a recipe's parts beyond the dense linears take their tensor-core path.
bool pff_tc() { return pff_mode() == 4; }

// A layer begins: its predecessor's converted weights go (once the kernels that read them have run). A fast mode whose handle and
// arena pff_idle freed (every model closed since) gets them again here, at a pass's first layer.
void pff_layer(stbl_model *m) {
    if (g_pff.mode > 0 && !g_pff.h) pff_set(g_pff.mode);
    if (!pff_mode() || !g_pff.used) return;
    CK(cudaStreamSynchronize(m->st));
    g_pff.used = 0, g_pff.w.clear();
}

void *pff_take(size_t bytes) {
    bytes = (bytes + 255) & ~(size_t)255;
    if (g_pff.used + bytes > g_pff.cap) return nullptr;
    void *p = g_pff.arena + g_pff.used;
    g_pff.used += bytes;
    return p;
}

// x [n][k] (rows ldx floats apart) into g_pff.x16 packed, as BF16, when conv. STBL_PF_FAST_XCHECK set: a line gives how many of the
// n * k inputs of this rows x k product are not BF16 values, and the arena's bytes in use.
void pff_x16(stbl_model *m, const float *x, int ldx, int k, int n, int rows, bool conv) {
    static const bool xcheck = [] { const char *e = getenv("STBL_PF_FAST_XCHECK"); return e && e[0] && strcmp(e, "0"); }();
    if (!conv && !xcheck) return;
    cudaStream_t st = m->st;
    const size_t xn = (size_t)n * k;
    if (conv && xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK((cudaFree)(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));  // (the process's, as pff_linear's: not the ledger's; pff_idle frees it)
    }
    if (xcheck && !g_pff.nz) CK((cudaMalloc)(&g_pff.nz, sizeof *g_pff.nz));
    if (xcheck) CK(cudaMemsetAsync(g_pff.nz, 0, sizeof *g_pff.nz, st));
    k_pff_x16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>(conv ? (__nv_bfloat16 *)g_pff.x16 : nullptr, x, ldx, k, xn, xcheck ? g_pff.nz : nullptr);
    if (!xcheck) return;
    unsigned long long nz = 0;
    CK(cudaMemcpyAsync(&nz, g_pff.nz, sizeof nz, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    fprintf(stderr, "stbl: STBL_PF_FAST_XCHECK: mode %d, %d x %d, %d positions: %llu of %zu inputs not BF16 values; arena %zu bytes in use\n",
            g_pff.mode, rows, k, n, nz, xn, g_pff.used);
}

// STBL_PF_FAST=3: y = w16 x as a BF16 GEMM (cuBLAS: A and B CUDA_R_16BF, C CUDA_R_32F, CUBLAS_COMPUTE_32F) on the BF16 matrix and x
// rounded to BF16, rounded to BF16 when round_out.
void pff_gemm16(stbl_model *m, const void *w16, int rows, int k, float *y, const float *x, int ldx, int n, bool round_out) {
    pff_x16(m, x, ldx, k, n, rows, true);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, m->st);
    const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, w16, CUDA_R_16BF, k, g_pff.x16, CUDA_R_16BF, k, &zero, y,
                                           CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, m->st>>>(y, (size_t)n * rows);
    g_pff.fast++;
}

// y [n][rows] = w [rows][k] x [n][k] (x: FP8-quantized when the linear is FP8); true when it took it.
bool pff_linear(stbl_model *m, const Linear &l, float *y, const float *x, int n, bool round_out) {
    const int mode = pff_mode();
    if (!mode || n < 32) return false;
    const bool fp8 = l.type == DT_F8_E4M3;
    if (!fp8 && mode < 2) return false;
    if (fp8 && (l.rows % 32 || l.k % 32)) return false;
    const size_t wn = (size_t)l.rows * l.k;
    cudaStream_t st = m->st;
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    cublasStatus_t rc;
    if (fp8) {
        void *&w16 = g_pff.w[l.w];
        if (!w16) {
            if (!(w16 = pff_take(wn * 2))) {
                g_pff.w.erase(l.w), g_pff.exact++;
                return false;
            }
            k_pff_fp8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)w16, (const uint8_t *)l.w, (const uint8_t *)l.s, l.rows, l.k);
        }
        const size_t xn = (size_t)n * l.k;
        if (xn > g_pff.x16_cap) {
            CK(cudaStreamSynchronize(st));
            if (g_pff.x16) CK((cudaFree)(g_pff.x16));
            g_pff.x16_cap = xn * 2;
            CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));
        }
        k_pff_f32_bf16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)g_pff.x16, x, xn);
        rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, l.rows, n, l.k, &one, w16, CUDA_R_16BF, l.k, g_pff.x16, CUDA_R_16BF, l.k, &zero, y,
                          CUDA_R_32F, l.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    } else {
        if (mode >= 3 && l.type == DT_BF16) {
            pff_gemm16(m, l.w, l.rows, l.k, y, x, l.k, n, round_out);
            return true;
        }
        const void *w32 = l.w;
        if (l.type == DT_BF16) {
            void *&c = g_pff.w[l.w];
            if (!c) {
                if (!(c = pff_take(wn * 4))) {
                    g_pff.w.erase(l.w), g_pff.exact++;
                    return false;
                }
                k_pff_bf16_f32<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((float *)c, (const __nv_bfloat16 *)l.w, wn);
            }
            w32 = c;
        } else if (l.type != DT_F32) {
            return false;
        }
        rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, l.rows, n, l.k, &one, w32, CUDA_R_32F, l.k, x, CUDA_R_32F, l.k, &zero, y, CUDA_R_32F,
                          l.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * l.rows + 255) / 256), 256, 0, st>>>(y, (size_t)n * l.rows);
    g_pff.fast++;
    return true;
}

// A grouped FP8 linear (stbl_pf_strided with group_rows: DeepSeek's wo_a): rows in groups of group_rows, group g reading
// k inputs at x + g * k of each position's ldx; y [n][rows] at ldy. One GEMM a group. True when it took it.
bool pff_grouped_fp8(stbl_model *m, float *y, const void *w, const void *s, const float *x, int ldx, int ldy, int rows, int k, int n,
                     bool round_out, int group_rows) {
    if (!pff_mode() || n < 32 || group_rows <= 0 || rows % group_rows || rows % 32 || k % 32 || ldy != rows) return false;
    const int G = rows / group_rows;
    if (ldx != G * k) return false;
    const size_t wn = (size_t)rows * k, xn = (size_t)n * ldx;
    cudaStream_t st = m->st;
    void *&w16 = g_pff.w[w];
    if (!w16) {
        if (!(w16 = pff_take(wn * 2))) {
            g_pff.w.erase(w), g_pff.exact++;
            return false;
        }
        k_pff_fp8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)w16, (const uint8_t *)w, (const uint8_t *)s, rows, k);
    }
    if (xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK((cudaFree)(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));
    }
    k_pff_f32_bf16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)g_pff.x16, x, xn);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    for (int g = 0; g < G; g++) {
        const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, group_rows, n, k, &one, (const __nv_bfloat16 *)w16 + (size_t)g * group_rows * k,
                                               CUDA_R_16BF, k, g_pff.x16 + (size_t)g * k, CUDA_R_16BF, ldx, &zero, y + (size_t)g * group_rows, CUDA_R_32F, ldy,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    }
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, st>>>(y, (size_t)n * rows);
    g_pff.fast++;
    return true;
}

// ---- The other models' dense linears (their recipes call these from their layer-wise prefill, with the weights in their own
// forms; DeepSeek-V4.1's go through pf_linear above). Each takes y [n][rows] = W [rows][k] x [n][k] (x's rows ldx >= k floats
// apart, y packed) and returns true when it took it; false (nothing queued): the caller runs its exact kernels.

// A wv12 block (core/wv12_format.h: dense, then rows 48-byte records, then the escapes esc) back into its values as F32: one
// thread a (row, lane), in the order of wv12::decode_block (stages in order, the lane's values t = 0..15, an escape its next one).
__global__ void k_pff_wv12_f32(float *d, const uint8_t *dense, const uint8_t *rec, const uint16_t *esc, int rows, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 32) return;
    const int r = i / 32, lane = i % 32, ns = k / 512;
    const uint8_t *R = rec + (size_t)r * 48;  // wv12::Rec: start (4 bytes, little-endian), base, 11 pad, cnt[32]
    uint32_t cur = (uint32_t)R[0] | (uint32_t)R[1] << 8 | (uint32_t)R[2] << 16 | (uint32_t)R[3] << 24;
    for (int l = 0; l < lane; l++) cur += R[16 + l];
    const uint32_t base = R[4];
    for (int s = 0; s < ns; s++) {
        const uint8_t *st = dense + ((size_t)r * ns + s) * 768;
        float *o = d + (size_t)r * k + s * 512;
        for (int t = 0; t < 16; t++) {
            const uint32_t raw = st[lane * 16 + t], nib = (st[512 + lane * 8 + t / 2] >> (4 * (t & 1))) & 15u;
            const uint32_t b = nib == 15u ? esc[cur++] : ((raw & 0x80u) << 8) | ((base + nib) << 7) | (raw & 0x7fu);
            o[((t / 8) * 32 + lane) * 8 + t % 8] = __uint_as_float(b << 16);
        }
    }
}
// The same into BF16 (STBL_PF_FAST=3): the bits k_pff_wv12_f32 widens.
__global__ void k_pff_wv12_bf16(uint16_t *d, const uint8_t *dense, const uint8_t *rec, const uint16_t *esc, int rows, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 32) return;
    const int r = i / 32, lane = i % 32, ns = k / 512;
    const uint8_t *R = rec + (size_t)r * 48;
    uint32_t cur = (uint32_t)R[0] | (uint32_t)R[1] << 8 | (uint32_t)R[2] << 16 | (uint32_t)R[3] << 24;
    for (int l = 0; l < lane; l++) cur += R[16 + l];
    const uint32_t base = R[4];
    for (int s = 0; s < ns; s++) {
        const uint8_t *st = dense + ((size_t)r * ns + s) * 768;
        uint16_t *o = d + (size_t)r * k + s * 512;
        for (int t = 0; t < 16; t++) {
            const uint32_t raw = st[lane * 16 + t], nib = (st[512 + lane * 8 + t / 2] >> (4 * (t & 1))) & 15u;
            const uint32_t b = nib == 15u ? esc[cur++] : ((raw & 0x80u) << 8) | ((base + nib) << 7) | (raw & 0x7fu);
            o[((t / 8) * 32 + lane) * 8 + t % 8] = (uint16_t)b;
        }
    }
}
// An MXFP8 matrix (E4M3 [rows][k], one E8M0 scale per 1 x 32: s [rows][k / 32]) into BF16: exact, as k_pff_fp8_bf16.
__global__ void k_pff_mx8_bf16(__nv_bfloat16 *d, const uint8_t *w, const uint8_t *s, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t x = w[i];
    const int ex = (x >> 3) & 15, man = x & 7;
    float v = ex ? ldexpf(1.f + man / 8.f, ex - 7) : ldexpf(man / 8.f, -6);
    v = ldexpf(x & 0x80 ? -v : v, (int)s[i / 32] - 127);
    d[i] = __float2bfloat16_rn(v);
}

// y = w32 x as STBL_PF_FAST=2's FP32 GEMM, rounded to BF16 when round_out.
void pff_gemm32(stbl_model *m, const float *w32, int rows, int k, float *y, const float *x, int ldx, int n, bool round_out) {
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, m->st);
    const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, w32, CUDA_R_32F, k, x, CUDA_R_32F, ldx, &zero, y,
                                           CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, m->st>>>(y, (size_t)n * rows);
    g_pff.fast++;
}

// STBL_PF_FAST=2, a matrix of BF16 values: given as BF16 (w16), as a wv12 block (dense, rec, esc), or through dec(stage), which
// queues its BF16 values into a stage (false: a shape it does not take). Its exact F32 copy goes into the arena once a layer (keyed
// by key, the recipe's pointer to the matrix; a stage sits past the copy and is given back once the widening is queued: a later
// stage is written after it ran), then pff_gemm32: the numbers the exact kernels multiply, added in another order.
// STBL_PF_FAST=3: w16 as it is, a wv12 / F11 matrix's BF16 values into the arena once a layer (the stage is the copy), then pff_gemm16.
template <class Dec>
bool pff_w16(stbl_model *m, const void *key, const void *w16, const void *dense, const void *rec, const uint16_t *esc, int rows, int k, float *y,
             const float *x, int ldx, int n, bool round_out, Dec &&dec) {
    const int mode = pff_mode();
    if (mode < 2 || n < 32 || ldx < k || (dense && (rows % 4 || k % 512))) return false;
    const size_t wn = (size_t)rows * k;
    cudaStream_t st = m->st;
    if (mode >= 3) {
        const void *w = w16;
        if (!w) {
            void *&c = g_pff.w[key];
            if (!c) {
                const size_t at = g_pff.used;
                if (!(c = pff_take(wn * 2)) || (!dense && !dec((uint16_t *)c))) {
                    g_pff.used = at, g_pff.w.erase(key), g_pff.exact++;
                    return false;
                }
                if (dense) k_pff_wv12_bf16<<<(unsigned)((rows * 32 + 255) / 256), 256, 0, st>>>((uint16_t *)c, (const uint8_t *)dense, (const uint8_t *)rec, esc, rows, k);
            }
            w = c;
        }
        pff_gemm16(m, w, rows, k, y, x, ldx, n, round_out);
        return true;
    }
    void *&c = g_pff.w[key];
    if (!c) {
        const size_t at = g_pff.used;
        uint16_t *stage = nullptr;
        if (!(c = pff_take(wn * 4)) || (!w16 && !dense && (!(stage = (uint16_t *)pff_take(wn * 2)) || !dec(stage)))) {
            g_pff.used = at, g_pff.w.erase(key), g_pff.exact++;
            return false;
        }
        if (dense) k_pff_wv12_f32<<<(unsigned)((rows * 32 + 255) / 256), 256, 0, st>>>((float *)c, (const uint8_t *)dense, (const uint8_t *)rec, esc, rows, k);
        else k_pff_bf16_f32<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((float *)c, (const __nv_bfloat16 *)(w16 ? w16 : stage), wn);
        g_pff.used = at + ((wn * 4 + 255) & ~(size_t)255);
    }
    pff_x16(m, x, ldx, k, n, rows, false);  // (STBL_PF_FAST_XCHECK's line only)
    pff_gemm32(m, (const float *)c, rows, k, y, x, ldx, n, round_out);
    return true;
}
bool pff_bf16(stbl_model *m, const void *w16, int rows, int k, float *y, const float *x, int ldx, int n, bool round_out) {
    return pff_w16(m, w16, w16, nullptr, nullptr, nullptr, rows, k, y, x, ldx, n, round_out, [](uint16_t *) { return false; });
}
bool pff_wv12(stbl_model *m, const void *dense, const void *rec, const uint16_t *esc, int rows, int k, float *y, const float *x, int ldx, int n,
              bool round_out) {
    return pff_w16(m, dense, nullptr, dense, rec, esc, rows, k, y, x, ldx, n, round_out, [](uint16_t *) { return false; });
}

// An F11 block (core/f11_format.h; stbl_f11_decode: its BF16 values, bit for bit).
bool pff_f11(stbl_model *m, const void *blk, int rows, int k, float *y, const float *x, int ldx, int n, bool round_out) {
    return pff_w16(m, blk, nullptr, nullptr, nullptr, nullptr, rows, k, y, x, ldx, n, round_out,
                   [&](uint16_t *d) { return stbl_f11_decode(d, blk, rows, k, nullptr, m->st) != 0; });
}

// STBL_PF_FAST=1 or 2, an MXFP8 matrix (w, s as k_pff_mx8_bf16) on inputs the caller quantized to MXFP8 by the model's own rule
// (xq [n][k] E4M3, xsc [n][k / 32] E8M0, queued on the stream): both copied into BF16 exactly (the weights once a layer, in the
// arena) and a BF16 GEMM with FP32 accumulation, rounded to BF16 when round_out -- as STBL_PF_FAST=1 takes the 32 x 32-block FP8
// linears.
bool pff_mx8(stbl_model *m, const void *w, const void *s, int rows, int k, float *y, const uint8_t *xq, const uint8_t *xsc, int n, bool round_out) {
    if (pff_mode() < 1 || n < 32 || k % 32) return false;
    const size_t wn = (size_t)rows * k, xn = (size_t)n * k;
    cudaStream_t st = m->st;
    void *&w16 = g_pff.w[w];
    if (!w16) {
        if (!(w16 = pff_take(wn * 2))) {
            g_pff.w.erase(w), g_pff.exact++;
            return false;
        }
        k_pff_mx8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)w16, (const uint8_t *)w, (const uint8_t *)s, wn);
    }
    if (xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK((cudaFree)(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));  // (the process's, as pff_linear's: not the ledger's; pff_idle frees it)
    }
    k_pff_mx8_bf16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)g_pff.x16, xq, xsc, xn);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, w16, CUDA_R_16BF, k, g_pff.x16, CUDA_R_16BF, k, &zero, y,
                                           CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, st>>>(y, (size_t)n * rows);
    g_pff.fast++;
    return true;
}

// STBL_PF_FAST=4, grouped BF16 GEMMs (a recipe's routed experts): rows q0[g] .. q0[g] + cnt[g] - 1 of y [q][rows] = the BF16 matrix
// [rows][k] at slot[g] + at times those rows of the inputs (row r of x at xi[r], xi null: at r; rows ldx floats apart), for g < ne;
// the items' rows together are 0 .. q - 1. The inputs rounded to BF16 into g_pff.x16 (stbl_pf_gather16), one GEMM an item (BF16
// operands, FP32 accumulation and output), y rounded to BF16 when round_out. False (nothing queued): no cuBLAS handle, or q < 1.
bool pff_tc_items(stbl_model *m, int ne, const uint8_t *const *slot, uint64_t at, const int *q0, const int *cnt, const float *x, const int *xi,
                  int ldx, int rows, int k, float *y, int q, bool round_out) {
    if (!g_pff.h || q < 1) return false;
    cudaStream_t st = m->st;
    const size_t xn = (size_t)q * k;
    if (xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK((cudaFree)(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));  // (the process's, as pff_linear's: not the ledger's; pff_idle frees it)
    }
    stbl_pf_gather16(g_pff.x16, x, xi, ldx, k, q, st);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    for (int g = 0; g < ne; g++) {
        if (cnt[g] < 1) continue;
        const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, cnt[g], k, &one, slot[g] + at, CUDA_R_16BF, k,
                                               g_pff.x16 + (size_t)q0[g] * k, CUDA_R_16BF, k, &zero, y + (size_t)q0[g] * rows, CUDA_R_32F, rows,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    }
    if (round_out) k_pff_round<<<(unsigned)(((size_t)q * rows + 255) / 256), 256, 0, st>>>(y, (size_t)q * rows);
    g_pff.fast++;
    return true;
}

// STBL_PF_FAST=4: device scratch of at least bytes (its contents not kept from call to call; the process's, as x16: pff_idle frees
// it), grown as needed once the stream's work before is done. nullptr: no cuBLAS handle or no device memory for it.
void *pff_scratch(stbl_model *m, size_t bytes) {
    if (!g_pff.h) return nullptr;
    if (bytes > g_pff.scr_cap) {
        CK(cudaStreamSynchronize(m->st));
        if (g_pff.scr) CK((cudaFree)(g_pff.scr));
        g_pff.scr = nullptr, g_pff.scr_cap = 0;
        if ((cudaMalloc)(&g_pff.scr, bytes) != cudaSuccess) {
            cudaGetLastError();
            g_pff.scr = nullptr;
            return nullptr;
        }
        g_pff.scr_cap = bytes;
    }
    return g_pff.scr;
}

// STBL_PF_FAST_CHECK=N: the first N linears also run the fast path into scratch after the exact one, and a line gives the
// largest difference between the two outputs against the largest output (the exact outputs are the ones used).
void pff_check(stbl_model *m, const Linear &l, const float *y, const float *x, int n, bool round_out) {
    static int left = [] { const char *e = getenv("STBL_PF_FAST_CHECK"); return e && e[0] ? atoi(e) : 0; }();
    if (left <= 0 || n < 32) return;
    const int keep = g_pff.mode;
    if (g_pff.mode < 0) pff_mode();
    if (!g_pff.h) {
        g_pff.cap = (size_t)2 << 30;
        if (cublasCreate(&g_pff.h) != CUBLAS_STATUS_SUCCESS || (cudaMalloc)(&g_pff.arena, g_pff.cap) != cudaSuccess) return;
        stbl_ledger_on_idle(pff_idle);
    }
    g_pff.mode = 2;
    float *t;
    CK(cudaMalloc(&t, (size_t)n * l.rows * 4));
    const bool ok = pff_linear(m, l, t, x, n, round_out);
    g_pff.mode = keep < 0 ? 0 : keep;
    if (ok) {
        std::vector<float> a((size_t)n * l.rows), b(a.size());
        CK(cudaMemcpyAsync(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaMemcpyAsync(b.data(), t, b.size() * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        double md = 0, mx = 0, sd = 0, sa = 0;
        size_t nd = 0;
        for (size_t i = 0; i < a.size(); i++) {
            const double d = fabs((double)a[i] - b[i]);
            md = std::max(md, d), mx = std::max(mx, fabs((double)a[i])), sd += d, sa += fabs((double)a[i]), nd += d != 0;
        }
        fprintf(stderr, "stbl: STBL_PF_FAST_CHECK: %s %d x %d, %d positions%s: largest output %.4g, largest difference %.3g, mean difference / mean "
                "output %.3g, %.1f%% of outputs differ\n", l.type == DT_F8_E4M3 ? "FP8" : l.type == DT_BF16 ? "BF16" : "F32", l.rows, l.k, n,
                round_out ? " (rounded to BF16)" : "", mx, md, sa > 0 ? sd / sa : 0.0, 100.0 * nd / a.size());
        left--;
    } else {
        CK(cudaStreamSynchronize(m->st));
    }
    CK(cudaFree(t));
}
#else  // built without the headers: the mode is refused, everything else runs as before
double pff_load_reserve_gib() { return 0; }  // (a fast mode fails the prefill here)
void pff_valid(int mode) {
    if (mode < 0 || mode > 4)
        throw std::runtime_error("STBL_PF_FAST=" + std::to_string(mode) + ": not a mode (0 exact, 1 the FP8 linears, 2 every dense linear, 3 as 2 "
                                 "with the BF16 matrices as BF16 GEMMs, 4 as 3 with the attention and the experts on the tensor cores)");
}
void pff_set(int mode) {
    pff_valid(mode);
    if (mode > 0) throw std::runtime_error("STBL_PF_FAST: " "this build has no fast prefill: cublas_v2.h was not found when it was compiled");
}
int pff_mode() {
    static const int env = [] { const char *e = getenv("STBL_PF_FAST"); return e && e[0] ? atoi(e) : 0; }();
    pff_valid(env);
    if (env > 0) throw std::runtime_error("STBL_PF_FAST: " "this build has no fast prefill: cublas_v2.h was not found when it was compiled");
    return 0;
}
bool pff_tc() { return pff_mode() == 4; }  // (never: pff_mode refuses a fast mode here)
void pff_layer(stbl_model *) { pff_mode(); }  // (each layer of a pass comes here: a fast mode asked of this build fails the prefill, it is not ignored)
void *pff_take(size_t) { return nullptr; }
bool pff_linear(stbl_model *, const Linear &, float *, const float *, int, bool) { return false; }
bool pff_grouped_fp8(stbl_model *, float *, const void *, const void *, const float *, int, int, int, int, int, bool, int) { return false; }
template <class Dec>
bool pff_w16(stbl_model *, const void *, const void *, const void *, const void *, const uint16_t *, int, int, float *, const float *, int, int, bool,
             Dec &&) {
    return false;
}
bool pff_bf16(stbl_model *, const void *, int, int, float *, const float *, int, int, bool) { return false; }
bool pff_wv12(stbl_model *, const void *, const void *, const uint16_t *, int, int, float *, const float *, int, int, bool) { return false; }
bool pff_f11(stbl_model *, const void *, int, int, float *, const float *, int, int, bool) { return false; }
bool pff_mx8(stbl_model *, const void *, const void *, int, int, float *, const uint8_t *, const uint8_t *, int, bool) { return false; }
bool pff_tc_items(stbl_model *, int, const uint8_t *const *, uint64_t, const int *, const int *, const float *, const int *, int, int, int, float *,
                  int, bool) {
    return false;
}
void *pff_scratch(stbl_model *, size_t) { return nullptr; }
void pff_check(stbl_model *, const Linear &, const float *, const float *, int, bool) {}
#endif
