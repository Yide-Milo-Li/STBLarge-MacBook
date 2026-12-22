// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// STBL_PF_FAST (core/pf_fast.cu; docs/cluster/06-fast-dense-prefill.md) on NemoChonk-Nano's layer-wise prefill: a sub-chunk's
// trunk products through cuBLAS GEMMs on the tensor cores. NOT bit for bit the decode path (the same products, added in another
// order), so off unless asked for: STBL_PF_FAST unset or 0 runs the exact kernels as before; stbl_prefill_fast and `stblarge serve
// --prefill exact|fast` switch it at run time. As the other models' (models/qwen4_exp/prefill_fast.cu, models/hy_v4_flash/prefill.cu):
//   mode 1: the MXFP8 trunk weights (attention wq / wk / wv / wo, indexer wq_b, dense FFN and shared expert w1 / w2, mtp_linear
//           when the head's prefill takes this path): their served values code x 2^e, exact in BF16, once a layer into the arena,
//           and their inputs, MXFP8-quantized by the model's own rule (BF16 values), as a BF16 GEMM with fp32 accumulation, BF16 out;
//   mode 2: also the BF16 matrices (GDP in-proj and wo, latent down / up, indexer wk / weights_proj) as fp32 GEMMs on the
//           weights widened to fp32 and the fp32 inputs (BF16 values);
//   mode 3 and 4: those as BF16 GEMMs (their inputs are BF16 values, so the same numbers as mode 2's).
// A pass of fewer than 32 positions (a short prompt, a turn's few new tokens) and a weight the arena cannot hold take the exact
// kernels. The routed experts keep their exact tensor-core products (kernels_ml5_xtc.cu), the attention and the indexer their
// exact kernels: neither is a dense linear. STBL_PF_FAST_CHECK=N: the first N products of the prefill also run the fast path into
// scratch and a line gives how the outputs differ (the exact outputs are used).
// Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace (model.cuh's prefill part), after core/pf_fast.cu;
// recipe.cu's ml5_gemv calls it.

#ifdef STBL_HAVE_CUBLAS
bool ml5_pff_gemv(stbl_model *m, float *y, const void *W, const uint8_t *E, const float *x, int rows, int k, int n) {
    const int mode = pff_mode();
    if (!mode || n < 32) return false;
    if (E) {
        void *&w16 = g_pff.w[W];
        if (!w16) {
            const size_t wn = (size_t)rows * k;
            if (!(w16 = pff_take(wn * 2))) {
                g_pff.w.erase(W), g_pff.exact++;
                return false;
            }
            // (k_pff_mx8_bf16 reads the exponent of value i at E[i / 32]: [rows][k / 32] for k a multiple of 32, as stored)
            k_pff_mx8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, m->st>>>((__nv_bfloat16 *)w16, (const uint8_t *)W, E, wn);
        }
        pff_gemm16(m, w16, rows, k, y, x, k, n, true);
        return true;
    }
    return mode >= 2 && pff_bf16(m, W, rows, k, y, x, k, n, true);
}

// STBL_PF_FAST_CHECK=N (core/pf_fast.cu pff_check's line, for this recipe's matrices): after the exact product y, the fast one
// (the mode in use, or 2 when the prefill is exact: the MXFP8 weights as BF16 GEMMs, the BF16 ones as fp32 GEMMs) into scratch.
void ml5_pff_check(stbl_model *m, const float *y, const void *W, const uint8_t *E, const float *x, int rows, int k, int n) {
    static int left = [] {
        const char *e = getenv("STBL_PF_FAST_CHECK");
        return e && e[0] ? atoi(e) : 0;
    }();
    if (left <= 0 || n < 32) return;
    const int keep = pff_mode();
    if (!g_pff.h) {
        g_pff.cap = (size_t)2 << 30;
        if (cublasCreate(&g_pff.h) != CUBLAS_STATUS_SUCCESS || (cudaMalloc)(&g_pff.arena, g_pff.cap) != cudaSuccess) return;
        stbl_ledger_on_idle(pff_idle);
    }
    if (!keep && g_pff.used) {  // (the exact prefill does not empty the arena at each layer: here, before the check's weight)
        CK(cudaStreamSynchronize(m->st));
        g_pff.used = 0, g_pff.w.clear();
    }
    g_pff.mode = keep ? keep : 2;
    float *t;
    CK((cudaMalloc)(&t, (size_t)n * rows * 4));
    const bool ok = ml5_pff_gemv(m, t, W, E, x, rows, k, n);
    g_pff.mode = keep;
    if (ok) {
        std::vector<float> a((size_t)n * rows), b(a.size());
        CK(cudaMemcpyAsync(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaMemcpyAsync(b.data(), t, b.size() * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        double md = 0, mx = 0, sd = 0, sa = 0;
        size_t nd = 0;
        for (size_t i = 0; i < a.size(); i++) {
            const double d = fabs((double)a[i] - b[i]);
            md = std::max(md, d), mx = std::max(mx, fabs((double)a[i])), sd += d, sa += fabs((double)a[i]), nd += d != 0;
        }
        fprintf(stderr, "stbl: STBL_PF_FAST_CHECK: %s %d x %d, %d positions (rounded to BF16): largest output %.4g, largest difference %.3g, "
                "mean difference / mean output %.3g, %.1f%% of outputs differ\n", E ? "MXFP8" : "BF16", rows, k, n, mx, md, sa > 0 ? sd / sa : 0.0,
                100.0 * nd / a.size());
        left--;
    } else {
        CK(cudaStreamSynchronize(m->st));
    }
    CK((cudaFree)(t));
}
#else  // built without cuBLAS: core/pf_fast.cu refuses a fast mode; the exact kernels always
bool ml5_pff_gemv(stbl_model *, float *, const void *, const uint8_t *, const float *, int, int, int) { return false; }
void ml5_pff_check(stbl_model *, const float *, const void *, const uint8_t *, const float *, int, int, int) {}
#endif
