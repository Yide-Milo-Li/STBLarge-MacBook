// split_engine.py: stbl/model.cu lines 4174-4193, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The routed experts' SwiGLU (gate clamped above, up both ways at swiglu_limit) times their routing weights, quantized to
// FP8 per 32 for the down projection in the same launch when q.
void ds_expert_act(float *mid, const float *g, const float *u, const float *w, int cnt, float limit, int inter, bool q,
                   cudaStream_t st) {
    if (q) stbl_swiglu_q_batch(nullptr, mid, g, u, w, cnt, limit, inter, st);
    else stbl_swiglu_batch(mid, g, u, w, cnt, limit, inter, st);
}

// The routed experts' products of a launch: n matrices w[j] of rows x k (each its region of a cache slot), as
// stbl_gemv_mxfp4_cols takes them, in the cache's layout. STBL_NURSERY: a nursery expert's scales are elsewhere, and matrices
// whose codes are not 16-byte aligned (the slower loads) get their own launch.
void ds_expert_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x,
                    float *const *y, int n, int rows, int k) {
    std::vector<const void *> s(n);
    int odd = 0;
    for (int j = 0; j < n; j++) {
        s[j] = (const uint8_t *)w[j] + (size_t)rows * k / 2;
        if (!m->nur_n) continue;
        if (const uint8_t *ns = nur_scales(m, w[j])) s[j] = ns;
        odd += ((uintptr_t)w[j] & 15) != 0;
    }
    if (odd == 0 || odd == n) return stbl_gemv_mxfp4_cols_split(w.data(), s.data(), nc, x, y, n, rows, k, m->st);
    for (int a = 0; a < 2; a++) {  // the aligned ones, then the others
        std::vector<const void *> w2, s2;
        std::vector<int> nc2;
        std::vector<const float *> x2;
        std::vector<float *> y2;
        for (int j = 0; j < n; j++) {
            if ((((uintptr_t)w[j] & 15) != 0) != (a == 1)) continue;
            w2.push_back(w[j]), s2.push_back(s[j]), nc2.push_back(nc[j]);
            x2.insert(x2.end(), x + (size_t)j * 8, x + (size_t)j * 8 + 8);
            y2.insert(y2.end(), y + (size_t)j * 8, y + (size_t)j * 8 + 8);
        }
        stbl_gemv_mxfp4_cols_split(w2.data(), s2.data(), nc2.data(), x2.data(), y2.data(), (int)w2.size(), rows, k, m->st);
    }
}

// The kernels' C entry points behind C++ functions (the table holds C++ function pointers).
void ds_expert_in(float *dst, const float *x, int count, cudaStream_t st) { stbl_act_quant_fp8_to(dst, x, count, st); }
void ds_expert_mid(float *mid, int count, cudaStream_t st) { stbl_act_quant_fp8(mid, count, st); }
void ds_expert_sum(float *out, const float *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim,
                   cudaStream_t st) {
    stbl_moe_sum(out, eo, shared, n, K, dim, st);
}

// STBL_PF_PARTS U (prefill_dense.cu pf_layer / pf_back / pf_end): while on, the prefill's sum is held for the pf_back that follows it, which
// runs it in its pass over hb (pf_fold2.cu stbl_pf_sum_back) or, when that does not take it, as below first.
struct DsSumHeld {
    float *out;
    const void *eo;
    const float *shared;
    int n, K, dim;
    bool on, held;
} g_ds_sum = {};
void ds_expert_pf_sum(float *out, const void *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim,
                      cudaStream_t st) {
    if (g_ds_sum.on) {
        g_ds_sum = {out, eo, shared, n, K, dim, true, true};
        return;
    }
    stbl_pf_moe_sum(out, eo, shared, n, K, dim, st);
}
void ds_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);  // prefill_dense.cu

// MXFP4 experts (the multi-column MXFP4 kernels), FP8 inputs, weights in the SwiGLU, fp32 sum in rank order; in the prefill
// the tree GEMM's MXFP4 form.
const ExpertOp kDsExpertOp = {3, WeightAt::kInAct, true, false, ds_expert_in, ds_expert_gemv, ds_expert_act, ds_expert_mid, nullptr,
                              ds_expert_sum, ds_expert_batch, ds_expert_pf_sum};

// The routed experts' segment table (core/expert_store.h) from the checkpoint under `pre` (layers.L. / mtp.S.): gate w1,
// up w3, down w2, each FP4 codes (I8 [rows][cols / 2], value 2i in the low nibble) and E8M0 scales ([rows][cols / 32]) in
// one shard: three segments with scales (16 code bytes per scale byte). A cache slot holds each matrix as its codes, then
// its scales; returns the slot bytes.
uint64_t expert_srcs(const StDir &f, Layer &l, const std::string &pre, int experts) {
    const char *w[3] = {"w1", "w3", "w2"};
    ExpertLayout &xs = l.xs;
    xs.nseg = xs.matrices = 3;
    uint64_t at = 0;
    for (int p = 0; p < 3; p++) {
        ExpSeg &g = xs.seg[p];
        xs.src[p].resize(experts);
        for (int e = 0; e < experts; e++) {
            const std::string n = pre + "ffn.experts." + std::to_string(e) + "." + w[p];
            const StTensor *t = f.tensor(n + ".weight"), *s = f.tensor(n + ".scale");
            if (!t || !s || t->type != DT_I8 || s->type != DT_F8_E8M0 || t->nbytes != s->nbytes * 16 ||
                t->shard != s->shard || (e && t->nbytes != g.bytes))
                throw std::runtime_error("unexpected expert tensor " + n);
            xs.src[p][e] = {t->shard, t->offset, s->offset};
            g.bytes = t->nbytes;
        }
        g.at = at, g.scale_at = at + g.bytes, g.sdiv = 16, g.mat = (int8_t)p;
        xs.mat_at[p] = at;
        at += g.bytes + g.bytes / 16;
    }
    xs.slot = at;
    xs.piece_read = kPiece + kPiece / 16;
    return xs.slot;
}
