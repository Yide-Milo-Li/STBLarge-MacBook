// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano's routed experts (core/expert_store.h ExpertOp; the mistral_large5 recipe): LatentMoE at the latent width 768,
// non-gated, each expert w1 [4096][768] and w2 [768][4096] as the checkpoint's MXFP4 codes (two a byte, the even element in the low
// nibble) with an E8M0 scale per 32, read straight from the shards. W4A8 as the official serves them (ML5/flashinfer_cutedsl_
// mxfp4_moe.py, ref/run_ref_nemochonk.py Model.moe): the latent input MXFP8-quantized, h = W1 z in fp32, act = bf16(relu(16
// tanh(h / 16))^2) MXFP8-quantized, y = W2 act in fp32, the routing weights on the outputs, r = sum of w y in fp32 in rank order;
// the recipe's expert_combine takes bf16(r) on (routed_expert_norm, routed_expert_up_proj, + the shared expert).
// The core's two-matrix form (ExpertOp::matrices 2) is for a merged gate / up of 2 inter rows: the products of "matrix 0" are
// asked for 2 inter rows and only w1's inter are computed (into the first half of each pair's row, which act2 reads).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

int g_ml5_inter = 0;  // the routed experts' hidden width (one model a process)

void ml5_expert_in(float *dst, const float *x, int count, cudaStream_t st) { stbl_ml5_qdq(dst, x, count, st); }

// n matrices of rows x k at w[j] (codes, then their scales, in the slot), nc[j] columns each.
void ml5_expert_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y,
                     int n, int rows, int k) {
    if (rows == 2 * g_ml5_inter) rows = g_ml5_inter;  // w1: its own rows (see above)
    Ml5XArgs a{};
    for (int j = 0; j < n; j++) {
        a.w[j] = (const uint8_t *)w[j];
        a.s[j] = (const uint8_t *)w[j] + (size_t)rows * k / 2;
        if (m->nur_n)
            if (const uint8_t *ns = nur_scales(m, w[j])) a.s[j] = ns;  // STBL_NURSERY: a nursery slot's scales are elsewhere
        a.nc[j] = nc[j];
        for (int c = 0; c < nc[j]; c++) a.x[j * kMl5XCols + c] = x[j * 8 + c], a.y[j * kMl5XCols + c] = y[j * 8 + c];
    }
    stbl_ml5_xgemv(a, n, rows, k, m->st);
}

// cnt pairs: h (the first inter values of each 2 inter row) -> the clamped squared ReLU, MXFP8-quantized (the down projection's
// input); no weights (kOnOutput).
void ml5_expert_act2(float *mid, const float *gu, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {
    stbl_ml5_act(mid, inter, gu, 2 * inter, inter, cnt, 1, st);
}
void ml5_expert_mid(float *mid, int count, cudaStream_t st) {}  // act2 quantized already

void ml5_expert_sum(float *out, const float *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim,
                    cudaStream_t st) {
    Ml5SumW sw{};
    for (int i = 0; i < n * K; i++) sw.w[i] = w[i];
    stbl_ml5_xsum(out, eo, sw, n, K, dim, st);
}

// The layer-wise prefill's form (models/mistral_large5/prefill.cu): the pairs' products as the decode path's columns, their
// weighted outputs fl(w y) into Ml5State::pf_eo; the sum (pf_sum: nothing) is the recipe's pf_combine's.
void ml5_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);
void ml5_expert_pf_sum(float *out, const void *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim,
                       cudaStream_t st) {}

const ExpertOp kMl5ExpertOp = {2, WeightAt::kOnOutput, true, false, ml5_expert_in, ml5_expert_gemv, nullptr, ml5_expert_mid,
                               ml5_expert_act2, ml5_expert_sum, ml5_expert_batch, ml5_expert_pf_sum, SumOrder::kRecipe};

// The routed experts' segment table (core/expert_store.h) of the MoE block whose tensors are pre* (layers.<s>., the MTP head's
// mtp_layers.0.): per expert pre experts.<e>.w1 / .w2, codes (U8 [rows][k / 2]) and scales (U8 [rows][k / 32]) in one shard: two segments with scales (16 code bytes per scale
// byte), each matrix's codes then its scales in the slot (256-aligned).
void ml5_expert_srcs(const StDir &f, Layer &l, const std::string &pre, int experts, int inter, int xw) {
    const char *nm[2] = {"w1", "w2"};
    const uint64_t rows[2] = {(uint64_t)inter, (uint64_t)xw}, ks[2] = {(uint64_t)xw, (uint64_t)inter};
    ExpertLayout &xs = l.xs;
    xs.nseg = xs.matrices = 2;
    uint64_t at = 0;
    for (int p = 0; p < 2; p++) {
        ExpSeg &g = xs.seg[p];
        g.bytes = rows[p] * ks[p] / 2;
        xs.src[p].resize(experts);
        for (int e = 0; e < experts; e++) {
            const std::string n = pre + "experts." + std::to_string(e) + "." + nm[p];
            const StTensor *t = f.tensor(n + ".weight"), *sc = f.tensor(n + ".weight_scale");
            // U8 is not one of StTensor's types (~0u): checked by shape and bytes
            if (!t || !sc || t->dims.size() != 2 || t->dims[0] != ks[p] / 2 || t->dims[1] != rows[p] || t->nbytes != g.bytes ||
                sc->dims.size() != 2 || sc->dims[0] != ks[p] / 32 || sc->dims[1] != rows[p] || sc->nbytes != g.bytes / 16 ||
                t->shard != sc->shard)
                throw std::runtime_error("mistral_large5: unexpected routed expert tensor " + n + " (MXFP4 codes [" + std::to_string(rows[p]) +
                                         "][" + std::to_string(ks[p] / 2) + "] and scales in one shard expected)");
            xs.src[p][e] = {t->shard, t->offset, sc->offset};
        }
        g.at = at, g.scale_at = at + g.bytes, g.sdiv = 16, g.mat = (int8_t)p;
        xs.mat_at[p] = at;
        at += (g.bytes + g.bytes / 16 + 255) / 256 * 256;
    }
    xs.slot = at;
    xs.piece_read = kPiece + kPiece / 16;
}
