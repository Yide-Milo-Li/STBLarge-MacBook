// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano's layer-wise prefill (core/recipe.h pf_*; core/prefill_pass.cu runs the pass): every position of a pass through
// a core layer (the blocks before an MoE block, its mixer half, its MoE) before the next layer, so that each layer's routed
// experts are read once for the whole pass. Bit for bit the decode path: a sub-chunk of rows (p.sub) runs the decode path's own
// steps (recipe.cu, on Ml5State::pw, the prefill's rows) with the products of the resident matrices made by stbl_ml5_gemm_pf
// (BF16) and stbl_ml5_mx_gemm_pf (the MXFP8 trunk weights' codes), each column as the decode path computes it; the GDP
// convolution and recurrence step every position in order (the state committed after each sub-chunk, the last forward's kept
// records folded at a block's first sub-chunk); the attention writes its fp8 cache rows and index keys in place before the rows
// that read them, and selects with the decode path's kernels for up to Ml5Work::ga rows at a time. The routed experts: each pair's column through stbl_ml5_xpf (the
// arithmetic of the decode path's stbl_ml5_xgemv, many columns per weight read), act2, and fl(w y) kept per (position, rank):
// the terms stbl_ml5_xsum adds, which pf_combine adds in rank order. The blocks after the last MoE block run in pf_layer_end of
// the last layer. The pass's streams stay in Ml5State::pf_S (fp32, BF16 values). With the MTP draft head, its cache rows of the
// pass's positions follow in the same sub-chunks (mtp.cu pf_end; its rows in Ml5State::pf_mtp).
// The routed experts of a wide batch go to the tensor cores (ml5_expert_batch_tc, kernels_ml5_xtc.cu: the same outputs as
// stbl_ml5_xpf bit for bit; STBL_ML5_PF_XTC=0 off, =2 both and a comparison line a batch). STBL_PF_FAST=1..4 (prefill_fast.cu; off
// unless asked for) sends the resident matrices' products of 32 positions or more through cuBLAS: not bit for bit.
// STBL_PREFILL_LAYERWISE=0 turns it off (prompts then run as forwards of kMaxPos positions; the same values). For checks only:
// STBL_ML5_PF_G=0 makes the resident matrices' products with stbl_pf_strided (BF16) and stbl_ml5_mx_gemv_strided (MXFP8),
// STBL_ML5_PF_X=0 the routed experts' with stbl_ml5_xgemv (8 columns a matrix), all the same outputs, slower.
// Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after core/prefill.cu.

void Ml5Recipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    Ml5State &s = *ml5_of(m);
    const Ml5Cfg &k = s.c;
    const size_t N = p.ncap, S = std::min(p.sub, p.ncap);
    Ml5Work &w = s.pw;
    w = Ml5Work();
    w.pf = true;
    s.pf_S = a.dev(N * 3 * k.D);
    s.pf_eo = a.dev(N * m->c.topk * k.xw);
    w.dv = a.devi(4);
    w.rec[0] = w.rec[1] = a.dev(S * k.gH * ml5_rec_floats(k));  // every GDP block's records in turn
    w.rec_blk = 0;
    // the routed experts on the tensor cores (ml5_expert_batch): w1's limbs and t, w2's t
    const size_t PQ = (size_t)p.pairs_cap, XW = k.xw, I = m->c.inter;
    s.pf_xl = (int8_t *)a.dev((PQ * 3 * XW + 3) / 4);
    s.pf_xt1 = a.dev(PQ * (XW / 32)), s.pf_xt2 = a.dev(PQ * (I / 32));
    // the index scores of ga rows of ctx keys at a time: up to 64 MiB
    w.ga = (int)std::max<size_t>(1, std::min(S, ((size_t)64 << 20) / (4 * (size_t)std::max(m->ctx, 1))));
    ml5_rows(m, w, S, [&](size_t n) { return a.dev(n); }, [&](size_t n) { return a.devi(n); });
    // the MTP draft head's rows of its pass over the prompt (mtp.cu pf_end)
    s.pf_mtp = m->drafter && !strcmp(m->drafter->name(), "mtp") ? a.dev(S * 6 * k.D) : nullptr;
}

// The pass's start: the embeddings into the three streams of every row (p.tok_dev holds the tokens).
void Ml5Recipe::pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) {
    Ml5State &s = *ml5_of(m);
    const int D = s.c.D, S = p.sub;
    s.pf_n = n;
    s.pf_tokens.assign(tokens, tokens + n);
    if (m->pos == 0) ml5_zero_states(m);
    for (int j0 = 0; j0 < n; j0 += S) {
        const int sn = std::min(S, n - j0);
        if (m->emb.fd[0] >= 0) {
            CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
            const size_t row = (size_t)D * 2;
            for (int j = 0; j < sn; j++)
                if (!row_read(m->emb, (uint64_t)tokens[j0 + j], (uint8_t *)p.emb_stage + j * row))
                    throw std::runtime_error("embedding row read failed");
            CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
            stbl_pf_embed(s.pf_S + (size_t)j0 * 3 * D, p.emb_dev, nullptr, D, 3, sn, m->st);
        } else {
            stbl_pf_embed(s.pf_S + (size_t)j0 * 3 * D, m->embed, p.tok_dev + j0, D, 3, sn, m->st);
        }
    }
    if (QvMm *mm = stbl_qv_mm_find(m)) stbl_qv_mm_embed(mm, s.pf_S, m->pos, n, D, 3, m->st);  // [IMG] tokens: their features
}

// The prefill's rows j0.. (the streams, x_sc into p.xn) and device words: positions from m->pos + j0; the last forward's kept
// GDP records are folded at each block's first sub-chunk (j0 0) only.
void ml5_pf_rows(stbl_model *m, PfState &p, int j0) {
    Ml5State &s = *ml5_of(m);
    s.pw.S = s.pf_S + (size_t)j0 * 3 * s.c.D, s.pw.xn = p.xn;
    ml5_words(m, s.pw.dv, m->pos + j0, j0 == 0 ? m->rec_pend : 0);
}

// Rows j0 .. j0 + sn - 1 of layer il up to the FFN input, as front: the blocks before its MoE block, then that block's mixer
// half (x_sc into p.xn, x_f kept in pw.xf for pf_shared).
void Ml5Recipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    Ml5State &s = *ml5_of(m);
    ml5_pf_rows(m, p, j0);
    for (int b = s.first[il]; b < s.moe_blk[il]; b++) ml5_block(m, s.pw, b, sn);
    ml5_mixer_half(m, s.pw, s.blk[s.moe_blk[il]], sn);
}

// The shared expert's output on x_f into p.shared rows j0.., the routed experts' input (expert_input, in_quant) into p.xq rows j0..
// (width xw).
void Ml5Recipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    Ml5State &s = *ml5_of(m);
    const Ml5Block &B = s.blk[s.moe_blk[il]];
    const int D = s.c.D, XW = s.c.xw;
    ml5_mlp(m, s.pw, B, s.pw.xf, p.shared + (size_t)j0 * D, sn);
    ml5_gemv(m, s.pw, s.pw.lat, B.down, p.xn, XW, D, sn);
    stbl_ml5_qdq(p.xq + (size_t)j0 * XW, s.pw.lat, sn * XW, m->st);
}

// ml5_expert_batch on the tensor cores (STBL_ML5_PF_XTC, default 1; models/mistral_large5/kernels_ml5_xtc.cu): each matrix's
// products by stbl_ml5_xtc on its inputs' limbs, the same outputs as stbl_ml5_xpf bit for bit. check (STBL_ML5_PF_XTC=2): the
// products by stbl_ml5_xpf as before give the outputs, stbl_ml5_xtc's go into scratch and are compared word for word, a line a
// batch (the flagged blocks, the differing outputs).
__global__ void k_ml5_xtc_cmp(const float *a, const float *b, size_t n, unsigned long long *cnt) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && __float_as_uint(a[i]) != __float_as_uint(b[i])) atomicAdd(cnt, 1ull);
}
void ml5_expert_batch_tc(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, cudaStream_t st, bool check) {
    Ml5State &s = *ml5_of(m);
    const int XW = s.c.xw, I = m->c.inter;
    Ml5XpfArgs a{};
    auto mats = [&](uint64_t at, int rows, int k) {
        for (int g = 0; g < b.ne; g++) {
            a.w[g] = b.slot[g] + at, a.s[g] = a.w[g] + (size_t)rows * k / 2;
            if (m->nur_n)
                if (const uint8_t *ns = nur_scales(m, a.w[g])) a.s[g] = ns;
            a.q0[g] = b.q0[g], a.cnt[g] = b.cnt[g];
        }
    };
    static unsigned long long *cnt = nullptr;  // check: [0] flagged blocks, [1] differing w1 outputs, [2] w2's
    static float *y1 = nullptr, *y2 = nullptr;
    static size_t cap = 0;
    if (check) {
        // (the process's scratch, as core/pf_fast.cu's: not the model's ledger)
        if (!cnt) CK((cudaMalloc)(&cnt, 3 * sizeof *cnt));
        if ((size_t)b.q > cap) {
            CK(cudaStreamSynchronize(st));
            if (y1) {
                CK((cudaFree)(y1));
                CK((cudaFree)(y2));
            }
            cap = b.q;
            CK((cudaMalloc)(&y1, cap * I * 4));
            CK((cudaMalloc)(&y2, cap * XW * 4));
        }
        CK(cudaMemsetAsync(cnt, 0, 3 * sizeof *cnt, st));
    }
    mats(xs.mat_at[0], I, XW);
    a.x = p.xq, a.xrow = p.xi, a.ldx = XW, a.y = p.g, a.ldy = I;
    stbl_ml5_xtc_limbs(s.pf_xl, s.pf_xt1, p.xq, p.xi, XW, XW, b.q, check ? cnt : nullptr, st);
    if (check) {
        stbl_ml5_xpf(a, b.ne, b.widest, I, XW, st);
        a.y = y1;
        stbl_ml5_xtc(a, b.ne, b.widest, I, XW, s.pf_xl, s.pf_xt1, 0, st);
        k_ml5_xtc_cmp<<<(unsigned)(((size_t)b.q * I + 255) / 256), 256, 0, st>>>(p.g, y1, (size_t)b.q * I, cnt + 1);
    } else {
        stbl_ml5_xtc(a, b.ne, b.widest, I, XW, s.pf_xl, s.pf_xt1, 0, st);
    }
    stbl_ml5_act(p.mid, I, p.g, I, I, b.q, 1, st);
    mats(xs.mat_at[1], XW, I);
    a.x = p.mid, a.xrow = nullptr, a.ldx = I, a.y = p.u, a.ldy = XW;
    int8_t *L2 = (int8_t *)p.g;  // [q][3][inter] int8: p.g's room (q inter floats), free after act2
    stbl_ml5_xtc_limbs(L2, s.pf_xt2, p.mid, nullptr, I, I, b.q, check ? cnt : nullptr, st);
    if (check) {
        stbl_ml5_xpf(a, b.ne, b.widest, XW, I, st);
        a.y = y2;
        stbl_ml5_xtc(a, b.ne, b.widest, XW, I, L2, s.pf_xt2, 0, st);
        k_ml5_xtc_cmp<<<(unsigned)(((size_t)b.q * XW + 255) / 256), 256, 0, st>>>(p.u, y2, (size_t)b.q * XW, cnt + 2);
        unsigned long long h[3];
        CK(cudaMemcpyAsync(h, cnt, sizeof h, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        fprintf(stderr, "stbl: STBL_ML5_PF_XTC=2: %d pairs of %d experts: %llu of %llu blocks flagged; differing outputs: w1 %llu of %zu, w2 %llu of %zu\n",
                b.q, b.ne, h[0], (unsigned long long)b.q * (XW / 32 + I / 32), h[1], (size_t)b.q * I, h[2], (size_t)b.q * XW);
    } else {
        stbl_ml5_xtc(a, b.ne, b.widest, XW, I, L2, s.pf_xt2, 0, st);
    }
    stbl_ml5_pf_scatter(s.pf_eo, p.u, p.yi, p.wts, b.q, XW, st);
}

// A group of experts over many pairs (core/prefill_pass.cu): w1 on each pair's input row of p.xq (8 columns a matrix entry, as
// the decode path's launches: each column alone), act2, w2, then fl(w y) into pf_eo row yi (position * topk + rank).
void ml5_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    Ml5State &s = *ml5_of(m);
    const int XW = s.c.xw, I = m->c.inter;
    static const int fast = [] {
        const char *e = getenv("STBL_ML5_PF_X");
        return e && e[0] ? atoi(e) : 1;
    }();
    if (fast) {
        static const int tc = [] {
            const char *e = getenv("STBL_ML5_PF_XTC");
            return e && e[0] ? atoi(e) : 1;
        }();
        // (a batch of fewer than 12 pairs an expert on average: stbl_ml5_xpf's 8-column tiles are faster there, the same outputs)
        if ((tc == 1 && b.q >= 12 * b.ne) || tc == 2) {
            ml5_expert_batch_tc(m, p, xs, b, st, tc == 2);
            return;
        }
        Ml5XpfArgs a{};
        auto mats = [&](uint64_t at, int rows, int k) {
            for (int g = 0; g < b.ne; g++) {
                a.w[g] = b.slot[g] + at, a.s[g] = a.w[g] + (size_t)rows * k / 2;
                if (m->nur_n)
                    if (const uint8_t *ns = nur_scales(m, a.w[g])) a.s[g] = ns;
                a.q0[g] = b.q0[g], a.cnt[g] = b.cnt[g];
            }
        };
        mats(xs.mat_at[0], I, XW);
        a.x = p.xq, a.xrow = p.xi, a.ldx = XW, a.y = p.g, a.ldy = I;
        stbl_ml5_xpf(a, b.ne, b.widest, I, XW, st);
        stbl_ml5_act(p.mid, I, p.g, I, I, b.q, 1, st);
        mats(xs.mat_at[1], XW, I);
        a.x = p.mid, a.xrow = nullptr, a.ldx = I, a.y = p.u, a.ldy = XW;
        stbl_ml5_xpf(a, b.ne, b.widest, XW, I, st);
        stbl_ml5_pf_scatter(s.pf_eo, p.u, p.yi, p.wts, b.q, XW, st);
        return;
    }
    auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof) {
        std::vector<const void *> w;
        std::vector<int> nc;
        std::vector<const float *> x;
        std::vector<float *> y;
        auto flush = [&] {
            if (!w.empty()) ml5_expert_gemv(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
            w.clear(), nc.clear(), x.clear(), y.clear();
        };
        for (int g = 0; g < b.ne; g++)
            for (int a0 = 0; a0 < b.cnt[g]; a0 += kMl5XCols) {
                const int cn = std::min((int)kMl5XCols, b.cnt[g] - a0);
                w.push_back(b.slot[g] + at), nc.push_back(cn);
                for (int cc = 0; cc < kMl5XCols; cc++) {
                    const int q = b.q0[g] + a0 + std::min(cc, cn - 1);
                    x.push_back(xof(q)), y.push_back(yof(q));
                }
                if ((int)w.size() == kMl5XMats) flush();
            }
        flush();
    };
    cols(xs.mat_at[0], I, XW, [&](int q) { return (const float *)p.xq + (size_t)p.xi_h[q] * XW; }, [&](int q) { return p.g + (size_t)q * I; });
    stbl_ml5_act(p.mid, I, p.g, I, I, b.q, 1, st);
    cols(xs.mat_at[1], XW, I, [&](int q) { return (const float *)p.mid + (size_t)q * I; }, [&](int q) { return p.u + (size_t)q * XW; });
    stbl_ml5_pf_scatter(s.pf_eo, p.u, p.yi, p.wts, b.q, XW, st);
}

// expert_combine on rows j0..: the routed experts' sum (stbl_ml5_xsum's) into p.lat, the latent norm, up, + the shared expert's
// output, into p.sub_out.
void Ml5Recipe::pf_combine(stbl_model *m, PfState &p, int il, int j0, int sn) {
    Ml5State &s = *ml5_of(m);
    const Ml5Block &B = s.blk[s.moe_blk[il]];
    const int D = s.c.D, XW = s.c.xw, K = m->c.topk;
    stbl_ml5_xsum_pre(p.lat, s.pf_eo + (size_t)j0 * K * XW, sn, K, XW, m->st);
    stbl_ml5_rmsn(s.pw.rn, XW, p.lat, XW, B.rnorm, s.c.eps, XW, sn, 1, m->st);
    ml5_gemv(m, s.pw, s.pw.upo, B.up, s.pw.rn, D, XW, sn);
    stbl_ml5_add(p.sub_out, p.shared + (size_t)j0 * D, s.pw.upo, sn * D, m->st);
}

// The MoE FFN's write of p.sub_out into the streams of rows j0..
void Ml5Recipe::pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) {
    Ml5State &s = *ml5_of(m);
    const Ml5Block &B = s.blk[s.moe_blk[il]];
    stbl_ml5_write(s.pf_S + (size_t)j0 * 3 * s.c.D, p.sub_out, B.fw, B.fret, s.c.D, sn, m->st);
}

// After the last layer: the blocks after the last MoE block (final_hidden's) on every row, sub-chunk by sub-chunk.
void Ml5Recipe::pf_layer_end(stbl_model *m, PfState &p, int il) {
    Ml5State &s = *ml5_of(m);
    if (il != m->c.layers - 1 || s.tail >= (int)s.blk.size()) return;
    for (int j0 = 0; j0 < s.pf_n; j0 += p.sub) {
        const int sn = std::min(p.sub, s.pf_n - j0);
        ml5_pf_rows(m, p, j0);
        for (int b = s.tail; b < (int)s.blk.size(); b++) ml5_block(m, s.pw, b, sn);
    }
}

// final_hidden's readout of row j into p.xn.
void Ml5Recipe::pf_final(stbl_model *m, PfState &p, int j) {
    Ml5State &s = *ml5_of(m);
    stbl_ml5_read(p.xn, s.pf_S + (size_t)j * 3 * s.c.D, Ml5F3{{s.rd_final[0], s.rd_final[1], s.rd_final[2]}}, m->out_norm, s.c.eps,
                  s.c.D, 1, m->st);
}
