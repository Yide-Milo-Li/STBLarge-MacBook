// Hy4-flash's layer-wise prefill (core/recipe.h pf_*; core/prefill_pass.cu runs the pass): every position of a pass through a
// layer before the next layer, so the routed experts are read once per layer for the whole pass (ExpertOp::batch,
// models/hy_v4_flash/experts.cu). Bit for bit the decode path: the dense part of a sub-chunk runs in groups of kMaxPos positions
// through the decode path's own steps (iHC, the attention with its cache writes in position order, Engram), and the products
// the decode path makes with stbl_gemv_bf16_n are made with stbl_pf_strided, each column as stbl_gemv_bf16 computes it. The
// pass's streams stay in HyPf::S (fp32, BF16 values). Not a compile unit: stbl/prefill.cuh includes it inside the anonymous
// namespace, after core/prefill.cu.

// STBL_PF_FAST=2 (core/pf_fast.cu): a resident matrix's product on n packed columns (x [n][k], y [n][rows]) as an FP32 GEMM on its
// exact F32 values, from BF16 or its wv12 form (STBL_F12_RES); not bit for bit the decode path. false: the caller's exact kernels.
bool hy_pff(stbl_model *m, const Linear &l, float *y, const float *x, int n) {
    if (l.type == DT_BF16) return pff_bf16(m, l.w, l.rows, l.k, y, x, l.k, n, true);
    if (l.type != kHyWv12) return false;
    return pff_wv12(m, l.w, l.s, (const uint16_t *)((const uint8_t *)l.s + (size_t)l.rows * wv12::kRec), l.rows, l.k, y, x, l.k, n, true);
}

// stbl_pf_strided's product of a BF16 matrix (rows x k at w), the fast one first when the columns are packed.
void hy_pf_bf16(stbl_model *m, const Linear &l, float *y, const float *x, int ldx, int ldy, int rows, int k, int sn) {
    if (ldx == l.k && ldy == l.rows && rows == l.rows && k == l.k && hy_pff(m, l, y, x, sn)) return;
    stbl_pf_strided(y, l.w, 1, nullptr, x, ldx, ldy, rows, k, sn, 1, 0, m->st);
}

void HyRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    const Cfg &c = m->c;
    const HyCfg &h = hy_of(m)->c;
    HyPf &f = hy_of(m)->pf;
    const size_t N = p.ncap, S = std::min(p.sub, p.ncap), H = (size_t)c.hc * c.dim;
    f.S = a.dev(N * H), f.post = a.dev(N * c.hc);
    f.dg = a.dev(S * h.dense_inter), f.du = a.dev(S * h.dense_inter), f.up = a.dev(S * c.dim);
    f.gu = a.dev((size_t)p.pairs_cap * 2 * c.inter), f.dout = a.dev((size_t)p.pairs_cap * c.xw);
    if (!h.eng_layers.empty())
        a.host(f.eng_stage, h.eng_layers.size() * N * (size_t)(h.eng_ngram - 1) * h.eng_heads * h.eng_hd * 2);
}

// The pass's start: the tokens' history and padding mask; their Engram rows read in the background (first Engram layer first,
// positions in order: eng_done[li * n + j]); the embeddings into every copy of the streams (p.tok_dev holds the tokens).
void HyRecipe::pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    HyPf &f = s.pf;
    const int S = p.sub;
    const size_t H = (size_t)c.hc * c.dim;
    f.n = n;
    const HyMm *mx = hy_mm_begin(m);  // the sequence's images (images.cu)
    const int img = mx ? mx->img : -1, vid = mx ? mx->vid : -1;
    f.mask.assign(n, 1);
    for (int j = 0; j < n; j++) s.history.push_back(tokens[j]), f.mask[j] = tokens[j] != h.eng_pad && tokens[j] != img && tokens[j] != vid;
    const int nl = (int)h.eng_layers.size(), per = (h.eng_ngram - 1) * h.eng_heads;
    f.eng_done.reset(new std::atomic<uint8_t>[std::max(1, nl * n)]());
    if (nl) {
        if (s.eng_ring.ur) row_reap(s.eng_ring, -1);  // the last forward's ring reads
        RowBatch rb;  // STBL_ENG_DIRECT bit 1: O_DIRECT
        for (int li = 0; li < nl; li++) rb.tab.push_back(&s.layer[h.eng_layers[li]].eng_rows);
        rb.n = n, rb.rows = per, rb.ncap = (size_t)p.ncap, rb.stage = f.eng_stage;
        rb.first = (int64_t)s.history.size() - n;
        rb.rows_of = [](const void *ctx, int li, int64_t q) {
            const HyState &y = *hy_of((const stbl_model *)ctx);
            std::vector<int64_t> r((size_t)(y.c.eng_ngram - 1) * y.c.eng_heads);
            hy_engram_hash(y, li).rows(y.history.data(), q, r.data());
            return r;
        };
        rb.ctx = m, rb.direct = (s.eng_direct & 1) != 0, rb.align = m->dio_align;
        if (pff_part(kPfpEngram)) rb.threads = pff_engram_threads(rb.threads);  // STBL_PF_ENGRAM_THREADS
        f.eng_read =pff_part(kPfpEngram) ? pff_row_batch_dedup(rb, f.eng_done.get()) : row_batch_read(rb, f.eng_done.get());  // STBL_PF_PARTS e
    }
    for (int j0 = 0; j0 < n; j0 += S) {
        const int sn = std::min(S, n - j0);
        if (m->emb.fd[0] >= 0) {
            CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
            const size_t row = (size_t)c.dim * 2;
            for (int j = 0; j < sn; j++)
                if (!row_read(m->emb, (uint64_t)tokens[j0 + j], (uint8_t *)p.emb_stage + j * row))
                    throw std::runtime_error("embedding row read failed");
            CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
            stbl_pf_embed(f.S + j0 * H, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
        } else {
            stbl_pf_embed(f.S + j0 * H, m->embed, p.tok_dev + j0, c.dim, c.hc, sn, m->st);
        }
        if (mx && mx->mm) stbl_qv_mm_embed(mx->mm, f.S + j0 * H, m->pos + j0, sn, c.dim, c.hc, m->st);  // image tokens: their features
    }
}

// Engram of an Engram layer on rows j0 .. j0 + sn - 1 (as begin + layer_input do in a forward), once their rows are in.
void HyRecipe::pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    HyPf &f = s.pf;
    const int li = s.layer[il].engram, per = (h.eng_ngram - 1) * h.eng_heads;
    if (li < 0) return;
    const size_t H = (size_t)m->c.hc * m->c.dim, row = (size_t)per * h.eng_hd * 2;
    for (int j = j0; j < j0 + sn; j++) {
        uint8_t d;
        while ((d = f.eng_done[(size_t)li * n + j].load()) == 0) std::this_thread::yield();
        if (d == 2) throw std::runtime_error("engram row read failed");
    }
    pf_mark(m, p, 12);  // (STBL_PF_TIMING: the wait for the rows)
    for (int g = 0; g < sn; g += kMaxPos) {
        const int cnt = std::min(kMaxPos, sn - g), j = j0 + g;
        hy_engram_on(m, il, cnt, f.S + j * H, f.eng_stage + ((size_t)li * p.ncap + j) * row, f.mask.data() + j);
    }
    pf_mark(m, p, 13);
}

// Rows j0 .. j0 + sn - 1 of layer il up to the FFN input, kMaxPos positions at a time as a forward of them: attn_hc, the attention
// (its rows written into the cache in position order: the sliding ring's oldest row is overwritten only after every query that
// reads it), attn_hc's post into the stream (res), ffn_hc (its post kept for pf_back) and the norm into p.xn.
bool hy_pf_front_tc(stbl_model *m, PfState &p, int il, int j0, int sn);  // STBL_PF_FAST=4 (models/hy_v4_flash/prefill_tc.cu)
void HyRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    if (pff_part(kPfpAttn) && hy_pf_front_tc(m, p, il, j0, sn)) return;  // STBL_PF_FAST=4 (models/hy_v4_flash/prefill_tc.cu)
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    HyPf &f = s.pf;
    const HyLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim;
    for (int g = 0; g < sn; g += kMaxPos) {
        const int cnt = std::min(kMaxPos, sn - g), j = j0 + g;
        float *Sg = f.S + j * H;
        hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, cnt);
        hy_pre_norm(m, s.x, m->t0, Sg, s.pre, W.in_norm, cnt);
        hy_attention_at(m, il, cnt, m->pos + j, m->sub, false, Sg, Sg, s.post);  // and attn_hc's post into Sg
        hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, cnt);
        CK(cudaMemcpyAsync(f.post + (size_t)j * c.hc, s.post, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, m->st));
        hy_pre_norm(m, p.xn + (size_t)g * c.dim, m->t0, Sg, s.pre, W.post_norm, cnt);
    }
}

// The shared expert's output into p.shared rows j0.. and the routed experts' latent input into p.xq rows j0.. (width xw), as
// shared_ffn and expert_input compute them.
void HyRecipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    const Layer &l = m->L[il];
    const HyLayer &W = hy_of(m)->layer[il];
    hy_pf_bf16(m, l.sh_w1, p.g, p.xn, c.dim, c.inter, c.inter, c.dim, sn);
    hy_pf_bf16(m, l.sh_w3, p.u, p.xn, c.dim, c.inter, c.inter, c.dim, sn);
    stbl_silu_mul_bf16(p.mid, p.g, p.u, sn * c.inter, m->st);
    hy_pf_bf16(m, l.sh_w2, p.shared + (size_t)j0 * c.dim, p.mid, c.inter, c.dim, c.dim, c.inter, sn);
    hy_pf_bf16(m, W.lat_down, p.xq + (size_t)j0 * c.xw, p.xn, c.dim, c.xw, c.xw, c.dim, sn);
    pf_mark(m, p, 10);
}

// Layer 0's dense FFN (dense_ffn) on p.xn into p.shared rows j0...
void HyRecipe::pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    HyPf &f = s.pf;
    const HyLayer &W = s.layer[il];
    const int I = s.c.dense_inter;
    float *out = p.shared + (size_t)j0 * c.dim;
    hy_pf_bf16(m, W.d_gate, f.dg, p.xn, c.dim, I, I, c.dim, sn);
    hy_pf_bf16(m, W.d_up, f.du, p.xn, c.dim, I, I, c.dim, sn);
    stbl_silu_mul_bf16(f.dg, f.dg, f.du, sn * I, m->st);
    hy_pf_bf16(m, W.d_down, out, f.dg, I, c.dim, c.dim, I, sn);
    stbl_hy_rms_norm(out, c.dim, out, c.dim, W.fc2_norm, sn, c.dim, c.eps, m->st);
}

// expert_combine on rows j0..: the routed sum p.lat up-projected, plus the shared expert, combine_output_norm into p.sub_out.
void HyRecipe::pf_combine(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[il];
    float *up = s.pf.up;
    hy_pf_bf16(m, W.lat_up, up, p.lat, c.xw, c.dim, c.dim, c.xw, sn);
    if (m->fuse & 2) {  // as expert_combine
        stbl_hy_add_norm(p.sub_out, up, up, p.shared + (size_t)j0 * c.dim, W.combine_norm, c.dim, c.eps, sn, m->st);
        return;
    }
    stbl_hy_add_bf16(up, up, p.shared + (size_t)j0 * c.dim, 0, sn * c.dim, m->st);
    stbl_hy_rms_norm(p.sub_out, c.dim, up, c.dim, W.combine_norm, sn, c.dim, c.eps, m->st);
}

// ffn_hc's post (back) on rows j0..: the stream for the next layer.
void HyRecipe::pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    HyPf &f = hy_of(m)->pf;
    float *Sg = f.S + (size_t)j0 * c.hc * c.dim;
    stbl_hy_ihc_post(Sg, Sg, p.sub_out, f.post + (size_t)j0 * c.hc, c.hc, c.dim, sn, m->st);
}

// final_hidden of row j into p.xn.
void HyRecipe::pf_final(stbl_model *m, PfState &p, int j) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const float *Sj = s.pf.S + (size_t)j * c.hc * c.dim;
    hy_mixes(m, s.pre, nullptr, Sj, s.hc_head_fn, s.hc_head_scale, s.hc_head_base, c.hc, 0.f, 1);
    hy_pre_norm(m, p.xn, m->t0, Sj, s.pre, m->out_norm, 1);
}

void HyRecipe::pf_end(stbl_model *m, PfState &p, bool ok) {
    HyPf &f = hy_of(m)->pf;
    if (!f.eng_read.valid()) return;
    if (ok) return f.eng_read.get();  // rethrows a failed read
    try {
        f.eng_read.get();
    } catch (...) {  // the pass failed already
    }
}

// STBL_PF_FAST=4 (core/pf_fast.cu pff_tc): the batch's experts on the tensor cores, not bit for bit the decode path. gate_up as one
// BF16 GEMM an expert (pff_tc_items; its inputs, p.xq's rows xi, hold BF16 values, so the rounding changes none), FP32 accumulation,
// rounded to BF16 into f.gu as hy_expert_gemv's outputs are; the SwiGLU as before; down the same way on p.mid into f.dout; the
// scatter as before. Each output is the same terms as the decode path's, added in another order. Slots in their f12 form (m->f12)
// are decoded into BF16 first; an expert of at most kHyTcMin pairs in the pass, whose weights the f12 kernels read once as they are, stays
// with them. By the expert's pairs (b.tot), not the item's: an item's place in a batch follows which reads have landed. The batch's
// experts come with the most pairs first, so the items up to the last larger expert's are taken. Returns the items taken, 0
// (nothing queued) without a cuBLAS handle or its scratch; the caller's path computes the rest.
constexpr int kHyTcMin = 64;  // (hy4_xbatch.cu: the columns a read of the weights serves)
int hy_expert_batch_tc(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const Cfg &c = m->c;
    HyPf &f = hy_of(m)->pf;
    const int XW = c.xw, I = c.inter, GI = 2 * I;
    const uint16_t *esc = m->f12 ? m->f12->esc : nullptr;
    if (m->f12 && !esc) return 0;
    const int *tot = b.tot ? b.tot : b.cnt;
    int ne = b.ne;
    while (esc && ne > 0 && tot[ne - 1] <= kHyTcMin) ne--;
    if (ne < 1) return 0;
    const int q = ne < b.ne ? b.q0[ne] : b.q;
    if (!pff_tc_items(m, ne, b.slot, xs.mat_at[0], b.q0, b.cnt, p.xq, p.xi, XW, GI, XW, f.gu, q, true, esc)) return 0;
    stbl_swiglu2_bf16(p.mid, f.gu, q, I, limit, st);
    if (!pff_tc_items(m, ne, b.slot, xs.mat_at[1], b.q0, b.cnt, p.mid, nullptr, I, XW, I, f.dout, q, true, esc))
        throw std::runtime_error("STBL_PF_FAST=4: the experts' down product not taken after their gate_up");
    stbl_hy_scatter_bf16(p.eo, f.dout, p.yi, q, XW, st);
    return ne;
}

// The layer-wise prefill's form (core/prefill_pass.cu): a group of experts over many pairs (host p.xi_h / p.yi_h, device p.yi),
// each pair's gate_up, SwiGLU and down as the decode path computes its column (the same multi-column kernel: every column as
// stbl_gemv_bf16 alone), its BF16 output into p.eo row yi (the routing weight goes to pf_sum: kOnOutput). STBL_F12 (m->f12): the
// f12 kernel, as the decode path's.
void hy_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b0, float limit, cudaStream_t st) {
    const Cfg &c = m->c;
    HyPf &f = hy_of(m)->pf;
    const int XW = c.xw, I = c.inter, GI = 2 * I;
    ExpertBatch b = b0;
    const int *xi_h = p.xi_h, *xi = p.xi, *yi = p.yi;
    std::vector<int> q0;
    if (const int t = pff_part(kPfpExperts) ? hy_expert_batch_tc(m, p, xs, b, limit, st) : 0) {  // STBL_PF_FAST=4: the tensor cores
        if (t == b0.ne) return;
        const int q = b0.q0[t];  // the rest, its pairs from 0 (the buffers of the pairs above are done with, in stream order)
        for (int g = t; g < b0.ne; g++) q0.push_back(b0.q0[g] - q);
        b = {b0.ne - t, *std::max_element(b0.cnt + t, b0.cnt + b0.ne), b0.q - q, b0.slot + t, q0.data(), b0.cnt + t};  // (tot not kept: the pick is made)
        xi_h += q, xi += q, yi += q;
    }
    const StblXbHy4 xa = {b.ne, b.q, b.slot, b.q0, b.cnt, xi_h, xs.mat_at[0], xs.mat_at[1], m->f12 ? m->f12->esc : nullptr, p.xq, xi, f.gu,
                          p.mid, f.dout, p.eo, yi, XW, I, limit, m->st, st};
    const int xr = stbl_pf_xbatch_hy4x(&xa);  // STBL_PF_XBATCH (stbl/hy4_xbatch.cu): 0 the current path, 1 done, 2 check
    if (xr == 1) return;
    const auto gemv = m->f12 ? hy_expert_gemv_f12 : hy_expert_gemv;
    auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof) {  // per expert its pairs, 8 columns a matrix entry
        std::vector<const void *> w;
        std::vector<int> nc;
        std::vector<const float *> x;
        std::vector<float *> y;
        auto flush = [&] {
            if (!w.empty()) gemv(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
            w.clear(), nc.clear(), x.clear(), y.clear();
        };
        for (int g = 0; g < b.ne; g++)
            for (int a0 = 0; a0 < b.cnt[g]; a0 += 8) {
                const int cn = std::min(8, b.cnt[g] - a0);
                w.push_back(b.slot[g] + at), nc.push_back(cn);
                for (int cc = 0; cc < 8; cc++) {
                    const int q = b.q0[g] + a0 + std::min(cc, cn - 1);
                    x.push_back(xof(q)), y.push_back(yof(q));
                }
                if ((int)w.size() == kMxBatch) flush();
            }
        flush();
    };
    cols(xs.mat_at[0], GI, XW, [&](int q) { return (const float *)p.xq + (size_t)xi_h[q] * XW; }, [&](int q) { return f.gu + (size_t)q * GI; });
    stbl_swiglu2_bf16(p.mid, f.gu, b.q, I, limit, st);
    cols(xs.mat_at[1], XW, I, [&](int q) { return (const float *)p.mid + (size_t)q * I; }, [&](int q) { return f.dout + (size_t)q * XW; });
    stbl_hy_scatter_bf16(p.eo, f.dout, yi, b.q, XW, st);
    if (xr == 2) stbl_pf_xbatch_hy4x_check(&xa);
}

// DFly after a layer-wise prefill: the pass's last position's final hidden state (its stream is still in HyPf::S) and the row of
// the target layers' picks it left (pf_front's groups of kMaxPos start at each sub-chunk's first row).
void HyDrafter::pf_end(stbl_model *m, PfState &p, int n) {
    m->recipe->pf_final(m, p, n - 1);
    CK(cudaMemcpyAsync(hfin, p.xn, (size_t)m->c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
    const int j0 = (n - 1) / p.sub * p.sub;
    have = pf_done = true, pf_row = (n - 1 - j0) % kMaxPos;
}
