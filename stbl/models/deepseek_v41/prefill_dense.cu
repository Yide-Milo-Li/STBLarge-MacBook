// The DeepSeek-V4.1 recipe's part of the layer-wise prefill (S7 of the generic-engine migration; core/prefill_pass.cu runs
// the pass): its buffers (DsPf) and the dense part, in the decode path's arithmetic (models/deepseek_v41/attn_dsa.cu,
// recipe.cu). Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after
// core/prefill.cu.

// STBL_PF_PARTS r / s (with x): the routed experts through kernels_pftcx2.cu (1 r, 2 s); 0: kernels_pftcx.cu.
int ds_tcx2() { return pff_part(kPfpExperts) ? (pff_part(kPfpXr) ? 1 : 0) | (pff_part(kPfpXs) ? 2 : 0) : 0; }
// STBL_PF_PARTS X (with x): the routed experts through kernels_pfkxr.cu (over r / s: their codes are not encoded with it, a group it refuses
// takes the tree GEMM, as r / s's): an item's column tiles outer (ds_kxr_flags), and with D the shared expert reads these input codes
// (ds_kxr_shared).
bool ds_kxr() { return pff_part(kPfpExperts) && pff_part(kPfpKxr); }
int ds_kxr_flags() { return 2; }
bool ds_kxr_shared() { return ds_kxr(); }
bool DsRecipe::pf_group_async(const stbl_model *) const { return ds_kxr(); }

// STBL_PF_PARTS 4 (with i): the indexer's scores through kernels_pfidx4.cu, where it takes the shape.
bool ds_idx4(const Cfg &c) { return pff_part(kPfpIdx4) && pff_part(kPfpIndex) && stbl_pf_index_f4_ok(ds_of(c)->ih, ds_of(c)->idim); }

// The dense part's buffers of a pass of at most p.ncap positions, in sub-chunks of p.sub.
void DsRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim, qd = (size_t)ds_of(c)->heads * ds_of(c)->head_dim, N = p.ncap, S = std::min(p.sub, p.ncap);
    d.hb = a.dev16(N * H);
    d.pre_mix = a.dev(N * c.hc), d.pre_ffn = a.dev(N * c.hc), d.post2 = a.dev(N * c.hc), d.comb2 = a.dev(N * c.hc * c.hc);
    d.kvs = a.dev(N * ds_of(c)->head_dim), d.compk = a.dev((N + 8) * ds_of(c)->head_dim), d.compg = a.dev((N + 8) * ds_of(c)->head_dim);
    d.picks = a.devi(N * ds_of(c)->index_topk);
    d.h = a.dev(S * H), d.res = a.dev(S * H), d.t0 = a.dev(S * std::max<size_t>(qd, H));
    d.qr = a.dev(S * ds_of(c)->q_rank), d.q = a.dev(S * qd), d.o = a.dev(S * qd), d.low = a.dev(S * ds_of(c)->o_groups * ds_of(c)->o_rank);
    d.idx_q = a.dev(S * ds_of(c)->ih * ds_of(c)->idim), d.idx_w = a.dev(S * ds_of(c)->ih), d.part = a.dev(S * 65);
    d.pre_attn = a.dev(S * c.hc), d.post = a.dev(S * c.hc), d.comb = a.dev(S * c.hc * c.hc);
    d.attn_sc = a.dev(S * stbl_pf_attn_scores_per_query());
    d.iscore = a.dev((size_t)64 * (m->ctx + 8));  // 64 queries at a time
    d.idx4 = ds_idx4(c) ? (uint8_t *)a.raw((S * ds_of(c)->ih + m->ctx + 8) * 68) : nullptr;
    d.lat = a.dev((N / 1 + 8) * ds_of(c)->head_dim), d.keys = a.dev((N + 8) * ds_of(c)->idim);
    d.moe_g_s = a.dev(S * c.inter), d.moe_u_s = a.dev(S * c.inter), d.moe_mid_s = a.dev(S * c.inter);
    const int rows = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads, nl = (int)ds_of(m)->eng_layers.size();
    if (nl) {
        d.eng_vals = a.dev(S * rows * 256), d.eng_kv = a.dev(S * (c.hc + 1) * c.dim);
        d.eng_raw = (uint8_t *)a.raw(S * rows * 264);
        a.host(d.eng_stage, (size_t)nl * N * rows * 264);
    }
    d.nq_dev = a.devi(N);  // per position of the pass: a pinned row is never rewritten while queued
    a.host(d.nq_h, N * sizeof(int));
    d.nm_dev = a.devi(N);
    a.host(d.nm_h, N * sizeof(int));
    if (ds_of(c)->cand_layer >= 0 && m->ctx > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block) {
        d.ldk = (size_t)m->ctx / ds_of(c)->cand_block + 8;
        d.ckeep = (uint8_t *)a.raw(N * d.ldk);
        d.cbs = a.dev((size_t)64 * d.ldk);
        d.cnb = a.devi(64);
        d.cpicks = a.devi((size_t)64 * ds_of(c)->cand_blocks);
    }
    d.mh = a.dev((size_t)128 * std::max<size_t>(ds_of(m)->dc.targets.size(), 1) * c.dim);
    if (stbl_pf_xsum_mode())  // STBL_PF_XSUM: its buffers (ops/prefill_xsum.cu) in the prefill's borrowed memory
        stbl_pf_xsum_bufs(a.raw(stbl_pf_xsum_bytes((int)N, (int)S, p.pairs_cap, c.dim, c.inter)), (int)N, (int)S, p.pairs_cap, c.dim, c.inter, p.g, p.u);
    if (ds_kxr())  // STBL_PF_PARTS X: kernels_pfkxr.cu's (in place of x's and r / s's)
        stbl_pf_kxr_bufs(a.raw(stbl_pf_kxr_bytes((int)N, p.pairs_cap, c.dim, c.inter, 0)), (int)N, p.pairs_cap, c.dim, c.inter, 0);
    else if (pff_part(kPfpExperts) && (!ds_tcx2() || stbl_pf_tcx2_check()))  // STBL_PF_FAST=4: the routed experts' codes (models/deepseek_v41/kernels_pftcx.cu)
        stbl_pf_tcx_bufs(a.raw(stbl_pf_tcx_bytes((int)N, p.pairs_cap, c.dim, c.inter)), (int)N, p.pairs_cap, c.dim, c.inter);
    if (ds_tcx2() && !ds_kxr())  // STBL_PF_PARTS r / s: kernels_pftcx2.cu's
        stbl_pf_tcx2_bufs(a.raw(stbl_pf_tcx2_bytes((int)N, p.pairs_cap, c.dim, c.inter)), (int)N, p.pairs_cap, c.dim, c.inter);
}

void ds_post_clear();  // STBL_PF_PARTS Y (below)

// The pass's start: the tokens' Engram history and rows (read in the background, first engram layer first, positions in
// order, while the layers before them run: eng_done[li * n + j] turns 1 once position j's rows of engram layer li are in, 2
// when a read failed), the embeddings into every copy of the stream and the one-hot pre_mix (the first copy), into hb.
void DsRecipe::pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const int S = p.sub;
    const size_t H = (size_t)c.hc * c.dim;
    ds_post_clear();  // (Y: a pass that threw may have left some)
    for (int j = 0; j < n; j++)
        ds_of(m)->history.push_back((!p.vl_mask.empty() && p.vl_mask[j]) ? kEngDead : (int64_t)ds_of(m)->token_map[tokens[j]]);
    // Engram rows of every position and engram layer, read (first engram layer first, positions in order) while the layers
    // before them run; eng_done[li * n + j] turns 1 once position j's rows of engram layer li are in (2: a read failed)
    const int erows = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads, nl = (int)ds_of(m)->eng_layers.size();
    d.eng_done.reset(new std::atomic<uint8_t>[std::max(1, nl * n)]());
    if (nl) {
        if (ds_of(m)->eng_ring.ur) row_reap(ds_of(m)->eng_ring, -1);
        RowBatch rb;  // STBL_ENG_DIRECT & 1: O_DIRECT
        for (int li = 0; li < nl; li++) rb.tab.push_back(&ds_of(m->L[ds_of(m)->eng_layers[li]])->eng_rows);
        rb.n = n, rb.rows = erows, rb.ncap = (size_t)p.ncap, rb.stage = d.eng_stage;
        rb.first = (int64_t)ds_of(m)->history.size() - n;
        rb.rows_of = [](const void *ctx, int li, int64_t q) { return engram_rows((const stbl_model *)ctx, li, (int)q); };
        rb.ctx = m, rb.direct = (ds_of(m)->eng_direct & 1) != 0, rb.align = m->dio_align;
        rb.skip = p.vl_mask.empty() ? nullptr : p.vl_mask.data();
        if (pff_part(kPfpEngram)) rb.threads = pff_engram_threads(rb.threads, m->calib.row_threads);  // STBL_PF_ENGRAM_THREADS
        d.eng_read = pff_part(kPfpEngram) ? pff_row_batch_dedup(rb, d.eng_done.get()) : row_batch_read(rb, d.eng_done.get());  // STBL_PF_PARTS e
    }
    // embedding and the one-hot pre_mix, sub-chunk by sub-chunk into hb (p.tok_dev holds the tokens)
    {
        std::vector<float> one((size_t)n * c.hc, 0.f);
        for (int j = 0; j < n; j++) one[(size_t)j * c.hc] = 1.f;
        CK(cudaMemcpyAsync(d.pre_mix, one.data(), one.size() * 4, cudaMemcpyHostToDevice, m->st));
        std::vector<int> vl_idx;
        if (p.vl_n > 0) {
            vl_idx.assign(n, -1);
            for (int k = 0; k < p.vl_n; k++) vl_idx[p.vl_pos[k]] = k;
        }
        const StTensor *emb_t = p.vl_n > 0 ? m->f.tensor("embed.weight") : nullptr;
        const size_t row = (size_t)c.dim * 2;
        for (int j0 = 0; j0 < n; j0 += S) {
            const int sn = std::min(S, n - j0);
            bool has_vl = false;
            if (!vl_idx.empty()) {
                for (int j = 0; j < sn; j++)
                    if (vl_idx[j0 + j] >= 0) { has_vl = true; break; }
            }
            if (has_vl) {
                CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
                for (int j = 0; j < sn; j++) {
                    uint8_t *dst = (uint8_t *)p.emb_stage + (size_t)j * row;
                    const int vk = vl_idx[j0 + j];
                    if (vk >= 0) {
                        memcpy(dst, p.vl_embeds + (size_t)vk * c.dim, row);
                    } else if (m->emb.fd[0] >= 0) {
                        if (!row_read(m->emb, (uint64_t)tokens[j0 + j], dst))
                            throw std::runtime_error("embedding row read failed");
                    } else if (emb_t) {
                        memcpy(dst, m->f.data(*emb_t) + (size_t)tokens[j0 + j] * row, row);
                    } else {
                        throw std::runtime_error("vision prefill: missing embed.weight");
                    }
                }
                CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, (size_t)sn * row, cudaMemcpyHostToDevice, m->st));
                stbl_pf_embed(d.h, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
            } else if (m->emb.fd[0] >= 0) {
                CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
                if (pff_part(kPfpEmbRows)) {  // STBL_PF_PARTS y: on threads
                    if (!pff_emb_rows(m, tokens + j0, sn, (uint8_t *)p.emb_stage)) throw std::runtime_error("embedding row read failed");
                } else
                for (int j = 0; j < sn; j++)
                    if (!row_read(m->emb, (uint64_t)tokens[j0 + j], (uint8_t *)p.emb_stage + j * row))
                        throw std::runtime_error("embedding row read failed");
                CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
                stbl_pf_embed(d.h, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
            } else {
                stbl_pf_embed(d.h, m->embed, p.tok_dev + j0, c.dim, c.hc, sn, m->st);
            }
            stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.h, (size_t)sn * H, m->st);
        }
        CK(cudaStreamSynchronize(m->st));  // `one` goes out of scope
    }
}

bool g_ds_kv16_new = true;  // a layer began (pf_layer): ds_kv16's next call is the layer's first
bool g_ds_h_pend = false;   // STBL_PF_PARTS P: pf_input left the sub-chunk's h to pf_front's pieces (each converts its rows before its mixes)
bool g_ds_in16 = false;     // STBL_PF_PARTS R: pf_input left the sub-chunk's h unwritten: the folds and the attention side's norm read hb

// The shapes pf_hbin.cu takes (B, R): its folds' (hc 4, hc dim a multiple of 1024) and stbl_hc_pre_norm's (dim / 256 of 2, 5 or 20); with f,
// t and u, whose kernels they stand for.
bool ds_hb16_ok(const Cfg &c) {
    return c.hc == 4 && (c.hc * c.dim) % 1024 == 0 && c.dim % 256 == 0 && (c.dim / 256 == 2 || c.dim / 256 == 5 || c.dim / 256 == 20) &&
           pff_part(kPfpFold) && pff_part(kPfpFoldHb) && pff_part(kPfpFuse);
}

// STBL_PF_PARTS Y: sub-chunks of the layer before whose pf_back (with U's sum) is not run: hb holds that layer's middle stream until the next
// layer's attention side's fold takes the sum and hc_post with it (ds_front_mix; the layer's input then only in the BF16 copy R keeps), or
// ds_post_settle runs stbl_pf_sum_back. Everything that reads hb as a layer's input goes through pf_input (or pf_final), which calls it for
// its rows. A held sub-chunk reads p.eo and p.shared of its layer: the next layer writes shared's rows after their pf_front and eo in its second
// stage, and its first stage reads every row held (C: the rows a layer computes are the rows the next one reads, pf_cone_plan); one left at
// its first pf_back is an error.
struct DsPostHeld {
    int il, j0, n, K;
    const void *eo;
    const float *shared;
};
std::vector<DsPostHeld> g_ds_post;          // held, by ascending j0
const DsPostHeld *g_ds_post_cur = nullptr;  // the held sub-chunk ds_front_mix folds (pf_input took it)
DsPostHeld g_ds_post_taken;
void ds_post_clear() { g_ds_post.clear(), g_ds_post_cur = nullptr; }
// Whether pf_back of layer il may be held: the parts it needs, a next layer without Engram, no dump, no cluster link, a shape the kernel takes.
bool ds_post_ok(stbl_model *m, const PfState &p, int il, int K) {
    const Cfg &c = m->c;
    return pff_part(kPfpPostNext) && pff_part(kPfpFold2) && pff_part(kPfpIn16) && ds_hb16_ok(c) && il + 1 < c.layers && ds_of(m->L[il + 1])->engram < 0 && !m->cl &&
           !p.dump && !m->dump_attn && stbl_pf_fold2_post(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, c.hc, c.dim, 0, m->st);
}
void ds_sum_back(stbl_model *m, int j0, int n, const void *eo, const float *shared, int K) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    if (!stbl_pf_sum_back(d.hb + (size_t)j0 * c.hc * c.dim, eo, shared, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc, K, c.hc, c.dim, n, m->st))
        throw std::runtime_error("STBL_PF_PARTS Y: the experts' sum refused a shape it was checked for");
}
// Rows j0 .. j0 + sn - 1 are about to be read as layer il's input: with fold (R reads them) a held sub-chunk of exactly these rows is taken for
// ds_front_mix; every other held one that has a row of them runs now.
void ds_post_settle(stbl_model *m, int il, int j0, int sn, bool fold) {
    g_ds_post_cur = nullptr;
    for (size_t i = 0; i < g_ds_post.size();) {
        const DsPostHeld h = g_ds_post[i];
        if (h.j0 >= j0 + sn || j0 >= h.j0 + h.n) {
            i++;
            continue;
        }
        if (h.il != il - 1) throw std::runtime_error("STBL_PF_PARTS Y: a held sum of another layer");
        g_ds_post.erase(g_ds_post.begin() + i);
        if (fold && h.j0 == j0 && h.n == sn) g_ds_post_taken = h, g_ds_post_cur = &g_ds_post_taken;
        else ds_sum_back(m, h.j0, h.n, h.eo, h.shared, h.K);
    }
}

// Compressor groups: the pass's rows of compk / compg start at row `lead` (the earlier positions of the first group come
// from the state).
void DsRecipe::pf_layer(stbl_model *m, PfState &p, int il, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    g_ds_kv16_new = true;
    g_ds_sum.on = pff_part(kPfpSumBack) && pff_part(kPfpFuse), g_ds_sum.held = false;  // STBL_PF_PARTS U (experts.cu ds_expert_pf_sum, pf_back)
    const Layer &l = m->L[il];
    const int P0 = m->pos, ratio = ds_of(c)->ratio[il], hd = ds_of(c)->head_dim;
    const int lead = ratio > 1 ? P0 % ratio : 0;
    if (ds_of(l)->kv_source && ratio > 1 && lead) {
        CK(cudaMemcpyAsync(d.compk + (size_t)(8 - lead) * hd, ds_of(l)->comp_state_kv, (size_t)lead * hd * 4, cudaMemcpyDeviceToDevice, m->st));
        CK(cudaMemcpyAsync(d.compg + (size_t)(8 - lead) * hd, ds_of(l)->comp_state_sc, (size_t)lead * hd * 4, cudaMemcpyDeviceToDevice, m->st));
    }
}

// Rows j0 .. j0 + sn - 1 of layer il's input: the stream from hb into h (where the drafter reads it), Engram.
void DsRecipe::pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const size_t H = (size_t)c.hc * c.dim;
    const int erows = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads;
    g_ds_in16 = p.h_late && ds_of(l)->engram < 0 && !m->dump_attn && pff_part(kPfpIn16) && ds_hb16_ok(c) &&
                pff_scratch(m, stbl_pf_hcf_bytes(c.hc, c.dim, sn)) != nullptr;  // STBL_PF_PARTS R (the folds' scratch taken now: they must not refuse)
    ds_post_settle(m, il, j0, sn, g_ds_in16);  // STBL_PF_PARTS Y
    g_ds_h_pend = !g_ds_in16 && p.h_late && ds_of(l)->engram < 0 && !m->dump_attn && pff_part(kPfpHbPiece) && pff_piece(sn) > 0;  // STBL_PF_PARTS P
    if (!g_ds_h_pend && !g_ds_in16) stbl_bf16_to_f32_async(d.h, d.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
    pf_mark(m, p, 12);
    if (ds_of(l)->engram >= 0) {
        const int li = ds_of(l)->engram;
        for (int j = j0; j < j0 + sn; j++) {  // this sub-chunk's rows
            int v;
            while ((v = d.eng_done[(size_t)li * n + j].load()) == 0) std::this_thread::yield();
            if (v == 2) throw std::runtime_error("engram row read failed");
        }
        CK(cudaMemcpyAsync(d.eng_raw, d.eng_stage + ((size_t)li * p.ncap + j0) * erows * 264, (size_t)sn * erows * 264,
                           cudaMemcpyHostToDevice, m->st));
        stbl_engram_rows(d.eng_vals, d.eng_raw, sn * erows, m->st);
        pf_linear(m, p, ds_of(l)->eng_kv, d.eng_kv, d.eng_vals, sn, true);
        if (p.vl_mask_d)
            stbl_pf_engram_gate_masked(d.h, d.eng_kv, ds_of(l)->eng_q, ds_of(l)->eng_k, c.dim, c.hc, c.eps, sn,
                                       p.vl_mask_d + j0, m->st);
        else
            stbl_pf_engram_gate(d.h, d.eng_kv, ds_of(l)->eng_q, ds_of(l)->eng_k, c.dim, c.hc, c.eps, sn, m->st);
        pf_mark(m, p, 13);
    }
}

// STBL_PF_PARTS k: BF16 copies of the rows layer il's attention reads for rows j0 .. j0 + sn - 1 of the pass (the rows hold BF16
// values: pf_front's stbl_act_quant_fp8 / _fp4 round them, ops/act_quant.cu), in pff_keep's buffers 2 .. 4:
// the window ring (at the layer's first call: its first sub-chunk, or with l the first that pf_front takes), the pass's rows up to the sub-chunk's last, the source layer's compressed rows up
// to the last group the sub-chunk completes (ncomp: up to that of the pass's last position). Rows never change once written, so each
// is converted once a layer. False (nothing queued): no memory; the caller reads the FP32 rows.
struct DsKv16Done {
    int kvs = 0, comp = 0;  // the layer's rows converted so far
} g_ds_kv16;
bool ds_kv16(stbl_model *m, int j0, int sn, int n, const float *win, int w, const float *kv2, int ncomp_pass, int ncomp, const void *(&r16)[3]) {
    const size_t hd = ds_of(m->c)->head_dim;
    uint16_t *b[3] = {(uint16_t *)pff_keep(m, 2, w * hd * 2), (uint16_t *)pff_keep(m, 3, (size_t)n * hd * 2),
                      (uint16_t *)pff_keep(m, 4, std::max(ncomp_pass, 1) * hd * 2)};
    if (!b[0] || !b[1] || !b[2]) return false;
    DsKv16Done &s = g_ds_kv16;
    if (g_ds_kv16_new) {
        g_ds_kv16_new = false;
        stbl_f32_to_bf16_async(b[0], win, w * hd, m->st);
        s = DsKv16Done();
    }
    if (j0 + sn > s.kvs) stbl_f32_to_bf16_async(b[1] + s.kvs * hd, ds_of(m)->pf.kvs + s.kvs * hd, (j0 + sn - s.kvs) * hd, m->st), s.kvs = j0 + sn;
    if (kv2 && ncomp > s.comp) stbl_f32_to_bf16_async(b[2] + s.comp * hd, kv2 + s.comp * hd, (ncomp - s.comp) * hd, m->st), s.comp = ncomp;
    r16[0] = b[0], r16[1] = b[2], r16[2] = b[1];  // window, compressed, pass rows
    return true;
}
// Whether ds_kv16's buffers are there for a pass of n positions (the same sizes, so ds_kv16 then finds them without growing).
bool ds_kv16_room(stbl_model *m, int n, int w, int ncomp_pass) {
    const size_t hd = ds_of(m->c)->head_dim;
    return pff_keep(m, 2, w * hd * 2) && pff_keep(m, 3, (size_t)n * hd * 2) && pff_keep(m, 4, std::max(ncomp_pass, 1) * hd * 2);
}

// STBL_PF_PARTS D: whether rows j0 .. j0 + sn - 1 of layer il take wq_b's output in BF16 -- the attention that follows is o with S
// (stbl_pf_w16_attn reads q in BF16 and runs its RoPE; its checks made here, ds_kv16's room taken), not a dump.
bool ds_q16_ok(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    if (!pff_part(kPfpW16) || !pff_part(kPfpMx8w) || m->dump_attn || !pff_part(kPfpAttn) || !pff_part(kPfpAttnOn) || !pff_part(kPfpOnStaged))
        return false;
    const int P0 = m->pos, pos0 = P0 + j0, ratio = ds_of(c)->ratio[il], hd = ds_of(c)->head_dim;
    const int rs = ratio ? pick_ratio(c, il) : 0, last = pos0 + sn - 1;
    const int nmax = std::min(ds_of(c)->window, last + 1) + (ratio ? std::min(pff_ktop(ds_of(c)->index_topk), (last + 1) / rs) : 0);  // (pf_front's)
    return ds_kv16_room(m, n, ds_of(c)->window, ratio ? (P0 + n) / rs : 0) &&
           stbl_pf_w16_attn(nullptr, nullptr, nullptr, ds_of(c)->rope, nullptr, ds_of(c)->window, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0, nmax,
                            nullptr, ds_of(c)->heads, hd, 1.f, m->st) == 1;
}

// STBL_PF_PIECE (core/pf_fast.cu pff_piece): pf_front's two runs of row-by-row steps over rows r0 .. r0 + rn - 1 of the sub-chunk at j0,
// one piece after another, so that a piece's stream stays in L2 from step to step while the GEMMs between the runs see the whole
// sub-chunk. Each step and its arguments as pf_front's, at the piece's rows; the mixes' scratch (d.part) is a piece's at a time. A piece of
// fewer than 32 rows in modes 3 .. 6 takes the exact mixes (pff_short), and the strict FP32 GEMM of m sees the piece's rows, as with
// STBL_PF_SUB=<rows>.
// stbl_pf_pre_norm16; with STBL_PF_PARTS N stbl_pf_pre_norm16n, t0 not written: after the attention side's norm the next access of d.t0 is wq_a's
// output, after the FFN side's a later layer's (or pf_final's) write.
int ds_pre_norm16(float *xn, float *q, float *t0, const void *x, const float *pre, const float *w, const Cfg &c, int n, cudaStream_t st) {
    if (!pff_part(kPfpNoT0)) return stbl_pf_pre_norm16(xn, q, t0, x, pre, w, c.hc, c.dim, c.eps, n, st);
    const int r = stbl_pf_pre_norm16n(xn, q, x, pre, w, c.hc, c.dim, c.eps, n, st);
    static bool said = false;
    if (r && !said) fprintf(stderr, "stbl: STBL_PF_PARTS N: the norms of B and R without hc_pre's own output (said once)\n");
    said = said || r;
    return r;
}
// The attention side's mixes, hc_pre and norm (and, with u, the FP8 codes of the norm); returns stbl_pff_pre_norm's (1: the codes written).
int ds_front_mix(stbl_model *m, PfState &p, int il, int j0, int r0, int rn, bool fu) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const size_t H = (size_t)c.hc * c.dim;
    float *h = d.h + (size_t)r0 * H, *pre = d.pre_attn + (size_t)r0 * c.hc, *post = d.post + (size_t)r0 * c.hc, *comb = d.comb + (size_t)r0 * c.hc * c.hc;
    if (g_ds_in16) {  // STBL_PF_PARTS R: the fold and the norm read hb; the fold keeps its rows (in h's room, as BF16) for the FFN side's fold
        const uint16_t *xb = d.hb + (size_t)(j0 + r0) * H;
        if (const DsPostHeld *y = g_ds_post_cur) {  // STBL_PF_PARTS Y: the layer before's sum and hc_post on the way; the layer's input only in the copy
            uint16_t *cp = (uint16_t *)d.h + (size_t)r0 * H;
            const size_t a = (size_t)(j0 + r0);
            if (!pff_fold2_post(m, pre, post, comb, d.part, (const uint16_t *)y->eo + (size_t)r0 * y->K * c.dim, y->shared + (size_t)r0 * c.dim, xb, cp,
                                d.post2 + a * c.hc, d.comb2 + a * c.hc * c.hc, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], y->K, c.hc, c.dim,
                                ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, rn))
                throw std::runtime_error("STBL_PF_PARTS Y: the attention side's fold refused a shape it was checked for");
            xb = cp;
            static bool said = false;
            if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS Y: the experts' sum and hc_post in the next layer's first fold (said once)\n");
            said = true;
        } else if (!pff_hc_fold16(m, pre, post, comb, (uint16_t *)d.h + (size_t)r0 * H, xb, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc,
                           c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, rn, d.part))
            throw std::runtime_error("STBL_PF_PARTS R: the attention side's fold refused a shape it was checked for");
        pf_mark(m, p, 14);
        float *q = ds_of(l)->wq_a.type == DT_F8_E4M3 ? p.xqs + (size_t)r0 * c.dim : nullptr;
        if (!ds_pre_norm16(p.xn + (size_t)r0 * c.dim, q, d.t0 + (size_t)r0 * c.dim, xb, d.pre_mix + (size_t)(j0 + r0) * c.hc, ds_of(l)->norm[0], c, rn,
                           m->st))
            throw std::runtime_error("STBL_PF_PARTS R: the attention side's norm refused a shape it was checked for");
        pf_mark(m, p, 0);
        static bool said = false;
        if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS R: a layer's input read from hb, not copied into FP32 (said once)\n");
        said = true;
        return q ? 1 : 0;
    }
    if (!(pff_part(kPfpFold) && pff_hc_fold(m, pre, post, comb, nullptr, h, nullptr, nullptr, nullptr, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0],
                                            ds_of(l)->hc_base[0], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, rn, d.part)) &&
        !(pff_part(kPfpMhc) && pff_hc_mixes(m, pre, post, comb, h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc, c.dim,
                                            ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, rn, d.part)))
        stbl_pf_hc_mixes(pre, post, comb, h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps,
                         ds_of(c)->hc_eps, rn, d.part, m->st);
    pf_mark(m, p, 14);
    float *xn = p.xn + (size_t)r0 * c.dim, *t0 = d.t0 + (size_t)r0 * c.dim;
    const float *pm = d.pre_mix + (size_t)(j0 + r0) * c.hc;
    int xq = 0;
    if (fu) {
        xq = stbl_pff_pre_norm(xn, ds_of(l)->wq_a.type == DT_F8_E4M3 ? p.xqs + (size_t)r0 * c.dim : nullptr, t0, h, pm, ds_of(l)->norm[0], c.hc, c.dim,
                               c.eps, rn, m->st);
    } else {
        stbl_hc_pre_n(t0, h, pm, c.hc, c.dim, rn, m->st);
        stbl_rms_norm(xn, t0, ds_of(l)->norm[0], rn, c.dim, c.eps, m->st);
    }
    pf_mark(m, p, 0);
    return xq;
}
// The FFN side's hc_post (or f's fold), mixes, hc_pre, norm and hb (u: stbl_pff_post and stbl_pff_res_hb in pairs, a piece at a time).
void ds_back_mix(stbl_model *m, PfState &p, int il, int j0, int r0, int rn, bool fu) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const size_t H = (size_t)c.hc * c.dim, a = (size_t)(j0 + r0);
    float *res = d.res + (size_t)r0 * H, *pre2 = d.pre_ffn + a * c.hc, *post2 = d.post2 + a * c.hc, *comb2 = d.comb2 + a * c.hc * c.hc;
    const float *so = p.sub_out + (size_t)r0 * c.dim, *h = d.h + (size_t)r0 * H, *post = d.post + (size_t)r0 * c.hc, *comb = d.comb + (size_t)r0 * c.hc * c.hc;
    void *hb = d.hb + a * H;
    const bool th = pff_part(kPfpFold) && pff_part(kPfpFoldHb);  // STBL_PF_PARTS t
    const bool b16 = fu && pff_part(kPfpStream16) && ds_hb16_ok(c);  // STBL_PF_PARTS B
    if (g_ds_in16 || b16) {  // R: the residual from the attention side's copy; B: the stream only into hb, the norm reading it
        const float *pa = d.pre_attn + (size_t)r0 * c.hc;
        float *xn = p.xn + (size_t)r0 * c.dim, *t0 = d.t0 + (size_t)r0 * c.dim;
        const uint16_t *cp = g_ds_in16 ? (const uint16_t *)d.h + (size_t)r0 * H : nullptr;
        if (pff_hc_fold_hb16(m, pre2, post2, comb2, b16 ? nullptr : res, hb, so, cp, g_ds_in16 ? nullptr : h, post, comb, ds_of(l)->hc_fn[1],
                             ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, rn, d.part)) {
            pf_mark(m, p, 18);
            pf_mark(m, p, 19);
            if (!b16) stbl_pff_pre_norm(xn, nullptr, t0, res, pa, ds_of(l)->norm[1], c.hc, c.dim, c.eps, rn, m->st);
            else if (!ds_pre_norm16(xn, nullptr, t0, hb, pa, ds_of(l)->norm[1], c, rn, m->st))
                throw std::runtime_error("STBL_PF_PARTS B: the FFN side's norm refused a shape it was checked for");
            pf_mark(m, p, 20);
            pf_mark(m, p, 8);
            if (b16) {
                static bool said = false;
                if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS B: the FFN side's stream in BF16 only (said once)\n");
                said = true;
            }
            return;
        }
        if (g_ds_in16) throw std::runtime_error("STBL_PF_PARTS R: the FFN side's fold refused a shape it was checked for");
    }
    const bool fold = pff_part(kPfpFold) &&
                      (th ? pff_hc_fold_hb(m, pre2, post2, comb2, res, hb, so, h, post, comb, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1],
                                           ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, rn, d.part)
                          : pff_hc_fold(m, pre2, post2, comb2, res, so, h, post, comb, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1],
                                        ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, rn, d.part));
    if (!fold && fu) stbl_pff_post(res, hb, so, h, post, comb, c.hc, c.dim, rn, m->st);
    else if (!fold) stbl_hc_post_n(res, so, h, post, comb, c.hc, c.dim, rn, m->st);
    pf_mark(m, p, 18);
    if (!fold && !(pff_part(kPfpMhc) && pff_hc_mixes(m, pre2, post2, comb2, res, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc,
                                                     c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, rn, d.part)))
        stbl_pf_hc_mixes(pre2, post2, comb2, res, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps,
                         ds_of(c)->hc_eps, rn, d.part, m->st);
    pf_mark(m, p, 19);
    float *xn = p.xn + (size_t)r0 * c.dim, *t0 = d.t0 + (size_t)r0 * c.dim;
    const float *pa = d.pre_attn + (size_t)r0 * c.hc;
    if (fu) {
        stbl_pff_pre_norm(xn, nullptr, t0, res, pa, ds_of(l)->norm[1], c.hc, c.dim, c.eps, rn, m->st);
    } else {
        stbl_hc_pre_n(t0, res, pa, c.hc, c.dim, rn, m->st);
        stbl_rms_norm(xn, t0, ds_of(l)->norm[1], rn, c.dim, c.eps, m->st);
    }
    pf_mark(m, p, 20);
    if (fold && th) {
        // t: the fold wrote hb
    } else if (fu) stbl_pff_res_hb(hb, res, (size_t)rn * H, m->st);
    else stbl_f32_to_bf16_async(hb, res, (size_t)rn * H, m->st);
    pf_mark(m, p, 8);
}

// The attention of c / o (a32 0 / 1) for rows j0 .. j0 + sn - 1 (out, q: from the pass's row 0; r16: ds_kv16's rows). o with S
// (STBL_PF_PARTS S) takes pf_attn32s.cu; it refusing, o as before. False: none took it (the caller's next path).
bool ds_attn32_any(stbl_model *m, int a32, float *out, const float *q, const void *const (&r16)[3], int rs, int P0, int j0, int sn, int nmax,
                   const float *sinks, int hd, float scale) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const int w = ds_of(c)->window, pst = ds_of(c)->index_topk, kt = pff_ktop(pst), heads = ds_of(c)->heads;  // (STBL_PF_PARTS 3: kt)
    if (a32 == 1 && pff_part(kPfpOnStaged)) {
        if (stbl_pf_attn32s(out, q, r16[0], w, r16[1], r16[2], d.picks, pst, kt, rs, P0, j0, sn, nmax, sinks, heads, hd, scale, m->st)) {
            static bool said = false;
            if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS S: o with its rows staged once a block (said once)\n");
            said = true;
            return true;
        }
    }
    return stbl_pf_attn32(a32, out, q, r16[0], w, r16[1], r16[2], d.picks, pst, kt, rs, P0, j0, sn, nmax, sinks, heads, hd, scale, m->st);
}

// STBL_PF_PARTS K: D's attention (stbl_pf_w16_attn's arguments; out from the pass's row 0) through kernels_pfattn2.cu -- with h's codes to
// take (pff_h_keep: wo_a8 / orows / ogk / rank as pff_h_begin's), its output in BF16 in out's room (Y, the same values) and h's codes from it
// (stbl_pf_rq_codes16, the same codes): coded; else its FP32 output as stbl_pf_w16_attn writes it. False (nothing queued): K off or the
// kernel refusing; the caller runs stbl_pf_w16_attn. With A that BF16 output comes from kernels_pfattn3.cu (the same bits) where it takes it.
bool ds_attn2(stbl_model *m, float *out, const void *q16, const float *cs, const void *const (&r16)[3], int rs, int P0, int j0, int sn, int nmax,
              const float *sinks, int hd, float scale, const void *wo_a8, int orows, int ogk, bool &coded) {
    if (!pff_part(kPfpAttn2)) return false;
    const Cfg &c = m->c;
    const int w = ds_of(c)->window, pst = ds_of(c)->index_topk, kt = pff_ktop(pst), heads = ds_of(c)->heads, rope = ds_of(c)->rope;
    const size_t qd = (size_t)heads * hd;
    uint8_t *xc, *xs;
    const bool y = wo_a8 && !m->dump_attn && pff_part(kPfpOutCodes) && pff_h_keep(m, sn, heads, hd, wo_a8, orows, ogk, ds_of(c)->o_rank, &xc, &xs);
    static bool said = false, said3 = false, saidc = false;
    // STBL_PF_PARTS L: A's kernel with h's codes written at its end (kernels_pfattn4.cu flags 10240)
    if (y && pff_part(kPfpAttn3) && pff_part(kPfpAttnEnc) &&
        stbl_pf_attn4(nullptr, xc, xs, 10240, q16, cs, rope, r16[0], w, r16[1], r16[2], ds_of(m)->pf.picks, pst, kt, rs, P0, j0, sn, nmax, sinks, heads, hd, scale,
                      nullptr, m->st)) {
        if (!saidc) fprintf(stderr, "stbl: STBL_PF_PARTS L: h's codes at the attention's end (said once)\n");
        saidc = true;
        return coded = true;
    }
    uint16_t *const o16 = (uint16_t *)(out + (size_t)j0 * qd) - (size_t)j0 * qd;
    // STBL_PF_PARTS A: the BF16 output through kernels_pfattn3.cu's flags 12 (Q G), else kernels_pfattn2.cu's flags 27
    const bool a3 = y && pff_part(kPfpAttn3) && stbl_pf_attn3(o16, 12, q16, cs, rope, r16[0], w, r16[1], r16[2], ds_of(m)->pf.picks, pst, kt, rs, P0, j0, sn,
                                                                 nmax, sinks, heads, hd, scale, nullptr, nullptr, nullptr, m->st);
    if (a3 && !said3) fprintf(stderr, "stbl: STBL_PF_PARTS A: the attention through kernels_pfattn3.cu (said once)\n");
    said3 = said3 || a3;
    if (y && (a3 || stbl_pf_attn2(o16, 27, q16, cs, rope, r16[0], w, r16[1], r16[2], ds_of(m)->pf.picks, pst, kt, rs, P0, j0, sn, nmax, sinks, heads, hd,
                                  scale, nullptr, nullptr, nullptr, m->st))) {
        if (!stbl_pf_rq_codes16(out + (size_t)j0 * qd, cs, sn, heads, hd, rope, xc, xs, m->st))
            throw std::runtime_error("STBL_PF_PARTS K: h's codes refused the BF16 output they were checked for");
        if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS K: the attention through kernels_pfattn2.cu (said once)\n");
        said = true;
        return coded = true;
    }
    if (!stbl_pf_attn2(out, 1, q16, cs, rope, r16[0], w, r16[1], r16[2], ds_of(m)->pf.picks, pst, kt, rs, P0, j0, sn, nmax, sinks, heads, hd, scale, nullptr,
                       nullptr, nullptr, m->st))
        return false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS K: the attention through kernels_pfattn2.cu (said once)\n");
    said = true;
    return true;
}

// Rows j0 .. j0 + sn - 1 from h: mHC, the attention (its products, the compressor's latents and index keys of the groups
// completing here, the picks, the sparse attention, the output), hc_post into hb, the FFN side's mHC and norm into p.xn.
void DsRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const int P0 = m->pos, pos0 = P0 + j0, ratio = ds_of(c)->ratio[il], hd = ds_of(c)->head_dim;
    const size_t H = (size_t)c.hc * c.dim, qd = (size_t)ds_of(c)->heads * ds_of(c)->head_dim;
    const float *rope_t = ratio ? ds_of(m)->rope_comp : ds_of(m)->rope_plain;
    float *compk = d.compk + (size_t)8 * hd, *compg = d.compg + (size_t)8 * hd;  // row j: position P0 + j
    const bool fu = pff_part(kPfpFuse);  // STBL_PF_PARTS u (pf_fuse.cu): the same bits in fewer passes
    int xq = 0;
    if (const int pc = m->dump_attn ? 0 : pff_piece(sn)) {  // STBL_PF_PIECE: the mixes, hc_pre and norm piece by piece (ds_front_mix)
        for (int r0 = 0; r0 < sn; r0 += pc) {
            if (g_ds_h_pend) {  // STBL_PF_PARTS P: the piece's stream from hb now, so the mixes read it from L2
                stbl_bf16_to_f32_async(d.h + (size_t)r0 * H, d.hb + (size_t)(j0 + r0) * H, (size_t)std::min(pc, sn - r0) * H, m->st);
                pf_mark(m, p, 12);
                static bool said = false;
                if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS P: a piece's stream from hb right before its mixes (said once)\n");
                said = true;
            }
            const int x = ds_front_mix(m, p, il, j0, r0, std::min(pc, sn - r0), fu);
            xq = r0 ? xq & x : x;
        }
        g_ds_h_pend = false;
    } else if (g_ds_in16) {
        xq = ds_front_mix(m, p, il, j0, 0, sn, fu);  // STBL_PF_PARTS R: the sub-chunk as one piece
    } else {
        if (!(pff_part(kPfpFold) && pff_hc_fold(m, d.pre_attn, d.post, d.comb, nullptr, d.h, nullptr, nullptr, nullptr, ds_of(l)->hc_fn[0],
                                                ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn,
                                                d.part)) &&  // STBL_PF_FAST=8: one pass over the stream
            !(pff_part(kPfpMhc) && pff_hc_mixes(m, d.pre_attn, d.post, d.comb, d.h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc,
                                                c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn, d.part)))  // STBL_PF_FAST=5: an FP32 GEMM
            stbl_pf_hc_mixes(d.pre_attn, d.post, d.comb, d.h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc, c.dim,
                             ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn, d.part, m->st);
        pf_mark(m, p, 14);
        if (fu) {
            xq = stbl_pff_pre_norm(p.xn, ds_of(l)->wq_a.type == DT_F8_E4M3 ? p.xqs : nullptr, d.t0, d.h, d.pre_mix + (size_t)j0 * c.hc, ds_of(l)->norm[0],
                                   c.hc, c.dim, c.eps, sn, m->st);
            if (m->dump_attn) pf_dump_bf16(m, m->dump_attn, il, sn, pos0, d.t0, nullptr, 0);
        } else {
            stbl_hc_pre_n(d.t0, d.h, d.pre_mix + (size_t)j0 * c.hc, c.hc, c.dim, sn, m->st);
            if (m->dump_attn) pf_dump_bf16(m, m->dump_attn, il, sn, pos0, d.t0, nullptr, 0);
            stbl_rms_norm(p.xn, d.t0, ds_of(l)->norm[0], sn, c.dim, c.eps, m->st);
        }
        pf_mark(m, p, 0);
    }
    // attention products (attention() part 0)
    float *kvs = d.kvs + (size_t)j0 * hd;
    const bool j1 = pff_part(kPfpEnc1) && ds_of(l)->wq_a.type == DT_F8_E4M3 && ds_of(l)->wkv.type == DT_F8_E4M3;  // STBL_PF_PARTS j
    if (j1) pff_enc_mark();
    pf_linear(m, p, ds_of(l)->wq_a, d.t0, xq ? p.xqs : p.xn, sn, true, xq != 0);  // (xq: u quantized p.xn into p.xqs)
    stbl_rms_norm(d.qr, d.t0, ds_of(l)->q_norm, sn, ds_of(c)->q_rank, c.eps, m->st);
    if (j1) pff_again(p.xqs);  // (wq_a's input, p.xqs either way)
    pf_linear(m, p, ds_of(l)->wkv, d.t0, p.xqs, sn, true, ds_of(l)->wq_a.type == DT_F8_E4M3);
    if (j1) pff_again(nullptr);  // (no later linear takes the codes, whether or not wkv did)
    stbl_rms_norm(kvs, d.t0, ds_of(l)->kv_norm, sn, hd, c.eps, m->st);
    stbl_rope_n(kvs, hd, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, 1, hd, ds_of(c)->rope, 0, m->st);
    stbl_act_quant_fp8(kvs, sn * hd, m->st);
    // STBL_PF_PARTS Z: a truncated layer's rows at or after ced_floor attend only to the rows from there (stbl_pf_attn_floor, on the FP32 rows
    // and q; not D's BF16 q, not the BF16 copies)
    const int64_t zf = p.ced_floor >= 0 && p.ced_on[il] && pos0 + sn > p.ced_floor ? p.ced_floor : -1;
    // D: wq_b's output in BF16 in d.q's room (q16 2) when the attention reads it so; its RoPE runs there
    const int q16 = zf < 0 && ds_q16_ok(m, p, il, j0, sn, n) ? pff_encq16(m, ds_of(l)->wq_b, d.q, d.qr, sn) : 0;
    if (q16 != 2) {
        if (!q16 && !pff_encq(m, ds_of(l)->wq_b, d.q, d.qr, sn, true)) pf_linear(m, p, ds_of(l)->wq_b, d.q, d.qr, sn, true);  // (Q: nothing else reads its p.xqs)
        stbl_rope_n(d.q, qd, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, ds_of(c)->heads, hd, ds_of(c)->rope, 0, m->st);
    }
    if (ratio) {
        // STBL_PF_PARTS J: the BF16 linears on p.xn (the compressor's kv and gate, the indexer's weights) one after another on one BF16
        // conversion of p.xn (the indexer's weights ahead of its wq_b: neither reads the other's output)
        const bool j16 = pff_part(kPfpX16) && pff_mode() >= 3 && (ds_of(l)->kv_source || ds_of(l)->index_source) &&
                         (!ds_of(l)->kv_source || (ds_of(l)->comp_wkv.type == DT_BF16 && (ratio == 1 || ds_of(l)->comp_gate.type == DT_BF16))) &&
                         (!ds_of(l)->index_source || ds_of(l)->idx_proj.type == DT_BF16);
        if (j16) {
            pff_x16_keep(p.xn);
            if (ds_of(l)->kv_source) {
                pf_linear(m, p, ds_of(l)->comp_wkv, compk + (size_t)j0 * hd, p.xn, sn, ratio == 1);
                if (ratio > 1) pf_linear(m, p, ds_of(l)->comp_gate, compg + (size_t)j0 * hd, p.xn, sn, false);
            }
            if (ds_of(l)->index_source) pf_linear(m, p, ds_of(l)->idx_proj, d.idx_w, p.xn, sn, true);
            pff_x16_keep(nullptr);
        }
        if (ds_of(l)->kv_source && !j16) {
            pf_linear(m, p, ds_of(l)->comp_wkv, compk + (size_t)j0 * hd, p.xn, sn, ratio == 1);
            if (ratio > 1) pf_linear(m, p, ds_of(l)->comp_gate, compg + (size_t)j0 * hd, p.xn, sn, false);
        }
        if (ds_of(l)->index_source) {
            pf_linear(m, p, ds_of(l)->idx_wq_b, d.idx_q, d.qr, sn, true);
            stbl_rope_n(d.idx_q, (size_t)ds_of(c)->ih * ds_of(c)->idim, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, ds_of(c)->ih, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
            stbl_act_quant_fp4(d.idx_q, sn * ds_of(c)->ih * ds_of(c)->idim, 32, 0, m->st);
            if (!j16) pf_linear(m, p, ds_of(l)->idx_proj, d.idx_w, p.xn, sn, true);
            stbl_scale_bf16(d.idx_w, (float)(1.0 / sqrt((double)ds_of(c)->idim) * (1.0 / sqrt((double)ds_of(c)->ih))), sn * ds_of(c)->ih, m->st);
        }
    }
    pf_mark(m, p, 1);
    // the compressor's latents of the groups completing in this sub-chunk, their index keys, the picks
    if (ratio) {
        if (ds_of(l)->kv_source) {
            // groups g (positions g * ratio .. g * ratio + ratio - 1) whose last position is in this sub-chunk
            const int gs = pos0 / ratio, ng = (pos0 + sn) / ratio - gs;
            if (ng > 0) {
                float *lat = ds_of(l)->comp_kv + (size_t)gs * hd;
                if (ratio == 1) {
                    stbl_rms_norm(lat, compk + (size_t)(gs - P0) * hd, ds_of(l)->comp_norm, ng, hd, c.eps, m->st);
                } else {
                    const long r0 = (long)gs * ratio - P0;  // row of the group's first position (>= -lead)
                    stbl_pf_compress_pool(d.lat, compk + r0 * hd, compg + r0 * hd, ratio, hd, ng, m->st);
                    stbl_rms_norm(lat, d.lat, ds_of(l)->comp_norm, ng, hd, c.eps, m->st);
                }
                if (ds_of(l)->index_source) {  // index keys from the latents before their RoPE
                    float *key = ds_of(l)->idx_k + (size_t)gs * ds_of(c)->idim;
                    pf_linear(m, p, ds_of(l)->idx_wk, d.keys, lat, ng, true);
                    stbl_rms_norm(key, d.keys, ds_of(l)->idx_k_norm, ng, ds_of(c)->idim, c.eps, m->st);
                    stbl_pf_rope(key, ds_of(c)->idim, ds_of(m)->rope_comp, gs * ratio, ratio, ng, 1, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
                    stbl_act_quant_fp4(key, ng * ds_of(c)->idim, 32, 0, m->st);
                }
                stbl_pf_rope(lat, hd, ds_of(m)->rope_comp, gs * ratio, ratio, ng, 1, hd, ds_of(c)->rope, 0, m->st);
                stbl_act_quant_fp4(lat, ng * hd, 16, 1, m->st);
            }
        }
        if (ds_of(l)->index_source) pf_index(m, p, il, P0, j0, sn);
    }
    pf_mark(m, p, 2);
    // sparse attention (part 2)
    const int rs = ratio ? pick_ratio(c, il) : 0, last = pos0 + sn - 1;
    const int ktp = pff_ktop(ds_of(c)->index_topk);  // STBL_PF_PARTS 3: the picks a query takes (pf_index picked that many)
    const int nmax = std::min(ds_of(c)->window, last + 1) + (ratio ? std::min(ktp, (last + 1) / rs) : 0);
    const float *kv2 = ratio ? ds_of(m->L[owner_of(c, il)])->comp_kv : ds_of(l)->win_kv;
    const float scale = (float)(1.0 / sqrt((double)hd));
    const void *r16[3];  // STBL_PF_PARTS k (c, o): the rows' BF16 copies (window, compressed, pass rows)
    const bool kv16 = zf < 0 && pff_part(kPfpKv16 | kPfpAttn32 | kPfpAttnOn) &&
                      ds_kv16(m, j0, sn, n, ds_of(l)->win_kv, ds_of(c)->window, ratio ? kv2 : nullptr, ratio ? (P0 + n) / rs : 0, ratio ? (last + 1) / rs : 0, r16);
    const int a32 = pff_part(kPfpAttnOn) ? 1 : pff_part(kPfpAttn32) ? 0 : -1;  // STBL_PF_PARTS o / c (ops/pf_attn32.cu)
    const int orows = ds_of(c)->o_groups * ds_of(c)->o_rank, ogk = (int)qd / ds_of(c)->o_groups;
    bool coded = false;  // STBL_PF_PARTS K: the attention wrote wo_a's input codes (keep 0 and 1), not d.o
    if (zf >= 0) {  // Z
        if (!stbl_pf_attn_floor(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, ds_of(l)->win_kv, ds_of(c)->window, kv2, d.kvs, d.picks, ds_of(c)->index_topk,
                                ktp, rs, P0, j0, sn, nmax, (int)zf, ds_of(l)->sinks, ds_of(c)->heads, hd, scale, d.attn_sc, m->st))
            throw std::runtime_error("STBL_PF_PARTS Z: stbl_pf_attn_floor refused the attention's shape");
    } else if (q16 == 2) {  // D: o with S on q in BF16 (ds_q16_ok's checks); K: through kernels_pfattn2.cu
        if (!kv16 || !(ds_attn2(m, d.o - (size_t)j0 * qd, d.q, rope_t + (size_t)pos0 * ds_of(c)->rope, r16, rs, P0, j0, sn, nmax, ds_of(l)->sinks, hd, scale,
                                ds_of(l)->wo_a8, orows, ogk, coded) ||
                       stbl_pf_w16_attn(d.o - (size_t)j0 * qd, d.q, rope_t + (size_t)pos0 * ds_of(c)->rope, ds_of(c)->rope, r16[0], ds_of(c)->window, r16[1],
                                        r16[2], d.picks, ds_of(c)->index_topk, ktp, rs, P0, j0, sn, nmax, ds_of(l)->sinks,
                                        ds_of(c)->heads, hd, scale, m->st)))
            throw std::runtime_error("STBL_PF_PARTS D: the attention refused the BF16 q it was checked for");
    } else if (pff_part(kPfpAttn) && kv16 && a32 >= 0 &&
        ds_attn32_any(m, a32, d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, r16, rs, P0, j0, sn, nmax, ds_of(l)->sinks, hd, scale)) {
        // c: k's bits, the scores kept on the chip; o: an online softmax
    } else if (!(pff_part(kPfpAttn) &&
          (kv16 ? stbl_pf_tc_attn16(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, r16[0], ds_of(c)->window, r16[1], r16[2], d.picks, ds_of(c)->index_topk,
                                    ktp, rs, P0, j0, sn, nmax, ds_of(l)->sinks, ds_of(c)->heads, hd, scale, d.attn_sc, m->st)
                : stbl_pf_tc_attn(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, ds_of(l)->win_kv, ds_of(c)->window, kv2, d.kvs, d.picks,
                                  ds_of(c)->index_topk, ktp, rs, P0, j0, sn, nmax, ds_of(l)->sinks, ds_of(c)->heads, hd, scale,
                                  d.attn_sc, m->st))) &&  // STBL_PF_FAST=4: BF16 MMAs (ops/pf_tc.cu)
             !(pff_part(kPfpWin2) && stbl_pf_sparse_attn3(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, ds_of(l)->win_kv, ds_of(c)->window, kv2, d.kvs,
                                                          d.picks, ds_of(c)->index_topk, ktp, rs, P0, j0, sn, nmax, ds_of(l)->sinks,
                                                          ds_of(c)->heads, hd, scale, d.attn_sc, m->st)))  // STBL_PF_PARTS w (pf_scores3.cu)
        stbl_pf_sparse_attn(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, ds_of(l)->win_kv, ds_of(c)->window, kv2, d.kvs, d.picks,
                            ds_of(c)->index_topk, ktp, rs, P0, j0, sn, nmax, ds_of(l)->sinks, ds_of(c)->heads, hd, scale, d.attn_sc,
                            m->st);
    pf_mark(m, p, 3);
    const bool hx = coded || (ds_of(l)->wo_a8 && pff_part(kPfpOutCodes) &&  // STBL_PF_PARTS h: wo_a's input codes in the pass that quantizes
                    pff_h_begin(m, d.o, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, ds_of(c)->heads, hd, ds_of(c)->rope, ds_of(l)->wo_a8, orows, ogk,
                                ds_of(c)->o_rank));
    if (!hx && fu) {
        stbl_pff_attn_rq(d.o, qd, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, ds_of(c)->heads, hd, ds_of(c)->rope, m->st);
    } else if (!hx) {
        stbl_rope_n(d.o, qd, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, ds_of(c)->heads, hd, ds_of(c)->rope, 1, m->st);
        stbl_act_quant_fp8(d.o, sn * (int)qd, m->st);
    }
    pf_mark(m, p, 15);
    int low16 = 0;  // D: 2 when wo_a's output is in BF16 in d.low's room (wo_b's codes then come from it); E: 3 when wo_b's codes are there
    if (hx && pff_h_gemm_rq(m, ds_of(l)->wo_b, d.low, ds_of(l)->wo_a8, ds_of(l)->wo_a8s, (int)qd, orows, ogk, sn, ds_of(c)->o_rank)) {
        low16 = 3;
    } else if (hx && pff_encq16_ok(m, ds_of(l)->wo_b, sn)) {
        low16 = pff_h_gemm16(m, d.low, ds_of(l)->wo_a8, ds_of(l)->wo_a8s, (int)qd, orows, ogk, sn, ds_of(c)->o_rank);
    } else if (hx) {
        pff_h_gemm(m, d.low, ds_of(l)->wo_a8, ds_of(l)->wo_a8s, (int)qd, orows, ogk, sn, true, ds_of(c)->o_rank);
    } else if (ds_of(l)->wo_a8 && pff_grouped_fp8(m, d.low, ds_of(l)->wo_a8, ds_of(l)->wo_a8s, d.o, (int)qd, ds_of(c)->o_groups * ds_of(c)->o_rank,
                                                   ds_of(c)->o_groups * ds_of(c)->o_rank, (int)qd / ds_of(c)->o_groups, sn, true, ds_of(c)->o_rank)) {
        // STBL_PF_FAST took it
    } else if (ds_of(l)->wo_a8)
        stbl_pf_strided(d.low, ds_of(l)->wo_a8, 2, ds_of(l)->wo_a8s, d.o, (int)qd, ds_of(c)->o_groups * ds_of(c)->o_rank, ds_of(c)->o_groups * ds_of(c)->o_rank,
                        (int)qd / ds_of(c)->o_groups, sn, 1, ds_of(c)->o_rank, m->st);
    else
        stbl_pf_strided(d.low, ds_of(l)->wo_a.w, 1, nullptr, d.o, (int)qd, ds_of(c)->o_groups * ds_of(c)->o_rank, ds_of(c)->o_groups * ds_of(c)->o_rank,
                        (int)qd / ds_of(c)->o_groups, sn, 1, ds_of(c)->o_rank, m->st);
    pf_mark(m, p, 16);
    if (low16 == 3) {
        pff_rq_linear(m, ds_of(l)->wo_b, p.sub_out, d.low, sn);
    } else if (low16 == 2) {
        if (!pff_encq_in16(m, ds_of(l)->wo_b, p.sub_out, d.low, sn, true)) throw std::runtime_error("STBL_PF_PARTS D: wo_b refused the BF16 input it was checked for");
    } else if (!pff_encq(m, ds_of(l)->wo_b, p.sub_out, d.low, sn, true)) pf_linear(m, p, ds_of(l)->wo_b, p.sub_out, d.low, sn, true);  // (Q: as wq_b)
    pf_mark(m, p, 17);
    // the FFN input (STBL_PF_FAST=8: hc_post and the mixes' product in one pass, timed as hc_post)
    if (const int pc = pff_piece(sn)) {  // STBL_PF_PIECE: hc_post, the mixes, hc_pre, norm and hb piece by piece (ds_back_mix)
        for (int r0 = 0; r0 < sn; r0 += pc) ds_back_mix(m, p, il, j0, r0, std::min(pc, sn - r0), fu);
        g_ds_in16 = false;
        return;
    }
    if (g_ds_in16 || (fu && pff_part(kPfpStream16) && ds_hb16_ok(c))) {  // STBL_PF_PARTS R / B: the sub-chunk as one piece
        ds_back_mix(m, p, il, j0, 0, sn, fu);
        g_ds_in16 = false;
        return;
    }
    const bool th = pff_part(kPfpFold) && pff_part(kPfpFoldHb);  // STBL_PF_PARTS t: the fold writes hb too
    const bool fold = pff_part(kPfpFold) &&
                      (th ? pff_hc_fold_hb(m, d.pre_ffn + (size_t)j0 * c.hc, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc, d.res,
                                           d.hb + (size_t)j0 * H, p.sub_out, d.h, d.post, d.comb, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1],
                                           ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn, d.part)
                          : pff_hc_fold(m, d.pre_ffn + (size_t)j0 * c.hc, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc,
                                        d.res, p.sub_out, d.h, d.post, d.comb, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1],
                                        ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn, d.part));
    if (!fold && fu) stbl_pff_post(d.res, d.hb + (size_t)j0 * H, p.sub_out, d.h, d.post, d.comb, c.hc, c.dim, sn, m->st);  // (and hb)
    else if (!fold) stbl_hc_post_n(d.res, p.sub_out, d.h, d.post, d.comb, c.hc, c.dim, sn, m->st);
    pf_mark(m, p, 18);
    if (!fold && !(pff_part(kPfpMhc) && pff_hc_mixes(m, d.pre_ffn + (size_t)j0 * c.hc, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc, d.res,
                                            ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps,
                                            ds_of(c)->hc_eps, sn, d.part)))  // STBL_PF_FAST=5: an FP32 GEMM
        stbl_pf_hc_mixes(d.pre_ffn + (size_t)j0 * c.hc, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc,
                         d.res, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn,
                         d.part, m->st);
    pf_mark(m, p, 19);
    if (fu) {
        stbl_pff_pre_norm(p.xn, nullptr, d.t0, d.res, d.pre_attn, ds_of(l)->norm[1], c.hc, c.dim, c.eps, sn, m->st);
    } else {
        stbl_hc_pre_n(d.t0, d.res, d.pre_attn, c.hc, c.dim, sn, m->st);
        stbl_rms_norm(p.xn, d.t0, ds_of(l)->norm[1], sn, c.dim, c.eps, m->st);
    }
    pf_mark(m, p, 20);
    if (fold && th) {
        // t: the fold wrote hb
    } else if (fu) stbl_pff_res_hb(d.hb + (size_t)j0 * H, d.res, (size_t)sn * H, m->st);  // hb now holds res (u: left out when stbl_pff_post wrote it)
    else stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.res, (size_t)sn * H, m->st);  // hb now holds res
    pf_mark(m, p, 8);
}

// The routed experts' input (FP8 per 32) into p.xq, which the shared expert (FP8 w1, w3, w2) reads too.
void DsRecipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    float *xq = p.xq + (size_t)j0 * c.dim;
    const int xm = stbl_pf_xsum_mode();  // STBL_PF_XSUM: =1 the same quantization, with the limbs; =2 both, compared
    if (xm != 1) stbl_act_quant_fp8_to(xq, p.xn, sn * c.dim, m->st);
    if (xm) stbl_pf_xsum_in(xq, p.xn, j0, sn, c.dim, m->st);
    const uint8_t *xc = nullptr, *xs = nullptr;  // STBL_PF_PARTS X: the routed experts' codes of these rows, which the shared expert's w1 and w3 read
    if (ds_kxr()) {
        stbl_pf_kxr_in(xq, j0, sn, c.dim, m->st);
        if (!ds_kxr_shared() || l.sh_w1.k != c.dim || !stbl_pf_kxr_codes(j0, sn, c.dim, &xc, &xs)) xc = xs = nullptr;
    } else {
        if (pff_part(kPfpExperts) && (!ds_tcx2() || stbl_pf_tcx2_check())) stbl_pf_tcx_in(xq, j0, sn, c.dim, m->st);  // STBL_PF_FAST=4: their codes (models/deepseek_v41/kernels_pftcx.cu)
        if (ds_tcx2()) stbl_pf_tcx2_in(xq, j0, sn, c.dim, m->st);  // STBL_PF_PARTS r / s: kernels_pftcx2.cu's
    }
    if (pff_pair16(m, l.sh_w1, l.sh_w3, d.moe_g_s, d.moe_u_s, xq, sn, xc, xs)) {  // STBL_PF_PARTS D: w1's and w3's outputs in BF16 in their rooms
        if (pff_swiglu_linear(m, l.sh_w2, p.shared + (size_t)j0 * c.dim, d.moe_g_s, d.moe_u_s, c.swiglu_limit, sn)) {  // E: d.moe_mid_s not written
            pf_mark(m, p, 10);
            return;
        }
        stbl_pf_w16_swiglu(d.moe_mid_s, d.moe_g_s, d.moe_u_s, c.swiglu_limit, sn * c.inter, m->st);
    } else {
        const bool j1 = pff_part(kPfpEnc1) && l.sh_w1.type == DT_F8_E4M3 && l.sh_w3.type == DT_F8_E4M3;  // STBL_PF_PARTS j
        if (j1) pff_enc_mark();
        pf_linear(m, p, l.sh_w1, d.moe_g_s, xq, sn, true, true);
        if (j1) pff_again(xq);
        pf_linear(m, p, l.sh_w3, d.moe_u_s, xq, sn, true, true);
        if (j1) pff_again(nullptr);
        stbl_swiglu(d.moe_mid_s, d.moe_g_s, d.moe_u_s, 1.f, c.swiglu_limit, sn * c.inter, m->st);
    }
    if (!pff_encq(m, l.sh_w2, p.shared + (size_t)j0 * c.dim, d.moe_mid_s, sn, true)) pf_linear(m, p, l.sh_w2, p.shared + (size_t)j0 * c.dim, d.moe_mid_s, sn, true);  // (Q: as wq_b)
    pf_mark(m, p, 10);
}

// The pass's rows of the window ring (its KV rows) and of the compressor's half-block state (its kv / gate rows).
const float *DsRecipe::pf_rows(stbl_model *m, PfState &p, int il, const StateEntry &s) {
    const DsLayer &l = *ds_of(m->L[il]);
    DsPf &d = ds_of(m)->pf;
    const size_t hd = ds_of(m->c)->head_dim;
    if (s.p == l.win_kv) return d.kvs;
    if (l.comp_state_kv && s.p == l.comp_state_kv) return d.compk + 8 * hd;
    if (l.comp_state_sc && s.p == l.comp_state_sc) return d.compg + 8 * hd;
    return nullptr;
}

// hc_post of the layer's output (p.sub_out) into hb, the next layer's stream; STBL_PF_DUMP appends it.
void DsRecipe::pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim;
    if (g_ds_sum.held) {  // STBL_PF_PARTS U: the sum held by ds_expert_pf_sum (prefill_pass.cu runs it right before this pf_back, for these rows)
        const DsSumHeld s = g_ds_sum;
        g_ds_sum.held = false;
        if (!g_ds_post.empty() && g_ds_post.front().il != il)
            throw std::runtime_error("STBL_PF_PARTS Y: a layer did not read all the rows the one before computed");
        if (s.out == p.sub_out && s.n == sn && s.dim == c.dim && pff_part(kPfpFuse) && ds_post_ok(m, p, il, s.K)) {
            g_ds_post.push_back({il, j0, sn, s.K, s.eo, s.shared});
            return;
        }
        if (s.out == p.sub_out && s.n == sn && s.dim == c.dim && !p.dump && pff_part(kPfpFuse) &&
            stbl_pf_sum_back(d.hb + (size_t)j0 * H, s.eo, s.shared, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc, s.K, c.hc, c.dim, sn, m->st)) {
            static bool said = false;
            if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS U: the experts' sum in pf_back's pass over hb (said once)\n");
            said = true;
            return;
        }
        stbl_pf_moe_sum(s.out, s.eo, s.shared, s.n, s.K, s.dim, m->st);
    }
    if (pff_part(kPfpFuse)) {  // STBL_PF_PARTS u (pf_fuse.cu): hb in place, the same bits
        stbl_pff_back(d.hb + (size_t)j0 * H, d.res, d.h, p.sub_out, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc, c.hc, c.dim, sn,
                      p.dump != nullptr, m->st);
    } else {
        stbl_bf16_to_f32_async(d.res, d.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
        stbl_hc_post_n(d.h, p.sub_out, d.res, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc, c.hc,
                       c.dim, sn, m->st);
        stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.h, (size_t)sn * H, m->st);
    }
    if (p.dump) {
        std::vector<float> hv = to_host(m, d.h, (int)(sn * H));
        fwrite(hv.data(), 4, hv.size(), p.dump);
    }
}

void DsRecipe::pf_layer_end(stbl_model *m, PfState &p, int il) {
    DsPf &d = ds_of(m)->pf;
    std::swap(d.pre_mix, d.pre_ffn);
}

// Row j's output head input: hc_pre with its pre_mix, the output norm.
void DsRecipe::pf_final(stbl_model *m, PfState &p, int j) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim;
    for (const DsPostHeld &h : g_ds_post)  // STBL_PF_PARTS Y (the last layer's pf_back is never held)
        if (h.j0 <= j && j < h.j0 + h.n) throw std::runtime_error("STBL_PF_PARTS Y: the output head's row is still held");
    stbl_bf16_to_f32_async(d.h, d.hb + (size_t)j * H, H, m->st);
    stbl_hc_pre_n(d.t0, d.h, d.pre_mix + (size_t)j * c.hc, c.hc, c.dim, 1, m->st);
    stbl_rms_norm(p.xn, d.t0, m->out_norm, 1, c.dim, c.eps, m->st);
}

// The Engram reads are over (ok: a failed one throws here).
void DsRecipe::pf_end(stbl_model *m, PfState &p, bool ok) {
    DsPf &d = ds_of(m)->pf;
    g_ds_sum.on = g_ds_sum.held = false;  // (U: outside a pass every sum runs as it is)
    if (stbl_pf_xsum_mode()) stbl_pf_xsum_report(m->st);  // STBL_PF_XSUM: the pass's line
    if (!d.eng_read.valid()) return;
    if (ok) return d.eng_read.get();
    try {
        d.eng_read.get();
    } catch (...) {
    }
}

// The routed experts of a prefill group (ExpertOp::batch): gate and up of every expert in one tree GEMM over their pairs
// (MXFP4 codes with their E8M0 scales, as in the slot), SwiGLU times the routing weights, FP8 quantization, down into p.eo.
void ds_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const Cfg &c = m->c;
    if (pff_part(kPfpExperts)) {  // STBL_PF_FAST=4: block-scaled FP8 MMAs (models/deepseek_v41/kernels_pftcx.cu); a group it does not take: below
        const uint64_t at[6] = {xs.seg[0].at, xs.seg[0].scale_at, xs.seg[1].at, xs.seg[1].scale_at, xs.seg[2].at, xs.seg[2].scale_at};
        if (ds_kxr()) {  // STBL_PF_PARTS X (models/deepseek_v41/kernels_pfkxr.cu): the weights in the cache's slots; a group it refuses: below
            if (stbl_pf_kxr_experts(m->ec.mem, m->ec.slot_bytes, m->ec.slots, b.slot, b.q0, b.cnt, b.ne, b.widest, b.q, at, p.xi, p.yi, p.wts, p.eo, c.dim,
                                    c.inter, limit, ds_kxr_flags(), st))
                return;
        } else if (const int x2 = ds_tcx2()) {  // STBL_PF_PARTS r / s (models/deepseek_v41/kernels_pftcx2.cu)
            if (stbl_pf_tcx2_experts(b.slot, b.q0, b.cnt, b.ne, b.widest, b.q, at, p.xi, p.yi, p.wts, p.eo, c.dim, c.inter, limit, x2, st)) return;
        } else if (stbl_pf_tcx_experts(b.slot, b.q0, b.cnt, b.ne, b.widest, b.q, at, p.xi, p.yi, p.wts, p.eo, c.dim, c.inter, limit, st)) return;
    }
    std::vector<PfMatH> gu, dn;
    for (int g = 0; g < b.ne; g++) {
        const uint8_t *w = b.slot[g];
        const int q0 = b.q0[g];
        gu.push_back({w + xs.seg[0].at, w + xs.seg[0].scale_at, p.xq, p.xi + q0, p.g + (size_t)q0 * c.inter, nullptr, b.cnt[g]});
        dn.push_back({w + xs.seg[2].at, w + xs.seg[2].scale_at, p.mid + (size_t)q0 * c.inter, nullptr, p.eo, p.yi + q0, b.cnt[g]});
    }
    for (int g = 0; g < b.ne; g++) {
        PfMatH x = gu[g];
        x.w = b.slot[g] + xs.seg[1].at, x.s = b.slot[g] + xs.seg[1].scale_at, x.y = p.u + ((float *)gu[g].y - p.g);
        gu.push_back(x);
    }
    const void *mg = pf_mats(m, p, gu);
    const int fmt = 2, xm = stbl_pf_xsum_mode();  // STBL_PF_XSUM: =1 the GEMMs on the tensor cores (the same outputs); =2 both, compared
    if (xm != 1) stbl_pf_tree(mg, (int)gu.size(), b.widest, fmt, p.tr, c.inter, c.dim, c.dim, c.inter, 1, 0, st);
    if (xm) stbl_pf_xsum_gu(mg, (int)gu.size(), b.widest, c.inter, c.dim, p.tr, p.xq, b.q, st);
    stbl_pf_swiglu(p.mid, p.g, p.u, p.wts, limit, c.inter, b.q, st);
    if (xm) stbl_pf_xsum_mid(p.mid, b.q * c.inter, st);
    if (xm != 1) stbl_act_quant_fp8(p.mid, b.q * c.inter, st);
    if (xm == 2) stbl_pf_xsum_mid_cmp(p.mid, b.q * c.inter, st);
    const void *md = pf_mats(m, p, dn);
    if (xm != 1) stbl_pf_tree(md, (int)dn.size(), b.widest, fmt, p.tr, c.dim, c.inter, c.inter, c.dim, 1, 1, st);
    if (xm) {
        stbl_pf_xsum_dn(md, (int)dn.size(), b.widest, c.dim, c.inter, p.tr, p.mid, p.yi, b.q, p.eo, st);
        stbl_pf_xsum_items(b.cnt, b.ne);
    }
}
