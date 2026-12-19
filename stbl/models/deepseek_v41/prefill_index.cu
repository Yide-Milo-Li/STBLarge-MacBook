// split_engine.py: stbl/prefill.cuh lines 405-452, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill.cuh (included by stbl/model.cu) includes it in the original order, inside the anonymous namespace.

// Index picks of queries j0 .. j0 + nq - 1 of the pass (positions P0 + j) at index source layer il, as index_pick: the scores,
// for the queries past cand_blocks * cand_block positions the candidate blocks (chosen at the candidate layer, applied after
// it), the top index_topk.
// STBL_PF_PARTS I with STBL_PF_TOPK_STATS=1: the guessed top-k tallies its rows and pf_end prints each pass's line (waits for the stream).
int ds_topk_count() {
    static const int v = [] { const char *e = getenv("STBL_PF_TOPK_STATS"); return e && e[0] && strcmp(e, "0") ? 1 : 0; }();
    return v;
}
void pf_index(stbl_model *m, PfState &p, int il, int P0, int j0, int nq) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &owner = m->L[owner_of(c, il)];
    const int ratio = ds_of(c)->ratio[il];
    const int kt = pff_ktop(ds_of(c)->index_topk);  // STBL_PF_PARTS 3: the picks a query takes (index_topk without it)
    for (int g0 = 0; g0 < nq; g0 += 64) {
        const int gn = std::min(64, nq - g0), jg = j0 + g0;
        int maxn = 0, maxm = 0, *nh = d.nq_h + jg, *nd = d.nq_dev + jg, *mh = d.nm_h + jg, *md = d.nm_dev + jg;
        for (int i = 0; i < gn; i++) {
            const int pos = P0 + jg + i;
            nh[i] = (pos + 1) / ratio;
            maxn = std::max(maxn, nh[i]);
            const bool cand = ds_of(c)->cand_layer >= 0 && il >= ds_of(c)->cand_layer && pos + 1 > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block;
            mh[i] = cand ? nh[i] : 0;
            maxm = std::max(maxm, mh[i]);
        }
        CK(cudaMemcpyAsync(nd, nh, gn * sizeof(int), cudaMemcpyHostToDevice, m->st));
        const size_t lds = (size_t)m->ctx + 8;
        if (ds_of(m)->idx_cand && maxm > 0 && il > ds_of(c)->cand_layer) {  // STBL_IDX_CAND: only the kept blocks' keys (stbl_pf_cand's scratch)
            if (!d.ckeep) throw std::runtime_error("prefill: no candidate buffers");
            CK(cudaMemcpyAsync(md, mh, gn * sizeof(int), cudaMemcpyHostToDevice, m->st));
            int maxl = 0;
            for (int i = 0; i < gn; i++) maxl = std::max(maxl, mh[i] ? std::min(nh[i], ds_of(c)->cand_blocks * ds_of(c)->cand_block) : nh[i]);
            if (!(pff_part(kPfpIndex) &&  // STBL_PF_FAST=6: the list scores on BF16 MMAs (ops/pf_tc.cu)
                  stbl_pf_index_cand_tc(d.picks + (size_t)jg * ds_of(c)->index_topk, ds_of(c)->index_topk, d.iscore, lds,
                                        d.idx_q + (size_t)g0 * ds_of(c)->ih * ds_of(c)->idim, ds_of(owner)->idx_k, d.idx_w + (size_t)g0 * ds_of(c)->ih, nd,
                                        md, d.ckeep + (size_t)jg * d.ldk, d.ldk, d.cpicks, d.cnb, maxl, gn, ds_of(c)->cand_block, ds_of(c)->cand_blocks,
                                        ds_of(c)->ih, kt, ds_of(c)->window, m->st)))
                stbl_pf_index_cand(d.picks + (size_t)jg * ds_of(c)->index_topk, ds_of(c)->index_topk, d.iscore, lds,
                                   d.idx_q + (size_t)g0 * ds_of(c)->ih * ds_of(c)->idim, ds_of(owner)->idx_k, d.idx_w + (size_t)g0 * ds_of(c)->ih, nd, md,
                                   d.ckeep + (size_t)jg * d.ldk, d.ldk, d.cpicks, d.cnb, maxl, gn, ds_of(c)->cand_block, ds_of(c)->cand_blocks, ds_of(c)->ih,
                                   kt, ds_of(c)->window, m->st);
            continue;
        }
        if (maxn > kt &&
            !(pff_part(kPfpIndex) &&  // STBL_PF_FAST=6: BF16 MMAs (ops/pf_tc.cu)
              stbl_pf_index_score_tc(d.iscore, lds, d.idx_q + (size_t)g0 * ds_of(c)->ih * ds_of(c)->idim, ds_of(owner)->idx_k,
                                     d.idx_w + (size_t)g0 * ds_of(c)->ih, nd, maxn, ds_of(c)->ih, gn, m->st)))
            stbl_pf_index_score(d.iscore, lds, d.idx_q + (size_t)g0 * ds_of(c)->ih * ds_of(c)->idim, ds_of(owner)->idx_k, d.idx_w + (size_t)g0 * ds_of(c)->ih,
                                nd, maxn, ds_of(c)->ih, gn, m->st);
        if (maxm > 0) {
            if (!d.ckeep) throw std::runtime_error("prefill: no candidate buffers");
            CK(cudaMemcpyAsync(md, mh, gn * sizeof(int), cudaMemcpyHostToDevice, m->st));
            if (il == ds_of(c)->cand_layer)
                stbl_pf_cand(d.ckeep + (size_t)jg * d.ldk, d.ldk, d.cbs, d.ldk, d.cnb, d.cpicks, d.iscore, lds, md, maxm, gn,
                             ds_of(c)->cand_block, ds_of(c)->cand_blocks, m->st);
            else
                stbl_pf_cand_mask(d.iscore, lds, d.ckeep + (size_t)jg * d.ldk, d.ldk, md, maxm, gn, ds_of(c)->cand_block, m->st);
        }
        if (jg > 0 && pff_part(kPfpTopkG)) {  // STBL_PF_PARTS I: guessed from the picks of row jg - 1 (any values: they only speed it up)
            static bool said = false;
            if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS I: the index top-k from the candidates at or above the lowest score at the row before's picks (said once)\n");
            said = true;
            stbl_pf_index_topk_g(d.picks + (size_t)jg * ds_of(c)->index_topk, ds_of(c)->index_topk, d.iscore, lds, nd, gn, kt, ds_of(c)->window,
                                 d.picks + (size_t)(jg - 1) * ds_of(c)->index_topk, maxn, ds_topk_count(), m->st);
        } else
            stbl_pf_index_topk(d.picks + (size_t)jg * ds_of(c)->index_topk, ds_of(c)->index_topk, d.iscore, lds, nd, gn, kt, ds_of(c)->window,
                               m->st);
    }
}
