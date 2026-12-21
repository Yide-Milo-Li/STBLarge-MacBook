// STBL_F12_RES's first batch of the rest: HyRes2Recipe's layer-wise prefill (models/hy_v4_flash/res2_copy.cu; checked by
// scripts/f12/check_res2_copy.py). Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after
// models/hy_v4_flash/res_copy_pf.cu.

// stbl_pf_strided's product of sn columns (column c reads x + c * ldx, writes y + c * ldy) for a matrix in either form: BF16, the
// same call; its wv12 form, hy_gemv on kMaxPos columns at a time (the decode path's products: every column as stbl_gemv_bf16
// computes it, as stbl_pf_strided's). The wv12 form needs the columns packed (ldx = k, ldy = rows), as every caller has them.
void hy_res2_pf(stbl_model *m, const Linear &l, float *y, const float *x, int ldx, int ldy, int sn) {
    if (ldx == l.k && ldy == l.rows && hy_pff(m, l, y, x, sn)) return;  // STBL_PF_FAST=2 (prefill.cu)
    if (l.type != kHyWv12) return stbl_pf_strided(y, l.w, 1, nullptr, x, ldx, ldy, l.rows, l.k, sn, 1, 0, m->st);
    if (ldx != l.k || ldy != l.rows) throw std::runtime_error("STBL_F12_RES: a prefill product the wv12 kernel does not cover");
    const uint16_t *esc = (const uint16_t *)((const uint8_t *)l.s + (size_t)l.rows * wv12::kRec);  // STBL_PF_XBATCH (stbl/hy4_xbatch.cu)
    const int xr = stbl_pf_xbatch_wv12(y, l.w, l.s, esc, x, ldx, ldy, l.rows, l.k, sn, 1, m->st);
    if (xr == 1) return;
    for (int g = 0; g < sn; g += kMaxPos) hy_gemv(m, l, y + (size_t)g * ldy, x + (size_t)g * ldx, std::min(kMaxPos, sn - g));
    if (xr == 2) stbl_pf_xbatch_wv12_check(y, l.w, l.s, esc, x, ldx, ldy, l.rows, l.k, sn, 1, m->st);
}

// Copy of HyRecipe::pf_input (prefill.cu): hy_res2_engram_on for hy_engram_on.
void HyRes2Recipe::pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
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
        hy_res2_engram_on(m, il, cnt, f.S + j * H, f.eng_stage + ((size_t)li * p.ncap + j) * row, f.mask.data() + j);
    }
    pf_mark(m, p, 13);
}

// Copy of HyRecipe::pf_shared (prefill.cu): the products through hy_res2_pf.
void HyRes2Recipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    const Layer &l = m->L[il];
    const HyLayer &W = hy_of(m)->layer[il];
    hy_res2_pf(m, l.sh_w1, p.g, p.xn, c.dim, c.inter, sn);
    hy_res2_pf(m, l.sh_w3, p.u, p.xn, c.dim, c.inter, sn);
    stbl_silu_mul_bf16(p.mid, p.g, p.u, sn * c.inter, m->st);
    hy_res2_pf(m, l.sh_w2, p.shared + (size_t)j0 * c.dim, p.mid, c.inter, c.dim, sn);
    hy_res2_pf(m, W.lat_down, p.xq + (size_t)j0 * c.xw, p.xn, c.dim, c.xw, sn);
    pf_mark(m, p, 10);
}

// Copy of HyRecipe::pf_dense (prefill.cu): the products through hy_res2_pf (down stays BF16: stbl_pf_strided as before).
void HyRes2Recipe::pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    HyPf &f = s.pf;
    const HyLayer &W = s.layer[il];
    const int I = s.c.dense_inter;
    float *out = p.shared + (size_t)j0 * c.dim;
    hy_res2_pf(m, W.d_gate, f.dg, p.xn, c.dim, I, sn);
    hy_res2_pf(m, W.d_up, f.du, p.xn, c.dim, I, sn);
    stbl_silu_mul_bf16(f.dg, f.dg, f.du, sn * I, m->st);
    hy_res2_pf(m, W.d_down, out, f.dg, I, c.dim, sn);
    stbl_hy_rms_norm(out, c.dim, out, c.dim, W.fc2_norm, sn, c.dim, c.eps, m->st);
}

// Copy of HyRecipe::pf_combine (prefill.cu): the product through hy_res2_pf.
void HyRes2Recipe::pf_combine(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[il];
    float *up = s.pf.up;
    hy_res2_pf(m, W.lat_up, up, p.lat, c.xw, c.dim, sn);
    if (m->fuse & 2) {  // as expert_combine
        stbl_hy_add_norm(p.sub_out, up, up, p.shared + (size_t)j0 * c.dim, W.combine_norm, c.dim, c.eps, sn, m->st);
        return;
    }
    stbl_hy_add_bf16(up, up, p.shared + (size_t)j0 * c.dim, 0, sn * c.dim, m->st);
    stbl_hy_rms_norm(p.sub_out, c.dim, up, c.dim, W.combine_norm, sn, c.dim, c.eps, m->st);
}

// Copy of HyDrafter::pf_end (prefill.cu), its name.
void HyRes2Drafter::pf_end(stbl_model *m, PfState &p, int n) {
    m->recipe->pf_final(m, p, n - 1);
    HY_RES_CK(cudaMemcpyAsync(hfin, p.xn, (size_t)m->c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
    const int j0 = (n - 1) / p.sub * p.sub;
    have = pf_done = true, pf_row = (n - 1 - j0) % kMaxPos;
}
