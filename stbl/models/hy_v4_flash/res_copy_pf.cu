// STBL_F12_RES: HyResRecipe's layer-wise prefill front (models/hy_v4_flash/res_copy.cu; checked by scripts/f12/check_res_copy.py).
// Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after models/hy_v4_flash/prefill.cu.

// STBL_PF_XBATCH_MASK bit 4 (stbl/hy4_xbatch.cu; default off): HyResRecipe::pf_front with the attention's resident products --
// linear_gate, q_a and kv_a, q_b, o_proj -- made for a run of groups at once (stbl_pf_xbatch_dense: each output bit for bit what
// hy_gemv / gemv_n give for its group of kMaxPos). Every other step is the copy's own, per group of kMaxPos positions with the
// same arguments: (1) per group the mixes and pre_norm (x into the run's buffer), the mixes' post kept; (2) gate, q_a, kv_a for the
// run; per group the q_a / kv_a norms; q_b for the run; (3) per group in position order q_absorb, hy_attention_mid (RoPE, the
// indexer, the attention and its cache writes, reading the group's x, q_a norm and kv row through s.x / s.qr / s.kv pointed at the
// run's rows), the value up-projection times the gate; (4) o_proj for the run; (5) per group post_proj_norm with the iHC post, the
// second mixes, ffn_hc's post, pre_norm into p.xn. A product reads only its own positions' rows, and a group's attention reads no
// other group's products (only the cache rows hy_attention_mid writes, in position order as before), so every value is the
// copy's. The run's buffers are the experts' f.gu (idle until this layer's experts run, on the same stream): x then o_proj's
// output, the gate, q then the value side (o_proj's input: its group's rows follow the q rows already read), q_a, its norm, kv,
// the posts; the run is as many groups as they hold (a 256-position sub-chunk once the pass has 1024 positions). False, nothing
// queued, for what it does not take (STBL_HY_SCOUT_Q4, STBL_HY_EAGER, another weight form or shape).
bool hy_res_pf_front_xb(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    HyPf &f = s.pf;
    const HyCfg &h = s.c;
    HyLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim;
    const int D = c.dim, la = h.kv_rank + h.rope, QR = h.q_rank, G = W.gate.rows, QB = W.q_b.rows, OK = W.o.k;
    auto form = [](const Linear &l) { return l.type == kHyWv12 ? 1 : l.type == DT_BF16 ? 2 : 0; };
    const size_t slot = ((size_t)kMaxPos * c.hc + 63) / 64 * 64;  // a group's post, 256-byte aligned
    const size_t per = (size_t)D + G + QB + 2 * QR + la, cap = f.gu ? (size_t)p.pairs_cap * 2 * c.inter : 0;
    const int run = (int)std::min<size_t>((size_t)(sn + kMaxPos - 1) / kMaxPos, cap / (kMaxPos * per + slot)) * kMaxPos;
    if (s.q4_now || s.eager || run < kMaxPos || !form(W.gate) || !form(W.q_b) || !form(W.o) || form(W.q_a) != 2 || form(W.kv_a) != 2 ||
        W.gate.k != D || W.q_a.k != D || W.kv_a.k != D || W.q_a.rows != QR || W.kv_a.rows != la || W.q_b.k != QR || W.o.rows != D ||
        G != W.heads * h.vdim || OK != W.heads * h.vdim || OK > QB) {
        stbl_pf_xbatch_attn_declined();
        return false;
    }
    float *const X = f.gu, *const Gv = X + (size_t)run * D, *const Q = Gv + (size_t)run * G, *const Qa = Q + (size_t)run * QB;
    float *const Qr = Qa + (size_t)run * QR, *const Kv = Qr + (size_t)run * QR, *const Pp = Kv + (size_t)run * la;
    float *const UP = X, *const AO = Q;  // o_proj's output over x (read last in (3)); the value side over q (group g's rows end where q's group g ends)
    auto prod = [&](const Linear &l, float *y, const float *x, int n) {
        if (hy_pff(m, l, y, x, n)) return;  // STBL_PF_FAST=2 (prefill.cu)
        const int fm = form(l);
        const uint16_t *esc = fm == 1 ? (const uint16_t *)((const uint8_t *)l.s + (size_t)l.rows * wv12::kRec) : nullptr;
        if (!stbl_pf_xbatch_dense(fm, y, l.w, fm == 1 ? l.s : nullptr, esc, x, l.k, l.rows, l.rows, l.k, n, 1, m->st))
            throw std::runtime_error("STBL_F12_RES: a shape or alignment the wv12 kernel does not cover");
    };
    struct Keep {  // s.x / s.qr / s.kv back as they were (recipe.cu's guess swaps buffers the same way)
        HyState &s;
        float *x, *qr, *kv;
        ~Keep() { s.x = x, s.qr = qr, s.kv = kv; }
    } keep{s, s.x, s.qr, s.kv};
    for (int r0 = 0; r0 < sn; r0 += run) {
        const int rn = std::min(run, sn - r0);
        auto groups = [&](auto &&fn) {
            for (int g = 0; g < rn; g += kMaxPos) fn(g, std::min(kMaxPos, rn - g), j0 + r0 + g);
        };
        groups([&](int g, int cnt, int j) {  // (1)
            float *Sg = f.S + j * H;
            hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, cnt);
            hy_pre_norm(m, X + (size_t)g * D, m->t0, Sg, s.pre, W.in_norm, cnt);
            HY_RES_CK(cudaMemcpyAsync(Pp + g / kMaxPos * slot, s.post, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, m->st));
        });
        prod(W.gate, Gv, X, rn);  // (2)
        prod(W.q_a, Qa, X, rn);
        prod(W.kv_a, Kv, X, rn);
        groups([&](int g, int cnt, int) {
            float *qa = Qa + (size_t)g * QR, *qr = Qr + (size_t)g * QR, *kv = Kv + (size_t)g * la;
            if (m->fuse & 1) {
                stbl_hy_rms_norm2(qr, QR, qa, QR, W.q_a_norm, QR, kv, la, kv, la, W.kv_a_norm, h.kv_rank, cnt, m->c.eps, m->st);
            } else {
                stbl_hy_rms_norm(qr, QR, qa, QR, W.q_a_norm, cnt, QR, m->c.eps, m->st);
                stbl_hy_rms_norm(kv, la, kv, la, W.kv_a_norm, cnt, h.kv_rank, m->c.eps, m->st);
            }
        });
        prod(W.q_b, Q, Qr, rn);
        groups([&](int g, int cnt, int j) {  // (3)
            mark(m, T_ATTN);
            s.x = X + (size_t)g * D, s.qr = Qr + (size_t)g * QR, s.kv = Kv + (size_t)g * la;
            stbl_hy_q_absorb(s.qab, Q + (size_t)g * QB, W.kv_b.w, cnt, W.heads, h.nope, h.rope, h.vdim, h.kv_rank, m->st);
            hy_attention_mid(m, il, cnt, m->pos + j, false);
            stbl_hy_attn_vup_gate(AO + (size_t)g * OK, s.olat, W.kv_b.w, Gv + (size_t)g * G, cnt, W.heads, h.nope, h.vdim, h.kv_rank, m->st);
        });
        s.x = keep.x, s.qr = keep.qr, s.kv = keep.kv;
        prod(W.o, UP, AO, rn);  // (4)
        groups([&](int g, int cnt, int j) {  // (5)
            float *Sg = f.S + j * H;
            HY_RES_CK(cudaMemcpyAsync(s.post, Pp + g / kMaxPos * slot, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, m->st));
            if (m->fuse & 1) {
                stbl_hy_norm_post(m->sub, Sg, Sg, UP + (size_t)g * D, W.proj_norm, s.post, c.hc, c.dim, c.eps, cnt, m->st);
            } else {
                stbl_hy_rms_norm(m->sub, c.dim, UP + (size_t)g * D, c.dim, W.proj_norm, cnt, c.dim, c.eps, m->st);
                stbl_hy_ihc_post(Sg, Sg, m->sub, s.post, c.hc, c.dim, cnt, m->st);
            }
            mark(m, T_HC);
            hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, cnt);
            HY_RES_CK(cudaMemcpyAsync(f.post + (size_t)j * c.hc, s.post, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, m->st));
            hy_pre_norm(m, p.xn + (size_t)(r0 + g) * c.dim, m->t0, Sg, s.pre, W.post_norm, cnt);
        });
    }
    return true;
}

// Copy of HyRecipe::pf_front (prefill.cu): hy_res_attention_at for hy_attention_at.
void HyResRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    if (pff_part(kPfpAttn) && hy_pf_front_tc(m, p, il, j0, sn)) return;  // STBL_PF_FAST=4 (models/hy_v4_flash/prefill_tc.cu)
    if (stbl_pf_xbatch_attn() && hy_res_pf_front_xb(m, p, il, j0, sn)) return;  // STBL_PF_XBATCH_MASK bit 4 (stbl/hy4_xbatch.cu)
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
        hy_res_attention_at(m, il, cnt, m->pos + j, m->sub, false, Sg, Sg, s.post);  // and attn_hc's post into Sg
        hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, cnt);
        HY_RES_CK(cudaMemcpyAsync(f.post + (size_t)j * c.hc, s.post, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, m->st));
        hy_pre_norm(m, p.xn + (size_t)g * c.dim, m->t0, Sg, s.pre, W.post_norm, cnt);
    }
}
