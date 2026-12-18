// Cluster support: DeepSeek-V4.1's side of the split prefill (core/cluster_pf.cu). Not a compile unit:
// stbl/prefill.cuh includes it through model.cuh, after prefill_dense.cu.

// Head: the mixing coefficients of every row [n][hc], then layer il's input of every row: the stream as it is in hb
// (bf16), or, at an Engram layer, as pf_input leaves it (F32: the gate's output is not a bf16 value). Queued on the
// stream; returns the bytes and sets *f32.
size_t DsRecipe::pf_split_export(stbl_model *m, PfState &p, int il, int n, uint8_t *dst, int *f32) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim;
    CK(cudaMemcpyAsync(dst, d.pre_mix, (size_t)n * c.hc * 4, cudaMemcpyDeviceToHost, m->st));
    dst += (size_t)n * c.hc * 4;
    if (ds_of(m->L[il])->engram < 0) {
        *f32 = 0;
        CK(cudaMemcpyAsync(dst, d.hb, (size_t)n * H * 2, cudaMemcpyDeviceToHost, m->st));
        return (size_t)n * c.hc * 4 + (size_t)n * H * 2;
    }
    *f32 = 1;
    for (int j0 = 0; j0 < n; j0 += p.sub) {
        const int sn = std::min(p.sub, n - j0);
        pf_input(m, p, il, j0, sn, n);
        CK(cudaMemcpyAsync(dst + (size_t)j0 * H * 4, d.h, (size_t)sn * H * 4, cudaMemcpyDeviceToHost, m->st));
    }
    return (size_t)n * c.hc * 4 + (size_t)n * H * 4;
}

// Worker: the mixing coefficients; returns where the rows' input starts.
size_t DsRecipe::pf_split_load(stbl_model *m, PfState &p, int il, const uint8_t *src, int n) {
    DsPf &d = ds_of(m)->pf;
    CK(cudaMemcpyAsync(d.pre_mix, src, (size_t)n * m->c.hc * 4, cudaMemcpyHostToDevice, m->st));
    return (size_t)n * m->c.hc * 4;
}

// Worker: rows j0 .. j0 + sn - 1 of the layer's input into h (as pf_input leaves it).
void DsRecipe::pf_split_input(stbl_model *m, PfState &p, int il, int j0, int sn, const uint8_t *src, bool f32) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim;
    if (f32) {
        CK(cudaMemcpyAsync(d.h, src + (size_t)j0 * H * 4, (size_t)sn * H * 4, cudaMemcpyHostToDevice, m->st));
    } else {
        CK(cudaMemcpyAsync(d.hb + (size_t)j0 * H, src + (size_t)j0 * H * 2, (size_t)sn * H * 2, cudaMemcpyHostToDevice, m->st));
        stbl_bf16_to_f32_async(d.h, d.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
    }
}

// Worker: what rows j0 .. j0 + sn - 1 leave for the rows after them, and nothing else: pf_front's KV rows, the
// compressor's rows and latents and the index keys, each by pf_front's own calls on the same inputs (no query, no index
// picks, no attention, no output).
void DsRecipe::pf_split_ctx(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const int P0 = m->pos, pos0 = P0 + j0, ratio = ds_of(c)->ratio[il], hd = ds_of(c)->head_dim;
    const float *rope_t = ratio ? ds_of(m)->rope_comp : ds_of(m)->rope_plain;
    float *compk = d.compk + (size_t)8 * hd, *compg = d.compg + (size_t)8 * hd;
    stbl_hc_pre_n(d.t0, d.h, d.pre_mix + (size_t)j0 * c.hc, c.hc, c.dim, sn, m->st);
    stbl_rms_norm(p.xn, d.t0, ds_of(l)->norm[0], sn, c.dim, c.eps, m->st);
    float *kvs = d.kvs + (size_t)j0 * hd;
    const bool q8 = ds_of(l)->wq_a.type == DT_F8_E4M3;
    if (q8) stbl_act_quant_fp8_to(p.xqs, p.xn, sn * ds_of(l)->wq_a.k, m->st);  // as pf_linear(wq_a) leaves it for wkv
    pf_linear(m, p, ds_of(l)->wkv, d.t0, q8 ? p.xqs : p.xn, sn, true, q8);
    stbl_rms_norm(kvs, d.t0, ds_of(l)->kv_norm, sn, hd, c.eps, m->st);
    stbl_rope_n(kvs, hd, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, 1, hd, ds_of(c)->rope, 0, m->st);
    stbl_act_quant_fp8(kvs, sn * hd, m->st);
    if (!ratio || !ds_of(l)->kv_source) return;
    pf_linear(m, p, ds_of(l)->comp_wkv, compk + (size_t)j0 * hd, p.xn, sn, ratio == 1);
    if (ratio > 1) pf_linear(m, p, ds_of(l)->comp_gate, compg + (size_t)j0 * hd, p.xn, sn, false);
    const int gs = pos0 / ratio, ng = (pos0 + sn) / ratio - gs;
    if (ng <= 0) return;
    float *lat = ds_of(l)->comp_kv + (size_t)gs * hd;
    if (ratio == 1) {
        stbl_rms_norm(lat, compk + (size_t)(gs - P0) * hd, ds_of(l)->comp_norm, ng, hd, c.eps, m->st);
    } else {
        const long r0 = (long)gs * ratio - P0;
        stbl_pf_compress_pool(d.lat, compk + r0 * hd, compg + r0 * hd, ratio, hd, ng, m->st);
        stbl_rms_norm(lat, d.lat, ds_of(l)->comp_norm, ng, hd, c.eps, m->st);
    }
    if (ds_of(l)->index_source) {
        float *key = ds_of(l)->idx_k + (size_t)gs * ds_of(c)->idim;
        pf_linear(m, p, ds_of(l)->idx_wk, d.keys, lat, ng, true);
        stbl_rms_norm(key, d.keys, ds_of(l)->idx_k_norm, ng, ds_of(c)->idim, c.eps, m->st);
        stbl_pf_rope(key, ds_of(c)->idim, ds_of(m)->rope_comp, gs * ratio, ratio, ng, 1, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
        stbl_act_quant_fp4(key, ng * ds_of(c)->idim, 32, 0, m->st);
    }
    stbl_pf_rope(lat, hd, ds_of(m)->rope_comp, gs * ratio, ratio, ng, 1, hd, ds_of(c)->rope, 0, m->st);
    stbl_act_quant_fp4(lat, ng * hd, 16, 1, m->st);
}

// The recipe's rows [M, n) that the rest of the pass and the sequence's state read: the stream after the attention
// (hb), the FFN side's mixing coefficients, the KV rows, the compressor's rows, and the latents and index keys of the
// groups completing in those rows. dir 0: worker, device to dst; 1: head, src to device. Returns the bytes.
size_t ds_pf_split_rows(stbl_model *m, PfState &p, int il, int M, int n, uint8_t *buf, int dir) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const size_t H = (size_t)c.hc * c.dim, hd = ds_of(c)->head_dim, W = n - M;
    const int P0 = m->pos, ratio = ds_of(c)->ratio[il];
    uint8_t *at = buf;
    auto mv = [&](void *dev, size_t bytes) {
        if (dir == 0) CK(cudaMemcpyAsync(at, dev, bytes, cudaMemcpyDeviceToHost, m->st));
        else CK(cudaMemcpyAsync(dev, at, bytes, cudaMemcpyHostToDevice, m->st));
        at += bytes;
    };
    mv(d.hb + (size_t)M * H, W * H * 2);
    mv(d.pre_ffn + (size_t)M * c.hc, W * c.hc * 4);
    mv(d.post2 + (size_t)M * c.hc, W * c.hc * 4);
    mv(d.comb2 + (size_t)M * c.hc * c.hc, W * c.hc * c.hc * 4);
    mv(d.kvs + (size_t)M * hd, W * hd * 4);
    if (ratio && ds_of(l)->kv_source) {
        mv(d.compk + (size_t)(8 + M) * hd, W * hd * 4);
        if (ratio > 1) mv(d.compg + (size_t)(8 + M) * hd, W * hd * 4);
        const int gs = (P0 + M) / ratio, ng = (P0 + n) / ratio - gs;
        if (ng > 0) {
            mv(ds_of(l)->comp_kv + (size_t)gs * hd, (size_t)ng * hd * 4);
            if (ds_of(l)->index_source) mv(ds_of(l)->idx_k + (size_t)gs * ds_of(c)->idim, (size_t)ng * ds_of(c)->idim * 4);
        }
    }
    return (size_t)(at - buf);
}
size_t DsRecipe::pf_split_pack(stbl_model *m, PfState &p, int il, int M, int n, uint8_t *dst) { return ds_pf_split_rows(m, p, il, M, n, dst, 0); }
void DsRecipe::pf_split_unpack(stbl_model *m, PfState &p, int il, int M, int n, const uint8_t *src) { ds_pf_split_rows(m, p, il, M, n, (uint8_t *)src, 1); }

// Head: the routed experts' input of rows j0 .. j0 + sn - 1 from p.xn, as pf_shared's first step.
void DsRecipe::pf_split_xq(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    float *xq = p.xq + (size_t)j0 * c.dim;
    const int xm = stbl_pf_xsum_mode();
    if (xm != 1) stbl_act_quant_fp8_to(xq, p.xn, sn * c.dim, m->st);
    if (xm) stbl_pf_xsum_in(xq, p.xn, j0, sn, c.dim, m->st);
    if (pff_part(kPfpExperts)) stbl_pf_tcx_in(xq, j0, sn, c.dim, m->st);  // STBL_PF_FAST=4: their codes (models/deepseek_v41/kernels_pftcx.cu)
}
