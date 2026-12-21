// Qwen3.8-Flash-Next's routed experts of the BF16 checkpoint in the layer-wise prefill (ExpertOp::batch, declared in experts_bf16.cu):
// here because core/prefill.h's PfState is complete only at this part. Not a compile unit: stbl/model.cu includes it through
// prefill.cuh (core/parts.h STBL_PART_PREFILL).
//
// Each pair's column goes through the decode path's entries (gate_up, the SwiGLU, down: a column's values do not depend on the
// columns beside it), so every output is the decode path's bit for bit (the BF16 checkpoint keeps the core's "prefill = decode").
// The pairs go in runs of p.pairs_cap / 4 so that the core's pair buffers hold a run: gate_up's [run][1280] in p.g, the SwiGLU's
// [run][640] in p.mid, down's [run][2560] in p.u (each pairs_cap x 640 floats); then the run's rows into p.eo as BF16 (they are BF16
// values already). The weights stay out (kOnOutput: pf_sum multiplies them). With STBL_F12 the products read the f12 blocks
// (qw_bf16_gemv).

void qw_bf16_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    if (pff_part(kPfpExperts) && qw_experts_tc(m, p, xs, b, st)) return;  // STBL_PF_FAST=4 (prefill_tc.cu)
    const int D = m->c.dim, I = m->c.inter, GI = 2 * I, run = std::max(1, p.pairs_cap / 4);
    // STBL_QW_PF_XBATCH=1 (kernels_xbq.cu): the items of kQwXbMin pairs or more by the batched kernel, each column bit for bit the same;
    // the experts' form: BF16 rows, f12 blocks (STBL_F12) or F11 blocks (STBL_F11, m->f12->f11)
    const int xb = stbl_qw_pf_xbatch(), form = m->f12 ? (m->f12->f11 ? 2 : 1) : 0;
    for (int lo = 0; lo < b.q; lo += run) {
        const int hi = std::min(b.q, lo + run);
        // per expert its pairs in [lo, hi), 8 columns a matrix entry; with xb the items of kQwXbMin pairs or more by stbl_qw_xb_gemm
        // (x: the pair's row through xi or q - xoff, y: row q - lo) when it takes them
        auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof, const float *xb_x, const int *xb_xi, int ldx, float *xb_y, int ldy) {
            std::vector<char> big(b.ne, 0);
            if (xb) {
                std::vector<const void *> bw;
                std::vector<int> bq, bc;
                for (int g = 0; g < b.ne; g++) {
                    const int q0 = std::max(lo, b.q0[g]), q1 = std::min(hi, b.q0[g] + b.cnt[g]);
                    if (q1 - q0 >= kQwXbMin) big[g] = 1, bw.push_back(b.slot[g] + at), bq.push_back(q0), bc.push_back(q1 - q0);
                }
                for (size_t a = 0; a < bw.size(); a += 64) {
                    const int nm = (int)std::min<size_t>(64, bw.size() - a);
                    if (!stbl_qw_xb_gemm(form, nm, bw.data() + a, bq.data() + a, bc.data() + a, m->f12 ? m->f12->esc : nullptr, xb_x, xb_xi,
                                         ldx, lo, xb_y, ldy, lo, rows, k, 1, m->st)) {
                        std::fill(big.begin(), big.end(), 0);  // not taken (checked before anything is queued): all by the decode kernels
                        break;
                    }
                }
            }
            std::vector<const void *> w;
            std::vector<int> nc;
            std::vector<const float *> x;
            std::vector<float *> y;
            auto flush = [&] {
                if (!w.empty()) qw_bf16_gemv(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
                w.clear(), nc.clear(), x.clear(), y.clear();
            };
            for (int g = 0; g < b.ne; g++) {
                const int q0 = std::max(lo, b.q0[g]), q1 = std::min(hi, b.q0[g] + b.cnt[g]);
                if (big[g]) continue;
                for (int a0 = q0; a0 < q1; a0 += 8) {
                    const int cn = std::min(8, q1 - a0);
                    w.push_back(b.slot[g] + at), nc.push_back(cn);
                    for (int cc = 0; cc < 8; cc++) {
                        const int q = a0 + std::min(cc, cn - 1);
                        x.push_back(xof(q)), y.push_back(yof(q));
                    }
                    if ((int)w.size() == kMxBatch) flush();
                }
            }
            flush();
        };
        cols(xs.mat_at[0], GI, D, [&](int q) { return (const float *)p.xq + (size_t)p.xi_h[q] * D; },
             [&](int q) { return p.g + (size_t)(q - lo) * GI; }, (const float *)p.xq, p.xi, D, p.g, GI);
        stbl_swiglu2_bf16(p.mid, p.g, hi - lo, I, 0.f, st);
        cols(xs.mat_at[1], D, I, [&](int q) { return (const float *)p.mid + (size_t)(q - lo) * I; },
             [&](int q) { return p.u + (size_t)(q - lo) * D; }, (const float *)p.mid, nullptr, I, p.u, D);
        stbl_qw_nvfp4_scatter(p.eo, p.u, p.yi + lo, hi - lo, D, st);  // (kq_nvfp4.h: row r of BF16 values into row yi[r] of eo)
    }
}
