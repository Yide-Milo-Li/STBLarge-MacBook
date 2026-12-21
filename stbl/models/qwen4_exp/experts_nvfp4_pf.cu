// Qwen3.8-Flash-Next's routed experts of the 4-bit checkpoint in the layer-wise prefill (ExpertOp::batch, declared in
// experts_nvfp4.cu): here because core/prefill.h's PfState is complete only at this part. Not a compile unit: stbl/model.cu includes it
// through prefill.cuh (core/parts.h STBL_PART_PREFILL).
//
// Each pair's column goes through the decode path's entries (FC1, the SwiGLU, FC2: a column's values do not depend on the columns
// beside it), so every output is the decode path's bit for bit (the main model's: qw_x_gemv's kernels and the op's SwiGLU). The pairs go in runs of p.pairs_cap / 4 so that the core's pair
// buffers hold a run: FC1's [run][1280] in p.g, the SwiGLU's [run][640] in p.mid, FC2's [run][2560] in p.u (each pairs_cap x 640
// floats); then the run's rows into p.eo as BF16. The weights stay out (kOnOutput: pf_sum multiplies them).

void qw_nvfp4_xbatch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, cudaStream_t st, decltype(ExpertOp::gemv) gemv,
                     decltype(&stbl_qw_nvfp4_act2) act2) {
    const int D = m->c.dim, I = m->c.inter, GI = 2 * I, run = std::max(1, p.pairs_cap / 4);
    for (int lo = 0; lo < b.q; lo += run) {
        const int hi = std::min(b.q, lo + run);
        auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof) {  // per expert its pairs in [lo, hi), 8 columns a matrix entry
            std::vector<const void *> w;
            std::vector<int> nc;
            std::vector<const float *> x;
            std::vector<float *> y;
            auto flush = [&] {
                if (!w.empty()) gemv(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
                w.clear(), nc.clear(), x.clear(), y.clear();
            };
            for (int g = 0; g < b.ne; g++) {
                const int q0 = std::max(lo, b.q0[g]), q1 = std::min(hi, b.q0[g] + b.cnt[g]);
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
             [&](int q) { return p.g + (size_t)(q - lo) * GI; });
        act2(p.mid, p.g, hi - lo, I, st);
        cols(xs.mat_at[1], D, I, [&](int q) { return (const float *)p.mid + (size_t)(q - lo) * I; },
             [&](int q) { return p.u + (size_t)(q - lo) * D; });
        stbl_qw_nvfp4_scatter(p.eo, p.u, p.yi + lo, hi - lo, D, st);
    }
}

void qw_nvfp4_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    if (pff_part(kPfpExperts) && qw_experts_tc(m, p, xs, b, st)) return;  // STBL_PF_FAST=4 (prefill_tc.cu)
    const int o = qw_of(m)->x_old;  // the official FC1 tail unless kQwXOldTail (or the b12x kernels: 7)
    qw_nvfp4_xbatch(m, p, xs, b, st, qw_nvfp4_gemv, o == 7 || (o & kQwXOldTail) ? stbl_qw_nvfp4_act2 : stbl_qw_xpipe_act2);
}
void qw_w4a16_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    qw_nvfp4_xbatch(m, p, xs, b, st, qw_w4a16_gemv, stbl_qw_nvfp4_act2);
}
