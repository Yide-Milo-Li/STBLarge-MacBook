// split_engine.py: stbl/model.cu lines 3883-4143, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The draft round (S8 of the generic-engine migration; core/drafter.h): the drafter's blocks, the core's draft output head,
// the drafter's bias, the argmax, and with a rule the choice of how many drafts to verify.

// Drafts the block's tokens after `token` (n of them; n 0: the drafter's block), the greedy token following the last
// position. ids[k] is the guess for the position k + 1 after `token`; conf[k] its confidence logit. Returns n; with a rule
// (STBL_DRAFT_LAZY), only the drafts the rule verifies, their count (the rest: ids -1, conf NaN past the deciding one).
// n (<= kMaxPos) other than the block: a longer block (more noise tokens); shift > 0: a relay, `token` taken to sit
// shift positions after the last position's successor (the window still ends at the last position).
int draft(stbl_model *m, int token, int *ids, float *conf, const DraftRule *rule = nullptr, int n = 0, int shift = 0) {
    const Cfg &c = m->c;
    Drafter *dr = m->drafter.get();
    DraftHead &dh = m->dh;
    if (!dr) throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
    if (m->pos < 2) throw std::runtime_error("draft needs at least two positions");
    if (token < 0 || token >= c.vocab) throw std::runtime_error("token out of range");
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();
    auto since = [](clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); };
    trace_ev(m, 'd', 0, 0);
    dr->flush(m);
    const int B = dr->block();
    if (n == 0) n = B;
    if (n < 1 || n > kMaxPos || shift < 0) throw std::runtime_error("bad draft block");
    if (m->leaf) stbl_leaf_round(m->leaf, rule ? m->pos : -1);  // core/leaf.h: no leaf hung but by this round's rule
    // STBL_DS_NOWAIT (in a block-sized draft, the drafter's experts in the cache): which of them count as cached is fixed
    // here, before any block runs (nw_have [group - layers][expert], nw_stride apart)
    m->nw_on = m->nowait && n == B && m->nw_stride > 0 && m->ur;
    if (m->nw_on) {
        const int G = (int)m->xg.size() - c.layers;
        m->nw_have.resize((size_t)G * m->nw_stride);
        for (int L = 0; L < G; L++)
            for (int e = 0; e < m->nw_stride; e++)
                m->nw_have[(size_t)L * m->nw_stride + e] = resident(m, (uint64_t)(c.layers + L) << 32 | (uint32_t)e);
    }
    dr->blocks(m, token, n, shift);
    m->nw_on = false;
    auto head = [&] {
        if (dh.head8) {  // STBL_DS_HEAD8: drafts only steer the verification, so an FP8 head reading half the bytes will do
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            stbl_gemv_fp8_n(m->logits, dh.head8, dh.head8_s, m->xq, c.vocab, c.dim, 0, n, m->st);
        } else if (dh.head6) {  // STBL_HEAD_MX6=2
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            stbl_gemv_mx6_n(m->logits, dh.head6, m->xq, (size_t)c.dim, c.vocab, c.dim, n, m->st);
        } else {
            stbl_gemv_bf16_n(m->logits, m->head, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        }
    };
    // Drafter::serial_head (Hy4-flash's DFly): draft k's row of the output head alone, once head_input has put its input in
    // row k of m->xn (head1: as head on that row; screen1: as the STBL_DS_SCREEN scores below on that row), the first V rows
    // of the head into logits [k][V] (V: the vocabulary, or the rows the drafter limits a round to, m->draft_vocab). The MXFP6
    // copy keeps its planes at offsets of the whole vocabulary: its first V rows go through the _v entries (stbl_gemv_mx6_v,
    // stbl_ds_screen_v), which take both counts.
    const bool serial = dr->serial_head();
    auto mx6_v = [&](float *y, const float *xq, int V) {
        if (V == c.vocab) stbl_gemv_mx6_n(y, dh.head6, xq, (size_t)c.dim, V, c.dim, 1, m->st);
        else if (!stbl_gemv_mx6_v(y, dh.head6, xq, V, c.vocab, c.dim, m->st))
            throw std::runtime_error("draft head: the MXFP6 copy's first " + std::to_string(V) + " rows (a multiple of 32 needed)");
    };
    auto head1 = [&](int k, int V) {
        const float *x = m->xn + (size_t)k * c.dim;
        float *xq = m->xq + (size_t)k * c.dim, *y = m->logits + (size_t)k * V;
        if (dh.head8) {
            stbl_act_quant_fp8_to(xq, x, c.dim, m->st);
            stbl_gemv_fp8_n(y, dh.head8, dh.head8_s, xq, V, c.dim, 0, 1, m->st);
        } else if (dh.head6) {
            stbl_act_quant_fp8_to(xq, x, c.dim, m->st);
            mx6_v(y, xq, V);
        } else {
            stbl_gemv_bf16_n(y, m->head, x, (size_t)c.dim, V, c.dim, 0, 0, 1, m->st);
        }
    };
    auto screen1 = [&](int k, int V) {
        float *xq = m->xq + (size_t)k * c.dim;
        stbl_act_quant_fp8_to(xq, m->xn + (size_t)k * c.dim, c.dim, m->st);
        const void *wp = dh.q4, *sp = dh.q4_s;
        const float *xs[1] = {xq};
        float *ys[1] = {m->logits + (size_t)k * V};
        const int one = 1;
        stbl_gemv_mxfp4_cols_split(&wp, &sp, &one, xs, ys, 1, V, c.dim, m->st);
        stbl_norm_ru(dh.xnorm + k, xq, 1, c.dim, m->st);
        if (dh.chk && dh.head6) mx6_v(dh.chk + (size_t)k * V, xq, V);
        else if (dh.chk) stbl_gemv_fp8_n(dh.chk + (size_t)k * V, dh.head8, dh.head8_s, xq, V, c.dim, 0, 1, m->st);
    };
    if (!rule && !serial) head();
    dr->features(m, n);  // also completes the blocks (and the output head)
    trace_ev(m, 'h', 0, 0);
    const int R = dr->ctx_dim();  // the draft context's width (DSpark: the markov embedding's)
    auto confidence = [&](int k, const float *ctx) { return dr->confidence(k, ctx); };
    if (rule) {  // drafts_to_verify step by step, past a rise too: the verify table is a step function (a width can cost what the
        // next one does), so the expected time per token can rise and fall again; the least one is kept
        m->dc_b = 0.9 * m->dc_b + 0.1 * since(t_start);
        m->round_t0 = t_start, m->round_open = true, m->vt_lo = rule->verify_s[0], m->vt_hi = rule->verify_s[kMaxPos - 1];
        for (int k = 0; k < n; k++) ids[k] = -1, conf[k] = NAN;
        if (m->draft_forget) {  // STBL_DRAFT_FORGET: the drafter's online calibration fades a round's weight first
            dr->round_start(m);
            if (m->conf_log) fprintf(m->conf_log, "F %.6f %.6f %.6f\n", dr->cal.mg_w[0], dr->cal.mg_w[1], dr->cal.mg_w[2]);
        }
        dr->ctx_token(m, token);
        const bool mg = m->conf_margin;
        const double H = std::max(m->dc_hm - m->dc_m, 0.0), rate = m->rt_tok / m->rt_sec;
        auto score = [&](int nv, double tokens) {  // the rule minimises this over the draft count nv
            const double draft = m->conf_dyn_ver ? m->dc_b + (nv ? H + nv * m->dc_m : 0.0) : rule->draft_s;
            const double sec = draft + rule->verify_s[std::min(nv, kMaxPos - 1)];  // the verify table's seconds of nv + 1 positions
            return m->conf_dyn_ver == 2 ? rate * sec - tokens : sec / tokens;
        };
        const DraftCalib &cl = dr->cal;
        auto p_right = [&](int k, float cf, double margin) {  // drafts past the block (STBL_DRAFT_EXT) with ext_bias
            const double ext = k < B ? 0.0 : cl.ext_bias;
            return 1 / (1 + exp(-((mg ? cl.mg_w[0] * cf + cl.mg_w[1] + cl.mg_w[2] * margin : cl.acc_a * cf + cl.acc_b) + ext)));
        };
        // rows scored: STBL_DRAFT_VOCAB with the FP8 head (a block drafter), or a serial drafter's screening copy limited by the
        // drafter (qwen4_exp's STBL_QW_DRAFT_ROWS sets m->draft_vocab in its flush, before this)
        const int V = m->draft_vocab > 0 && (serial ? dh.q4 != nullptr : dh.head8 != nullptr) ? std::min(m->draft_vocab, c.vocab) : c.vocab;
        std::vector<float> hvv(R + 2);  // host: the context of the newest draft, then its top two values
        float *hv = hvv.data();
        int id[kMaxPos];
        std::copy_n(to_host(m, dr->ctx_dev(), R).data(), R, hv);
        int steps = 0;  // STBL_HEAD_DUMP: drafts whose argmax ran
        // STBL_DS_SCREEN: logits hold the MXFP4 copy's scores until a position has too many candidates (then the full head)
        bool exact = !(dh.q4 && (V == c.vocab || serial));
        const float *bias = nullptr;
        auto step = [&](int k) {  // draft k: (with the first, the output head,) the bias, argmax and the next context
            const auto t0 = clk::now();
            steps++;
            if (serial) {
                dr->head_input(m, k);
                if (exact) head1(k, V);
                else screen1(k, V);
            } else if (k == 0 && V == c.vocab) {
                if (exact) head();
                else {
                    stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
                    const uint8_t *w4 = dh.q4, *s4 = dh.q4_s;
                    const float *xs[kMaxPos];
                    float *ys[kMaxPos];
                    for (int j = 0; j < n; j++) xs[j] = m->xq + (size_t)j * c.dim, ys[j] = m->logits + (size_t)j * V;
                    const void *wp = w4, *sp = s4;
                    stbl_gemv_mxfp4_cols_split(&wp, &sp, &n, xs, ys, 1, V, c.dim, m->st);
                    stbl_norm_ru(dh.xnorm, m->xq, n, c.dim, m->st);
                    if (dh.chk && dh.head6)  // STBL_DS_SCREEN=2: the full head too, to check every screened draft against
                        stbl_gemv_mx6_n(dh.chk, dh.head6, m->xq, (size_t)c.dim, V, c.dim, n, m->st);
                    else if (dh.chk)
                        stbl_gemv_fp8_n(dh.chk, dh.head8, dh.head8_s, m->xq, V, c.dim, 0, n, m->st);
                }
            }
            if (!serial && k == 0 && V < c.vocab) {  // STBL_DRAFT_VOCAB: logits [n][V]
                stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
                stbl_gemv_fp8_n(m->logits, dh.head8, dh.head8_s, m->xq, V, c.dim, 0, n, m->st);
            }
            bias = dr->bias(m);
            auto pick = [&] {
                if (exact)
                    stbl_argmax2_add(dh.ids + k, dh.top2 + 2 * k, m->logits + (size_t)k * V, bias, V, dh.pv, dh.pi, dh.pv2, m->st);
                else if (dh.head6 && V < c.vocab)
                    stbl_ds_screen_v(dh.ids + k, dh.top2 + 2 * k, dh.cnt + k, m->logits + (size_t)k * V, bias, dh.cb, dh.head6,
                                     m->xq + (size_t)k * c.dim, dh.xnorm + k, dh.screen_c, V, c.vocab, c.dim, kScreenCap, dh.scr, m->st);
                else
                    stbl_ds_screen(dh.ids + k, dh.top2 + 2 * k, dh.cnt + k, m->logits + (size_t)k * V, bias, dh.cb,
                                   dh.head6 ? dh.head6 : dh.head8, dh.head6 ? nullptr : dh.head8_s, m->xq + (size_t)k * c.dim,
                                   dh.xnorm + k, dh.screen_c, V, c.dim, kScreenCap, dh.scr, m->st);
                if (k + 1 < n) dr->ctx_draft(m, dh.ids + k);
                CK(cudaMemcpyAsync(hv, dr->ctx_dev(), R * 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(hv + R, dh.top2 + 2 * k, 2 * 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(id + k, dh.ids + k, 4, cudaMemcpyDeviceToHost, m->st));
            };
            pick();
            int cnt = 0, cid = 0;
            float cv[2];
            if (!exact) CK(cudaMemcpyAsync(&cnt, dh.cnt + k, 4, cudaMemcpyDeviceToHost, m->st));
            if (!exact && dh.chk) {
                stbl_argmax2_add(dh.chk_id, (float *)(dh.chk_id + 2), dh.chk + (size_t)k * V, bias, V, dh.pv, dh.pi, dh.pv2, m->st);
                CK(cudaMemcpyAsync(&cid, dh.chk_id, 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(cv, dh.chk_id + 2, 8, cudaMemcpyDeviceToHost, m->st));
            }
            CK(cudaStreamSynchronize(m->st));
            if (!exact) {
                dh.counts.push_back(cnt);
                if (dh.chk && cnt <= kScreenCap && (cid != id[k] || memcmp(cv, hv + R, 8))) dh.bad++;
                if (cnt > kScreenCap) {  // too many candidates: the full head from here on
                    dh.full++;
                    exact = true;
                    if (serial) head1(k, V);
                    else head();
                    pick();  // the bias is still that of draft k; the next embedding comes from the new id
                    CK(cudaStreamSynchronize(m->st));
                }
            }
            if (m->leaf)  // core/leaf.h: draft k's runner-up id, before the next step's screen reuses its scratch
                stbl_leaf_id2(m->leaf, k, exact, m->logits + (size_t)k * V, bias, V, dh.scr, kScreenCap, dh.cnt + k, dh.top2 + 2 * k, dh.ids + k, m->st);
            double &avg = k == 0 ? m->dc_hm : m->dc_m;
            avg = 0.9 * avg + 0.1 * since(t0);
        };
        double acc = 1, tokens = 1, best = score(0, tokens);
        int nv = 0;
        const uint64_t rd = m->conf_rounds;
        const int force = rd < m->conf_force.size() ? m->conf_force[rd] : -1;
        if (m->conf_log)  // ... and last the rows the drafts are scored on
            fprintf(m->conf_log, "R %llu %d %d %.6f %.6f %.6f %.6f %d\n", (unsigned long long)rd, m->pos, n, m->dc_b, H, m->dc_m, best, V);
        auto can_win = [&](int k) {  // a count past k beats the best if every draft from k on comes right
            for (int j = k + 1; j <= n; j++)
                if (score(j, tokens + acc * (j - k)) < best) return true;
            return false;
        };
        for (int k = 0; k < n; k++) {
            conf[k] = confidence(k, hv);
            if (force >= 0 ? k >= force : mg && k == 0 && !(rule->first ? can_win(0) : score(1, 1 + p_right(0, conf[0], cl.mg_gate)) < best)) {  // not even then: skip the head
                if (m->draft_forget && force < 0)  // STBL_DRAFT_FORGET: unobserved, the step prices move toward the priors as an observation would
                    m->dc_hm = 0.9 * m->dc_hm + 0.1 * cl.dc_hm, m->dc_m = 0.9 * m->dc_m + 0.1 * cl.dc_m;
                break;
            }
            if (mg) step(k);
            const double mgn = mg ? hv[R] - hv[R + 1] : 0.0, p = p_right(k, conf[k], mgn);
            if (m->leaf) stbl_leaf_note(m->leaf, k, p, mgn);
            acc *= p;
            tokens += acc;
            const double v = score(k + 1, tokens);
            if (m->conf_log) fprintf(m->conf_log, "k %d %.4f %.4f %.5f %.5f %.6f %d\n", k, conf[k], mgn, p, tokens, v, mg ? id[k] : -1);  // ... the draft
            if (force >= 0 || v < best) best = v, nv = k + 1;
            if (!mg) step(k);
            // A further draft takes its step (dc_m: 0.1 ms in a block drafter, 2 ms and more in a serial one) whether it is verified
            // or not. Stop once no higher count would beat the best even with every draft to come right: at the same step price the
            // count kept is the full search's, without the steps that could not change it.
            if (force < 0 && !can_win(k + 1)) break;
        }
        if (m->conf_log) fprintf(m->conf_log, "N %d\n", nv);
        if (m->leaf && mg && force < 0) {  // core/leaf.h: the runner-up of one draft as a leaf, where it beats the price of a position
            // (the table's step from nv + 1 to nv + 2 positions; past kMaxPos the leaf does not fit, its last step stands in)
            const int w = std::min(nv + 2, kMaxPos);
            const int lf = stbl_leaf_choose(m->leaf, nv, best, m->conf_dyn_ver == 2, rate, rule->verify_s[w - 1] - rule->verify_s[w - 2], m->st);
            int lp0, ld, lt, lc;
            if (m->conf_log && lf && stbl_leaf_get(m->leaf, &lp0, &ld, &lt, &lc)) fprintf(m->conf_log, "L %d %d %.4f\n", ld, lt, stbl_leaf_t(m->leaf));
        }
        std::copy(id, id + nv, ids);
        if (m->hd_draft) {  // STBL_HEAD_DUMP: {pos, token, n, nv, steps, ids[kMaxPos]}, xq [n][dim], xn [n][dim]
            int hdr[5 + kMaxPos] = {m->pos, token, n, nv, steps};
            for (int k = 0; k < kMaxPos; k++) hdr[5 + k] = k < n && k < steps ? id[k] : -1;
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            const std::vector<float> q = to_host(m, m->xq, n * c.dim), x = to_host(m, m->xn, n * c.dim);
            fwrite(hdr, 4, 5 + kMaxPos, m->hd_draft);
            fwrite(q.data(), 4, q.size(), m->hd_draft);
            fwrite(x.data(), 4, x.size(), m->hd_draft);
            fflush(m->hd_draft);
        }
        trace_ev(m, 'e', 0, 0);
        m->ext_nv = nv;
        return nv;
    }
    if (m->dsguess > 0 || m->costlog) dr->probe(m, n);  // (experimental: STBL_DSGUESS, STBL_COSTLOG)
    for (int k = 0; k < n; k++) {  // on the device: the bias of the previous token's context, then argmax
        if (k == 0) dr->ctx_token(m, token);
        else dr->ctx_draft(m, dh.ids + k - 1);
        if (serial) dr->head_input(m, k), head1(k, c.vocab);
        CK(cudaMemcpyAsync(dh.ctxs + (size_t)k * R, dr->ctx_dev(), R * 4, cudaMemcpyDeviceToDevice, m->st));
        const float *bias = dr->bias(m);
        stbl_argmax_add(dh.ids + k, m->logits + (size_t)k * c.vocab, bias, c.vocab, dh.pv, dh.pi, m->st);
        if (m->draft_alt) {  // the runner-up of row k + bias, on the host
            const std::vector<float> row = to_host(m, m->logits + (size_t)k * c.vocab, c.vocab), b = to_host(m, bias, c.vocab);
            int b1 = 0, b2 = -1;
            for (int v = 1; v < c.vocab; v++) {
                const float x = row[v] + b[v];
                if (x > row[b1] + b[b1]) b2 = b1, b1 = v;
                else if (b2 < 0 || x > row[b2] + b[b2]) b2 = v;
            }
            m->alt[k] = b2;
        }
        if (m->draft_topk) {  // STBL_DRAFT_TOPK: the top candidates of row k with and without the bias, on the host
            const std::vector<float> row = to_host(m, m->logits + (size_t)k * c.vocab, c.vocab), b = to_host(m, bias, c.vocab);
            std::vector<float> rb(c.vocab);
            for (int v = 0; v < c.vocab; v++) rb[v] = row[v] + b[v];
            if (k == 0) {
                const int head[2] = {m->pos, token};
                fwrite(head, 4, 2, m->draft_topk);
            }
            for (int t = 0; t < 2; t++) {
                const std::vector<float> &x = t ? row : rb;
                const int K = t ? 64 : 16;
                std::vector<int> ix(c.vocab);
                for (int v = 0; v < c.vocab; v++) ix[v] = v;
                std::partial_sort(ix.begin(), ix.begin() + K, ix.end(), [&](int p, int q) { return x[p] > x[q]; });
                std::vector<float> val(K);
                for (int j = 0; j < K; j++) val[j] = x[ix[j]];
                fwrite(ix.data(), 4, K, m->draft_topk);
                fwrite(val.data(), 4, K, m->draft_topk);
            }
        }
    }
    std::vector<int> id(n);
    CK(cudaMemcpyAsync(id.data(), dh.ids, n * sizeof(int), cudaMemcpyDeviceToHost, m->st));
    const std::vector<float> emb = to_host(m, dh.ctxs, n * R);  // completes the copy above too
    for (int k = 0; k < n; k++) ids[k] = id[k], conf[k] = confidence(k, emb.data() + (size_t)k * R);
    trace_ev(m, 'e', 0, 0);
    return n;
}

// What the rule learns within a request: the draft prices (dc_b, dc_hm, dc_m, rt_tok, rt_sec) and the drafter's online calibration
// (Drafter::rule_words). stbl_reset (a new request) puts them back to the load's priors, hard constraint 6; a saved state carries
// them (core/state.cu), so that a conversation loaded again goes on with what it had learned. STBL_DRAFT_CAL's fit
// (core/draft_cal.h) comes after the drafter's words.
constexpr size_t kRuleCore = 5;
void rule_reset(stbl_model *m) {
    m->dc_b = m->rule0[0], m->dc_hm = m->rule0[1], m->dc_m = m->rule0[2], m->rt_tok = m->rule0[3], m->rt_sec = m->rule0[4];
    if (m->drafter) m->drafter->rule_reset(m);
    if (m->dcal) {  // a new request: the drafter's curve again
        m->dcal->start(m->dcal->p1, m->dcal->p2);
        m->drafter->cal.mg_w[1] = m->dcal->w1, m->drafter->cal.mg_w[2] = m->dcal->w2;
    }
    if (m->leaf) stbl_leaf_reset(m->leaf);  // core/leaf.h: the leaf's temperature from its prior
}
// With a leaf (core/leaf.h), its fit's words follow the drafter's and STBL_DRAFT_CAL's.
static size_t rule_leaf_at(const stbl_model *m) {
    return kRuleCore + (m->drafter ? m->drafter->rule_words() : 0) + (m->dcal ? DraftCal::kWords : 0);
}
size_t rule_words(const stbl_model *m) {
    return rule_leaf_at(m) + (m->leaf ? stbl_leaf_words(m->leaf) : 0);
}
void rule_save(const stbl_model *m, double *w) {
    w[0] = m->dc_b, w[1] = m->dc_hm, w[2] = m->dc_m, w[3] = m->rt_tok, w[4] = m->rt_sec;
    if (m->drafter) m->drafter->rule_save(m, w + kRuleCore);
    if (m->dcal) m->dcal->save(w + kRuleCore + m->drafter->rule_words());
    if (m->leaf) stbl_leaf_save(m->leaf, w + rule_leaf_at(m));
}
void rule_load(stbl_model *m, const double *w) {
    m->dc_b = w[0], m->dc_hm = w[1], m->dc_m = w[2], m->rt_tok = w[3], m->rt_sec = w[4];
    if (m->drafter) m->drafter->rule_load(m, w + kRuleCore);
    if (m->dcal) {
        m->dcal->load(w + kRuleCore + m->drafter->rule_words());
        m->drafter->cal.mg_w[1] = m->dcal->w1, m->drafter->cal.mg_w[2] = m->dcal->w2;
    }
    if (m->leaf) stbl_leaf_load(m->leaf, w + rule_leaf_at(m));
}
