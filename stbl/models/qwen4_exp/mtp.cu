// Qwen3.8-Flash-Next's draft head (core/drafter.h): the MTP layer (mtp.*), after vLLM b40673cd0 models/qwen3_8_flash_next/mtp.py.
// A step on the hidden streams H [4][dim] of a position and the embedding e of the token after it (the main model's shared
// embedding; mtp_use_dedicated_embeddings false):
//   the feedback (mtp.py:351-392, b12x sequence/mtp_feedback/reference.py:94-111): t = fc_embedding((1 + w) RMSNorm(e));
//     s = fc_hidden applied to each stream of (1 + w) RMSNorm(H) (pre_fc_norm_hidden, 4 x dim weights); the layer's streams
//     X[s] = bf16(s[s] + t). The norm's variance (STBL_QW_MTP_HNORM): 1 each stream its own, as Transformers' MtpLayerHC.hnorm
//     (modeling_layers.py 344-346: group_size the hidden size), the default on both checkpoints; 0 one over all 4 x dim
//     values, as vLLM / b12x (mtp_feedback's one flattened S*H group), the qwen4_moe recipe's default (QwState::mtp_hnorm_def).
//     On the 4-bit checkpoint the per-stream norm drafts better:
//     on 48 training prompts (not the benchmark's), every draft run to 7 and verified, a_1 0.699 -> 0.759 (+0.060, standard
//     error 0.011), tokens a round 3.03 -> 3.31, the outputs token for token the same;
//   one decoder layer without a previous block (model.py:249-300 with prev_block_output None): the attention side's Gated
//     Residual mix (no write-back before it), QSA with its own indexer, the write-back fused with the MoE side's norm, its mix,
//     the MoE (512 routed experts of their own, top 10, the shared expert and its gate);
//   the MTP's final mixer (mtp.py:433-438): the write-back fused with the mixer's norm gives the next step's streams, its mix
//     the output head's input (no final norm; the output head is the core's draft head).
// H is the main model's streams after its last write-back, before its final mixer (QwState::hfin4; model.py:526-536) for the
// first step, the previous step's streams after (speculator.py:515-542, 709-735: the feedback hidden state is multi_hidden).
// The draft is serial (Drafter::serial_head): draft k's input needs draft k - 1.
// Its state: the layer's K / V, the indexer's raw keys and pooled group keys at every committed position, written from the main
// model's streams and the true next tokens only: flush writes the last forward's kept positions but the newest one (whose next
// token comes with the next forward or draft), the first draft step writes that one (the anchor). Those rows need only the
// caches (their outputs have no reader: vLLM computes them and keeps the last row's), so on the 4-bit checkpoint, whose experts
// are all resident, flush and pf_end stop after the cache writes; on the BF16 checkpoint they run the whole layer, whose expert
// lookups keep the draft experts cached (GLM-5.3-Flash's MTP measured more expert reads without them). The later draft steps
// reuse the anchor's selection (config index_share_for_mtp_iteration; vLLM nvidia/qsa.py:1629-1709, b12x attention/qsa/
// _draft_selection.py:142-170): its tokens plus the positions after the anchor up to the step's own; they write the step's K / V
// at its position (past every committed one; the next commit there rewrites it) and no indexer key.
// Drafts only steer the verification; this layer is not held to the reference bit for bit. Not a compile unit: stbl/model.cu
// includes it through prefill.cuh, after models/qwen4_exp/prefill.cu (core/parts.h STBL_PART_PREFILL).

// STBL_QW_CAL (default 1 on the 4-bit checkpoint; 0 off): the draft rule's acceptance curve fitted on the current request. The rule
// (core/spec.cu) prices draft k at P(right | the drafts before it right) = sigmoid(mg_w[0] conf + mg_w[1] + mg_w[2] margin)
// (DraftCalib; margin = top 1 - top 2 of draft k's logits). This head has no confidence output (conf 0) and no curve of its own,
// so the rule starts from DraftCalib's defaults (DeepSeek-V4.1-Flash's DSpark). Each verify forward labels its drafts: the
// accepted ones right, the first rejected one wrong (the ones after it have no label: the curve is conditional on the drafts
// before being right). The labels go into margin bins (kBinW wide, the last one open); after each forward (mg_w[1], mg_w[2]) is
// the logistic fit, by a few Newton steps from the last fit, of those bins together with the prior curve taken as kPrior drafts
// spread over the margins 0, 2, 4, 6, 8, so that it starts at the defaults (no label yet: the rule as before) and the request's
// own labels outweigh them after a few rounds (about 2 rounds of 4 drafts). Only how many drafts are verified changes; the
// tokens are the greedy ones. Nothing here comes from anything but the request itself and DraftCalib's defaults.
struct QwCal {
    static constexpr int kBins = 32;
    static constexpr double kBinW = 0.5, kPrior = 10.0;
    double right[kBins] = {}, total[kBins] = {}, msum[kBins] = {};
    double p1 = 0, p2 = 0, w1 = 0, w2 = 0;  // the prior's (DraftCalib at load) and the current fit
    uint64_t labels = 0;

    void start(double a, double b) { p1 = w1 = a, p2 = w2 = b; }
    void add(double margin, bool ok) {
        if (!(margin >= 0)) margin = 0;  // NaN too
        const int b = std::min(kBins - 1, (int)(margin / kBinW));
        right[b] += ok, total[b] += 1, msum[b] += margin, labels++;
    }
    void fit(bool halve = false) {
        for (int it = 0; it < 4; it++) {
            double g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
            auto pt = [&](double x, double y, double w) {  // y: the share right, w: the drafts
                const double p = 1 / (1 + exp(-(w1 + w2 * x))), d = w * p * (1 - p);
                g0 += w * (y - p), g1 += w * (y - p) * x, h00 += d, h01 += d * x, h11 += d * x * x;
            };
            for (int j = 0; j < 5; j++) pt(2.0 * j, 1 / (1 + exp(-(p1 + p2 * 2.0 * j))), kPrior / 5);
            for (int b = 0; b < kBins; b++)
                if (total[b] > 0) pt(msum[b] / total[b], right[b] / total[b], total[b]);
            const double det = h00 * h11 - h01 * h01;
            if (!(det > 1e-12)) return;
            if (!halve) {
                w1 += (h11 * g0 - h01 * g1) / det, w2 += (h00 * g1 - h01 * g0) / det;
                continue;
            }
            // STBL_DRAFT_FORGET: the step halved until the objective does not rise (one far label cannot run the curve off)
            const double d1 = (h11 * g0 - h01 * g1) / det, d2 = (h00 * g1 - h01 * g0) / det, l0 = loss(w1, w2);
            double t = 1;
            while (t > 1e-9 && !(loss(w1 + t * d1, w2 + t * d2) <= l0)) t *= 0.5;
            if (!(t > 1e-9)) return;
            w1 += t * d1, w2 += t * d2;
        }
    }
    // the fit's objective: the logistic loss of the prior's drafts and the bins at (a, b)
    double loss(double a, double b) const {
        auto sp = [](double z) { return z > 0 ? z + std::log1p(exp(-z)) : std::log1p(exp(z)); };
        double l = 0;
        for (int j = 0; j < 5; j++) {
            const double z = a + b * 2.0 * j;
            l += kPrior / 5 * (sp(z) - z / (1 + exp(-(p1 + p2 * 2.0 * j))));
        }
        for (int i = 0; i < kBins; i++)
            if (total[i] > 0) {
                const double z = a + b * msum[i] / total[i];
                l += total[i] * sp(z) - right[i] * z;
            }
        return l;
    }
    // STBL_DRAFT_FORGET: the request's labels keep `keep` of their weight (the prior's stays)
    void forget(double keep) {
        for (int i = 0; i < kBins; i++) right[i] *= keep, total[i] *= keep, msum[i] *= keep;
    }
};

class QwMtp final : public Drafter {
   public:
    ~QwMtp() override {  // EMBASYNC's events (stbl_close destroys the model's own)
        for (cudaEvent_t e : {ev_rows, ev_ctx, ev_id})
            if (e) cudaEventDestroy(e);
    }
    // the feedback's norms and projections, the layer's attention and indexer, the shared expert, the Gated Residual sites
    QwLinear fc_e, fc_h, q, k, v, o, idx_qk, sh_gate, sh_up, sh_down, sh_g;
    const uint16_t *n_emb = nullptr, *n_hid = nullptr, *q_norm = nullptr, *k_norm = nullptr, *idx_qn = nullptr, *idx_kn = nullptr;
    QwGr gr[2], mixer;  // attention side, MoE side; the final mixer (no inject)
    Layer moe;          // router (gate16), segment table, ExpertOp
    void *kc = nullptr, *vc = nullptr, *ik = nullptr;  // [ctx][2][256] K / V (QwRound::kv_fp8), [ctx][128] raw index keys
    float *gk = nullptr;                               // [ctx / ratio + 1][128] pooled group keys
    int group = 0, drafts = 4;
    bool kv_only = true;      // flush / pf_end rows: the caches only
    bool hnorm_each = false;  // STBL_QW_MTP_HNORM: pre_fc_norm_hidden's variance per stream (else one over the 4 streams)
    // the newest kept position's streams (carry) waiting for its next token; the last forward's first position and count
    float *carry = nullptr;
    int pend_p0 = 0, pend_n = 0, carry_pos = -1;
    bool carry_done = false;  // the first draft step wrote the carry's rows already
    std::vector<int> pend_tok;
    // a run's buffers [kMaxPos][...]
    float *emb = nullptr, *hin = nullptr, *tn = nullptr, *tp = nullptr, *sn = nullptr, *X = nullptr, *N = nullptr, *G = nullptr;
    float *lr = nullptr, *lra = nullptr, *injl = nullptr, *inj0 = nullptr, *inj1 = nullptr, *x = nullptr, *ones = nullptr;
    float *qraw = nullptr, *qz = nullptr, *kraw = nullptr, *vraw = nullptr, *qq = nullptr, *gate = nullptr, *kk = nullptr;
    float *iqk = nullptr, *iq = nullptr, *go = nullptr, *att = nullptr;
    float *sg = nullptr, *su = nullptr, *smid = nullptr, *sh = nullptr, *sgate = nullptr, *ffn = nullptr, *out = nullptr;
    // the draft context (the embedding of the token before the next draft), the previous step's streams, a zero bias
    float *prev = nullptr, *hprev = nullptr, *zero = nullptr;
    int *sel = nullptr, *nsel = nullptr;  // [kMaxPos][kQwSelCap], [kMaxPos]: row 0 the anchor's selection, extended step by step
    int anchor = -1, n0 = 0;              // the first step's position and its selection's count
    int *tail = nullptr;                  // pinned: [k] the position anchor + k, [kMaxPos + k] the count n0 + k
    uint16_t *row_d = nullptr;
    uint8_t *row_h = nullptr;
    uint64_t hits = 0, misses = 0;
    // STBL_QW_MTP_INPLACE (4-bit default 1): a draft step reads its embedding and streams where they are (prev; the carry or the
    // previous step's X), writes the output head's input straight into its row of m->xn, gives the W4A16 experts x itself
    // (their in_quant is a copy) and writes the selection's tail entries and counts once, at the first step: no device copy
    // in a step. The same values reach the same kernels.
    // STBL_QW_MTP_EMBASYNC (4-bit default 1; embedding rows read from the file): a row of pinned staging per row of a batch
    // (flush, pf_end) and one for the draft context; a staging row's reuse waits for its last upload (an event) instead of
    // the whole stream, and a drafted id's row is read at the next step's head_input (the id's copy to the host done by then:
    // the core syncs after each pick) instead of a sync in ctx_draft. The same rows reach the same kernels.
    bool inplace = false, embasync = false;
    cudaEvent_t ev_rows = nullptr, ev_ctx = nullptr, ev_id = nullptr;  // EMBASYNC: the last uploads, the drafted id's copy
    int *id_h = nullptr;                                                // EMBASYNC (pinned): the drafted id ctx_draft queued
    bool ctx_pending = false;                                           // EMBASYNC: prev waits for id_h's row
    // STBL_QW_CAL: the fit (QwCal); the draft round a verify forward checks (its first position, the steps drafted) and that
    // forward's positions (1 + the drafts verified), labelled at the next flush
    bool cal_on = false;
    bool cal_def = false, cal_said = false;  // STBL_QW_CAL unset (alloc); its line printed (flush)
    QwCal qcal;
    int lab_p0 = -1, lab_steps = 0, lab_n = 0;
    int lab_acc = -1;  // a kept leaf (qw_leaf_adopt): the drafts that forward kept (keep - 2), else -1
    void learn(stbl_model *m, int nv, int acc);
    void round_start(stbl_model *m) override;
    // the fit (QwCal) back to the prior at stbl_reset; with a state, its bins and curve (3 kBins + 5 doubles)
    void rule_reset(stbl_model *m) override;
    size_t rule_words() const override { return 3 * QwCal::kBins + 5; }
    void rule_save(const stbl_model *m, double *w) const override;
    void rule_load(stbl_model *m, const double *w) override;
    // STBL_QW_DRAFT_ROWS (default 1 on either checkpoint: qw_switch_def on the 4-bit one, qw_draft_switch on the BF16 one; 0 every row): a round's drafts scored on the first V rows of the draft output head's
    // screening copy only (core/spec.cu, m->draft_vocab), V the least multiple of rows_step above every ordinary token id the
    // request holds so far (its prompt and kept outputs, QwState::hist; ids from rows_special on, the tokenizer's added tokens,
    // left out); V reaching rows_special scores every row. rows_step: rows_special / 8 rounded up to 1,024 rows. A draft it cannot
    // reach is a rejected draft: the tokens are the greedy ones.
    bool rows_on = false;
    int rows_special = 0, rows_step = 0, rows_max = -1;
    size_t rows_seen = 0;
    void rows_update(stbl_model *m);
    // STBL_QW_DRAFT_SPECIAL (with STBL_QW_DRAFT_ROWS; on by default where that is on the 4-bit checkpoint; BF16 default 0, set 1 with ROWS on): the tokenizer's added tokens (tokenizer_config.json's
    // added_tokens_decoder: spec_n ids, ascending, on the device) scored for every draft of a round limited to V rows, merged into its
    // pick (kernels_vspec.cu) at ctx_draft, before its embedding and before the core reads the pick back. The last draft step of a
    // round (no ctx_draft after it) keeps the V rows' pick.
    int spec_n = 0, *spec_ids = nullptr;
    float *spec_v = nullptr;

    enum class Run : uint8_t { kCaches, kCommit, kDraft };

    const char *name() const override { return "mtp"; }
    int block() const override { return drafts; }
    int ctx_dim() const override { return 0; }
    const float *ctx_dev() const override { return prev; }
    bool serial_head() const override { return true; }
    std::vector<ExpertGroup> groups(const stbl_model *m) const override { return {{&moe.xs, m->c.experts, false}}; }
    void state(stbl_model *m, StateList &s) const override {
        const QwState &y = *qw_of(m);
        const QwCfg &h = y.c;
        const int L = m->c.layers;
        const size_t kv = (size_t)h.kv_heads * h.hd * (y.round->kv_fp8 ? 1 : 2) / 4, ikr = (size_t)h.idx_dim * (y.round->idx_key ? 1 : 2) / 4;
        s.e.push_back({StateKind::kAppend, L, (float *)kc, kv, m->ctx});
        s.e.push_back({StateKind::kAppend, L, (float *)vc, kv, m->ctx});
        s.e.push_back({StateKind::kAppend, L, (float *)ik, ikr, m->ctx});
        s.e.push_back({StateKind::kAppend, L, gk, (size_t)h.idx_dim, m->ctx / h.idx_ratio + 1, h.idx_ratio});
    }

    // slot (EMBASYNC's staging row): 0 .. kMaxPos - 1 a batch's rows in order (the first waits for the last batch's uploads),
    // kMaxPos the draft context's
    void embed_host(stbl_model *m, int token, float *dst, int slot) {
        const int dim = m->c.dim;
        if (m->emb.fd[0] < 0) return stbl_embed(dst, m->embed, token, dim, 1, m->st);
        uint8_t *h = row_h;
        if (!embasync) {
            CK(cudaStreamSynchronize(m->st));  // the pinned row is reused
        } else {
            h = row_h + (size_t)slot * dim * 2;
            if (slot == kMaxPos) CK(cudaEventSynchronize(ev_ctx));
            else if (slot == 0) CK(cudaEventSynchronize(ev_rows));
        }
        if (!row_read(m->emb, (uint64_t)token, h)) throw std::runtime_error("embedding row read failed");
        CK(cudaMemcpyAsync(row_d, h, (size_t)dim * 2, cudaMemcpyHostToDevice, m->st));
        if (embasync) CK(cudaEventRecord(slot == kMaxPos ? ev_ctx : ev_rows, m->st));
        stbl_bf16_to_f32_async(dst, row_d, dim, m->st);
    }

    // the main model's streams stay in QwState::hfin4 until the next forward's final_hidden, after the flush that reads them
    void on_final_hidden(stbl_model *m, int n) override {
        pend_p0 = m->pos, pend_n = n, pend_tok = qw_of(m)->tokens;
        const int nc = n - (qw_of(m)->lf_col >= 0);  // a leaf (core/leaf.h) is not one of the drafts verified
        lab_n = lab_steps > 0 && m->pos == lab_p0 ? nc : 0, lab_steps = 0, lab_acc = -1;  // STBL_QW_CAL: the forward right after a draft round
    }
    void flush(stbl_model *m) override;
    void sync(stbl_model *m) override {
        pend_n = 0, carry_pos = -1, anchor = -1, carry_done = false, ctx_pending = false;
        lab_steps = lab_n = 0;
    }
    int unwritten() const override { return carry_done ? -1 : carry_pos; }  // the carry's: written once its next token is known
    void pf_end(stbl_model *m, PfState &p, int n) override;
    void blocks(stbl_model *m, int token, int n, int shift) override {
        if (shift || n < 1 || n > drafts) throw std::runtime_error("mtp: drafts come one at a time from the newest kept position");
        if (carry_pos < 0 || carry_pos != m->pos - 1) throw std::runtime_error("mtp: no streams of the newest position");
    }
    void features(stbl_model *m, int n) override { CK(cudaStreamSynchronize(m->st)); }
    // STBL_QW_NG_EARLY: the round's first token and each drafted id, as the host gets them, start the next forward's n-gram rows
    void ctx_token(stbl_model *m, int token) override {
        ctx_pending = false;
        if (qw_of(m)->ng_early) qw_ng_early(m, token, true);
        embed_host(m, token, prev, kMaxPos);
    }
    void ctx_draft(stbl_model *m, const int *dev_id) override {
        if (spec_n && m->round_open && m->draft_vocab > 0 && m->dh.head6) {  // STBL_QW_DRAFT_SPECIAL: a rule round's draft on V rows
            const ptrdiff_t k = dev_id - m->dh.ids;
            stbl_qw_dspec(m->dh.ids + k, m->dh.top2 + 2 * k, m->dh.head6, m->xq + k * m->c.dim, spec_ids, spec_n, m->c.vocab, m->c.dim,
                          spec_v, m->st);
        }
        if (m->emb.fd[0] < 0) return stbl_embed_dev(prev, m->embed, dev_id, m->c.dim, m->st);
        if (embasync) {  // its row at the next head_input (ctx_dim 0: nothing reads prev before that)
            CK(cudaMemcpyAsync(id_h, dev_id, sizeof(int), cudaMemcpyDeviceToHost, m->st));
            CK(cudaEventRecord(ev_id, m->st));
            ctx_pending = true;
            return;
        }
        int id;
        CK(cudaMemcpyAsync(&id, dev_id, sizeof id, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        if (qw_of(m)->ng_early) qw_ng_early(m, id, false);
        embed_host(m, id, prev, kMaxPos);
    }
    const float *bias(stbl_model *m) override { return zero; }
    float confidence(int k, const float *ctx) const override { return 0.f; }
    void head_input(stbl_model *m, int k) override;
    void lookups(const stbl_model *m, uint64_t *h, uint64_t *mi) const override { *h = hits, *mi = misses; }

    // A Gated Residual site's mix on the grouped norm N: the low-rank gate, the inject projection (inj non-null), x and inj.
    void mix(stbl_model *m, const QwGr &r, float *xo, float *inj, int n);
    // The layer on n rows at positions p0 ..: embeddings in emb, streams in hin. kCaches: up to the cache writes (K / V, the
    // indexer's raw keys and the pools they complete); kCommit: those and the whole layer (the indexer's selection per row);
    // kDraft (a later draft step, n 1): the step's K / V, the anchor's selection extended (head_input), the whole layer.
    // Streams out into X, the output head's input into out. In place of emb, hin, out and nsel (non-null): e_in, h_in
    // (may be X itself: read before X is written), head_out and ns (row 0's count).
    void layer(stbl_model *m, int n, int p0, Run r, const float *e_in = nullptr, const float *h_in = nullptr, float *head_out = nullptr,
               const int *ns = nullptr);
    // The routed experts of the layer's group on x [n][dim], the shared expert's gated output `shared` added, into o.
    void experts(stbl_model *m, const float *xin, const float *shared, float *o, int n);
    Run rows_run() const { return kv_only ? Run::kCaches : Run::kCommit; }
    void alloc(stbl_model *m);
};

void QwMtp::mix(stbl_model *m, const QwGr &r, float *xo, float *inj, int n) {
    const QwState &s = *qw_of(m);
    const size_t H = (size_t)m->c.hc * m->c.dim;
    qw_lin(m, r.down, lr, N, H, n, QwRole::kDecode);
    stbl_qw_hc_lowrank_act(lra, lr, n, s.c.hc_lowrank, s.round->gr_mix, m->st);
    qw_lin(m, r.up, G, lra, s.c.hc_lowrank, n, QwRole::kDecode);
    if (inj) qw_lin(m, r.inject, injl, N, H, n, QwRole::kDecode);
    stbl_qw_hc_mix(xo, inj, N, G, inj ? injl : nullptr, n, (int)m->c.dim, s.round->gr_mix, m->st);
}

void QwMtp::layer(stbl_model *m, int n, int p0, Run r, const float *e_in, const float *h_in, float *head_out, const int *ns) {
    const QwState &s = *qw_of(m);
    if (!e_in) e_in = emb;
    if (!h_in) h_in = hin;
    if (!head_out) head_out = out;
    if (!ns) ns = nsel;
    const QwCfg &h = s.c;
    const QwRound &R = *s.round;
    const size_t D = m->c.dim, H = (size_t)m->c.hc * D, A = (size_t)h.heads * h.hd;
    const QwRole dec = QwRole::kDecode;
    // the feedback: X[s] = bf16(fc_hidden(norm(H))[s] + fc_embedding(norm(e))), the add as a write-back with coefficients 1
    stbl_qw_rms1p(tn, e_in, n_emb, n, (int)D, R.rms, m->st);
    qw_lin(m, fc_e, tp, tn, D, n, dec);
    if (hnorm_each) stbl_qw_hc_norm(sn, h_in, n_hid, n, (int)D, R.rms, m->st);
    else stbl_qw_rms1p(sn, h_in, n_hid, n, (int)H, R.rms, m->st);
    qw_lin(m, fc_h, X, sn, D, n * m->c.hc, dec);
    stbl_qw_hc_combine(X, X, tp, ones, n, (int)D, kQwWbHfTwo, m->st);
    // the attention side
    stbl_qw_hc_norm(N, X, gr[0].norm, n, (int)D, R.rms, m->st);
    mix(m, gr[0], x, inj0, n);
    const bool query = r != Run::kCaches;
    if (query) qw_lin(m, q, qraw, x, D, n, dec);
    qw_lin(m, k, kraw, x, D, n, dec);
    qw_lin(m, v, vraw, x, D, n, dec);
    const float *cs = qw_cs(s, p0 / h.idx_ratio * h.idx_ratio, p0 + n, m->st);  // the sequence's RoPE rows (layer.cu)
    stbl_qw_qk_post(qq, gate, kk, query ? qraw : qz, kraw, q_norm, k_norm, cs, p0, n, h.heads, R.rope, m->st);
    stbl_qw_kv_write(kc, vc, kk, vraw, p0, n, R.kv_fp8, R.kv_fp8, m->st);
    if (r != Run::kDraft) {  // true tokens only: the indexer's raw keys and the groups these positions complete
        qw_lin(m, idx_qk, iqk, x, D, n, dec);
        stbl_qw_idx_post(iq, ik, iqk, idx_qn, cs, p0, n, R.idx_key, m->st);
        const int g0 = p0 / h.idx_ratio, count = (p0 + n) / h.idx_ratio - g0;
        if (count > 0) stbl_qw_idx_pool(gk + (size_t)g0 * h.idx_dim, ik, idx_kn, cs, g0, count, R.idx_key, m->st);
    }
    if (r == Run::kCaches) return;
    if (r == Run::kCommit)
        stbl_qw_idx_select(sel, nsel, s.score, s.gcap, iq, gk, p0, n, kQwSelCap, (s.qsa_split ? 1 : 0) | (s.qsa_idx ? 2 : 0), m->st);
    stbl_qw_qsa_attn(go, qq, gate, kc, vc, sel, ns, p0, n, h.heads, R.kv_fp8, R.rope, s.qsa_split ? 64 : 0,
                     s.qsa_split == 2 ? h.heads / h.kv_heads : 1, s.qsa_ws, m->st);  // one row: 64
    qw_lin(m, o, att, go, A, n, dec);
    // the MoE side
    stbl_qw_hc_combine_norm(X, N, X, att, inj0, gr[1].norm, n, (int)D, R.gr_wb, s.fma_cnorm(), m->st);
    mix(m, gr[1], x, inj1, n);
    qw_lin(m, sh_gate, sg, x, D, n, dec);
    qw_lin(m, sh_up, su, x, D, n, dec);
    stbl_qw_shared_act(smid, sg, su, n, h.shared_inter, R.shared_act, m->st);
    qw_lin(m, sh_down, sh, smid, h.shared_inter, n, dec);
    qw_lin(m, sh_g, sgate, x, D, n, dec);
    stbl_qw_shared_gate(sh, sh, sgate, n, (int)D, R.shared_gate, m->st);
    experts(m, x, sh, ffn, n);
    // the final mixer: the next step's streams in X, the output head's input
    stbl_qw_hc_combine_norm(X, N, X, ffn, inj1, mixer.norm, n, (int)D, R.gr_wb, s.fma_cnorm(), m->st);
    mix(m, mixer, head_out, nullptr, n);
}

// core/draft_moe.cu group_moe for two-matrix experts (gate and up merged in matrix 0, act2; core/moe_sched.cu run_set): the
// group's routed experts looked up, read when missing and computed as moe() computes a layer's, the main model's hit and miss
// counts left as they were.
void QwMtp::experts(stbl_model *m, const float *xin, const float *shared, float *o, int n) {
    const Cfg &c = m->c;
    const int g = group, E = m->xg[g].experts, K = c.topk, XW = c.xw;
    const size_t GI = 2 * (size_t)c.inter;
    const Layer &l = moe;
    const ExpertOp &xo = *l.xop;
    if (XW != c.dim || xo.matrices != 2 || xo.at != WeightAt::kOnOutput) throw std::runtime_error("mtp: the experts' form is not the main layers'");
    router_gemv(l, m->router, xin, E, c.dim, n, m->st);
    route_scores(c.router, m->router, n * E, m->st);
    const std::vector<float> sc = to_host(m, m->router, n * E);  // syncs: no queued kernel still reads a slot a miss evicts
    const bool direct = inplace && xo.in_quant == qw_nvfp4_in;  // INPLACE: the experts read x itself (in_quant would copy it)
    if (!direct) xo.in_quant(m->moe_xq, xin, n * XW, m->st);
    const float *xq = direct ? xin : m->moe_xq;
    std::vector<std::vector<int>> order(n);
    std::vector<float> sum(n, 0.f), wk((size_t)n * K);
    for (int j = 0; j < n; j++) {
        order[j] = route_topk(c.router, sc.data() + (size_t)j * E, l.bias_h, E, K);
        sum[j] = route_sum(c.router, sc.data() + (size_t)j * E, order[j].data(), K);
        for (int i = 0; i < K; i++) wk[(size_t)j * K + i] = route_weight(c.router, sc[(size_t)j * E + order[j][i]], sum[j]);
    }
    std::vector<int> us;
    for (int j = 0; j < n; j++)
        for (int e : order[j])
            if (std::find(us.begin(), us.end(), e) == us.end()) us.push_back(e);
    std::vector<const uint8_t *> ew(us.size());
    m->ds_tick++;  // a new call: to_host synced the stream, so the slots the calls before read may be evicted again
    const uint64_t h0 = m->ec.hits, m0 = m->ec.misses;
    for (int e : us) {  // touched first so that a miss cannot evict one of them; use counts as moe() keeps them
        auto it = m->ec.where.find((uint64_t)g << 32 | (uint32_t)e);
        if (it != m->ec.where.end()) m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
        if (m->evs && it != m->ec.where.end()) evs_front(m, it->first, it->second.first);
        if (it != m->ec.where.end()) m->ds_use[it->second.first] = m->ds_tick;  // read by this call: take_slot skips it
        if (m->ev_tail > 0) m->ev_freq[(size_t)g * c.experts + e] += exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
    }
    std::vector<Piece> ps;
    std::vector<std::shared_ptr<PfJob>> pending(us.size());
    for (size_t u = 0; u < us.size(); u++) expert(m, g, us[u], ps, &ew[u], &pending[u]);
    read_pieces(m, ps);
    for (auto &jb : pending) {
        if (!jb) continue;
        while (jb->state.load() == 1) std::this_thread::yield();
        if (jb->state.load() == 4) read_pieces(m, jb->ps);
    }
    hits += m->ec.hits - h0, misses += m->ec.misses - m0;
    m->ec.hits = h0, m->ec.misses = m0;
    const uint64_t down = l.xs.mat_at[1];
    for (size_t u0 = 0; u0 < us.size(); u0 += kMxBatch / 2) {
        const int ne = (int)std::min<size_t>(kMxBatch / 2, us.size() - u0);
        std::vector<const void *> w(ne), wd(ne);
        std::vector<int> nc(ne);
        std::vector<const float *> xs(ne * 8), xd(ne * 8);
        std::vector<float *> y(ne * 8), yd(ne * 8);
        int q = 0;
        for (int gg = 0; gg < ne; gg++) {
            const uint8_t *we = ew[u0 + gg];
            w[gg] = we, wd[gg] = we + down;
            int col = 0;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < K; i++) {
                    if (order[j][i] != us[u0 + gg]) continue;
                    xs[gg * 8 + col] = xq + (size_t)j * XW, y[gg * 8 + col] = m->moe_g + (size_t)q * GI;
                    xd[gg * 8 + col] = m->moe_mid + (size_t)q * c.inter, yd[gg * 8 + col] = m->moe_eo + ((size_t)j * K + i) * XW;
                    col++, q++;
                }
            nc[gg] = col;
        }
        xo.gemv(m, w, nc.data(), xs.data(), y.data(), ne, (int)GI, XW);
        for (int q0 = 0; q0 < q; q0 += kMxBatch)
            xo.act2(m->moe_mid + (size_t)q0 * c.inter, m->moe_g + (size_t)q0 * GI, nullptr, std::min<int>(kMxBatch, q - q0),
                    c.swiglu_limit, c.inter, false, m->st);
        xo.mid_quant(m->moe_mid, q * c.inter, m->st);
        xo.gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, XW, c.inter);
    }
    std::vector<int> ids;
    if (xo.sum_ids)
        for (const std::vector<int> &r : order) ids.insert(ids.end(), r.begin(), r.end());
    op_sum(xo, o, m->moe_eo, nullptr, shared, wk.data(), ids.empty() ? nullptr : ids.data(), n, K, XW, m->st);
}

// The last forward's kept positions (after its rollback: m->batch_n of them) into the caches: the carry with the forward's first
// token, then every kept position but the newest with the token after it; the newest becomes the carry.
void QwMtp::rows_update(stbl_model *m) {
    const std::vector<int64_t> &h = qw_of(m)->hist;
    if (h.size() < rows_seen) rows_seen = 0, rows_max = -1;  // cut back (a reset, a rollback below the last look, a state load)
    for (; rows_seen < h.size(); rows_seen++)
        if (h[rows_seen] >= 0 && h[rows_seen] < rows_special) rows_max = std::max(rows_max, (int)h[rows_seen]);
    const int v = (rows_max / rows_step + 1) * rows_step;
    m->draft_vocab = v >= rows_special ? 0 : v;
}

void QwMtp::flush(stbl_model *m) {
    if (cal_on && !cal_said) {  // STBL_QW_CAL (alloc), once the core's fit is made or not (m->dcal): one fit writes the curve
        cal_said = true;
        if (m->dcal) {
            cal_on = false;
            fprintf(stderr, "stbl: STBL_QW_CAL: 0 (STBL_DRAFT_CAL is set: the core's fit, core/draft_cal.h, is the rule's curve)\n");
        } else if (cal_def) {
            fprintf(stderr, "stbl: STBL_QW_CAL: 1 (qwen4_exp's recipe default on the 4-bit checkpoint, not set: the rule's acceptance "
                            "curve fitted on the request's own verified drafts; a value set is used as is)\n");
        }
    }
    if (rows_on) rows_update(m);
    if (!pend_n) return;
    const size_t D = m->c.dim, H = (size_t)m->c.hc * D;
    const int keep = std::min(pend_n, m->batch_n);
    pend_n = 0;
    if (lab_n > 1 && cal_on) learn(m, lab_n - 1, lab_acc >= 0 ? lab_acc : keep - 1);  // STBL_QW_CAL: the drafts that forward verified, kept or not
    lab_n = 0, lab_acc = -1;
    if (keep <= 0) return;
    const float *hf = qw_of(m)->hfin4;
    int rows = 0, p0 = -1;
    if (carry_pos >= 0 && carry_pos == pend_p0 - 1 && !carry_done) {
        embed_host(m, pend_tok[0], emb, 0);
        CK(cudaMemcpyAsync(hin, carry, H * 4, cudaMemcpyDeviceToDevice, m->st));
        rows = 1, p0 = carry_pos;
    }
    for (int j = 0; j + 1 < keep; j++) {
        if (p0 < 0) p0 = pend_p0 + j;
        embed_host(m, pend_tok[j + 1], emb + (size_t)rows * D, rows);
        CK(cudaMemcpyAsync(hin + (size_t)rows * H, hf + (size_t)j * H, H * 4, cudaMemcpyDeviceToDevice, m->st));
        rows++;
    }
    if (rows) layer(m, rows, p0, rows_run());
    CK(cudaMemcpyAsync(carry, hf + (size_t)(keep - 1) * H, H * 4, cudaMemcpyDeviceToDevice, m->st));
    carry_pos = pend_p0 + keep - 1, carry_done = false;
}

// STBL_QW_CAL: a verify forward's nv drafts, acc of them kept (the bench and run.py verify the drafts the rule gave, in order):
// their margins from the draft head's top two (DraftHead::top2, still the round's: nothing writes it between the round and this
// flush), the labels, the fit into the rule's curve.
void QwMtp::learn(stbl_model *m, int nv, int acc) {
    nv = std::min(nv, kMaxPos - 1), acc = std::max(0, std::min(acc, nv));
    float t2[2 * kMaxPos];
    CK(cudaMemcpyAsync(t2, m->dh.top2, 2 * nv * sizeof(float), cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    for (int k = 0; k < acc; k++) qcal.add(t2[2 * k] - t2[2 * k + 1], true);
    if (acc < nv) qcal.add(t2[2 * acc] - t2[2 * acc + 1], false);
    qcal.fit(m->draft_forget);
    cal.mg_w[1] = qcal.w1, cal.mg_w[2] = qcal.w2;
}

// STBL_DRAFT_FORGET (core/spec.cu, every rule round before the rule reads the curve): the request's labels keep 0.9 of their
// weight a round, the weight the core's draft prices keep; without new labels the curve goes back toward the prior.
void QwMtp::round_start(stbl_model *m) {
    if (!cal_on) return;
    qcal.forget(0.9);
    qcal.fit(true);
    cal.mg_w[1] = qcal.w1, cal.mg_w[2] = qcal.w2;
}

// A new request (stbl_reset): the fit from its prior (the curve the load started with, STBL_QW_CAL_PRIOR or DraftCalib's).
void QwMtp::rule_reset(stbl_model *m) {
    const double a = qcal.p1, b = qcal.p2;
    qcal = QwCal();
    qcal.start(a, b);
    cal.mg_w[1] = a, cal.mg_w[2] = b;
}

// A saved state's words: right, total, msum [kBins] each, then p1, p2, w1, w2 and the label count.
void QwMtp::rule_save(const stbl_model *m, double *w) const {
    const int B = QwCal::kBins;
    std::copy(qcal.right, qcal.right + B, w), std::copy(qcal.total, qcal.total + B, w + B), std::copy(qcal.msum, qcal.msum + B, w + 2 * B);
    w[3 * B] = qcal.p1, w[3 * B + 1] = qcal.p2, w[3 * B + 2] = qcal.w1, w[3 * B + 3] = qcal.w2, w[3 * B + 4] = (double)qcal.labels;
}
void QwMtp::rule_load(stbl_model *m, const double *w) {
    const int B = QwCal::kBins;
    std::copy(w, w + B, qcal.right), std::copy(w + B, w + 2 * B, qcal.total), std::copy(w + 2 * B, w + 3 * B, qcal.msum);
    qcal.p1 = w[3 * B], qcal.p2 = w[3 * B + 1], qcal.w1 = w[3 * B + 2], qcal.w2 = w[3 * B + 3], qcal.labels = (uint64_t)w[3 * B + 4];
    cal.mg_w[1] = qcal.w1, cal.mg_w[2] = qcal.w2;
}

// After a layer-wise prefill (m->pos at its first position): the carry and the pass's positions but its last into the caches,
// kMaxPos rows a run, from the pass's streams after the last write-back (QwPf::X, which pf_final reads too); the last the carry.
void QwMtp::pf_end(stbl_model *m, PfState &p, int n) {
    const QwState &s = *qw_of(m);
    const size_t D = m->c.dim, H = (size_t)m->c.hc * D;
    const std::vector<int> &tok = s.pf.tokens;
    const int P0 = m->pos;
    int rows = 0, p0 = -1;
    auto run = [&] {
        if (rows) layer(m, rows, p0, rows_run());
        rows = 0, p0 = -1;
    };
    if (carry_pos >= 0 && carry_pos == P0 - 1 && !carry_done) {
        embed_host(m, tok[0], emb, 0);
        CK(cudaMemcpyAsync(hin, carry, H * 4, cudaMemcpyDeviceToDevice, m->st));
        rows = 1, p0 = carry_pos;
    }
    for (int j = 0; j + 1 < n; j++) {
        if (p0 < 0) p0 = P0 + j;
        CK(cudaMemcpyAsync(hin + (size_t)rows * H, s.pf.X + (size_t)j * H, H * 4, cudaMemcpyDeviceToDevice, m->st));
        embed_host(m, tok[j + 1], emb + (size_t)rows * D, rows);
        if (++rows == kMaxPos) run();
    }
    run();
    CK(cudaMemcpyAsync(carry, s.pf.X + (size_t)(n - 1) * H, H * 4, cudaMemcpyDeviceToDevice, m->st));
    carry_pos = P0 + n - 1, pend_n = 0, carry_done = false;
}

// Draft k's output-head input into row k of xn: k 0 the carry's position with the context token (its rows written, the indexer's
// selection recorded), k > 0 the next position from the previous step's streams and the previous draft, attending to the anchor's
// selection and the positions after it up to its own (the count follows stbl_qw_idx_select's rule, so no read-back).
void QwMtp::head_input(stbl_model *m, int k) {
    const QwCfg &h = qw_of(m)->c;
    const size_t D = m->c.dim, H = (size_t)m->c.hc * D;
    const int p = carry_pos + k;
    if (k == 0) lab_p0 = m->pos;  // STBL_QW_CAL: the verify forward that follows starts there
    lab_steps = k + 1;
    if (k == 0 && qw_of(m)->head_pipe && m->dh.q4)  // STBL_QW_HEAD_PIPE: the core's screening of this copy taken by kernels_q4pipe.cu
        stbl_qw_q4_open(m->dh.q4, m->dh.q4_s, m->c.vocab, m->c.dim);
    if (ctx_pending) {  // EMBASYNC: the drafted id's row (the core synced after the pick that queued its copy)
        ctx_pending = false;
        CK(cudaEventSynchronize(ev_id));
        if (qw_of(m)->ng_early) qw_ng_early(m, *id_h, false);
        embed_host(m, *id_h, prev, kMaxPos);
    }
    if (!inplace) {
        CK(cudaMemcpyAsync(emb, prev, D * 4, cudaMemcpyDeviceToDevice, m->st));
        CK(cudaMemcpyAsync(hin, k ? hprev : carry, H * 4, cudaMemcpyDeviceToDevice, m->st));
    }
    if (k == 0) {
        const int vis = p + 1, all = h.idx_budget + h.idx_ratio - 1;  // every visible token up to 2051, else 512 groups + the tail
        anchor = p;
        n0 = vis <= all ? vis : h.idx_ratio * std::min(h.idx_budget / h.idx_ratio, vis / h.idx_ratio) + vis % h.idx_ratio;
        for (int i = 1; i < kMaxPos; i++) tail[i] = p + i, tail[kMaxPos + i] = n0 + i;  // the last round's copies have run (it synced)
    } else {
        if (anchor != carry_pos) throw std::runtime_error("mtp: a draft step without the first step's selection");
        if (!inplace) {
            CK(cudaMemcpyAsync(sel + n0 + k - 1, tail + k, sizeof(int), cudaMemcpyHostToDevice, m->st));
            CK(cudaMemcpyAsync(nsel, tail + kMaxPos + k, sizeof(int), cudaMemcpyHostToDevice, m->st));
        }
    }
    if (!inplace) {
        layer(m, 1, p, k ? Run::kDraft : Run::kCommit);
        if (k == 0) carry_done = true;
        CK(cudaMemcpyAsync(hprev, X, H * 4, cudaMemcpyDeviceToDevice, m->st));
        CK(cudaMemcpyAsync(m->xn + (size_t)k * D, out, D * 4, cudaMemcpyDeviceToDevice, m->st));
        return;
    }
    // INPLACE: step k attends to row 0's selection with count nsel[k]; the first step (after its selection is written)
    // appends every later step's position to row 0 and their counts to nsel[1 ..] (drafts <= the block, so they fit)
    layer(m, 1, p, k ? Run::kDraft : Run::kCommit, prev, k ? X : carry, m->xn + (size_t)k * D, nsel + k);
    if (k == 0) {
        carry_done = true;
        if (drafts > 1) {
            CK(cudaMemcpyAsync(sel + n0, tail + 1, (drafts - 1) * sizeof(int), cudaMemcpyHostToDevice, m->st));
            CK(cudaMemcpyAsync(nsel + 1, tail + kMaxPos + 1, (drafts - 1) * sizeof(int), cudaMemcpyHostToDevice, m->st));
        }
    }
}

// The caches, the run buffers and the draft count (after the weights; the kind decides what flush and pf_end run).
void QwMtp::alloc(stbl_model *m) {
    const Cfg &c = m->c;
    const QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const int D = c.dim, H = c.hc * D, L = h.hc_lowrank, A = h.heads * h.hd, KV = h.kv_heads * h.hd, I = h.shared_inter;
    kv_only = s.kind == QwKind::kNvfp4;
    // STBL_QW_MTP_HNORM: "1" per stream, "0" one group; unset or empty, QwState::mtp_hnorm_def (BF16: the recipe's, Transformers' 1
    // but qwen4_moe's 0; 4-bit: 1, the head's note); one line either way
    const char *hv = getenv("STBL_QW_MTP_HNORM");
    const bool hset = hv && hv[0];
    if (hset && strcmp(hv, "0") && strcmp(hv, "1"))
        throw std::runtime_error(std::string("qwen4_exp: STBL_QW_MTP_HNORM=") + hv + " is not a value it takes (0 or 1; unset or empty: " +
                                 (s.mtp_hnorm_def ? "1" : "0") + ")");
    hnorm_each = hset ? hv[0] == '1' : s.mtp_hnorm_def != 0;
    fprintf(stderr, "stbl: qwen4_exp: STBL_QW_MTP_HNORM: %d, the draft head's pre_fc_norm_hidden %s (%s)\n", hnorm_each ? 1 : 0,
            hnorm_each ? "normalizes each stream on its own (Transformers MtpLayerHC.hnorm)" : "normalizes the 4 streams as one group (vLLM / b12x)",
            hset                          ? "set"
            : s.kind == QwKind::kNvfp4    ? "the 4-bit checkpoint's default, not set"
            : s.mtp_hnorm_def             ? "the BF16 checkpoint's default, not set"
                                          : "the recipe's default on the BF16 checkpoint, not set");
    // the caches
    const size_t kvb = (size_t)KV * (s.round->kv_fp8 ? 1 : 2), ikb = (size_t)h.idx_dim * (s.round->idx_key ? 1 : 2);
    kc = dalloc(((size_t)m->ctx * kvb + 3) / 4), vc = dalloc(((size_t)m->ctx * kvb + 3) / 4);
    ik = dalloc(((size_t)m->ctx * ikb + 3) / 4);
    gk = dalloc(((size_t)m->ctx / h.idx_ratio + 1) * h.idx_dim);
    // drafts: at most a verify forward's positions less the token (kMaxPos - 1) and what the selection's row holds past the
    // anchor's own (idx_budget + idx_ratio - 1 = 2051); by default that most on the 4-bit checkpoint (the rule verifies as many of
    // them as pay, round by round), 7 on the BF16 one (vLLM's num_speculative_tokens is 4); STBL_MTP_DRAFTS within 1 .. cap as set
    const int cap = std::min(kMaxPos - 1, kQwSelCap - (h.idx_budget + h.idx_ratio - 1) + 1);
    if (const char *e = getenv("STBL_MTP_DRAFTS"); e && e[0]) {
        drafts = atoi(e);
    } else if (s.kind == QwKind::kNvfp4) {
        drafts = cap;
        fprintf(stderr, "stbl: STBL_MTP_DRAFTS: %d (qwen4_exp's recipe default on the 4-bit checkpoint, not set: the most a verify "
                "forward and the selection's row hold; a value set is used as is)\n", cap);
    } else if (s.kind == QwKind::kBf16) {
        drafts = 7;
    }
    drafts = std::max(1, std::min(cap, drafts));
    if (const char *de = getenv("STBL_MTP_DRAFTS"); de && de[0] && s.kind == QwKind::kBf16)
        fprintf(stderr, "stbl: qwen4_exp: STBL_MTP_DRAFTS: %d (set %s; at most %d: a verify forward's positions and the selection's row)\n",
                drafts, de, cap);
    else if (s.kind == QwKind::kBf16)
        fprintf(stderr, "stbl: qwen4_exp: STBL_MTP_DRAFTS: %d (the BF16 checkpoint's default 7, not set; at most %d: a verify forward's "
                        "positions and the selection's row; =4 vLLM's)\n", drafts, cap);
    // STBL_QW_CAL (QwCal): unset, on for the 4-bit checkpoint (one line), as set otherwise (refused on the BF16 one by qw_switch);
    // off where the core fits the same curve from the same labels (core/draft_cal.h, its Newton steps halved; STBL_DRAFT_CAL)
    // (m->dcal, which the core makes after this head, core/engine_load.cu: the first flush settles it and prints the line)
    if (const char *e = getenv("STBL_QW_CAL"); e && e[0]) cal_on = qw_switch(s, "STBL_QW_CAL");
    else cal_def = cal_on = s.kind == QwKind::kNvfp4;
    const size_t NP = kMaxPos;
    emb = dalloc(NP * D), hin = dalloc(NP * H), tn = dalloc(NP * D), tp = dalloc(NP * D), sn = dalloc(NP * H);
    X = dalloc(NP * H), N = dalloc(NP * H), G = dalloc(NP * H), lr = dalloc(NP * L), lra = dalloc(NP * L);
    injl = dalloc(NP * c.hc), inj0 = dalloc(NP * c.hc), inj1 = dalloc(NP * c.hc), x = dalloc(NP * D);
    qraw = dalloc(NP * 2 * A), qz = dalloc(NP * 2 * A), kraw = dalloc(NP * KV), vraw = dalloc(NP * KV);
    qq = dalloc(NP * A), gate = dalloc(NP * A), kk = dalloc(NP * KV);
    iqk = dalloc(NP * (h.idx_heads + 1) * h.idx_dim), iq = dalloc(NP * h.idx_heads * h.idx_dim);
    go = dalloc(NP * A), att = dalloc(NP * D);
    sg = dalloc(NP * I), su = dalloc(NP * I), smid = dalloc(NP * I), sh = dalloc(NP * D), sgate = dalloc(NP);
    ffn = dalloc(NP * D), out = dalloc(NP * D);
    carry = dalloc(H), prev = dalloc(D), hprev = dalloc(H), zero = dalloc(c.vocab);
    ones = dalloc(NP * c.hc);
    const std::vector<float> one(NP * c.hc, 1.f);
    CK(cudaMemcpy(ones, one.data(), one.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&sel, NP * kQwSelCap * sizeof(int)));
    CK(cudaMalloc(&nsel, NP * sizeof(int)));
    CK(cudaMallocHost(&tail, 2 * NP * sizeof(int)));
    inplace = qw_switch_def(*qw_of(m), "STBL_QW_MTP_INPLACE", 1), embasync = qw_switch_def(*qw_of(m), "STBL_QW_MTP_EMBASYNC", 1);
    row_d = (uint16_t *)dalloc(D / 2);
    CK(cudaMallocHost(&row_h, (size_t)D * 2 * (embasync ? kMaxPos + 1 : 1)));
    if (embasync) {
        CK(cudaEventCreateWithFlags(&ev_rows, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_ctx, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_id, cudaEventDisableTiming));
        CK(cudaMallocHost(&id_h, sizeof(int)));
    }
    // the conf auto rule: no confidence output and no fitted curve of its own (DraftCalib's defaults; with STBL_QW_CAL the
    // request's own fit from there); no longer block
    cal.ext = block();
    // STBL_QW_CAL_PRIOR "w1,w2" (unset: DraftCalib's): the curve's (mg_w[1], mg_w[2]) at the start, e.g. a fit on training
    // prompts by scripts' fit_accept.py (runs that verified every draft); it only changes how many drafts are verified
    if (const char *e = getenv("STBL_QW_CAL_PRIOR"); e && e[0]) {
        double w1 = NAN, w2 = NAN;
        char tail;
        if (sscanf(e, "%lf,%lf%c", &w1, &w2, &tail) != 2 || !std::isfinite(w1) || !std::isfinite(w2))
            throw std::runtime_error(std::string("qwen4_exp: STBL_QW_CAL_PRIOR=") + e + " is not two numbers w1,w2");
        cal.mg_w[1] = w1, cal.mg_w[2] = w2;
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_CAL_PRIOR: the acceptance curve starts at sigmoid(%g + %g margin)\n", w1, w2);
    }
    qcal.start(cal.mg_w[1], cal.mg_w[2]);
    // STBL_QW_DRAFT_ROWS: the tokenizer's added tokens from text_config.eos_token_id on (its <|endoftext|>, the first of them)
    // unset or empty: 1 on either checkpoint (the BF16 one prints its default line here)
    if (s.kind == QwKind::kNvfp4) {
        rows_on = qw_switch_def(s, "STBL_QW_DRAFT_ROWS", 1);
    } else {
        const char *rv = getenv("STBL_QW_DRAFT_ROWS");
        const bool rset = rv && rv[0];
        rows_on = rset ? qw_draft_switch(s, "STBL_QW_DRAFT_ROWS", s.kind == QwKind::kBf16) : s.kind == QwKind::kBf16;
        if (s.kind == QwKind::kBf16 && !rset)
            fprintf(stderr, "stbl: qwen4_exp: STBL_QW_DRAFT_ROWS: the BF16 checkpoint's default 1, not set (=0 off)\n");
    }
    if (rows_on) {
        rows_special = h.eos > 0 && h.eos < c.vocab ? h.eos : c.vocab;
        rows_step = ((rows_special + 7) / 8 + 1023) / 1024 * 1024;
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_DRAFT_ROWS: a round's drafts scored on the rows below the request's largest ordinary "
                        "token id rounded up to %d rows (ordinary: below %d; the vocabulary %d; with STBL_DS_SCREEN=0 every row)\n",
                rows_step, rows_special, c.vocab);
    }
    if (s.kind == QwKind::kNvfp4 ? qw_switch_def(s, "STBL_QW_DRAFT_SPECIAL", 1, rows_on) : qw_draft_switch(s, "STBL_QW_DRAFT_SPECIAL")) {
        if (!rows_on) throw std::runtime_error("qwen4_exp: STBL_QW_DRAFT_SPECIAL needs STBL_QW_DRAFT_ROWS (it adds rows to the first V)");
        const std::string &p0 = m->f.paths.at(0), path = p0.substr(0, p0.rfind('/') + 1) + "tokenizer_config.json";
        CkptMeta t;
        t.add_json(path, "added_tokens_decoder", "");
        std::vector<int> ids;
        for (const auto &[key, v] : t.kv) {
            const size_t dot = key.find('.');
            if (dot == std::string::npos || key.compare(dot, std::string::npos, ".content")) continue;
            char *end = nullptr;
            const long id = strtol(key.c_str(), &end, 10);
            if (end != key.c_str() + dot || id < 0 || id >= c.vocab)
                throw std::runtime_error(path + ": added token id " + key.substr(0, dot) + " outside the vocabulary");
            ids.push_back((int)id);
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        if (ids.empty()) throw std::runtime_error(path + ": no added_tokens_decoder entries (STBL_QW_DRAFT_SPECIAL)");
        spec_n = (int)ids.size();
        CK(cudaMalloc(&spec_ids, ids.size() * sizeof(int)));
        CK(cudaMemcpy(spec_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        spec_v = dalloc(ids.size());
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_DRAFT_SPECIAL: the tokenizer's %d added tokens (ids %d .. %d, tokenizer_config.json) "
                        "scored for every draft but a round's last besides its first V rows (%d rows a draft more)\n",
                spec_n, ids.front(), ids.back(), spec_n);
    }
    // a draft step's reads (load.cu qw_rule_defaults prices it): the layer's projections, the router, top k experts of the group, and
    // the draft output head's 4-bit screening copy (vocab x dim / 2)
    double b = 2.0 * c.experts * D + (double)c.topk * moe.xs.slot + (double)c.vocab * D / 2;
    for (const QwLinear *l : {&fc_e, &fc_h, &q, &k, &v, &o, &idx_qk, &sh_gate, &sh_up, &sh_down, &sh_g}) b += qw_lin_bytes(*l);
    for (const QwGr *r : {&gr[0], &gr[1], &mixer}) b += qw_lin_bytes(r->down) + qw_lin_bytes(r->up) + qw_lin_bytes(r->inject);
    qw_of(m)->mtp_step_bytes = b;
}

// The E4M3 code of x (OCP FP8 E4M3FN: bias 7, no infinities), rounded to nearest even, saturating at 448.
uint8_t qw_e4m3_rne(float x) {
    const uint8_t sign = std::signbit(x) ? 0x80 : 0;
    const double a = std::fabs((double)x);
    if (!(a > 0)) return a == 0 ? sign : 0x7f;  // NaN: the NaN code
    if (a >= 464) return sign | 0x7e;           // past 448's rounding range (448 + 16 is the tie to 512): 448
    if (a < std::ldexp(1.0, -6)) {              // subnormal: steps of 2^-9
        const int q = (int)std::nearbyint(a * 512);
        return sign | (uint8_t)(q >= 8 ? 0x08 : q);
    }
    int e = std::ilogb(a);
    int q = (int)std::nearbyint(std::ldexp(a, 3 - e));  // 8 .. 16
    if (q == 16) q = 8, e++;
    if (e > 8 || (e == 8 && q > 14)) return sign | 0x7e;
    return sign | (uint8_t)((e + 7) << 3 | (q - 8));
}

// STBL_QW_MTP_FP8 (default 0; the 4-bit checkpoint): the draft head's BF16 matrix [rows][k] as an MXFP8 copy the A16 kernels read
// (stbl_qw_mxfp8_a16: E4M3 codes [rows][k], E8M0 scales [rows][k / 32], the main layers' checkpoint layout): per 32 values along k
// the scale 2^e with the least e that brings the block's largest magnitude to 448 or under, each value rounded to nearest even.
// Made from the matrix itself at load; it only steers what is drafted (the main model's weights and the verify forward are untouched).
QwLinear qw_mtp_mxfp8(const StDir &f, const StTensor &t, int rows, int k) {
    const uint16_t *src = (const uint16_t *)f.data(t);
    std::vector<uint8_t> codes((size_t)rows * k), scales((size_t)rows * (k / 32));
    auto bf = [](uint16_t v) {
        uint32_t u = (uint32_t)v << 16;
        float x;
        memcpy(&x, &u, 4);
        return x;
    };
    for (size_t b = 0; b < scales.size(); b++) {
        const uint16_t *v = src + b * 32;
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(bf(v[i])));
        int e = 0;
        if (amax > 0 && std::isfinite(amax)) {
            e = std::ilogb(amax) - 8;
            while (std::ldexp((double)amax, -e) > 448) e++;
            while (e > -127 && std::ldexp((double)amax, -(e - 1)) <= 448) e--;
            e = std::max(-127, std::min(127, e));
        }
        scales[b] = (uint8_t)(e + 127);
        for (int i = 0; i < 32; i++) codes[b * 32 + i] = qw_e4m3_rne((float)std::ldexp((double)bf(v[i]), -e));
    }
    QwLinear l;
    l.kind = QwLinKind::kMXFP8, l.rows = rows, l.k = k, l.a16 = true;
    void *w, *s;
    CK(cudaMalloc(&w, codes.size()));
    CK(cudaMalloc(&s, scales.size()));
    CK(cudaMemcpy(w, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(s, scales.data(), scales.size(), cudaMemcpyHostToDevice));
    l.w = w, l.s = (const uint8_t *)s;
    return l;
}

std::unique_ptr<Drafter> qw_mtp_make(stbl_model *m, const CkptMeta &g, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    if (h.mtp != 1) throw std::runtime_error("qwen4_exp: one MTP layer expected");
    const bool mx8 = qw_switch(s, "STBL_QW_MTP_FP8");  // the shapes the A16 kernels take (rows % 8, k % 64); the rest stays BF16
    double mx8_bytes = 0;
    auto lin = [&](const std::string &name, int rows, int k, bool may8 = true) {  // BF16 in both checkpoints (may8: not the router)
        const StTensor &t = need(f, name + ".weight");
        if (t.type != DT_BF16 || t.dims.size() != 2 || (int)t.dims[0] != k || (int)t.dims[1] != rows)
            throw std::runtime_error(name + ": not a BF16 [" + std::to_string(rows) + "][" + std::to_string(k) + "] matrix");
        if (mx8 && may8 && rows % 8 == 0 && k % 64 == 0) {
            mx8_bytes += (double)rows * k * 2;
            return qw_mtp_mxfp8(f, t, rows, k);
        }
        QwLinear l;
        l.kind = QwLinKind::kBF16, l.w = upload(f, t), l.rows = rows, l.k = k;
        return l;
    };
    auto vec = [&](const std::string &name, size_t count) {
        const StTensor &t = need(f, name);
        if (t.type != DT_BF16 || t.nbytes != count * 2) throw std::runtime_error(name + ": not " + std::to_string(count) + " BF16 values");
        return (const uint16_t *)upload(f, t);
    };
    const int D = c.dim, H = c.hc * D, L = h.hc_lowrank, A = h.heads * h.hd, KV = h.kv_heads * h.hd, I = h.shared_inter;
    auto site = [&](QwGr &r, const std::string &b, bool inject) {
        r.norm = vec(b + "hc_norm.weight", H);
        r.down = lin(b + "input_mix_weight_down", L, H);
        r.up = lin(b + "input_mix_weight_up", H, L);
        if (inject) r.inject = lin(b + "block_inject_weight", c.hc, H);
    };
    auto d = std::make_unique<QwMtp>();
    d->group = c.layers;
    const std::string b = "mtp.", y = b + "layers.0.", a = y + "self_attn.";
    d->n_emb = vec(b + "pre_fc_norm_embedding.weight", D);
    d->n_hid = vec(b + "pre_fc_norm_hidden.weight", H);
    d->fc_e = lin(b + "fc_embedding", D, D);
    d->fc_h = lin(b + "fc_hidden", D, D);
    site(d->gr[0], y + "attn_hyper_connection.", true);
    site(d->gr[1], y + "mlp_hyper_connection.", true);
    site(d->mixer, b + "hyper_connection_mixer.", false);
    d->q = lin(a + "q_proj", 2 * A, D);
    d->k = lin(a + "k_proj", KV, D);
    d->v = lin(a + "v_proj", KV, D);
    d->o = lin(a + "o_proj", D, A);
    d->idx_qk = lin(a + "indexer.index_qk_proj", (h.idx_heads + 1) * h.idx_dim, D);
    d->q_norm = vec(a + "q_norm.weight", h.hd), d->k_norm = vec(a + "k_norm.weight", h.hd);
    d->idx_qn = vec(a + "indexer.q_layernorm.weight", h.idx_dim), d->idx_kn = vec(a + "indexer.k_layernorm.weight", h.idx_dim);
    d->sh_gate = lin(y + "mlp.shared_expert.gate_proj", I, D);
    d->sh_up = lin(y + "mlp.shared_expert.up_proj", I, D);
    d->sh_down = lin(y + "mlp.shared_expert.down_proj", D, I);
    d->sh_g = lin(y + "mlp.shared_expert_gate", 1, D);
    // the routed experts: one expert group after the main layers; the 4-bit checkpoint's are W4A16 (the input stays BF16)
    d->moe.gate16 = const_cast<void *>(lin(y + "mlp.gate", c.experts, D, false).w);  // router_gemv reads BF16
    if (mx8)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_MTP_FP8: the draft head's dense matrices of %.3f GB BF16 drafted from MXFP8 copies of "
                        "%.3f GB (the main model untouched)\n", mx8_bytes / 1e9, mx8_bytes / 2 * (1 + 1.0 / 32) / 1e9);
    d->moe.bias_h.assign(c.experts, 0.f);
    const bool q4 = s.kind == QwKind::kNvfp4;
    const uint64_t bytes = q4 ? qw_layout_nvfp4(m, y + "mlp.experts.", c.experts, true, d->moe.xs)
                              : qw_layout_bf16(m, y + "mlp.experts.", c.experts, d->moe.xs);
    d->moe.xop = q4 ? &kQwXopW4a16 : &kQwXopBf16;
    if (bytes > slot) throw std::runtime_error("mtp: experts larger than the cache slot");
    d->alloc(m);
    return d;
}

std::unique_ptr<Drafter> QwRecipe::drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) { return qw_mtp_make(m, g, slot); }

// STBL_QW_LEAF (core/leaf.h): the leaf of the forward from pos0, kept at depth dep (the core's rollback kept dep + 1 positions; the
// leaf's own rows sit where its column col's go, past the drafts'): every row of its position copied into place from there (each
// GDN layer's record and convolution input, each QSA layer's K, V and raw index key, the PLE layer's normed value, the streams the
// draft head reads), the indexer's group it completes pooled again (the next forward pools from the position after it), its token
// into the history and into the forward's tokens the draft head writes its caches from; the draft head's acceptance label counts
// the drafts before it.
void qw_leaf_adopt(void *mv, int pos0, int dep, int col, int tok) {
    stbl_model *m = (stbl_model *)mv;
    QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const int pl = pos0 + dep, pc = pos0 + col;
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, H = (size_t)m->c.hc * m->c.dim, rr = stbl_qw_gdn_rec_row(h.lv_heads);
    const size_t kv = (size_t)h.kv_heads * h.hd * (s.round->kv_fp8 ? 1 : 2) / 4, ik = (size_t)h.idx_dim * (s.round->idx_key ? 1 : 2) / 4;
    constexpr int kCap = 256;
    float *dst[kCap];
    const float *src[kCap];
    size_t len[kCap];
    int cnt = 0;
    auto add = [&](float *base, size_t row, int to, int from) {
        if (cnt == kCap) throw std::runtime_error("qwen4_exp: a kept leaf's rows outgrow their copy list");
        dst[cnt] = base + (size_t)to * row, src[cnt] = base + (size_t)from * row, len[cnt] = row, cnt++;
    };
    for (const QwLayer &W : s.layer) {
        if (W.qsa) {
            add((float *)W.kc, kv, pl, pc), add((float *)W.vc, kv, pl, pc), add((float *)W.ik, ik, pl, pc);
        } else {
            add(s.rec[m->rec_par] + (size_t)W.gidx * s.rec_layer, rr, dep, col);
            add(W.ring, QKV, pl % h.ring, pc % h.ring);
        }
        if (W.ple) add(W.ple_ring, H, pl % h.ple_ring, pc % h.ple_ring);
    }
    add(s.hfin4, H, dep, col);
    stbl_leaf_copy(m->leaf, dst, src, len, cnt, m->st);
    if ((pl + 1) % h.idx_ratio == 0)
        for (QwLayer &W : s.layer)
            if (W.qsa) {
                const int g = pl / h.idx_ratio;
                stbl_qw_idx_pool(W.gk + (size_t)g * h.idx_dim, W.ik, W.idx_kn, qw_cs(s, g * h.idx_ratio, g * h.idx_ratio + 1, m->st), g, 1,
                                 s.round->idx_key, m->st);
            }
    s.hist[pl] = tok, s.tokens[dep] = tok;
    QwMtp *d = static_cast<QwMtp *>(m->drafter.get());
    d->pend_tok[dep] = tok, d->lab_acc = dep - 1;
}
