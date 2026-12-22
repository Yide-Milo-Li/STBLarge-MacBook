// The draft head (S8 of the generic-engine migration; design 3.2): what proposes the tokens a multi-position forward
// verifies. The recipe makes it at load (Recipe::drafter; DeepSeek-V4.1: DSpark, models/deepseek_v41/dspark.cu). The core
// runs a draft round (core/spec.cu draft): the drafter's blocks leave each draft position's output-head input; the core's
// draft output head (DraftHead: FP8 / MXFP6 copies of the output head, STBL_DS_SCREEN's MXFP4 screen) scores it, the
// drafter's bias (DSpark: its markov head) is added and the argmax picks; with run.py's --conf auto rule (dynamic verification; STBL_DRAFT_LAZY)
// the core decides draft by draft how many are worth verifying, from the drafter's confidence and its calibration
// (DraftCalib) and the round's cost (STBL_CONF_DYN_VER). STBL_DRAFT_EXT's long block and STBL_DS_NOWAIT's snapshot of the
// drafter's cached experts are the core's too.
// A drafter that writes the main model's state (Hy4-flash's DFly writes the main KV) logs what it overwrites with
// state_undo, as a multi-position forward does, so that stbl_rollback undoes it.
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, before core/recipe.h.

// run.py's --conf auto: verify_s[w - 1] the seconds of a verify forward of w positions (w = 1 .. kMaxPos: the verify table,
// stbl_verify_table), draft_s the draft's seconds. first: the first draft takes the later ones' test in place of the gate (mg_gate).
struct DraftRule {
    const double *verify_s;
    double draft_s;
    bool first = false;
};

// A drafter's calibration (design 4.2): data fitted per draft head by a calibration script, not code. The defaults are
// DeepSeek-V4.1's DSpark. mg_w and ext_bias: logistic fits (mean log loss) on 91 prompts of scripts/prompts_train.json, the
// five that share a topic with the speed suite or the held-out ablation prompts left out, 192 tokens each, every round
// verifying all its drafts (fitted offline on runs recorded 2026-11-22): mg_w on 13,984
// drafts of the 5-position block (log loss 0.3984; leave-one-kind-out 0.3988), ext_bias on 1,157 sixth and seventh drafts
// of the 7-position block (95% interval -0.40 .. -0.10). acc_a / acc_b: fitted on 96 prompts of 21 kinds (2026-11-06); mg_gate:
// an offline replay of dynamic verification's draft costs.
struct DraftCalib {
    // P(draft right | the drafts before it right) = sigmoid(acc_a conf + acc_b); with STBL_CONF_MARGIN
    // sigmoid(mg_w[0] conf + mg_w[1] + mg_w[2] margin), margin = top 1 - top 2 of logits + bias. mg_gate: the margin the
    // first draft is scored at by dynamic verification before the output head is read (even then not worth it: no head at all).
    double acc_a = 1.15, acc_b = -0.1;
    double mg_w[3] = {0.6607, -0.8429, 0.4208};
    double mg_gate = 4.0;
    // STBL_DRAFT_EXT: the long block's positions (its verify, ext + 1, fits kMaxPos), and the logit added to the drafts past
    // the block the head was trained on (with the curve alone their acceptance comes out high: 0.682 said, 0.646 right)
    int ext = 7;
    double ext_bias = -0.25;
    // STBL_DS_SCREEN_C's default: the screen computes exactly the rows within this many times their error bound of the top two
    float screen_c = 0.1f;
    // STBL_CONF_DYN_VER's priors (seconds; moving averages from there): the blocks, the first draft's step (output head + bias),
    // a later step; STBL_CONF_DYN_VER=2's rate prior (tokens / seconds over the recent rounds)
    double dc_b = 0.0065, dc_hm = 0.0035, dc_m = 0.0004;
    double rt_tok = 3.2, rt_sec = 0.22;
};

// The core's draft output head (core/spec.cu; made by draft_head_init in core/head.cu): the output head's FP8 copy
// (STBL_DS_HEAD8, which STBL_HEAD_SCREEN borrows) or with STBL_HEAD_MX6=2 its MXFP6 copy, STBL_DS_SCREEN's MXFP4 copy of that
// with its row bounds, and the picks' buffers.
struct DraftHead {
    uint8_t *head8 = nullptr, *head8_s = nullptr;
    uint8_t *head6 = nullptr;
    // STBL_DS_SCREEN: the MXFP4 copy (codes, scales), its row bounds, the drafts' input norms, scratch, candidate counts per
    // position (device), per screened draft its count, the full-head fallbacks and (=2) disagreements
    uint8_t *q4 = nullptr, *q4_s = nullptr;
    float *cb = nullptr, *xnorm = nullptr, screen_c = 0.1f;
    void *scr = nullptr;
    int *cnt = nullptr;
    std::vector<int> counts;
    uint64_t full = 0, bad = 0;
    float *chk = nullptr;  // =2: the full head's logits [kMaxPos][vocab], its pick {id, -, top, second}
    int *chk_id = nullptr;
    // the drafts' ids, argmax scratch, per draft the top two of logits + bias; each draft's context [kMaxPos][ctx_dim]
    int *ids = nullptr, *pi = nullptr;
    float *pv = nullptr, *pv2 = nullptr, *top2 = nullptr, *ctxs = nullptr;
};

class Drafter {
   public:
    virtual ~Drafter() = default;
    virtual const char *name() const = 0;
    DraftCalib cal;
    // The positions of a draft block (DSpark: dspark_block_size).
    virtual int block() const = 0;
    // Its routed experts' groups (core/expert_store.h), numbered after the main layers (DSpark: a group per block); its
    // state entries (core/state_list.h; layer = layers + block), after the recipe's.
    virtual std::vector<ExpertGroup> groups(const stbl_model *m) const { return {}; }
    virtual void state(stbl_model *m, StateList &s) const {}
    // The main model's forward: before layer il's front half (DSpark: the attention inputs of its target layers);
    // on_final_hidden: after the last layer, the output head's input of the n positions in m->xn [n][dim] (Recipe::
    // final_hidden done; Hy4-flash's DFly reads the main model's final hidden state). Positions a rollback drops are the
    // drafter's to forget (flush keeps the kept ones). In the layer-wise prefill a drafter that needs every position's gets
    // them in pf_end, row by row through Recipe::pf_final (the pass's stream is still there).
    virtual void layer_input(stbl_model *m, int il, int n) {}
    virtual void on_final_hidden(stbl_model *m, int n) {}
    // flush: the last forward's kept positions into the drafter's state, before a forward, a draft, a state save and a
    // prefill (DSpark: its window rows); sync: after stbl_state_load / stbl_reset, its state stands for positions < m->pos.
    virtual void flush(stbl_model *m) {}
    virtual void sync(stbl_model *m) {}
    // The layer-wise prefill (core/prefill_pass.cu): rows j0 .. j0 + sn - 1 of a pass of n positions at layer il's input
    // (Recipe::pf_input done), and after the pass (m->pos still at its first position) its state of the pass's positions.
    virtual void pf_layer_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {}
    virtual void pf_end(stbl_model *m, PfState &p, int n) {}
    // A draft round: blocks of n positions for the drafts after `token` (shift > 0: a relay, `token` taken to sit shift
    // positions after the last position's successor), each position's output-head input into m->xn [n][dim]; features:
    // what confidence reads of them, to the host (syncs the stream, so also completes the blocks).
    virtual void blocks(stbl_model *m, int token, int n, int shift) = 0;
    virtual void features(stbl_model *m, int n) = 0;
    // The draft context (DSpark: the markov head's embedding of the token before a draft, ctx_dim() floats at ctx_dev()),
    // queued from a token on the host or a drafted id on the device; bias: queues the context's bias over the vocabulary
    // and returns it (device; DSpark: the markov head), added to the logits before the argmax.
    virtual int ctx_dim() const = 0;
    virtual const float *ctx_dev() const = 0;
    virtual void ctx_token(stbl_model *m, int token) = 0;
    virtual void ctx_draft(stbl_model *m, const int *dev_id) = 0;
    virtual const float *bias(stbl_model *m) = 0;
    // A drafter whose draft k's output-head input depends on draft k - 1 (serial_head(); Hy4-flash's DFly: its hidden
    // correction reads the embedding of the token before the draft): blocks leaves nothing in m->xn, and before draft k's
    // output head the core calls head_input(m, k), which queues row k of m->xn from the context ctx_token / ctx_draft set
    // last (the token before draft k); the core then runs the output head row by row (STBL_DRAFT_VOCAB unused).
    virtual bool serial_head() const { return false; }
    virtual void head_input(stbl_model *m, int k) {}
    // Draft k's confidence logit from the features and its context (ctx_dim() floats on the host).
    virtual float confidence(int k, const float *ctx) const = 0;
    // (experimental: STBL_DSGUESS / STBL_COSTLOG) after features, in a round without a rule
    virtual void probe(stbl_model *m, int n) {}
    // Its counters at close; its expert cache lookups (stbl_draft_stats).
    virtual void close(stbl_model *m) {}
    virtual void lookups(const stbl_model *m, uint64_t *hits, uint64_t *misses) const { *hits = *misses = 0; }
    // STBL_DRAFT_FORGET (m->draft_forget): a rule round starts, before the rule reads `cal` (a drafter that fits its calibration
    // online lets its evidence fade by the weight the core's draft prices keep a round, 0.9, and refits)
    virtual void round_start(stbl_model *m) {}
    // The rule's calibration the drafter learns online, as rule_words() doubles: back to its load-time prior at stbl_reset (a
    // new request: hard constraint 6), saved with a state and restored by its load (the same conversation goes on). None by default.
    virtual void rule_reset(stbl_model *m) {}
    virtual size_t rule_words() const { return 0; }
    virtual void rule_save(const stbl_model *m, double *w) const {}
    virtual void rule_load(stbl_model *m, const double *w) {}
    // Cluster support: the first row of a pass of n whose layer inputs pf_layer_input reads (the rows before it are not shown
    // to it when another machine computes them: core/cluster_pf.cu). 0: every row.
    virtual int pf_first_row(int n) const { return 0; }
    // After flush: the newest kept position when its rows wait for the token after it (what the state's buffers hold there is not
    // this sequence's), else -1. A state save zeroes them in its copy (core/state.cu state_clear).
    virtual int unwritten() const { return -1; }
};
