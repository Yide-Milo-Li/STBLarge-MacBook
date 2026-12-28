// Qwen3.8-Flash-Next's part of the load (core/recipe.h LoadStep): config.json and the weight kind, the resident weights, the routed
// experts' segment tables, the n-gram tables, the state buffers. Not a compile unit: stbl/model.cu includes it inside the
// anonymous namespace, after models/qwen4_exp/recipe.cu.

const char *const kQwPre = "model.language_model.";

// A default for a variable the core reads while this model loads, where the environment says nothing: set for the load only
// (QwState::env_set; qw_env_restore unsets it again once the core has read it, at LoadStep::kLookahead, or when the model is freed),
// so that a model loaded later in the process sees the environment as it was.
void qw_env_default(QwState &s, const char *k, const char *v) {
    if (getenv(k)) return;
    setenv(k, v, 1);
    s.env_set.push_back(k);
}
void qw_env_restore(QwState &s) {
    for (const std::string &k : s.env_set) unsetenv(k.c_str());
    s.env_set.clear();
}

// The 4-bit checkpoint's defaults, only where the environment says nothing (as Hy4-flash's STBL_DIRECT_SLOT), for this load only:
// every expert resident (no prefetch, no look-ahead, no waves), the token embedding resident (1.27 GB: no row read, upload or sync
// per forward and draft step). The stall-time guess is off unless STBL_SPEC_PF is set (QwRecipe::guesses; the core reads that
// variable after the last load step). The switches whose slot layouts or derived formats differ are refused. The prefill computes
// as the decode path does (QwRound::pf_role 0), so its passes and cuts are the core's speed settings; with STBL_QW_VLLM_PREFILL=1
// (pf_role 1, the old value) the prefill is cut as the vLLM build batches it (4096 tokens a step; under 9 positions the decode
// path, the role A16 then), and other values of the two prefill switches are refused (they set the roles).
void qw_nvfp4_switches(QwState &s) {
    for (const auto &[k, v] : {std::pair<const char *, const char *>{"STBL_PREFETCH", "0"}, {"STBL_LOOKAHEAD", "0"}, {"STBL_WAVE", "0"},
                               {"STBL_EMBED_RESIDENT", "1"}})
        qw_env_default(s, k, v);
    if (s.round->pf_role)
        for (const auto &[k, v] : {std::pair<const char *, const char *>{"STBL_PREFILL_MAX", "4096"}, {"STBL_PF_MIN", "9"}}) qw_env_default(s, k, v);
    const char *sp = getenv("STBL_SPEC_PF"), *sl = getenv("STBL_SPEC_LOG"), *sc = getenv("STBL_SPEC_CHECK");
    if (!(sp && sp[0]) && ((sl && sl[0]) || (sc && sc[0] && atoi(sc))))
        throw std::runtime_error("qwen4_exp (4-bit checkpoint): STBL_SPEC_LOG / STBL_SPEC_CHECK need STBL_SPEC_PF set (the stall-time guess "
                                 "is off by default here)");
    for (const char *k : {"STBL_NURSERY", "STBL_DIRECT_SLOT", "STBL_ENT", "STBL_GDEC", "STBL_F12", "STBL_F12_RES", "STBL_F11_RES", "STBL_F11"}) {
        const char *v = getenv(k);
        if (v && v[0] && strcmp(v, "0")) throw std::runtime_error(std::string("qwen4_exp (4-bit checkpoint): ") + k + " is not supported");
    }
    if (!s.round->pf_role) return;
    for (const auto &[k, want] : {std::pair<const char *, int>{"STBL_PREFILL_MAX", 4096}, {"STBL_PF_MIN", 9}})
        if (atoi(getenv(k)) != want)
            throw std::runtime_error(std::string("qwen4_exp (4-bit checkpoint): ") + k + "=" + getenv(k) + " is not supported (" +
                                     std::to_string(want) + ": the prefill's passes and their roles follow the vLLM build's batches)");
    if (const char *v = getenv("STBL_PREFILL_LAYERWISE"); v && !strcmp(v, "0"))
        throw std::runtime_error("qwen4_exp (4-bit checkpoint): STBL_PREFILL_LAYERWISE=0 would run the prompt in the decode role");
}

// An engineering switch STBL_QW_<name>, read once at load: unset, empty or "0" off, "1" on (up to top: STBL_QW_QSA_SPLIT also
// takes 2); any other value refuses the load. The switches have been checked on the 4-bit checkpoint only: set on the BF16
// checkpoint, they refuse the load.
int qw_switch(const QwState &s, const char *k, int top = 1) {
    const char *v = getenv(k);
    if (!v || !v[0] || !strcmp(v, "0")) return 0;
    int x = 0;
    const char *c = v;
    for (; *c >= '0' && *c <= '9' && x <= top; c++) x = x * 10 + (*c - '0');
    if (*c || v[0] == '0' || x < 1 || x > top)
        throw std::runtime_error(std::string("qwen4_exp: ") + k + "=" + v + " is not a value it takes (0 to " + std::to_string(top) +
                                 "; unset or empty: 0)");
    if (s.kind != QwKind::kNvfp4)
        throw std::runtime_error(std::string("qwen4_exp: ") + k + " is supported on the 4-bit checkpoint only for now");
    return x;
}

// An engineering switch on by default on the 4-bit checkpoint: set, as qw_switch reads it ("0" off); unset or empty, def where
// its prerequisites hold (ok), with one line, else 0 (the BF16 checkpoint: 0).
int qw_switch_def(const QwState &s, const char *k, int def, bool ok = true, int top = 1) {
    if (const char *v = getenv(k); v && v[0]) return qw_switch(s, k, top);
    if (s.kind != QwKind::kNvfp4 || !ok) return 0;
    fprintf(stderr, "stbl: %s: %d (qwen4_exp's recipe default on the 4-bit checkpoint, not set; %s=0 turns it off)\n", k, def, k);
    return def;
}

// A switch of the BF16 checkpoint that takes back one step of its arithmetic to the engine's earlier form, read once at load:
// unset, empty or "0" off, "1" on; any other value, or the switch set on the 4-bit checkpoint (whose arithmetic it does not
// touch), refuses the load.
int qw_b_switch(const QwState &s, const char *k) {
    const char *v = getenv(k);
    if (!v || !v[0] || !strcmp(v, "0")) return 0;
    if (strcmp(v, "1")) throw std::runtime_error(std::string("qwen4_exp: ") + k + "=" + v + " is not a value it takes (0 or 1; unset or empty: 0)");
    if (s.kind != QwKind::kBf16) throw std::runtime_error(std::string("qwen4_exp: ") + k + " is a switch of the BF16 checkpoint");
    return 1;
}

// A switch of the draft head's output scoring (mtp.cu), read once at load on either checkpoint (both score drafts on the core's
// copies of the BF16 lm_head): unset, empty or "0" off, "1" on; any other value refuses the load (`unset`: what the caller takes
// when it is unset, for the message).
int qw_draft_switch(const QwState &, const char *k, int unset = 0) {
    const char *v = getenv(k);
    if (!v || !v[0] || !strcmp(v, "0")) return 0;
    if (strcmp(v, "1"))
        throw std::runtime_error(std::string("qwen4_exp: ") + k + "=" + v + " is not a value it takes (0 or 1; unset or empty: " +
                                 std::to_string(unset) + ")");
    return 1;
}

// The routed experts' engineering switches (QwXSw). STBL_QW_X_SCHED holds a layer's expert matrices until its last pair: it needs
// SwiGLU in FC2, and it is refused with the core's paths that leave pairs out of moe() or change their order (the stall's waves,
// the stall-time guess and its log, the look-ahead and the prefetch), here at LoadStep::kConfig, before the core starts any thread.
// On by default on the 4-bit checkpoint (qw_switch_def): XQ_DIRECT, X_PREREAD, X_FUSE, X_SCHED (where X_FUSE is on and none of those
// paths is set), X_PIPE 1 (where X_SCHED is on and the official experts' kernels are), L2_ROLL 1 (the dense MXFP8 projections).
void qw_x_switches(QwState &s) {
    auto set = [](const char *k) {
        const char *v = getenv(k);
        return v && v[0] && atoi(v) != 0;
    };
    const char *sl = getenv("STBL_SPEC_LOG");
    bool held_ok = !(sl && sl[0]);
    for (const char *k : {"STBL_WAVE", "STBL_SPEC_PF", "STBL_SPEC_CHECK", "STBL_LOOKAHEAD", "STBL_PREFETCH"}) held_ok &= !set(k);
    s.xsw.xq_direct = qw_switch_def(s, "STBL_QW_XQ_DIRECT", 1);
    s.xsw.preread = qw_switch_def(s, "STBL_QW_X_PREREAD", 1);
    s.xsw.fuse = qw_switch_def(s, "STBL_QW_X_FUSE", 1);
    s.xsw.sched = qw_switch_def(s, "STBL_QW_X_SCHED", 1, s.xsw.fuse && held_ok);
    if (s.xsw.sched && !s.xsw.fuse)
        throw std::runtime_error("qwen4_exp: STBL_QW_X_SCHED needs STBL_QW_X_FUSE (the SwiGLU's own launches cannot be held back)");
    s.x_pipe = qw_switch_def(s, "STBL_QW_X_PIPE", 1, s.xsw.sched && s.x_old != 7, 10);
    if (s.x_pipe && !s.xsw.sched) throw std::runtime_error("qwen4_exp: STBL_QW_X_PIPE needs STBL_QW_X_SCHED (it takes a held layer)");
    if (s.x_pipe && s.x_old == 7)
        throw std::runtime_error("qwen4_exp: STBL_QW_X_PIPE is the official experts' kernel: not with STBL_QW_VLLM_XQUANT, XALPHA and XTAIL all set "
                                 "(the b12x kernels then)");
    // the experts' unit order (kq_nvfp4.h): unset kQwXTabDef, 1 .. 9 that order, 10 order 0; the load prints the one it takes
    if (const int t = qw_switch(s, "STBL_QW_X_TAB", 10); s.kind == QwKind::kNvfp4) stbl_qw_xpipe_set_tab(t == 10 ? 0 : t ? t : kQwXTabDef);
    s.a16_pipe = qw_switch(s, "STBL_QW_A16_PIPE", 1);
    s.w4a16_pipe = qw_switch(s, "STBL_QW_W4A16_PIPE", 1);
    s.bf_pipe = qw_switch(s, "STBL_QW_BF_PIPE", 7);
    // how that kernel reads its rows (kq_bf16.h): bit 2 only; bit 1 (the rows' copies evict-first) is withdrawn and refused
    if (const int r = qw_switch(s, "STBL_QW_BF_READ", 3)) {
        if (r & 1)
            throw std::runtime_error("qwen4_exp: STBL_QW_BF_READ's bit 1 (the rows' copies with an L2 evict-first policy) is withdrawn: "
                                     "the value 2 or unset");
        stbl_qw_bf16_pipe_read(r);
    }
    if (s.kind == QwKind::kNvfp4) {  // the BF16 checkpoint's STBL_QW_GR_SEL: qw_gr_switches
        s.gr_sel = qw_switch_def(s, "STBL_QW_GR_SEL", 1, !(s.bf_pipe & 1));  // unset with BF_PIPE's bit 1: 0
        if (s.gr_sel && s.bf_pipe & 1)
            throw std::runtime_error("qwen4_exp: STBL_QW_GR_SEL picks the Gated Residual's down kernel by n: not with STBL_QW_BF_PIPE's bit 1 (always the streamed one)");
    }
    s.sh_pipe = qw_switch(s, "STBL_QW_SH_PIPE", 1);
    s.head_pipe = qw_switch(s, "STBL_QW_HEAD_PIPE", 1);
    kq_l2_roll = qw_switch_def(s, "STBL_QW_L2_ROLL", 1, true, 15);  // kQwRoll* bits (kq_nvfp4.h); the kernels read it at each launch
    // STBL_QW_QSA_PAR (kernels_qsa_par.cu reads it, once a process): unset, 3 on the 4-bit checkpoint (the BF16 one: qw_qsa_par_switch);
    // set, 0 to 3. The load prints the value it takes.
    if (s.kind == QwKind::kNvfp4) {
        const char *qp = getenv("STBL_QW_QSA_PAR");
        if (!(qp && qp[0])) {
            stbl_qw_qsa_par_default(3);
            fprintf(stderr, "stbl: STBL_QW_QSA_PAR: 3 (qwen4_exp's recipe default on the 4-bit checkpoint, not set; STBL_QW_QSA_PAR=0 turns it off)\n");
        }
        if (stbl_qw_qsa_par_on())
            fprintf(stderr, "stbl: STBL_QW_QSA_PAR: on, the QSA sdpa's key blocks over many thread blocks, the chain's L2 prefetch %d key blocks "
                            "(STBL_QW_QSA_PAR_PF), form %d\n", stbl_qw_qsa_par_pf(), stbl_qw_qsa_par_on());
        else
            fprintf(stderr, "stbl: STBL_QW_QSA_PAR: off (the QSA sdpa in one kernel, kq_qsa_sdpa)\n");
    }
    // STBL_QW_GATE1 (kernels_gate1.cu reads it, once a process; its first call with it on prints a line): unset, 1 on the 4-bit
    // checkpoint (0 on the BF16 one).
    if (const char *g1 = getenv("STBL_QW_GATE1"); !(g1 && g1[0]) && s.kind == QwKind::kNvfp4) {
        stbl_qw_gate1_default(1);
        fprintf(stderr, "stbl: STBL_QW_GATE1: 1 (qwen4_exp's recipe default on the 4-bit checkpoint, not set; STBL_QW_GATE1=0 turns it off)\n");
    }
    if (!s.xsw.sched) return;
    for (const char *k : {"STBL_WAVE", "STBL_SPEC_PF", "STBL_SPEC_CHECK", "STBL_LOOKAHEAD", "STBL_PREFETCH"})
        if (set(k)) throw std::runtime_error(std::string("qwen4_exp: STBL_QW_X_SCHED does not go with ") + k);
    if (sl && sl[0]) throw std::runtime_error("qwen4_exp: STBL_QW_X_SCHED does not go with STBL_SPEC_LOG");
}

// The Gated Residual's down and inject on the BF16 checkpoint (QwState::gr_bf16, gr_sel), read once at load: STBL_QW_GR_BF16=1 keeps
// them in their BF16 form (qw_gr), the two in one launch (layer.cu qw_gr_mix); STBL_QW_GR_SEL=1 (needs it) picks their kernel by n at
// the load (layer.cu qw_gr_tune). STBL_QW_GR_BF16 unset or empty: 1 on the BF16 checkpoint (its default), "0" off; STBL_QW_GR_SEL
// unset, empty or "0" off. The 4-bit checkpoint refuses STBL_QW_GR_BF16 set (its Gated Residual is BF16 already); its STBL_QW_GR_SEL
// is qw_x_switches' (the down kernel by n).
void qw_gr_switches(QwState &s) {
    const char *gv = getenv("STBL_QW_GR_BF16");
    const bool gset = gv && gv[0];
    s.gr_bf16 = gset ? qw_b_switch(s, "STBL_QW_GR_BF16") : s.kind == QwKind::kBf16;
    if (s.kind != QwKind::kBf16) return;  // the 4-bit checkpoint's STBL_QW_GR_SEL: qw_x_switches
    s.gr_sel = qw_b_switch(s, "STBL_QW_GR_SEL");
    if (s.gr_sel && !s.gr_bf16 && std::find(s.env_set.begin(), s.env_set.end(), std::string("STBL_QW_GR_SEL")) != s.env_set.end()) {
        s.gr_sel = 0;  // the recipe's default (qw_config) where STBL_QW_GR_BF16=0 is set
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_GR_SEL: the recipe's default left off (STBL_QW_GR_BF16=0 is set)\n");
    }
    if (s.gr_sel && !s.gr_bf16)
        throw std::runtime_error("qwen4_exp: STBL_QW_GR_SEL picks between kernels of the BF16 down and inject: it needs STBL_QW_GR_BF16=1");
    if (s.kind == QwKind::kBf16 && !gset)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_GR_BF16: the BF16 checkpoint's default 1, not set (=0 off)\n");
    if (s.gr_bf16)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_GR_BF16: 1 (the Gated Residual's down and inject resident in BF16, one launch a site; "
                        "STBL_QW_GR_SEL %d)\n", s.gr_sel);
    else if (s.kind == QwKind::kBf16)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_GR_BF16: 0 (set: the Gated Residual's down and inject in their resident form, a launch "
                        "each)\n");
}

// The BF16 checkpoint's launch folds (kernels_zfold.cu, the same outputs; QwState::shgu, upmix, mix_plain), read once at load, each
// unset, empty or "0" off, "1" on; set on the 4-bit checkpoint refused. STBL_QW_UPMIX and STBL_QW_MIX_PLAIN change the same launch:
// both set refused.
void qw_fold_switches(QwState &s) {
    s.shgu = qw_b_switch(s, "STBL_QW_SHGU");
    s.upmix = qw_b_switch(s, "STBL_QW_UPMIX");
    s.mix_plain = qw_b_switch(s, "STBL_QW_MIX_PLAIN");
    if (s.upmix && s.mix_plain) throw std::runtime_error("qwen4_exp: STBL_QW_UPMIX folds the mix into the up's launch; STBL_QW_MIX_PLAIN does not go with it");
    if (s.shgu)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_SHGU: 1 (the shared expert's gate and up in one launch on their F11 blocks)\n");
    if (s.upmix)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_UPMIX: 1 (the Gated Residual's up on its F11 block forms the mix in the same launch; no mix launch)\n");
    if (s.mix_plain)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_MIX_PLAIN: 1 (the Gated Residual's mix as a plain launch, not a programmatic dependent one)\n");
}

// STBL_QW_QSA_PAR (kernels_qsa_par.cu reads it, once a process): unset or empty, 1 on the BF16 checkpoint (0 on the 4-bit one); "0"
// off; "2" / "3" kq_qsa_par.cuh's forms 2 / 3 (one more line). Read here at the load, which prints on the BF16 checkpoint the value it
// takes.
void qw_qsa_par_switch(const QwState &s) {
    if (s.kind != QwKind::kBf16) return;
    const char *v = getenv("STBL_QW_QSA_PAR");
    if (!(v && v[0])) {
        stbl_qw_qsa_par_default(1);
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_QSA_PAR: the BF16 checkpoint's default 1, not set (=0 off)\n");
    }
    if (stbl_qw_qsa_par_on())
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_QSA_PAR: on, the QSA sdpa's key blocks over many thread blocks, the chain's L2 prefetch "
                        "%d key blocks (STBL_QW_QSA_PAR_PF)\n", stbl_qw_qsa_par_pf());
    if (stbl_qw_qsa_par_on() > 1)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_QSA_PAR: form %d (the second launch also takes each key block's P V%s)\n",
                stbl_qw_qsa_par_on(), stbl_qw_qsa_par_on() == 3 ? ", the run table made once a position" : "");
    else if (!stbl_qw_qsa_par_on())
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_QSA_PAR: off (the QSA sdpa in one kernel, kq_qsa_sdpa)\n");
}

// STBL_QW_PF_XBATCH (kernels_xbq.cu reads it, once a process; its on line): unset or empty, 1 on the BF16 checkpoint (the only one
// whose prefill reaches it); "0" off. Read here at the load, which prints the off line.
void qw_pf_xbatch_switch(const QwState &s) {
    if (s.kind != QwKind::kBf16) return;
    const char *v = getenv("STBL_QW_PF_XBATCH");
    if (!(v && v[0])) {
        stbl_qw_pf_xbatch_default(1);
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_PF_XBATCH: the BF16 checkpoint's default 1, not set (=0 off)\n");
    }
    if (!stbl_qw_pf_xbatch()) fprintf(stderr, "stbl: STBL_QW_PF_XBATCH: off (the prefill's expert products 8 columns an item)\n");
}

// STBL_QW_F11_ROWRD (kernels_zzf11rd.cu, the same outputs; QwState::f11rd), read once at load by qw_b_switch (0 or 1, the BF16
// checkpoint's only); it acts where experts_bf16.cu takes F11 blocks (STBL_F11). Unset or empty with STBL_F11 on (f11_on, as
// qw_config left it): 1, the BF16 checkpoint's default; "0" off.
void qw_f11rd_switch(QwState &s, bool f11_on) {
    const char *v = getenv("STBL_QW_F11_ROWRD");
    const bool dflt = !(v && v[0]) && s.kind == QwKind::kBf16 && f11_on;
    s.f11rd = dflt ? 1 : qw_b_switch(s, "STBL_QW_F11_ROWRD");
    if (dflt) fprintf(stderr, "stbl: qwen4_exp: STBL_QW_F11_ROWRD: the BF16 checkpoint's default 1 with STBL_F11 on, not set (=0 off)\n");
    if (s.f11rd)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_F11_ROWRD: 1 (the routed experts' F11 launches read a segment's code bytes once, a row's "
                        "eight threads together)\n");
}

// STBL_QW_XIN_EARLY (QwState::xin_early), read once at load by qw_b_switch (0 or 1, the BF16 checkpoint's only): the copy of the FFN
// input into m->moe_xq that the core's moe() queues once the host has routed (ExpertOp::in_quant) is queued by shared_ffn instead,
// before the shared expert, and the core skips its own (expert_input_ready).
void qw_xin_early_switch(QwState &s) {
    s.xin_early = qw_b_switch(s, "STBL_QW_XIN_EARLY");
    if (s.xin_early)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_XIN_EARLY: 1 (the routed experts' input copied before the shared expert, not after the "
                        "host's routing)\n");
}

// STBL_QW_F11_MERGE and STBL_QW_F11_XS (QwState::f11m / f11xs; kernels_zwm.cu), read once at load by qw_b_switch (0 or 1, the BF16
// checkpoint's only). They act where the projections are F11 W blocks (STBL_F11_RES on, k % 512 == 0); elsewhere the launches are
// as before. kernels_zwm.cu prints a line at the first launch each takes.
void qw_f11m_switches(QwState &s) {
    s.f11m = qw_b_switch(s, "STBL_QW_F11_MERGE");
    s.f11xs = qw_b_switch(s, "STBL_QW_F11_XS");
    if (s.f11m)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_F11_MERGE: 1 (the attention's F11 projections of one input in one launch: GDN qkv, z, a, "
                        "b; QSA q, k, v, idx_qk)\n");
    if (s.f11xs)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_F11_XS: 1 (the F11 W launches with a stage's x in shared memory)\n");
}

// With the weights' forms known (LoadStep::kLookahead): how many sites each set launch fold can take, one line each, so that a switch
// set where the forms keep it from acting says so (the sites it cannot take launch as before): STBL_QW_UPMIX the Gated Residual ups that
// are F11 K blocks of 4 x hidden rows; STBL_QW_SHGU the shared experts whose gate and up are F11 W blocks of one shape;
// STBL_QW_F11_MERGE the layers whose four input projections are F11 W blocks of one k.
void qw_fold_report(const stbl_model *m, const QwState &s) {
    auto f11 = [](const QwLinear &l, bool w) { return l.kind == QwLinKind::kF11 && (l.k % 512 == 0) == w; };
    int up = 0, ups = 0, sh = 0, mg = 0;
    auto gr = [&](const QwGr &r) { ups++, up += f11(r.up, false) && r.up.rows == m->c.hc * (int)m->c.dim; };
    for (int il = 0; il < m->c.layers; il++) {
        const QwLayer &y = s.layer[il];
        gr(y.gr[0]), gr(y.gr[1]);
        sh += f11(y.sh_gate, true) && f11(y.sh_up, true) && y.sh_gate.rows == y.sh_up.rows && y.sh_gate.k == y.sh_up.k;
        const QwLinear *p[4] = {&y.q, &y.k, &y.v, &y.idx_qk}, *g[4] = {&y.qkv, &y.z, &y.a, &y.b}, *const *l = y.qsa ? p : g;
        bool all = true;
        for (int i = 0; i < 4; i++) all = all && f11(*l[i], true) && l[i]->k == l[0]->k;
        mg += all;
    }
    gr(s.mixer);
    const int L = m->c.layers;
    if (s.upmix) fprintf(stderr, "stbl: qwen4_exp: STBL_QW_UPMIX: taken at %d of %d Gated Residual sites (the others: their up is not an F11 K block of 4 x %d rows, two launches)\n", up, ups, (int)m->c.dim);
    if (s.shgu) fprintf(stderr, "stbl: qwen4_exp: STBL_QW_SHGU: taken at %d of %d shared experts (the others: gate and up not F11 W blocks of one shape)\n", sh, L);
    if (s.f11m) fprintf(stderr, "stbl: qwen4_exp: STBL_QW_F11_MERGE: taken at %d of %d layers (the others: the four projections not F11 W blocks of one k)\n", mg, L);
}

// The router's softmax variant (ops/router_softmax.cu) for a forward of `rows` positions: the vLLM build routes a batch of at
// most QwRound::route_split rows with its Triton kernel and a larger one with the CUDA topk_softmax (fused_topk_router.py:66-104);
// Transformers' torch.softmax for the BF16 checkpoint and wherever the table's route_split is 0.
int qw_route_variant(const QwState &s, int rows) {
    if (s.kind != QwKind::kNvfp4 || !s.round->route_split) return STBL_RS_TORCH;
    return rows > s.round->route_split ? STBL_RS_VLLM_CUDA : STBL_RS_VLLM_TRITON;
}

// The engineering switches (QwEng), read once, each on by default on the 4-bit checkpoint (qw_switch_def).
void qw_eng_switches(QwState &s) {
    s.eng.preread = qw_switch_def(s, "STBL_QW_PREREAD", 1);
    s.eng.merge = qw_switch_def(s, "STBL_QW_MERGE", 1);
    s.eng.fuse = s.kind == QwKind::kBf16 ? qw_draft_switch(s, "STBL_QW_FUSE") : qw_switch_def(s, "STBL_QW_FUSE", 1);
    s.eng.embed1 = qw_switch_def(s, "STBL_QW_EMBED1", 1);
    // The BF16 checkpoint takes STBL_QW_FUSE (default off there) for GDN's convolution and prep in one launch (layer.cu qw_attn_mid,
    // the same bits); the shared expert's fused path needs MXFP8 projections and is not taken there.
    if (s.kind == QwKind::kBf16 && s.eng.fuse)
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_FUSE: 1 (GDN's convolution and its prep in one launch, kq_gdn_conv_prep)\n");
}

// The CuTe-derived kernels' multiply-add contraction, by kernel (QwState::cnorm_fma / gdn_fma): STBL_QW_CNORM_FMA for
// combine_norm, STBL_QW_GDN_FMA for the GDN prep and recurrence, STBL_QW_FMA for both where a kernel's own is unset or empty;
// each read by qw_switch (0 or 1; refused on the BF16 checkpoint). None set: the table's (qround.h).
void qw_fma_switches(QwState &s) {
    auto set = [&s](const char *k) {
        const char *v = getenv(k);
        return v && v[0] ? qw_switch(s, k) : -1;
    };
    const int both = set("STBL_QW_FMA"), cn = set("STBL_QW_CNORM_FMA"), gdn = set("STBL_QW_GDN_FMA");
    s.cnorm_fma = (int8_t)(cn >= 0 ? cn : both);
    s.gdn_fma = (int8_t)(gdn >= 0 ? gdn : both);
}

// The 4-bit checkpoint's official implementation (Transformers' model code with the quantized layers its quantization_config
// names; the products of codes exact, fp32 sums, the scales last) where it differs from kQwRoundVllm, one rule at a time; each
// rule's switch (qw_switch: unset or 0 the official value, 1 the old one) puts its fields back as kQwRoundVllm has them:
//   STBL_QW_KV_FP8  the QSA caches (and the draft head's) hold BF16 k and v (config.json has no kv_cache_quant_algo).
//   STBL_QW_VLLM_DENSE  the steps outside the quantized layers as the BF16 checkpoint's table has them (the same model code):
//     the Gated Residual's write-backs and mixes, the shared expert's activation and gate, GDN's convolution, gated norm and
//     recurrence, the RMSNorms, the RoPE and QSA's attention as sdpa computes it (it reads BF16 caches), PLE, and the
//     multiply-adds of combine_norm and GDN not contracted (STBL_QW_CNORM_FMA / STBL_QW_GDN_FMA still set them). The routed
//     experts' sum (moe_sum) is the expert kernels' rule, not this one's.
//   STBL_QW_VLLM_ROUTE  the router's softmax as torch.softmax computes it for any number of rows (route_split 0); the old value
//     picks vLLM's Triton or CUDA variant by the pass's rows.
//   STBL_QW_VLLM_PREFILL  the prefill in the decode path's arithmetic (pf_role 0: the prompt's positions computed as the decode
//     path computes them, bit for bit); the old value gives a prefill pass of more than 8 positions the role kPrefillQ.
//   STBL_QW_A16  the MXFP8 projections quantize their activations at every row count (QwState::mx_qact; config.json's
//     MXFP8 groups: input_activations dynamic); the old value keeps them BF16 up to 8 rows (A16).
//   STBL_QW_VLLM_XQUANT, STBL_QW_VLLM_XALPHA, STBL_QW_VLLM_XTAIL  the routed experts' rules 3, 4, 6 (QwState::x_old, kQwXOld*): the
//     inputs quantized as modelopt does (each projection by its input_scale, exact division), alpha = input_scale * weight_scale_2
//     once per output (FC2 one chain), FC1's outputs BF16 then bf16(bf16(silu(gate)) * up); the old values are the b12x kernels'.
//     Any of the three at its official value: every expert matrix in the official kernels (the same arithmetic and sum order at
//     any position count and switch); all three old: the b12x kernels.
void qw_off_rules(QwState &s) {
    QwRound &r = s.round_own;
    r = kQwRoundVllm;
    if (!qw_switch(s, "STBL_QW_KV_FP8")) r.kv_fp8 = 0;
    if (!qw_switch(s, "STBL_QW_VLLM_DENSE")) {
        const QwRound &h = kQwRoundHf;
        r.gr_wb = h.gr_wb, r.gr_wb_ple = h.gr_wb_ple, r.gr_fuse_norm = h.gr_fuse_norm, r.gr_mix = h.gr_mix;
        r.shared_act = h.shared_act, r.shared_gate = h.shared_gate, r.gdn_gate = h.gdn_gate, r.gdn_conv = h.gdn_conv;
        r.rms = h.rms, r.rope = h.rope, r.idx_key = h.idx_key, r.ple = h.ple, r.cnorm_fma = h.cnorm_fma, r.gdn_fma = h.gdn_fma;
    }
    if (!qw_switch(s, "STBL_QW_VLLM_ROUTE")) r.route_split = kQwRoundHf.route_split;
    if (!qw_switch(s, "STBL_QW_VLLM_PREFILL")) r.pf_role = 0;
    s.mx_qact = !qw_switch(s, "STBL_QW_A16");
    s.mx_off = s.mx_qact && !qw_switch(s, "STBL_QW_VLLM_MXQ");
    if (!qw_switch(s, "STBL_QW_VLLM_XSUM")) r.moe_sum = kQwSumGrouped;
    s.x_old = (qw_switch(s, "STBL_QW_VLLM_XQUANT") ? kQwXOldQuant : 0) | (qw_switch(s, "STBL_QW_VLLM_XALPHA") ? kQwXOldAlpha : 0) |
              (qw_switch(s, "STBL_QW_VLLM_XTAIL") ? kQwXOldTail : 0);
    if (r.rope == kQwFormHfSdpa && r.kv_fp8)
        throw std::runtime_error("qwen4_exp: STBL_QW_KV_FP8=1 needs STBL_QW_VLLM_DENSE=1 (QSA's sdpa form reads BF16 caches)");
    s.round = &r;
}

// The BF16 checkpoint's memory fit, its sums (qw_fit; qw_config's expert-form default): the routed experts as the cache holds them in form
// xf, the rest of what the load uploads, the caches of ctx positions, the output head's screening copy, the n-gram table, MemAvailable and
// the core's cache headroom (see qw_fit). The F11 form's bytes are its manifest's (f11dir/f11.manifest: each layer's experts x
// expert_bytes and its exceptions, one byte each; the draft head's layers, those whose blocks are mtp.* tensors, with STBL_DSPARK only);
// without a readable manifest, each block's F11 bytes by its shape (core/f11_format.h) and no exceptions (form "F11, by shape").
enum class QwXf { kBf16, kF12, kF11 };
struct QwFitSum {
    double avail = 0, head = 0, rest = 0, caches = 0, experts = 0, table = 0, screen = 0;
    const char *form = "BF16";
    double room() const { return avail - head; }
    double need() const { return rest + caches + experts + screen; }
};
bool qw_f11_manifest_bytes(const std::string &dir, bool draft, double &bytes) {
    FILE *mf = fopen((dir + "/f11.manifest").c_str(), "r");
    if (!mf) return false;
    char line[1024], tn[512];
    unsigned long long experts = 0, xbytes = 0, a, b;
    int L, p;
    std::vector<std::pair<int, unsigned long long>> lay;  // layer, its exceptions
    std::vector<int> mtp;                                 // layers whose block 0 is a draft-head tensor
    while (fgets(line, sizeof line, mf)) {
        if (sscanf(line, "experts %llu", &a) == 1) experts = a;
        else if (sscanf(line, "expert_bytes %llu", &a) == 1) xbytes = a;
        else if (sscanf(line, "layer %d %*s %llu %llu", &L, &a, &b) == 3) lay.push_back({L, b});
        else if (sscanf(line, "src %d %d %511s", &L, &p, tn) == 3 && p == 0 && !strncmp(tn, "mtp.", 4)) mtp.push_back(L);
    }
    fclose(mf);
    if (!experts || !xbytes || lay.empty()) return false;
    bytes = 0;
    for (const auto &[l, esc] : lay)
        if (draft || std::find(mtp.begin(), mtp.end(), l) == mtp.end()) bytes += (double)experts * xbytes + (double)esc;
    return true;
}
QwFitSum qw_fit_sum(const stbl_model *m, const QwState &s, QwXf xf, const std::string &f11dir, int ctx) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const QwCfg &h = s.c;
    QwFitSum q;
    uint64_t avail_kb = 0;
    if (FILE *mi = fopen("/proc/meminfo", "r")) {
        char line[128];
        while (fgets(line, sizeof line, mi))
            if (sscanf(line, "MemAvailable: %lu kB", &avail_kb) == 1) break;
        fclose(mi);
    }
    const char *hr = getenv("STBL_CACHE_HEADROOM_GIB"), *rs = getenv("STBL_CACHE_RESERVE_GIB"), *dsp = getenv("STBL_DSPARK");
    const double gib = (double)(1LL << 30);
    q.avail = (double)avail_kb * 1024;
    q.head = ((hr && hr[0] ? atof(hr) : kTurboBaseGiB + (double)ctx * kHostPerPos / gib) + (rs && rs[0] ? atof(rs) : 0.0)) * gib;
    const bool draft = dsp && dsp[0] && strcmp(dsp, "0");
    double f11man = 0;
    const bool man = xf == QwXf::kF11 && qw_f11_manifest_bytes(f11dir, draft, f11man);
    q.form = xf == QwXf::kF12 ? "f12" : xf == QwXf::kF11 ? (man ? "F11" : "F11, by shape") : "BF16";
    for (const auto &[name, t] : f.tensors) {
        const bool mtp = name.rfind("mtp.", 0) == 0, main = name.rfind(kQwPre, 0) == 0 || name == "lm_head.weight";
        if (!(main || (mtp && draft))) continue;
        if (name.find("ngram_embedding.shard_") != std::string::npos) {
            q.table += (double)t.nbytes;
        } else if (name.find(".mlp.experts.") != std::string::npos && t.dims.size() == 3) {
            const double rows = (double)t.dims[1], k = (double)t.dims[0], e = (double)t.dims[2];
            q.experts += xf == QwXf::kF12 ? e * std::ceil((rows * k / 2 * 3 + rows * 16) / 4096) * 4096
                         : xf == QwXf::kF11 ? (man ? 0.0 : e * (double)f11::expert_block_bytes((int)t.dims[1], (int)t.dims[0]))
                                            : (double)t.nbytes;
        } else {
            q.rest += (double)t.nbytes;
        }
    }
    if (man) q.experts = f11man;
    const size_t kvb = s.round->kv_fp8 ? 1 : 2, ikb = s.round->idx_key ? 1 : 2;
    const int nqsa = (int)std::count(h.qsa.begin(), h.qsa.end(), true), ngdn = c.layers - nqsa;
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd;
    q.caches = (double)(nqsa + (draft ? 1 : 0)) * ctx * (2.0 * h.kv_heads * h.hd * kvb + h.idx_dim * ikb + 4.0 * h.idx_dim / h.idx_ratio) +
               (double)ngdn * ((double)h.lv_heads * h.lhd * h.lhd * 4 + (double)h.ring * QKV * 4);
    // the output head's screening copy (core/head_screen.cu, made before the cache is sized): at most a byte a weight and its
    // scales; the layer-wise prefill's borrowed slots are known only at LoadStep::kFiles, where qw_fit_check checks the slots
    const char *hsc = getenv("STBL_HEAD_SCREEN");
    q.screen = hsc && hsc[0] && !atoi(hsc) ? 0.0 : (double)c.vocab * c.dim + 4.0 * c.vocab;
    return q;
}

void qw_config(stbl_model *m, const CkptMeta &g, const char *type, const std::vector<const char *> &on) {
    m->rs = std::make_unique<QwState>();
    QwState &s = *qw_of(m);
    m->c.rc = &s.c;
    Cfg &c = m->c;
    QwCfg &h = s.c;
    auto qm = g.kv.find("quantization_config.quant_method");
    s.kind = qm != g.kv.end() && qm->second.size() == 1 && qm->second[0] == "modelopt" ? QwKind::kNvfp4 : QwKind::kBf16;
    s.round = s.kind == QwKind::kNvfp4 ? &kQwRoundVllm : &kQwRoundHf;
    if (s.kind == QwKind::kNvfp4) qw_off_rules(s);
    qw_eng_switches(s);
    qw_fma_switches(s);
    c.vocab = g.u32("vocab_size");
    c.dim = g.u32("hidden_size");
    c.inter = g.u32("moe_intermediate_size");
    c.layers = g.u32("num_hidden_layers");
    c.experts = g.u32("num_experts");
    c.topk = g.u32("num_experts_per_tok");
    c.hc = g.u32("hc_count");
    c.eps = g.f32("rms_norm_eps");
    c.swiglu_limit = INFINITY;  // no clamp
    h.lk_heads = g.u32("linear_num_key_heads"), h.lv_heads = g.u32("linear_num_value_heads");
    h.lhd = g.u32("linear_key_head_dim"), h.conv_kw = g.u32("linear_conv_kernel_dim");
    h.heads = g.u32("num_attention_heads"), h.kv_heads = g.u32("num_key_value_heads"), h.hd = g.u32("head_dim");
    h.rot = (int)std::lround(h.hd * (double)g.f32("rope_parameters.partial_rotary_factor"));
    h.rope_theta = g.f32("rope_parameters.rope_theta");
    h.idx_heads = g.u32("indexer_n_heads"), h.idx_dim = g.u32("indexer_head_dim");
    h.idx_budget = g.u32("indexer_budget"), h.idx_ratio = g.u32("indexer_compress_ratio");
    h.hc_lowrank = g.u32("hc_lowrank");
    h.shared_inter = g.u32("shared_expert_intermediate_size");
    for (uint64_t id : g.uints("ple_layer_ids")) h.ple_layers.push_back((int)id - 1);  // 1-based
    h.ple_kw = g.u32("ple_conv_kernel_size");
    h.ngram = g.u32("ngram_size"), h.ngram_heads = g.u32("heads_per_ngram"), h.ngram_parts = g.u32("split_ngram_parts");
    h.eos = (int)g.u32("eos_token_id");
    h.mtp = g.kv.count("mtp_num_hidden_layers") ? g.u32("mtp_num_hidden_layers") : 0;  // a checkpoint without a draft head may not have it
    for (const std::string &t : g.strs("layer_types")) h.qsa.push_back(t == "full_attention");
    if ((int)h.qsa.size() < c.layers) throw std::runtime_error("qwen4_exp: short layer_types");
    h.qsa.resize(c.layers);
    // the n-gram rows and the PLE convolution as the modeling builds them: a head's row ple_embed_dim / heads_per_ngram values over
    // the 2- and 3-grams' heads, the dilation ngram_size (the PLE projections take the hidden size: ple_embed_dim must equal it)
    const int ple_dim = (int)g.u32("ple_embed_dim");
    h.ngram_hd = ple_dim / ((h.ngram - 1) * h.ngram_heads);
    h.ple_dil = h.ngram;
    // the kernels' shapes (models/qwen4_exp/kq_*.h): the sizes the dense kernels are built for (stbl_qw_shape_ok: the hidden size,
    // GDN and QSA heads), the router's softmax for the experts' count (ops/router_softmax.cu: 512, 256), what both models share
    // (4 streams, the convolutions' kernels of 4, the partial RoPE of 64, the indexer, the n-gram's 2- and 3-grams of 8 heads whose
    // rows make up the hidden size, one PLE layer after the first); the 4-bit checkpoint's own kernels (experts, MXFP8 projections,
    // n-gram rows) Qwen3.8-Flash-Next's sizes only
    if (c.hc != 4 || !stbl_qw_shape_ok((int)c.dim, h.lk_heads, h.lv_heads, h.lhd, h.heads, h.kv_heads, h.hd) ||
        g.u32("linear_value_head_dim") != (uint32_t)h.lhd || (c.experts != 512 && c.experts != 256) || h.conv_kw != 4 || h.rot != 64 ||
        h.idx_heads != 4 || h.idx_dim != 128 || h.idx_budget != 2048 || h.idx_ratio != 4 || h.ple_kw != 4 || h.ngram != 3 ||
        h.ngram_heads != 8 || ple_dim != (int)c.dim || h.ngram_hd * (h.ngram - 1) * h.ngram_heads != ple_dim || h.ple_layers.size() != 1 || h.ple_layers[0] < 1 ||
        h.ple_layers[0] >= c.layers)
        throw std::runtime_error("qwen4_exp: a configuration the kernels do not take");
    if (s.kind == QwKind::kNvfp4 && (c.dim != 2560 || c.inter != 640 || h.shared_inter != 640 || c.experts != 512 || c.topk != 10 ||
                                     h.lv_heads != 48 || h.heads != 24 || h.hc_lowrank != 320))
        throw std::runtime_error("qwen4_exp: the 4-bit checkpoint's kernels take Qwen3.8-Flash-Next's sizes only");
    // the draft head's RoPE: the main model's table (its own theta, text_config.mtp.rope_theta when the config gives one, must be the same)
    if (g.kv.count("mtp.rope_theta") && g.f32("mtp.rope_theta") != h.rope_theta)
        throw std::runtime_error("qwen4_exp: the MTP layer's rope_theta differs from the main model's (one RoPE table)");
    if (g.strs("output_gate_type") != std::vector<std::string>{"sigmoid"} || g.u32("indexer_kv_heads") != 1)
        throw std::runtime_error("qwen4_exp: unexpected attention configuration");
    h.ring = h.conv_kw - 1 + kMaxPos;
    h.ple_ring = (h.ple_kw - 1) * h.ple_dil + kMaxPos;
    c.scratch = c.dim;
    qw_env_default(s, "STBL_HEAD_ROWS", "0");  // the BF16 output head's hook (stbl_hb_open) and the row-read head do not go together
    if (s.kind == QwKind::kNvfp4) qw_nvfp4_switches(s);
    // STBL_DIRECT_SLOT on the BF16 checkpoint (its experts come from the drive): default 1, as Hy4-flash's recipe (the expert cache
    // in host NUMA memory, the reads landing in the slots: no copy from the stage competing with the kernels); =0 turns it off.
    // Set for this load (qw_env_default), before its only read at the expert cache's allocation (core/engine_load.cu), which
    // checks the load's conditions (dslot_alloc: O_DIRECT alignment, slot phase, slots) and prints why when it stays off.
    if (s.kind == QwKind::kBf16) {
        qw_env_default(s, "STBL_DIRECT_SLOT", "1");
        fprintf(stderr, "stbl: qwen4_exp: STBL_DIRECT_SLOT %s (the BF16 checkpoint's default 1 unless set)\n", getenv("STBL_DIRECT_SLOT"));
        // STBL_PF_DEVTMP (core/pf_devtmp.cu, read at the same allocation, only with the direct slots): default 1 where STBL_DIRECT_SLOT
        // is on, the layer-wise prefill's buffers in device memory for each prefill and their slots the cache's again after it; =0 off.
        if (const char *ds = getenv("STBL_DIRECT_SLOT"); ds && ds[0] && atoi(ds)) qw_env_default(s, "STBL_PF_DEVTMP", "1");
        const char *dt = getenv("STBL_PF_DEVTMP");
        fprintf(stderr, "stbl: qwen4_exp: STBL_PF_DEVTMP %s (the BF16 checkpoint's default 1 with STBL_DIRECT_SLOT on, unless set)\n",
                dt && dt[0] ? dt : "unset");
    }
    // STBL_F12 not set on the BF16 checkpoint: the experts' f12 directory beside the checkpoint (its path + ".f12") when it has
    // f12.manifest, set for this load (qw_env_default: gdec_decide and f12_open read it before LoadStep::kLookahead restores it; f12_open
    // checks the manifest against this checkpoint and prints its line); else its off line (res_io.cpp qw_res_io_f12_auto). =0 off;
    // =1 or a directory as before. STBL_F11 set (the experts' F11 form, opened at LoadStep::kWeights by core/f11_store.cu): its off
    // line. STBL_F11 and STBL_F12 both not set (the BF16 checkpoint's default): STBL_F11 is the directory beside the checkpoint (its
    // path + ".f11") when it has f11.manifest (res_io.cpp qw_res_io_f11x_auto prints its line), set for this load; else as above.
    // STBL_F11=0: as above (the f12 directory if there, else the BF16 experts). The default holds whether the experts stream or all fit
    // resident (F11 with its row reads, STBL_QW_F11_ROWRD, reads fewer bytes than the f12 blocks at every width); qw_fit counts the
    // form the load opens.
    const char *f11 = getenv("STBL_F11");
    bool f11_on = f11 && f11[0] && strcmp(f11, "0");
    if (const char *v = getenv("STBL_F12"); s.kind == QwKind::kBf16 && !(v && v[0])) {
        char dir[4096];
        const bool dflt = !(f11 && f11[0]) && qw_res_io_f11x_auto(&m->f, dir, sizeof dir);
        if (dflt) qw_env_default(s, "STBL_F11", dir), f11 = getenv("STBL_F11"), f11_on = true;
        if (f11_on) fprintf(stderr, "stbl: STBL_F12: off (STBL_F11=%s is %s)\n", f11, dflt ? "the default" : "set");
        else if (qw_res_io_f12_auto(&m->f, dir, sizeof dir)) qw_env_default(s, "STBL_F12", dir);
    }
    // The recipe's own defaults on the BF16 checkpoint (QwRecipe::bf16_on, its factory's): each switch 1 where the environment says
    // nothing, for this load (qw_env_default), one line each; =0 off
    if (s.kind == QwKind::kBf16)
        for (const char *k : on)
            if (!getenv(k)) {
                qw_env_default(s, k, "1");
                fprintf(stderr, "stbl: qwen4_exp: %s: the %s recipe's default 1 on the BF16 checkpoint, not set (=0 off)\n", k, type);
            }
    qw_x_switches(s);
    qw_gr_switches(s);
    qw_fold_switches(s);
    qw_qsa_par_switch(s);
    qw_pf_xbatch_switch(s);
    qw_f11rd_switch(s, f11_on);
    qw_xin_early_switch(s);
    qw_f11m_switches(s);
}

// ---------------------------------------------------------------- STBL_F12_RES
// STBL_F12_RES (the BF16 checkpoint; default: on when the directory beside the checkpoint is there; 0: off): the resident BF16
// matrices of a shape the wv12 kernel takes (rows % 4, k % 512: the main model's projections but the Gated Residual's up [10240][320],
// the shared expert's down [2560][640] and its gate [1][2560]; the router and the output head are the core's) resident in their wv12
// form (core/wv12_format.h; stbl/f12resconv.cpp wrote res.bin and, last, res.manifest; model.json's f12res step names the same
// matrices), computed by stbl_gemv_wv_f12 bit for bit as the BF16 matrices (qw_lin, kWV12; the prefill's sub-chunks kMaxPos columns
// a launch). 1: the directory beside the checkpoint (its path + ".f12res"); else that directory; not set: the one beside the
// checkpoint if it has res.manifest, else off. The checks are GLM-5.3-Flash's (res_io.cpp): the manifest names this checkpoint
// (core/derived_store.cu's derived_identity), each matrix the very tensor, shard, offset and shape the load reads, every block's
// row records and CRC32C as it is read, every manifest matrix used and every matrix the load asks for on a line of it,
// STBL_F12_RES_SAMPLE matrices (default 4) decoded at load and compared with the checkpoint's bytes; anything else stops the load
// (no quiet fall back to the BF16 matrices). The 4-bit checkpoint refuses the switch (its projections are MXFP8).
std::vector<std::string> derived_identity(const stbl_model *m, const std::string &ckpt, const std::string &dir, const char *sw,
                                          const char *file, const char *magic, unsigned version, std::string *tag);  // core/derived_store.cu

std::vector<std::string> qw_res_identity(const stbl_model *m, const std::string &ckpt, const std::string &dir, std::string *tag) {
    return derived_identity(m, ckpt, dir, "STBL_F12_RES", "res.manifest", "stbl-f12res", wv12::kVersion, tag);
}

std::vector<std::string> qw_f11res_identity(const stbl_model *m, const std::string &ckpt, const std::string &dir, std::string *tag) {
    return derived_identity(m, ckpt, dir, "STBL_F11_RES", "res.manifest", "stbl-f11res", f11::kVersion, tag);
}

// The STBL_F12_RES directory checked against the checkpoint (res_io.cpp); nullptr when the switch is off.
// STBL_F11_RES (1: the directory beside the checkpoint, its path + ".f11res", written by f12resconv --format f11; else that
// directory; 0 off; unset with STBL_F12_RES unset too: on when that directory has res.manifest, the BF16 checkpoint's default): the
// resident matrices in their F11 form (core/f11_format.h, 11 bits a value, also the shapes wv12 does not take:
// the Gated Residual's up [10240][320], the shared expert's down [2560][640]), computed by stbl_gemv_f11 (n <= kMaxPos) or decoded
// once into QwState::f11_ws for the BF16 prefill GEMM, bit for bit the BF16 matrices' outputs; the checks and the log line are
// STBL_F12_RES's, which it replaces for the load.
QwResIo *qw_res_open(stbl_model *m) {
    const char *f = getenv("STBL_F11_RES");
    const char *v = getenv("STBL_F12_RES");
    const bool dflt = !(f && f[0]) && !(v && v[0]);
    if (dflt) f = qw_res_io_f11_auto(&m->f);
    if (f && f[0] && strcmp(f, "0")) {
        fprintf(stderr, "stbl: STBL_F12_RES: off (STBL_F11_RES=%s is %s)\n", f, dflt ? "the default" : "set");
        char err[1024];
        QwResIo *r = qw_res_io_open(f, &m->f, m, qw_f11res_identity, err, sizeof err, 1);
        if (!r) qw_res_io_error(err);
        return r;
    }
    if (!v || !v[0]) v = qw_res_io_auto(&m->f);
    if (!v || !strcmp(v, "0")) return nullptr;
    char err[1024];
    QwResIo *r = qw_res_io_open(v, &m->f, m, qw_res_identity, err, sizeof err);
    if (!r) qw_res_io_error(err);
    return r;
}

// After the layers: every manifest matrix taken, the sample check, the log line.
void qw_res_close(stbl_model *m, QwResIo *r) {
    if (!r) return;
    char err[1024];
    if (!qw_res_io_close(r, &m->f, err, sizeof err)) qw_res_io_error(err);
}

// NAME.weight [rows][k]: MXFP8 (E4M3 with NAME.weight_scale, E8M0 per 32 stored as U8) or BF16, uploaded as stored; with STBL_F12_RES
// (r) a BF16 matrix of a shape the wv12 kernel takes in its wv12 form (kWV12: w its dense part, s its row records, esc its escapes),
// unless the manifest's skip line names it.
QwLinear qw_linear(const StDir &f, const std::string &name, int rows, int k, QwResIo *r = nullptr) {
    const StTensor &t = need(f, name + ".weight");
    if (t.dims.size() != 2 || t.dims[0] != (uint64_t)k || t.dims[1] != (uint64_t)rows) throw std::runtime_error(name + ": unexpected shape");
    QwLinear l;
    l.rows = rows, l.k = k;
    if (t.type == DT_F8_E4M3) {
        const StTensor &sc = need(f, name + ".weight_scale");
        if (k % 32 || sc.nbytes != (uint64_t)rows * (k / 32) || (sc.type != ~0u && sc.type != DT_F8_E8M0))
            throw std::runtime_error(name + ".weight_scale: not E8M0 per 32");
        l.kind = QwLinKind::kMXFP8, l.w = upload(f, t), l.s = (const uint8_t *)upload(f, sc);
    } else if (t.type == DT_BF16 && r && (qw_res_io_is_f11(r) ? f11::shape_ok(rows, k) : wv12::shape_ok(rows, k))) {
        char err[1024];
        QwResMat x;
        const int got = qw_res_io_find(r, &f, name.c_str(), rows, k, &x, err, sizeof err);
        if (got < 0) qw_res_io_error(err);
        if (!got) return qw_linear(f, name, rows, k);  // left BF16 by the converter's scope (a skip line names this very tensor)
        const void *blk = qw_res_io_read(r, &x, err, sizeof err);
        if (!blk) qw_res_io_error(err);
        void *d;
        CK(cudaMalloc(&d, x.bytes));
        g_uploaded += x.bytes;
        g_up_list.emplace_back(d, x.bytes);
        CK(cudaMemcpy(d, blk, x.bytes, cudaMemcpyHostToDevice));
        if (qw_res_io_is_f11(r)) {
            l.kind = QwLinKind::kF11, l.w = d;
            return l;
        }
        l.kind = QwLinKind::kWV12, l.w = d, l.s = (const uint8_t *)d + wv12::dense_bytes(rows, k);
        l.esc = (const uint16_t *)(l.s + (size_t)rows * wv12::kRec);
    } else if (t.type == DT_BF16) {
        l.kind = QwLinKind::kBF16, l.w = upload(f, t);
    } else {
        throw std::runtime_error(name + ": not MXFP8 or BF16");
    }
    return l;
}

// A BF16 tensor of `count` values, uploaded as stored.
const uint16_t *qw_bf16(const StDir &f, const std::string &name, size_t count) {
    const StTensor &t = need(f, name);
    if (t.type != DT_BF16 || t.nbytes != count * 2) throw std::runtime_error(name + ": not BF16 of " + std::to_string(count));
    return (const uint16_t *)upload(f, t);
}

// An I64 tensor's values (safetensors I64 is not one of the engine's dtypes: checked by size).
std::vector<int64_t> qw_i64(const StDir &f, const std::string &name, size_t count) {
    const StTensor &t = need(f, name);
    if (t.type != ~0u || t.nbytes != count * 8) throw std::runtime_error(name + ": not I64 of " + std::to_string(count));
    std::vector<int64_t> v(count);
    memcpy(v.data(), f.data(t), count * 8);
    return v;
}

// STBL_QW_GR_BF16: NAME in its BF16 form though STBL_F12_RES may have its wv12 block (checked against the manifest as qw_linear checks
// it, not read: res_io.cpp qw_res_io_pass).
QwLinear qw_linear_bf16(const StDir &f, const std::string &name, int rows, int k, QwResIo *r) {
    char err[1024];
    if (r && qw_res_io_pass(r, &f, name.c_str(), rows, k, err, sizeof err) < 0) qw_res_io_error(err);
    return qw_linear(f, name, rows, k);
}

// bf16: STBL_QW_GR_BF16 (the down and inject in their BF16 form; the up as before)
void qw_gr(const StDir &f, const Cfg &c, int lowrank, QwGr &r, const std::string &b, bool inject, QwResIo *res, bool bf16 = false) {
    const int H = c.hc * c.dim;
    r.norm = qw_bf16(f, b + "hc_norm.weight", H);
    r.down = bf16 ? qw_linear_bf16(f, b + "input_mix_weight_down", lowrank, H, res) : qw_linear(f, b + "input_mix_weight_down", lowrank, H, res);
    r.up = qw_linear(f, b + "input_mix_weight_up", H, lowrank, res);
    if (inject)
        r.inject = bf16 ? qw_linear_bf16(f, b + "block_inject_weight", c.hc, H, res) : qw_linear(f, b + "block_inject_weight", c.hc, H, res);
}

// The PLE layer's weights and its n-gram table: one RowTable per part (shard_k: rows of 80 E2M1 code bytes and a companion
// of 10 E4M3 scale bytes, the table's one weight_scale_2; or rows of 160 BF16 values), the hash's constants.
void qw_ple_weights(stbl_model *m, QwLayer &y, const std::string &b, QwResIo *res) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    QwCfg &h = s.c;
    const int H = c.hc * c.dim, heads = (h.ngram - 1) * h.ngram_heads;
    const std::string p = b + "ple.", e = p + "ple_embedding.";
    y.key = qw_linear(f, p + "key_proj", H, c.dim, res);
    y.value = qw_linear(f, p + "value_proj", c.dim, c.dim, res);
    y.norm_key = qw_bf16(f, p + "norm_key.weight", H);
    y.norm_query = qw_bf16(f, p + "norm_query.weight", H);
    y.norm_conv = qw_bf16(f, p + "norm_conv.weight", H);
    y.ple_conv = qw_bf16(f, p + "conv1d.weight", (size_t)H * h.ple_kw);
    y.ple_ring = dalloc((size_t)h.ple_ring * H);
    y.ng_mult = qw_i64(f, e + "layer_multipliers", h.ngram);
    y.ng_off = qw_i64(f, e + "ngram_heads_offsets", heads);
    y.ng_vsz = qw_i64(f, e + "ngram_heads_vocab_sizes", heads);
    const bool q = s.kind == QwKind::kNvfp4;
    if (q) {
        const std::vector<float> s2 = host_f32(f, e + "ngram_embedding.weight_scale_2");
        if (s2.size() != 1) throw std::runtime_error(e + "ngram_embedding.weight_scale_2: not one value");
        y.ng_scale2 = s2[0];
    }
    y.ng.resize(h.ngram_parts);
    int64_t rows = -1;
    for (int k = 0; k < h.ngram_parts; k++) {
        const std::string t = e + "ngram_embedding.shard_" + std::to_string(k) + ".";
        const StTensor &w = need(f, t + "weight");
        if (rows < 0) rows = (int64_t)w.dims.at(1);
        RowTable &r = y.ng[k];
        if (q) {
            const StTensor &sc = need(f, t + "weight_scale");
            if (w.dims.size() != 2 || w.dims[0] != (uint64_t)h.ngram_hd / 2 || w.dims[1] != (uint64_t)rows || w.nbytes != (uint64_t)rows * 80 ||
                sc.type != DT_F8_E4M3 || sc.nbytes != (uint64_t)rows * (h.ngram_hd / 16))
                throw std::runtime_error(t + ": unexpected 4-bit n-gram part");
            r.off[1] = sc.offset, r.bytes[1] = (uint32_t)(h.ngram_hd / 16), r.fd[1] = f.fd[sc.shard], r.shard[1] = sc.shard;
            r.bytes[0] = (uint32_t)(h.ngram_hd / 2);
        } else {
            if (w.type != DT_BF16 || w.dims.size() != 2 || w.dims[0] != (uint64_t)h.ngram_hd || w.dims[1] != (uint64_t)rows)
                throw std::runtime_error(t + ": unexpected BF16 n-gram part");
            r.bytes[0] = (uint32_t)h.ngram_hd * 2;
        }
        r.off[0] = w.offset, r.fd[0] = f.fd[w.shard], r.shard[0] = w.shard;
    }
    h.ngram_part_rows = rows;
    for (int i = 0; i < heads; i++)
        if (y.ng_off[i] < 0 || y.ng_vsz[i] <= 0 || y.ng_off[i] + y.ng_vsz[i] > rows * h.ngram_parts)
            throw std::runtime_error(e + ": n-gram heads beyond the table");
    s.ng_row = y.ng[0].bytes[0] + y.ng[0].bytes[1];
}

// The BF16 checkpoint's fit, at LoadStep::kWeights before anything is uploaded (core/engine_load.cu sizes the expert cache from
// MemAvailable after this step): room = MemAvailable less the core's cache headroom (its formula: STBL_CACHE_HEADROOM_GIB, else
// kTurboBaseGiB + ctx kHostPerPos; plus STBL_CACHE_RESERVE_GIB); need = the checkpoint's tensors the load uploads (the main model's
// and the output head; the draft head's with STBL_DSPARK) + the attention caches and recurrent states of ctx (config's sizes) +
// every routed expert as the cache holds it (its F11 blocks and exceptions by the manifest with STBL_F11, its f12 blocks with STBL_F12,
// else BF16; the draft head's group with STBL_DSPARK; qw_fit_sum).
//  - resident: need <= room. Every expert is warmed into the cache at LoadStep::kLate2 and the drive's machinery has nothing to do:
//    STBL_PREFETCH, STBL_LOOKAHEAD, STBL_WAVE default to 0 and STBL_EMBED_RESIDENT to 1 for this load (qw_env_default: a value set
//    is used as is);
//  - ng_mem: the n-gram table in device memory as well, when need + the table <= room (the experts first: they are read every
//    token, the table 4 KB a position); STBL_QW_ENGRAM_MEM=1 / =0 forces it on / off (the drive's row reads, as before).
// Neither holds for a checkpoint larger than memory: the load goes on as it did (experts and rows from the drive).
void qw_fit(stbl_model *m, QwState &s) {
    const char *f11 = getenv("STBL_F11"), *f12 = getenv("STBL_F12"), *em = getenv("STBL_QW_ENGRAM_MEM");
    const double gib = (double)(1LL << 30);
    if (em && em[0] && strcmp(em, "0") && strcmp(em, "1"))
        throw std::runtime_error(std::string("qwen4_exp: STBL_QW_ENGRAM_MEM=") + em + " is not a value it takes (0 or 1; unset: by memory)");
    // the form f11_open / f12_open will take (STBL_F11 as core/f11_store.cu reads it: "1" the directory beside the checkpoint)
    const std::string &p0 = m->f.paths.at(0);
    const bool on11 = f11 && f11[0] && strcmp(f11, "0"), on12 = f12 && f12[0] && strcmp(f12, "0");
    const std::string d11 = !on11 ? "" : strcmp(f11, "1") ? std::string(f11) : p0.substr(0, p0.rfind('/')) + ".f11";
    const QwFitSum q = qw_fit_sum(m, s, on11 ? QwXf::kF11 : on12 ? QwXf::kF12 : QwXf::kBf16, d11, m->ctx);
    const double head = q.head / gib, rest = q.rest, caches = q.caches, experts = q.experts, table = q.table;
    const uint64_t avail_kb = (uint64_t)(q.avail / 1024);
    const double room = q.room(), need = q.need();
    s.resident = need <= room;
    const bool mem = em && em[0] ? em[0] == '1' : s.resident && need + table <= room;
    s.ng_mem_bytes = mem ? (size_t)table : 0;
    if (s.resident)
        for (const auto &[k, v] : {std::pair<const char *, const char *>{"STBL_PREFETCH", "0"}, {"STBL_LOOKAHEAD", "0"}, {"STBL_WAVE", "0"},
                                   {"STBL_EMBED_RESIDENT", "1"}})
            qw_env_default(s, k, v);
    // STBL_PF_DEVTMP's default (qw_config) gives the prefill buffers' slots to the cache for the experts it streams: with every expert
    // resident there is nothing to stream, and a prefill taking the cache's last slots would evict resident experts; the default is
    // taken back before the cache's allocation reads it (the prefill borrows the slots qw_fit_check keeps for it). Set, it stays.
    if (auto it = std::find(s.env_set.begin(), s.env_set.end(), std::string("STBL_PF_DEVTMP")); s.resident && it != s.env_set.end()) {
        unsetenv("STBL_PF_DEVTMP");
        s.env_set.erase(it);
        fprintf(stderr, "stbl: qwen4_exp: STBL_PF_DEVTMP: its default taken back (every expert resident: the prefill borrows the slots the fit "
                        "keeps for it; =1 sets it)\n");
    }
    fprintf(stderr, "stbl: qwen4_exp: memory fit: %.1f GiB available less %.1f GiB headroom; the load's weights %.1f GiB, caches %.1f GiB, "
                    "every routed expert %.1f GiB (%s), the n-gram table %.1f GiB: %s, the n-gram table %s%s\n",
            avail_kb / (1024.0 * 1024), head, rest / gib, caches / gib, experts / gib, q.form, table / gib,
            s.resident ? "every expert resident (prefetch, look-ahead and waves off by default)" : "experts from the drive",
            mem ? "in device memory, hashed and gathered on the GPU" : "rows read from the drive", em && em[0] ? " (STBL_QW_ENGRAM_MEM)" : "");
}

// qw_fit's resident, checked at LoadStep::kFiles (the cache's slots are allocated, the core has not read STBL_PREFETCH /
// STBL_LOOKAHEAD / STBL_WAVE yet): every routed expert and the slots the layer-wise prefill borrows (none where its buffers have
// device memory of their own, STBL_DIRECT_SLOT's pf_dev, whose slots dslot_alloc took off the cache) must fit in the slots; otherwise
// the defaults qw_fit set for those switches (and STBL_EMBED_RESIDENT) are taken back, the core's own apply, and no expert is
// warmed at kLate2.
size_t qw_pf_bytes(const PfState &p);  // prefill.cu: the bytes the layer-wise prefill borrows from the cache
void qw_fit_check(stbl_model *m, QwState &s) {
    if (!s.resident) return;
    int64_t all = 0;
    for (const ExpertGroup &x : m->xg)
        if (!x.resident) all += x.experts;
    const int64_t borrow = m->lwp && !m->pf_dev ? (int64_t)((qw_pf_bytes(*m->lwp) + m->ec.slot_bytes - 1) / m->ec.slot_bytes) : 0;
    if ((int64_t)m->ec.slots >= all + borrow) return;
    s.resident = false;
    for (const char *k : {"STBL_PREFETCH", "STBL_LOOKAHEAD", "STBL_WAVE", "STBL_EMBED_RESIDENT"}) {
        auto it = std::find(s.env_set.begin(), s.env_set.end(), std::string(k));
        if (it == s.env_set.end()) continue;
        unsetenv(k);
        s.env_set.erase(it);
    }
    fprintf(stderr, "stbl: qwen4_exp: memory fit taken back: the cache has %d slots for %lld experts and %lld slots the layer-wise prefill "
                    "borrows: experts from the drive (prefetch, look-ahead and waves by the core's defaults)\n",
            m->ec.slots, (long long)all, (long long)borrow);
}

// The table load's check sum of a piece: its 8-byte words v_i, w0 the first one's index from the table's start, summed as v_i * (2 (w0 + i)
// + 1) mod 2^64 (kernels_engram.cu stbl_qw_ng_sum computes the same on the device).
uint64_t qw_ng_piece_sum(const uint8_t *p, size_t len, uint64_t w0) {
    uint64_t s = 0;
    for (size_t i = 0; i < len / 8; i++) {
        uint64_t v;
        memcpy(&v, p + 8 * i, 8);
        s += v * (2 * (w0 + i) + 1);
    }
    return s;
}

// STBL_QW_NG_READ (default 1; 0: qw_ng_mem_load's copies piece by piece): the table's parts in pieces of 32 MiB read by pread on
// STBL_QW_NG_THREADS threads (default 8), each thread with two pinned buffers and a stream of its own: a piece is read (O_DIRECT where the
// shard opens with it, the page cache untouched; else buffered, its pages dropped after) while the thread's previous one is copied to its
// place in device memory (cudaMemcpyAsync). STBL_QW_NG_CHECK (default 1; 0 off): every piece summed on the host as it is read and on the
// device after the copies (qw_ng_piece_sum, stbl_qw_ng_sum); a piece whose two sums differ stops the load. False (device memory as it was
// before, the caller copies piece by piece) when the buffers, streams or descriptors cannot be had; a read or copy that fails throws.
struct QwNgRead {
    int threads = 0, direct = 0, shards = 0;  // threads, shards opened with O_DIRECT, shards the parts are in
    size_t pieces = 0;
    double read_s = 0, check_s = 0;  // the reads' and copies' wall time; the check's
    std::vector<double> part_done;   // each part's last piece in, seconds from the start
    bool checked = false;
};
bool qw_ng_mem_read(stbl_model *m, QwLayer &y, size_t part, QwNgRead &o) {
    QwState &s = *qw_of(m);
    const StDir &f = m->f;
    const char *tv = getenv("STBL_QW_NG_THREADS"), *cv = getenv("STBL_QW_NG_CHECK");
    const int T = tv && tv[0] && atoi(tv) > 0 ? std::min(64, atoi(tv)) : 8;
    const bool check = !(cv && cv[0] && !strcmp(cv, "0"));
    const size_t P = (size_t)32 << 20, A = 4096, B = P + 2 * A;  // a piece, the O_DIRECT alignment, a buffer
    struct Piece {
        int k;
        size_t at, len;
    };
    std::vector<Piece> pcs;
    for (size_t k = 0; k < y.ng.size(); k++)
        for (size_t at = 0; at < part; at += P) pcs.push_back({(int)k, at, std::min(P, part - at)});
    std::map<int, int> dfd;  // shard -> its O_DIRECT descriptor (-1: buffered)
    for (const RowTable &r : y.ng)
        if (!dfd.count(r.shard[0])) dfd[r.shard[0]] = ::open(f.paths.at(r.shard[0]).c_str(), O_RDONLY | O_DIRECT);
    std::vector<uint8_t *> buf(2 * T, nullptr);
    std::vector<cudaStream_t> st(T, nullptr);
    std::vector<cudaEvent_t> ev(2 * T, nullptr);
    bool ok = true;
    for (int i = 0; ok && i < 2 * T; i++) ok = cudaMallocHost((void **)&buf[i], B) == cudaSuccess && cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < T; i++) ok = cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking) == cudaSuccess;
    auto release = [&] {
        for (uint8_t *b : buf)
            if (b) cudaFreeHost(b);
        for (cudaEvent_t e : ev)
            if (e) cudaEventDestroy(e);
        for (cudaStream_t x : st)
            if (x) cudaStreamDestroy(x);
        for (auto &[sh, d] : dfd)
            if (d >= 0) ::close(d);
    };
    if (!ok) {
        cudaGetLastError();
        release();
        return false;
    }
    using clk = std::chrono::steady_clock;
    const clk::time_point t0 = clk::now();
    std::vector<uint64_t> hsum(pcs.size(), 0);
    std::vector<double> done(pcs.size(), 0);
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex emu;
    std::string err;
    auto work = [&](int t) {  // a new thread's current device is device 0, the engine's (as its other threads)
        bool used[2] = {false, false};
        for (int c = 0; !failed.load(); c++) {
            const size_t i = next.fetch_add(1);
            if (i >= pcs.size()) break;
            const Piece &p = pcs[i];
            const RowTable &r = y.ng[p.k];
            const int b = c & 1, d = dfd[r.shard[0]];
            if (used[b] && cudaEventSynchronize(ev[2 * t + b]) != cudaSuccess) {
                std::lock_guard<std::mutex> g(emu);
                err = "a copy into device memory failed", failed = true;
                break;
            }
            const uint64_t fo = r.off[0] + p.at, a0 = d >= 0 ? fo / A * A : fo, head = fo - a0;
            const size_t want = d >= 0 ? (head + p.len + A - 1) / A * A : p.len;
            size_t got = 0;
            while (got < head + p.len) {
                const ssize_t n = pread(d >= 0 ? d : r.fd[0], buf[2 * t + b] + got, want - got, (off_t)(a0 + got));
                if (n <= 0) break;
                got += (size_t)n;
            }
            if (got < head + p.len) {
                std::lock_guard<std::mutex> g(emu);
                err = "a read of " + f.paths.at(r.shard[0]) + " came short", failed = true;
                break;
            }
            if (d < 0) posix_fadvise(r.fd[0], (off_t)fo, (off_t)p.len, POSIX_FADV_DONTNEED);
            const size_t dst = (size_t)p.k * part + p.at;
            if (check) hsum[i] = qw_ng_piece_sum(buf[2 * t + b] + head, p.len, dst / 8);
            if (cudaMemcpyAsync((uint8_t *)s.ng_mem + dst, buf[2 * t + b] + head, p.len, cudaMemcpyHostToDevice, st[t]) != cudaSuccess ||
                cudaEventRecord(ev[2 * t + b], st[t]) != cudaSuccess) {
                std::lock_guard<std::mutex> g(emu);
                err = "a copy into device memory could not be queued", failed = true;
                break;
            }
            used[b] = true;
            done[i] = std::chrono::duration<double>(clk::now() - t0).count();
        }
        if (cudaStreamSynchronize(st[t]) != cudaSuccess) {
            std::lock_guard<std::mutex> g(emu);
            err = "a copy into device memory failed", failed = true;
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back(work, t);
    for (std::thread &x : th) x.join();
    o.read_s = std::chrono::duration<double>(clk::now() - t0).count();
    o.threads = T, o.pieces = pcs.size();
    for (auto &[sh, d] : dfd) o.direct += d >= 0;
    o.shards = (int)dfd.size();
    release();
    if (failed) throw std::runtime_error("qwen4_exp: the n-gram table's load (STBL_QW_NG_READ): " + err);
    o.part_done.assign(y.ng.size(), 0);
    for (size_t i = 0; i < pcs.size(); i++) o.part_done[pcs[i].k] = std::max(o.part_done[pcs[i].k], done[i]);
    if (check) {  // the device's sums of the same pieces
        const clk::time_point tc = clk::now();
        const int n = (int)pcs.size();
        std::vector<uint64_t> off(n), len(n), dsum(n);
        for (int i = 0; i < n; i++) off[i] = (uint64_t)pcs[i].k * part + pcs[i].at, len[i] = pcs[i].len;
        uint64_t *dd = nullptr;
        CK(cudaMalloc(&dd, 3 * (size_t)n * sizeof(uint64_t)));
        CK(cudaMemcpy(dd, off.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd + n, len.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
        stbl_qw_ng_sum((unsigned long long *)(dd + 2 * n), s.ng_mem, dd, dd + n, n, m->st);
        CK(cudaMemcpyAsync(dsum.data(), dd + 2 * n, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        CK(cudaFree(dd));
        for (int i = 0; i < n; i++)
            if (dsum[i] != hsum[i])
                throw std::runtime_error("qwen4_exp: the n-gram table's piece " + std::to_string(i) + " (part " + std::to_string(pcs[i].k) +
                                         ", byte " + std::to_string(pcs[i].at) + ") differs in device memory from what was read (STBL_QW_NG_CHECK)");
        // and 64 spans of 4 KiB at spread places against the shard's mapping itself (the reads' offsets, independent of the sums)
        std::vector<uint8_t> got(4096);
        for (int j = 0; j < 64; j++) {
            const Piece &p = pcs[(size_t)j * pcs.size() / 64];
            const size_t x = p.len > got.size() ? (size_t)j * 7919 * 8 % (p.len - got.size()) / 8 * 8 : 0, n2 = std::min(got.size(), p.len);
            const RowTable &r = y.ng[p.k];
            CK(cudaMemcpy(got.data(), (const uint8_t *)s.ng_mem + (size_t)p.k * part + p.at + x, n2, cudaMemcpyDeviceToHost));
            if (memcmp(got.data(), f.map[r.shard[0]] + r.off[0] + p.at + x, n2))
                throw std::runtime_error("qwen4_exp: the n-gram table's part " + std::to_string(p.k) + " at byte " + std::to_string(p.at + x) +
                                         " differs in device memory from the checkpoint (STBL_QW_NG_CHECK)");
        }
        o.check_s = std::chrono::duration<double>(clk::now() - tc).count();
        o.checked = true;
    }
    return true;
}

// The n-gram table into device memory (s.ng_mem_bytes, qw_fit): qw_ng_mem_read's threads (STBL_QW_NG_READ, the default), or the parts in
// their order, each copied in pieces of 256 MiB (stbl_upload_range: through the uploads' stage, or from the shard's mapping with
// STBL_UPLOAD_STAGE=0) whose pages are dropped from the mapping and the page cache right after (the table never sits in the page cache
// as a whole). The parts must be back to back in the table's row order (part k = rows k R .. (k + 1) R - 1).
void qw_ng_mem_load(stbl_model *m, QwLayer &y) {
    QwState &s = *qw_of(m);
    const StDir &f = m->f;
    const size_t part = (size_t)s.c.ngram_part_rows * y.ng[0].bytes[0], piece = (size_t)256 << 20, pg = (size_t)sysconf(_SC_PAGESIZE);
    if (part * y.ng.size() != s.ng_mem_bytes) throw std::runtime_error("qwen4_exp: the n-gram parts do not add up to the table's bytes");
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const clk::time_point t0 = clk::now();
    CK(cudaMalloc(&s.ng_mem, s.ng_mem_bytes));
    g_uploaded += s.ng_mem_bytes;
    double t_copy = 0, t_drop = 0;
    std::vector<double> t_part(y.ng.size());  // each part's copies and drops (the threads: from the part before's last piece in to its own)
    const char *rv = getenv("STBL_QW_NG_READ");
    if (rv && rv[0] && strcmp(rv, "0") && strcmp(rv, "1"))
        throw std::runtime_error(std::string("qwen4_exp: STBL_QW_NG_READ=") + rv + " is not a value it takes (0 or 1; unset or empty: 1)");
    QwNgRead nr;
    const bool asked = !(rv && !strcmp(rv, "0")), threaded = asked && qw_ng_mem_read(m, y, part, nr);
    if (threaded) {
        t_copy = nr.read_s;
        for (size_t k = 0; k < y.ng.size(); k++) t_part[k] = std::max(0.0, nr.part_done[k] - (k ? nr.part_done[k - 1] : 0.0));
    } else {
        for (size_t k = 0; k < y.ng.size(); k++) {
            const RowTable &r = y.ng[k];
            const uint8_t *src = f.map[r.shard[0]] + r.off[0];
            const std::string what = "n-gram part " + std::to_string(k);
            const clk::time_point tk = clk::now();
            for (size_t at = 0; at < part; at += piece) {
                const size_t len = std::min(piece, part - at);
                const clk::time_point ta = clk::now();
                stbl_upload_range((uint8_t *)s.ng_mem + k * part + at, f, r.shard[0], r.off[0] + at, len, what.c_str());
                const clk::time_point tb = clk::now();
                const uintptr_t a = ((uintptr_t)(src + at) + pg - 1) / pg * pg, b = ((uintptr_t)(src + at + len)) / pg * pg;
                if (b > a) madvise((void *)a, b - a, MADV_DONTNEED);
                posix_fadvise(r.fd[0], (off_t)(r.off[0] + at), (off_t)len, POSIX_FADV_DONTNEED);
                t_copy += secs(ta, tb), t_drop += secs(tb, clk::now());
            }
            t_part[k] = secs(tk, clk::now());
        }
    }
    // the parts' seconds summed in 8 bands of consecutive parts (a slowdown that grows as memory fills shows in the later bands)
    std::string bands;
    const size_t nb = std::max<size_t>(1, std::min<size_t>(8, t_part.size())), per = std::max<size_t>(1, (t_part.size() + nb - 1) / nb);
    for (size_t i = 0; i < t_part.size(); i += per) {
        double t = 0;
        for (size_t j = i; j < std::min(t_part.size(), i + per); j++) t += t_part[j];
        char b[32];
        snprintf(b, sizeof b, "%s%.1f", bands.empty() ? "" : " ", t);
        bands += b;
    }
    char how[256];
    if (threaded)
        snprintf(how, sizeof how, "STBL_QW_NG_READ: %zu pieces of 32 MiB read on %d threads, %d of %d shards O_DIRECT; STBL_QW_NG_CHECK: %s",
                 nr.pieces, nr.threads, nr.direct, nr.shards, nr.checked ? "every piece's sums equal on the host and the device" : "off");
    else
        snprintf(how, sizeof how, "STBL_QW_NG_READ: %s, the parts copied piece by piece", asked ? "no pinned buffers or streams" : "0");
    KqNgHash &e = s.ng_hash;
    e.ngram = s.c.ngram, e.heads = s.c.ngram_heads, e.eos = s.c.eos;
    for (int i = 0; i < s.c.ngram; i++) e.mult[i] = y.ng_mult[i];
    for (int i = 0; i < (s.c.ngram - 1) * s.c.ngram_heads; i++) e.vsz[i] = y.ng_vsz[i], e.off[i] = y.ng_off[i];
    fprintf(stderr, "stbl: qwen4_exp: n-gram table in device memory: %zu parts, %.2f GiB in %.1f s (copies %.1f s, page drops %.1f s; parts in %zu bands of %zu: "
                    "%s s); %s%s\n", y.ng.size(), s.ng_mem_bytes / (double)(1LL << 30), secs(t0, clk::now()), t_copy, t_drop, (t_part.size() + per - 1) / per, per,
            bands.c_str(), how, nr.checked ? (" in " + std::to_string((int)(nr.check_s * 1000)) + " ms").c_str() : "");
}

void qw_weights(stbl_model *m) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const std::string P = kQwPre;
    const int ctx = m->ctx, D = c.dim, H = c.hc * c.dim;
    const int QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, V = h.lv_heads * h.lhd;
    const size_t kvb = s.round->kv_fp8 ? 1 : 2, ikb = s.round->idx_key ? 1 : 2;
    const std::unique_ptr<QwResIo, void (*)(QwResIo *)> res(s.kind == QwKind::kBf16 ? qw_res_open(m) : nullptr, qw_res_io_free);
    QwResIo *r = res.get();  // STBL_F12_RES (nullptr: off)
    embed_open(m, need(f, P + "embed_tokens.weight"));
    const StTensor &head = need(f, "lm_head.weight");
    if (head.type != DT_BF16 || head.dims[0] != (uint64_t)D || head.dims[1] != (uint64_t)c.vocab) throw std::runtime_error("unexpected lm_head");
    m->head = upload(f, head);
    qw_gr(f, c, h.hc_lowrank, s.mixer, P + "hyper_connection_mixer.", false, r, s.gr_bf16);
    s.layer.resize(c.layers);
    for (int il = 0; il < c.layers; il++) m->L[il].rl = &s.layer[il];
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        QwLayer &y = s.layer[il];
        const std::string b = P + "layers." + std::to_string(il) + ".";
        y.qsa = h.qsa[il];
        y.ple = std::find(h.ple_layers.begin(), h.ple_layers.end(), il) != h.ple_layers.end();
        qw_gr(f, c, h.hc_lowrank, y.gr[0], b + "attn_hyper_connection.", true, r, s.gr_bf16);
        qw_gr(f, c, h.hc_lowrank, y.gr[1], b + "mlp_hyper_connection.", true, r, s.gr_bf16);
        if (y.qsa) {
            const std::string a = b + "self_attn.";
            y.qidx = s.nqsa++;
            y.q = qw_linear(f, a + "q_proj", 2 * h.heads * h.hd, D, r);
            y.k = qw_linear(f, a + "k_proj", h.kv_heads * h.hd, D, r);
            y.v = qw_linear(f, a + "v_proj", h.kv_heads * h.hd, D, r);
            y.o = qw_linear(f, a + "o_proj", D, h.heads * h.hd, r);
            y.idx_qk = qw_linear(f, a + "indexer.index_qk_proj", (h.idx_heads + 1) * h.idx_dim, D, r);
            y.q_norm = qw_bf16(f, a + "q_norm.weight", h.hd), y.k_norm = qw_bf16(f, a + "k_norm.weight", h.hd);
            y.idx_qn = qw_bf16(f, a + "indexer.q_layernorm.weight", h.idx_dim);
            y.idx_kn = qw_bf16(f, a + "indexer.k_layernorm.weight", h.idx_dim);
            y.kc = dalloc(((size_t)ctx * h.kv_heads * h.hd * kvb + 3) / 4);
            y.vc = dalloc(((size_t)ctx * h.kv_heads * h.hd * kvb + 3) / 4);
            y.ik = dalloc(((size_t)ctx * h.idx_dim * ikb + 3) / 4);
            y.gk = dalloc(((size_t)ctx / h.idx_ratio + 1) * h.idx_dim);
        } else {
            const std::string a = b + "linear_attn.";
            y.gidx = s.ngdn++;
            y.qkv = qw_linear(f, a + "in_proj_qkv", QKV, D, r);
            y.z = qw_linear(f, a + "in_proj_z", V, D, r);
            y.a = qw_linear(f, a + "in_proj_a", h.lv_heads, D, r);
            y.b = qw_linear(f, a + "in_proj_b", h.lv_heads, D, r);
            y.out = qw_linear(f, a + "out_proj", D, V, r);
            y.conv_w = qw_bf16(f, a + "conv1d.weight", (size_t)QKV * h.conv_kw);
            y.A_log = qw_bf16(f, a + "A_log", h.lv_heads), y.dt_bias = qw_bf16(f, a + "dt_bias", h.lv_heads);
            y.gnorm = qw_bf16(f, a + "norm.weight", h.lhd);
            y.S = dalloc((size_t)h.lv_heads * h.lhd * h.lhd);
            y.ring = dalloc((size_t)h.ring * QKV);
        }
        if (y.ple) qw_ple_weights(m, y, b, r);
        if (y.ple && s.ng_mem_bytes) qw_ng_mem_load(m, y);
        gate_bf16(l, f, b + "mlp.gate.weight", c.experts, D);
        l.bias_h.assign(c.experts, 0.f);  // no selection bias: the host top k adds zeros (score + 0 is the score)
        y.sh_gate = qw_linear(f, b + "mlp.shared_expert.gate_proj", h.shared_inter, D, r);
        y.sh_up = qw_linear(f, b + "mlp.shared_expert.up_proj", h.shared_inter, D, r);
        y.sh_down = qw_linear(f, b + "mlp.shared_expert.down_proj", D, h.shared_inter, r);
        y.sh_g = qw_linear(f, b + "mlp.shared_expert_gate", 1, D, r);
        const std::string xp = b + "mlp.experts.";
        if (s.kind == QwKind::kNvfp4) qw_layout_nvfp4(m, xp, c.experts, false, l.xs);
        else qw_layout_bf16(m, xp, c.experts, l.xs);
    }
    if (const uint64_t mv = qw_res_io_max_vals(r); mv && qw_res_io_is_f11(r)) CK(cudaMalloc(&s.f11_ws, mv * 2));  // qw_lin's n > kMaxPos
    qw_res_close(m, r);
    (void)H;
}

// The RoPE table cs [ctx][rot]: per position p the cos of p * inv_freq[i] (i < rot / 2), then the sin; inv_freq[i] = 1 /
// theta^(2 i / rot) in fp32 as torch builds it, p * inv_freq in fp32. gpu (the BF16 checkpoint): the cos / sin as Transformers
// computes them on the GPU, rounded to BF16 (the core's stbl_rope_table_il: cosf / sinf of the fp32 product, its interleaved rows
// taken apart here; the layers round the table to BF16 as they read it, so the values they take are the same); else (the 4-bit
// checkpoint, or the BF16 one with STBL_QW_ROPE_HOST=1) the cos / sin of that fp32 value rounded once to fp32, on the host.
const float *qw_rope_table(int ctx, int rot, double theta, bool gpu, cudaStream_t st) {
    const int half = rot / 2;
    std::vector<float> inv(half), t((size_t)ctx * rot);
    for (int i = 0; i < half; i++) inv[i] = 1.0f / powf((float)theta, (float)(2 * i) / (float)rot);
    if (gpu) {
        float *di = nullptr, *il = nullptr;
        CK(cudaMalloc(&di, inv.size() * 4));
        CK(cudaMalloc(&il, t.size() * 4));
        CK(cudaMemcpy(di, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice));
        stbl_rope_table_il(il, di, rot, ctx, st);  // [ctx][half][cos, sin]
        CK(cudaStreamSynchronize(st));
        std::vector<float> v(t.size());
        CK(cudaMemcpy(v.data(), il, v.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(il));
        CK(cudaFree(di));
        for (size_t p = 0; p < (size_t)ctx; p++)
            for (int i = 0; i < half; i++) t[p * rot + i] = v[(p * half + i) * 2], t[p * rot + half + i] = v[(p * half + i) * 2 + 1];
    } else {
        for (int p = 0; p < ctx; p++)
            for (int i = 0; i < half; i++) {
                const float a = (float)p * inv[i];
                t[(size_t)p * rot + i] = (float)cos((double)a), t[(size_t)p * rot + half + i] = (float)sin((double)a);
            }
    }
    float *d = dalloc(t.size());
    CK(cudaMemcpy(d, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

int cache_warm(stbl_model *m, const uint64_t *keys, int n);  // core/state.cu

// The expert keys of every expert group (the main layers, then the draft head's group when it is loaded; a group kept resident by
// the drafter itself is skipped), for cache_warm: the 4-bit checkpoint keeps them all resident (48 x 512 + 512 = 25,088).
int qw_warm(stbl_model *m) {
    std::vector<uint64_t> keys;
    for (size_t g = 0; g < m->xg.size(); g++)
        if (!m->xg[g].resident)
            for (int e = 0; e < m->xg[g].experts; e++) keys.push_back((uint64_t)g << 32 | (uint32_t)e);
    const int got = cache_warm(m, keys.data(), (int)keys.size());
    if (got < (int)keys.size())
        fprintf(stderr, "stbl: qwen4_exp: %d of %zu experts resident (the cache has %d slots)\n", got, keys.size(), m->ec.slots);
    return (int)keys.size() - got;
}

// The bytes a projection's weights take as stored (kWV12: 12 bits a value).
double qw_lin_bytes(const QwLinear &l) {
    const double v = (double)l.rows * l.k;
    return !l.w ? 0.0 : l.kind == QwLinKind::kBF16 ? 2 * v : l.kind == QwLinKind::kMXFP8 ? v + v / 32 : l.kind == QwLinKind::kF11 ? 1.375 * v : 1.5 * v;
}

// The draft rule's defaults from this load's bytes over the GPU's read rate the calibration measured (calib.json's B). The 4-bit
// checkpoint: only when every expert is resident (load: qw_warm found none missing), the bytes being then what a forward reads.
// The BF16 checkpoint (its experts streamed from the drive): the same bytes, which price a further position's experts as if each
// were in the cache and none shared with the other positions (the experts the positions share lower it, the drive's reads raise
// it); the level comes from the passes from the first one on, and passes over several widths move the slope to theirs.
// Host side (stbl/run.py VerifyCost reads them through the C environment), each only where the environment says nothing, kept
// while this model is loaded (QwState::env_keep; unset when it is freed), one line each:
//   STBL_VPRIOR_AS "a,s" (seconds): the verify cost a + s positions, a from a forward's resident reads (the main layers'
//     projections and Gated Residual sites, the final mixer, the routers, the GDN states read and written; the output head left
//     out), s from a further position's routed experts (top k of every MoE layer's slot, no overlap with the other positions
//     counted). VerifyCost takes it as the cost's shape: its slope until the passes span several widths, its level from the
//     passes themselves;
//   STBL_VPRIOR_SCALE 1 (the 4-bit checkpoint, qw_keep_on; the BF16 one, keep), with that shape: its whole line scaled to the
//     level the passes measure;
//   STBL_VCOST_CARRY 1: what the cost learned (the machine's own seconds) carried from one turn or request to the next in the
//     process;
//   STBL_DRAFT_CAL 1 (the BF16 checkpoint with the draft head; the 4-bit one sets it with qw_keep_on at LoadStep::kLate2): the
//     acceptance curve fitted on the request's own verified drafts (core/draft_cal.h).
// STBL_QW_LEAF (the 4-bit checkpoint's default 1 where its needs below hold, qw_switch_def; 0 off; set on the BF16 one, refused):
// the draft head's runner-up as a leaf of the verify forward (core/leaf.h),
// with this recipe's path state for it (layer.cu, the kernels' leaf column; mtp.cu qw_leaf_adopt). It needs the draft head (the
// rule hangs leaves with its margins only: STBL_CONF_MARGIN, on by default), GDN's convolution fused with its prep (STBL_QW_FUSE), QSA's sdpa form (the official one: not STBL_QW_VLLM_DENSE, not
// STBL_QW_QSA_SPLIT, not STBL_QW_QSA_IDX) and no stall-time guess (STBL_SPEC_PF). STBL_LEAF_T (unset: 1, the draft head's own
// softmax scale): the temperature's prior, which the request's labels move. Leaves are not hung where the leaf's position completes
// an indexer group past the dense range (the leaf would need a pooled key of its own).
void qw_leaf_adopt(void *m, int pos0, int dep, int col, int tok);  // mtp.cu
void qw_leaf_open(stbl_model *m, QwState &s) {
    const bool ok = m->drafter && s.eng.fuse && s.round->rope == kQwFormHfSdpa && !s.qsa_split && !s.qsa_idx && !m->recipe->guesses();
    if (!qw_switch_def(s, "STBL_QW_LEAF", 1, ok)) return;
    if (!m->drafter) throw std::runtime_error("qwen4_exp: STBL_QW_LEAF needs the draft head");
    if (!s.eng.fuse) throw std::runtime_error("qwen4_exp: STBL_QW_LEAF runs GDN's convolution fused with its prep (STBL_QW_FUSE)");
    if (s.round->rope != kQwFormHfSdpa || s.qsa_split || s.qsa_idx)
        throw std::runtime_error("qwen4_exp: STBL_QW_LEAF takes QSA's sdpa form (not with STBL_QW_VLLM_DENSE, STBL_QW_QSA_SPLIT, STBL_QW_QSA_IDX)");
    if (m->recipe->guesses()) throw std::runtime_error("qwen4_exp: STBL_QW_LEAF does not go with the stall-time guess (STBL_SPEC_PF)");
    double t0 = 1;
    if (const char *e = getenv("STBL_LEAF_T"); e && e[0]) {
        char *end = nullptr;
        t0 = strtod(e, &end);
        if (*end || !(t0 > 0) || !std::isfinite(t0)) throw std::runtime_error(std::string("qwen4_exp: STBL_LEAF_T=") + e + " is not a number > 0");
    }
    m->leaf = stbl_leaf_new(t0, s.c.idx_ratio, s.c.idx_budget / s.c.idx_ratio, kMaxPos, qw_leaf_adopt);
    fprintf(stderr, "stbl: STBL_QW_LEAF: 1 (the draft head's runner-up as a leaf of the verify forward; temperature prior %g)\n", t0);
}

// A switch the core reads after the last load step (STBL_DRAFT_CAL, core/engine_load.cu), the host reads after the load
// (STBL_VPRIOR_SCALE, stbl/run.py VerifyCost) or a kernel unit reads at the first forward (STBL_QW_IDX2, kernels_idx2.cu), on by default on the 4-bit checkpoint: unset or empty, "1" while this model is
// loaded (QwState::env_keep, as qw_rule_defaults' values), with one line; set, as they read it ("0" off).
void qw_keep_on(QwState &s, const char *k) {
    if (const char *v = getenv(k); v && v[0]) return;
    setenv(k, "1", 1);
    s.env_keep.push_back(k);
    fprintf(stderr, "stbl: %s: 1 (qwen4_exp's recipe default on the 4-bit checkpoint, not set; %s=0 turns it off)\n", k, k);
}

// Engine side, the draft prices' starting values (core/spec.cu's moving averages; the core starts them from DraftCalib, DeepSeek's
// DSpark): a draft step from its reads (QwState::mtp_step_bytes), the round's fixed part 0 (this head's blocks queue nothing;
// the round's flush is measured from the first round on).
void qw_rule_defaults(stbl_model *m, QwState &s) {
    const Cfg &c = m->c;
    double dense = 0, expert = 0;
    auto gr = [&](const QwGr &r) { dense += qw_lin_bytes(r.down) + qw_lin_bytes(r.up) + qw_lin_bytes(r.inject); };
    for (int il = 0; il < c.layers; il++) {
        const QwLayer &y = s.layer[il];
        for (const QwLinear *l : {&y.qkv, &y.z, &y.a, &y.b, &y.out, &y.q, &y.k, &y.v, &y.o, &y.idx_qk, &y.sh_gate, &y.sh_up, &y.sh_down,
                                  &y.sh_g, &y.key, &y.value})
            dense += qw_lin_bytes(*l);
        gr(y.gr[0]), gr(y.gr[1]);
        if (!y.qsa) dense += 2.0 * s.c.lv_heads * s.c.lhd * s.c.lhd * 4;  // the recurrent state, read and written
        if (m->L[il].kind == LayerKind::kMoE) dense += m->L[il].gate16 ? 2.0 * c.experts * c.dim : 0.0, expert += (double)c.topk * m->L[il].xs.slot;
    }
    gr(s.mixer);
    const double bw = m->calib.b_dev_gbps * 1e9;
    auto keep = [&](const char *k, const std::string &v, const std::string &why) {
        if (getenv(k)) return;
        setenv(k, v.c_str(), 1);
        s.env_keep.push_back(k);
        fprintf(stderr, "stbl: %s: %s (qwen4_exp's recipe default, not set%s; a value set is used as is)\n", k, v.c_str(), why.c_str());
    };
    if (m->drafter && s.kind == QwKind::kBf16) keep("STBL_DRAFT_CAL", "1", "");
    if (bw > 0 && expert > 0) {
        char v[64], why[200];
        snprintf(v, sizeof v, "%.6f,%.6f", dense / bw, expert / bw);
        snprintf(why, sizeof why, ": a forward's resident reads %.2f GB and a further position's experts %.2f GB over the calibrated read "
                 "rate %.0f GB/s", dense / 1e9, expert / 1e9, bw / 1e9);
        keep("STBL_VPRIOR_AS", v, why);
        if (s.kind == QwKind::kNvfp4) qw_keep_on(s, "STBL_VPRIOR_SCALE");
        if (s.kind == QwKind::kBf16) keep("STBL_VPRIOR_SCALE", "1", "; the BF16 checkpoint's, =0 off");
    }
    keep("STBL_VCOST_CARRY", "1", "");
    if (m->drafter && bw > 0 && s.mtp_step_bytes > 0) {
        m->dc_b = 0, m->dc_hm = m->dc_m = s.mtp_step_bytes / bw;
        fprintf(stderr, "stbl: qwen4_exp: the draft rule's step price starts at %.2f ms (%.3f GB a draft step over %.0f GB/s), the round's "
                        "fixed part at 0\n", m->dc_m * 1e3, s.mtp_step_bytes / 1e9, bw / 1e9);
    }
}

void qw_gr_tune(stbl_model *m, QwState &s);  // layer.cu (STBL_QW_GR_SEL)

// stbl_close once no model is open (core/close_ledger.h): the expert pipes' per-stream scratch, which each load's new streams add to.
void qw_pipes_idle() {
    const int x = stbl_qw_xpipe_forget(), sh = stbl_qw_shpipe_forget();
    if (x || sh) fprintf(stderr, "stbl: close: qwen expert pipes' scratch of %d + %d streams freed\n", x, sh);
    if (const size_t b = stbl_qw_qsa_par_forget()) fprintf(stderr, "stbl: close: qwen attention's scratch freed (%.1f MB)\n", b / 1e6);
}

void QwRecipe::load(stbl_model *m, const CkptMeta &g, LoadStep step) {
    if (step == LoadStep::kConfig) {
        stbl_ledger_on_idle(qw_pipes_idle);
        qw_config(m, g, type, bf16_on);
        kind = qw_of(m)->kind;
        qw_of(m)->mtp_hnorm_def = kind == QwKind::kBf16 ? mtp_hnorm_bf16 : 1;
        x_fuse = qw_of(m)->xsw.fuse;
        x_sum_g = qw_of(m)->round->moe_sum == kQwSumGrouped;
        x_old = qw_of(m)->x_old;
        if (const char *sp = getenv("STBL_SPEC_PF"); kind == QwKind::kNvfp4) guess_ok = sp && sp[0];
        // STBL_QW_TIES_LOW=1: the BF16 checkpoint's equal scores ranked by expert (the lower first) instead of torch.topk's order
        torch_ranks = !qw_b_switch(*qw_of(m), "STBL_QW_TIES_LOW") && kind == QwKind::kBf16;
        // STBL_QW_SUM_SEQ=1: the BF16 checkpoint's routing denominator added one by one in rank order instead of torch's tree
        tree_sum = !qw_b_switch(*qw_of(m), "STBL_QW_SUM_SEQ") && kind == QwKind::kBf16;
        return;
    }
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const size_t NP = kMaxPos, D = c.dim, H = (size_t)c.hc * c.dim;
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, V = (size_t)h.lv_heads * h.lhd;
    switch (step) {
    case LoadStep::kWeights:
        if (s.kind == QwKind::kBf16) qw_fit(m, s);
        qw_weights(m);
        // STBL_F11 (default off; 1: the directory beside the checkpoint, its path + ".f11", written by f12conv --format f11; else that
        // directory): the experts' F11 form (core/f11_store.cu checks it and prints its line), read by stbl_f11_cols (qw_f12_gemv) bit
        // for bit as the BF16 experts; the core then leaves STBL_F12 closed. The 4-bit checkpoint refuses it (qw_nvfp4_switches).
        if (s.kind == QwKind::kBf16) {
            const std::string &p0 = m->f.paths.at(0);
            m->f12 = f11_open(m, p0.substr(0, p0.rfind('/')));
        }
        // STBL_QW_ROPE_HOST=1: the BF16 checkpoint's table on the host (double-precision cos / sin) instead of the GPU's cosf / sinf
        s.cs = qw_rope_table(m->ctx, h.rot, h.rope_theta, !qw_b_switch(s, "STBL_QW_ROPE_HOST") && s.kind == QwKind::kBf16, m->st);
        s.hook_st = m->st, s.hook_rs = true;  // ops/router_softmax.cu: the softmax in place of the declared sigmoid, on this stream
        stbl_router_softmax_set(m->st, c.experts, qw_route_variant(s, 1));
        break;
    case LoadStep::kFiles:
        if (s.kind == QwKind::kBf16) qw_fit_check(m, s);
        break;
    case LoadStep::kRows: {  // the n-gram rows: pinned staging [kMaxPos][16][row], the device rows, the ring (none with the table in memory)
        if (s.ng_mem) break;
        const size_t per = (size_t)(h.ngram - 1) * h.ngram_heads;
        CK(cudaMallocHost(&s.ng_stage, NP * per * s.ng_row));
        s.ng_dev = dalloc((NP * per * s.ng_row + 3) / 4);
        const char *eu = getenv("STBL_ENGRAM_URING");
        if (!eu || !eu[0] || atoi(eu)) {
            s.ng_ring.ur = std::make_unique<Uring>();
            ring_setup(*s.ng_ring.ur, (unsigned)(4 * NP * per));  // a row and its companion: two reads
            s.ng_ring.left.assign(1, 0);
        }
        if ((s.ng_early = qw_switch(s, "STBL_QW_NG_EARLY", 1))) {  // ngram.cu qw_ng_early
            if (!s.ng_ring.ur) throw std::runtime_error("qwen4_exp: STBL_QW_NG_EARLY queues the rows on the n-gram ring: not with STBL_ENGRAM_URING=0");
            fprintf(stderr, "stbl: STBL_QW_NG_EARLY: 1 (the next forward's n-gram rows queued as the draft round picks its tokens)\n");
        }
        break;
    }
    case LoadStep::kStream: {  // the Gated Residual's, the sublayer input, qw_lin's scratch
        s.N = dalloc(NP * H), s.G = dalloc(NP * H);
        s.lr = dalloc(NP * h.hc_lowrank), s.lra = dalloc(NP * h.hc_lowrank), s.injl = dalloc(NP * c.hc);
        s.inj[0] = dalloc(NP * c.hc), s.inj[1] = dalloc(NP * c.hc);
        s.x = dalloc(NP * D), s.att = dalloc(NP * D);
        s.lin_ws = dalloc(4 * NP * std::max({QKV, H, (size_t)2 * h.heads * h.hd}));  // A16's [4][n][rows]: q_proj has the most rows
        s.hfin4 = dalloc(NP * H);
        s.sp_N = dalloc(NP * H), s.sp_inj = dalloc(NP * c.hc), s.sp_att = dalloc(NP * D);
        break;
    }
    case LoadStep::kScratch: {  // GDN, QSA, the shared expert, PLE
        const int rr = stbl_qw_gdn_rec_row(h.lv_heads);
        s.qkv = dalloc(NP * QKV), s.qkvc = dalloc(NP * QKV), s.z = dalloc(NP * V);
        s.a = dalloc(NP * h.lv_heads), s.b = dalloc(NP * h.lv_heads);
        s.qn = dalloc(NP * h.lk_heads * h.lhd), s.o = dalloc(NP * V), s.go = dalloc(NP * V);
        s.rec_layer = NP * (size_t)rr;
        for (int q = 0; q < 2; q++) s.rec[q] = dalloc(std::max(1, s.ngdn) * s.rec_layer);
        s.rec_guess = dalloc(s.rec_layer);
        s.qraw = dalloc(NP * 2 * h.heads * h.hd), s.kraw = dalloc(NP * h.kv_heads * h.hd), s.vraw = dalloc(NP * h.kv_heads * h.hd);
        s.q = dalloc(NP * h.heads * h.hd), s.gate = dalloc(NP * h.heads * h.hd), s.kk = dalloc(NP * h.kv_heads * h.hd);
        s.iqk = dalloc(NP * (h.idx_heads + 1) * h.idx_dim), s.iq = dalloc(NP * h.idx_heads * h.idx_dim);
        CK(cudaMalloc(&s.sel, NP * kQwSelCap * sizeof(int)));
        CK(cudaMalloc(&s.nsel, NP * sizeof(int)));
        s.gcap = m->ctx / h.idx_ratio + 1, s.score = dalloc(NP * s.gcap);
        s.qsa_split = qw_switch(s, "STBL_QW_QSA_SPLIT", 2);
        if (s.qsa_split && (!s.round->kv_fp8 || s.round->rope != kQwFormVllm))
            throw std::runtime_error("qwen4_exp: STBL_QW_QSA_SPLIT is the vLLM form on FP8 caches: it needs STBL_QW_KV_FP8=1 and "
                                     "STBL_QW_VLLM_DENSE=1");
        if (s.qsa_split) s.qsa_ws = dalloc((size_t)kQwSplitRows * h.heads * (h.hd + 1));
        s.qsa_idx = qw_switch(s, "STBL_QW_QSA_IDX");
        if (s.qsa_idx && s.round->rope != kQwFormVllm)
            throw std::runtime_error("qwen4_exp: STBL_QW_QSA_IDX is the vLLM form's group scores: it needs STBL_QW_VLLM_DENSE=1");
        s.sg = dalloc(NP * h.shared_inter), s.su = dalloc(NP * h.shared_inter), s.smid = dalloc(NP * h.shared_inter);
        s.sgate = dalloc(NP);
        s.e = dalloc(NP * D), s.key = dalloc(NP * H), s.val = dalloc(NP * D);
        break;
    }
    case LoadStep::kGuess0:  // the stall-time guess's stream exists (core/engine_load.cu)
        // STBL_QW_GUESS_RS=1 (default 0): the guess's router (core/moe_guess.cu spec_front, on m->sp_st) scores by the same softmax
        // as the forward's instead of the declared sigmoid: the same ranks, and routing weights the stall's waves can match (a switch
        // of the BF16 checkpoint, whose experts are read from the drive: qw_b_switch)
        if (qw_b_switch(s, "STBL_QW_GUESS_RS")) {
            stbl_router_softmax_set(m->sp_st, c.experts, qw_route_variant(s, 1));
            s.hook_sp = m->sp_st;
            fprintf(stderr, "stbl: qwen4_exp: STBL_QW_GUESS_RS: the stall-time guess's router scores by the router's softmax\n");
        }
        break;
    case LoadStep::kLookahead:  // STBL_LENS (default off: every expert is resident on the 4-bit checkpoint)
        if (const char *ln = getenv("STBL_LENS"); ln && ln[0]) s.lens = atoi(ln) != 0;
        if (s.lens) s.lens_N = dalloc(NP * H), s.lens_xn = dalloc(NP * D);
        // The environment set and unset here, before the load starts its threads (the io_uring reader, whose first statement is a
        // getenv; the prefetch workers), as stbl.h asks of stbl_open: no getenv walks an array a setenv moves. Every default the core
        // reads at the load has been read by now (the last ones, STBL_LOOKAHEAD and STBL_PREFETCH, just before this step).
        qw_env_restore(s);
        qw_fold_report(m, s);
        if (s.kind == QwKind::kBf16) qw_rule_defaults(m, s);  // the 4-bit checkpoint's waits for qw_warm (kLate2)
        break;
    case LoadStep::kLate2: {  // the output head's BF16 logits (ops/head_bf16.cu); the 4-bit checkpoint's experts all resident
        stbl_hb_open(m->head, c.vocab, c.dim);  // after head_rows_open (core/engine_load.cu); refuses STBL_HEAD_ROWS
        s.hook_head = m->head;
        const int miss = s.kind == QwKind::kNvfp4 || s.resident ? qw_warm(m) : 0;  // every expert resident (qw_fit)
        if (miss && s.xsw.sched)  // still exact (every pair before the sum), only slower
            fprintf(stderr, "stbl: qwen4_exp: STBL_QW_X_SCHED with experts read from the drive: their reads no longer overlap the "
                            "resident experts' kernels\n");
        if (s.xsw.sched && (m->wave || m->ahead > 0))  // refused at kConfig already (qw_x_switches); kept as the last word
            throw std::runtime_error("qwen4_exp: STBL_QW_X_SCHED does not go with the stall's waves or the look-ahead");
        // STBL_QW_IDX2 (kernels_idx2.cu reads it once a process, at the first selection): before this load's first forward
        if (s.kind == QwKind::kNvfp4) qw_keep_on(s, "STBL_QW_IDX2");
        if (s.gr_sel) qw_gr_tune(m, s);  // before any forward and any graph: the choice is part of what a graph captures
        // the 4-bit checkpoint's draft rule defaults (BF16: kLookahead), the bytes while no expert comes from the drive; the reader
        // thread served qw_warm's reads, so it is past its getenv
        if (s.kind == QwKind::kNvfp4 && !miss) qw_rule_defaults(m, s);
        if (s.kind == QwKind::kNvfp4 && m->drafter) qw_keep_on(s, "STBL_DRAFT_CAL");  // the core reads it next (core/engine_load.cu)
        qw_leaf_open(m, s);
        break;
    }
    default:
        break;
    }
}
