// split_engine.py: stbl/model.cu lines 402-817, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, at file scope.


struct Cluster;  // core/cluster.h (cluster support)

struct stbl_model {
    StDir f;        // the checkpoint's shards
    Cfg c;
    std::vector<Layer> L;
    std::vector<ExpertGroup> xg;  // the expert groups (core/expert_store.h): the layers, then the draft head's
    Calib calib;          // the machine's numbers (core/calib.h, measured once into calib.json)
    double resident = 0;  // bytes of the weights the load uploaded (read once per forward: the bound's estimate)
    double bw_state[6] = {};  // STBL_BW_PROBE=2: the machine's state at the load (core/bw_probe.cu; stbl_bw_state)
    bool bw_measured = false;
    void *embed = nullptr, *head = nullptr;  // embed: the table, or with emb.fd[0] >= 0 the rows of this forward [kMaxPos][dim]
    RowTable emb;                             // the table on the drive (core/row_table.h; fd[0] -1: resident), emb_stage pinned rows
    uint8_t *emb_stage = nullptr;
    float *out_norm = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 0, pos = 0;
    std::string err;
    // activations
    float *h, *h2, *res, *xn, *sub, *xq;
    // activations: [kMaxPos][...] per position
    float *t0;
    float *router, *moe_xq, *moe_g, *moe_u, *moe_mid, *moe_out, *moe_eo, *logits;
    float *moe_lat = nullptr;  // LatentMoE (Cfg::xw != dim): the routed experts' sum at their width [kMaxPos][xw] (moe_sum)
    ExpertCache ec;
    // expert readers: one pinned stage and copy stream each; rfd: the shards' O_DIRECT descriptors when direct,
    // else f.fd (buffered)
    std::vector<int> rfd;
    bool direct = false;
    std::vector<uint8_t *> rstage;
    std::vector<cudaStream_t> rstream;
    std::vector<int> last_route;
    // STBL_LOOKAHEAD: guessed experts of layer pred_layer, and whether each was uncached when guessed;
    // la = {uncached guesses, of them routed, misses at guessed layers, of them guessed}
    int ahead = 0, pred_layer = -1;
    float *router2 = nullptr;
    // the look-ahead input (Recipe::lookahead; DeepSeek: STBL_LENS): its scores' events and pinned rows
    cudaEvent_t route2_ev[2] = {};  // by layer parity: the lens scores are in lens_h[parity]
    float *lens_h[2] = {};           // pinned: the lens scores [kMaxPos][experts] by layer parity
    bool lens_now[2] = {};           // by layer parity: moe_front queued the lens (block_front; not stbl_block_test)
    std::vector<int> pred;
    std::vector<char> pred_cold;
    uint64_t la[4] = {};
    // generic: experimental. STBL_DSGUESS: per layer, the draft positions' guesses; per layer {guesses, of them routed, routed,
    // stale-router guesses, of them routed, routed covered by either}
    int dsguess = 0;
    FILE *costlog = nullptr;  // STBL_COSTLOG
    bool cost_ready = false;
    float cost_pred[kMaxPos] = {};
    int cost_act[kMaxPos] = {};
    std::vector<std::vector<std::vector<int>>> dsg_pred;
    std::vector<uint64_t> dsg;
    // STBL_PREFETCH: jobs stay in pf_jobs until their layer consumes them or the slot is evicted; slots
    // come from next_slot (never used), free_slots (cancelled prefetches) or the LRU end
    int prefetch = 0, prefetch2 = 0, next_slot = 0, pf_verify = 0, pf_demote = 0;
    float pf_thresh = 0.f;
    // STBL_EVICT_TAIL (default 1024): evict the lowest decayed use count among this many least recently used (0: LRU).
    // The decay clock is ev_clock() = pos + ev_off: the position within one sequence, and it carries on across
    // stbl_reset / stbl_state_load (ev_off grows by the positions left behind), so it never runs backwards between sequences
    int ev_tail = 0;
    int64_t ev_pos0 = 0, ev_off = 0;
    double ev_half = 128;
    // STBL_EVICT_LONG=G[,TAIL[,HALF]] (default 1024; 0: off): once G positions have followed the last layer-wise prefill (or the
    // sequence's start), the eviction takes the lowest decayed use count among TAIL (default 4096) least recently used with
    // half-life HALF (default 256) positions instead (long outputs: the cache is full and most misses are experts it evicted);
    // the counts are first decayed to the switch with the old half-life. A prefill, stbl_reset or stbl_state_load switches
    // back the same way. In that mode the tail scan looks a slot's prefetch job up only when its count would win.
    int ev_long = 0, ev_long_tail = 4096, ev_tail0 = 0;
    double ev_long_half = 256, ev_half0 = 128;
    int64_t ev_long_from = 0;
    bool ev_long_on = false;
    uint64_t ev_long_switches = 0;
    double ev_scan_ms = 0;               // take_slot: host time in the tail scan, scans, slots looked at
    uint64_t ev_scans = 0, ev_seen = 0;
    std::vector<double> ev_freq;
    // STBL_HEAT_SOFT=RHO[,K] (default 0.5,12; =0 off): in decoding, the unrouted experts at rank r = 7..K (default 12) of a
    // position's ranking also add RHO^(r - 6) uses to the decayed use counts (the largest over the forward's positions)
    double ev_soft = 0.5;
    int ev_soft_k = 12;
    float *router3 = nullptr;
    float *route_h = nullptr;  // pinned: router, router2, router3 scores ([kMaxPos][experts] each)
    cudaEvent_t route_ev[2] = {};  // by layer parity: the next layer's front half may be queued before this one is read
    // STBL_GRAPH: graph_now in a forward that replays them; d_pos its first position; gexec by gkey()
    bool graphs = true, graph_now = false, capturing = false;
    // STBL_FUSE bits (default 3, =0 the plain kernels), read by the recipe's steps (DeepSeek: 1 the attention side's small
    // kernels fused, hc_pre + norm + quantization, q / kv norms with their quantization and RoPE, the output RoPE +
    // quantization; 2 the FFN side's, the routed experts' input quantized by the ffn norm for the shared and the routed
    // experts, SwiGLU + quantization). fuse_xq: bit 2 in this forward (and the model width a multiple of 256).
    int fuse = 3;
    bool fuse_xq = false;
    // STBL_GEMV_MERGE bits: GEMVs that read the same input in one launch (stbl_gemv_multi, bit for bit the separate ones):
    // 1 the router with the look-ahead routers, 2 the shared expert's w1 + w3, 4 wq_a + wkv, 8 the compressor's wkv + wgate
    int gmerge = 15;
    CUdeviceptr d_pos = 0;
    std::unordered_map<uint64_t, cudaGraphExec_t> gexec;
    Predictor pr[3];  // by ahead
    float *pr_one = nullptr, *pr_xs = nullptr, *pr_h = nullptr;
    // STBL_SPEC_LOG / STBL_SPEC_CHECK (spec 1 / 2): scratch stream and buffers, the save area of the attention's cache
    // writes, the guess (sp_rh, pinned) for layer sp_layer with the uncached set and stale scores at guess time
    int spec = 0, sp_layer = -1, sp_nmiss = 0;
    FILE *spec_log = nullptr;
    FILE *guess_log = nullptr;  // STBL_GUESS_LOG
    float *sp_h = nullptr, *sp_sub0 = nullptr, *sp_xn = nullptr, *sp_router = nullptr;
    float *sp_rh = nullptr;
    std::vector<char> sp_cold;
    std::vector<float> sp_stale;
    float sp_wfrac = 0.f, sp_err = 0.f;
    bool sp_ran = false;
    cudaEvent_t sp_t0 = nullptr, sp_t1 = nullptr;
    double sp_ms = 0;
    uint64_t sp_runs = 0, sp_check[2] = {};
    int spec_pf = 4, spec_stale = 0;  // STBL_SPEC_PF, STBL_SPEC_STALE
    int spec_rule = 1, spec_topk = 6;  // STBL_SPEC_RULE, STBL_SPEC_TOPK
    cudaStream_t sp_st = nullptr;
    cudaEvent_t sp_ready = nullptr;
    // STBL_WAVE (default 1, 0: off): the next layer's cached experts for the stall's exact positions (wave_launch); wave_st: launches,
    // pairs computed, pairs used, row differed, position 0 blocked, weight differed, experts skipped, experts computed
    int wave = 0, wave_layer = -1, wave_rows = 0;
    std::vector<std::tuple<int, int, float>> wave_cols;  // pair p (output wave_eo + p * dim): position, expert, weight
    std::vector<uint64_t> wave_pin;                      // keys take_slot skips (pf_mu)
    float *wave_x = nullptr, *wave_xq = nullptr, *wave_g = nullptr, *wave_u = nullptr, *wave_mid = nullptr, *wave_eo = nullptr;
    int *wave_eq = nullptr;  // pinned
    cudaEvent_t wave_ev = nullptr;
    uint64_t wave_st[8] = {};
    uint64_t sp_pf[3] = {};  // guesses on time, late, issued reads
    int spec_min = 1;        // STBL_SPEC_MIN
    float spec_wait = 0.f;   // STBL_SPEC_WAIT
    double disk_bpms = 12.3e6;  // the drive's bytes per millisecond (calib.disk_bpms(), STBL_SPEC_WAIT's read estimate)
    bool spec_wait_auto = false;
    int spec_cap = 32, spec_late = 1, spec_poll = 1, spec_hold = 1, spec_stats = 0;  // STBL_SPEC_CAP / LATE / POLL / HOLD / STATS
    // STBL_SPEC_STATS, by n > 1 and gate (0 last layer, 1 nothing to read, 2 under STBL_SPEC_MIN, 3 under STBL_SPEC_WAIT,
    // 4 guessed): layers, those whose wait (W -> X) took over 0.05 ms, the waits in ms
    uint64_t sp_gate[2][5] = {}, sp_gstall[2][5] = {}, sp_drop = 0, sp_gpu_n = 0;
    double sp_gms[2][5] = {}, sp_host_ms = 0, sp_gpu_ms = 0;  // on-time guesses: queued -> issued (host); all: sp_t0 -> sp_t1
    // STBL_SPEC_LOG, two layers ahead (by target parity): guess and stale scores (pinned), uncached set, layer
    float *sp_router2 = nullptr, *sp_rh2[2] = {}, *sp_st2h[2] = {};
    std::vector<char> sp2_cold[2];
    int sp2_layer[2] = {-1, -1}, sp2_nmiss[2] = {};
    float sp2_wfrac[2] = {};
    uint64_t sp_use[5] = {};  // guessed reads at their layer: routed and landed, routed not landed, unrouted read,
                              // unrouted cancelled; stale-router reads cancelled by the guess
    std::vector<int> free_slots;
    std::unordered_map<uint64_t, std::shared_ptr<PfJob>> pf_jobs;
    std::deque<std::pair<std::shared_ptr<PfJob>, int>> pf_queue;  // (job, piece), best guesses first
    std::deque<std::pair<std::shared_ptr<PfJob>, int>> pf_bg;     // STBL_PF_BG background pieces
    int pf_early = 0;
    int pf_refine = 0;              // STBL_PF_REFINE: drop the next layer's earlier prefetches its new guess leaves out
    uint64_t pf_refined = 0;
    int pf_abandon = 1;             // STBL_PF_ABANDON: stop the reads of a layer's unrouted prefetches at its routing
    uint64_t pf_piece = 0;          // STBL_PF_PIECE: FP4 code bytes per prefetch piece (0: kPiece)
    std::vector<int> pf_free;       // STBL_PF_ABANDON: slots of abandoned prefetches whose last piece has landed (pf_mu)
    uint64_t pf_abandoned = 0;
    int pf_dem = 1;                  // STBL_PF_PROMOTE
    int pf_keep = 0, pf_notake = 0;  // STBL_PF_KEEPQ, STBL_PF_NOTAKE (the paper's ablation; default off)
    // generic: experimental (STBL_PF_DEFER, default off; an offline fit of its traces' C events): pf_defer through pf_idle_copied
    int pf_defer = 0;                // STBL_PF_DEFER
    int pf_defer_from = 0;           // STBL_PF_DEFER_FROM
    std::atomic<int> gpu_wait{0};    // STBL_PF_DEFER: the host waits for reads; the GPU is idle once idle_ev has passed
    cudaEvent_t idle_ev = nullptr;
    uint64_t pf_staged = 0, pf_unused = 0, pf_idle_copied = 0;  // staged pieces, dropped unused, copied while the GPU waited
    uint64_t pf_promoted = 0;
    // stbl_pf_disposition (counters only): pf_promoted split into STBL_PF_PROMOTE's pf_demand and the background class's
    // pf_promote; STBL_PF_DEMOTE's moves to the LRU end; prefetch jobs STBL_PF_EARLY issued before the layer's wait
    uint64_t pf_promo_dem = 0, pf_promo_bg = 0, pf_demoted = 0, pf_early_n = 0;
    // STBL_EXPERT_EARLY=2 (land-and-compute; counters only, the host thread's): gate / up launched before the expert's last
    // piece landed; down launched as soon as the rest landed, ahead of the layer's other missing experts
    uint64_t land_gu = 0, land_down = 0;
    int pf_adapt = 0;                // STBL_PF_ADAPT
    static constexpr int kPaB = 3 * 6 * 2;  // buckets: source x rank band x positions
    // per bucket, totals: issued, on time, late, taken, unrouted read, useful pieces, white pieces, white in flight at routing,
    // polluting misses, held back
    uint64_t pa_cnt[kPaB][10] = {};
    double pa_dec[kPaB][5] = {};     // decayed: issued, useful pieces, white pieces, white in flight, polluting misses
    uint32_t pa_tick[kPaB] = {};
    bool pa_off[kPaB] = {};          // STBL_PF_OFF
    // STBL_PA_CAL (with STBL_PF_ADAPT): fit f (+0 / 1 / 2 / 3) of the read wait gives beta / gamma: 0 y ~ [1 x z]; 1 [1 s x z] (s:
    // several positions); 2 [1 s xd xp z] (x split into demand pieces and the rest of the prefetches being read; beta from xd);
    // 3 [1 x z3], z3 = max(0, z - 3) (the drive serves about 3 pieces ahead of a demand read for free), and each guess's white
    // pieces in flight count by the routing's share above 3. +4: a useful guess's pieces still in flight at its routing count
    // half; +8: not at all (only landed pieces are useful); +16: gamma 0 (a white read costs only its bandwidth). All four fits
    // run and print at close.
    int pa_cal = 0;
    double pa_g[4][6][7] = {};       // the fits' decayed normal equations [features | y]
    double pa_fb[4][2] = {{0.15, 0.12}, {0.15, 0.12}, {0.15, 0.12}, {0.15, 0.12}};  // the fits' beta, gamma
    uint64_t pa_fly[kPaB] = {};      // per bucket: useful pieces still in flight at the routing
    double pa_beta = 0.15, pa_gamma = 0.12, pa_bw = 0.03;  // ms: per demand piece, per white piece ahead, per white piece's bandwidth
    uint64_t pa_waits = 0;
    int pa_by = -1;                  // the bucket whose prefetch is taking a slot
    std::unordered_map<uint64_t, std::pair<int, uint64_t>> pa_evicted;  // experts evicted for a prefetch's slot -> its bucket, pa_evn then
    uint64_t pa_evn = 0;             // evictions so far
    std::mutex pf_mu;
    std::condition_variable pf_cv;
    bool pf_stop = false;
    std::vector<std::thread> pf_threads;
    std::unique_ptr<Uring> ur;  // STBL_URING
    std::atomic<int> demand{0};  // demand reads in flight; prefetch readers wait while it is non-zero
    uint64_t pf[4] = {};         // issued, routed and landed, routed and still reading, cancelled
    // stbl_blocking (always on): the main model's routed experts that were not there to compute: not cached and no prefetch,
    // a prefetch not started taken as demand reads, a prefetch routed before it landed
    uint64_t blk[3] = {};
    // stbl_read_wait (always on): per layer [layers][4], moe()'s waits for its expert reads (queuing them to all in), the
    // stalls among them (over kStallNs), and their nanoseconds
    std::vector<uint64_t> rwait;
    // stbl_guess_stats (always on), by whether the layer stalled (its read wait over kStallNs): the layer's prefetches at its
    // routing [stalled][source: router guess, stall-time guess, both, two ahead][rank band 0, 1, 2, 3, 4-5, 6+][routed and
    // landed, routed still reading, routed not started, unrouted]; the routed ones' lead (routing - issue, ns) by source;
    // the routed experts with no prefetch that had to be read (misses)
    uint64_t gs[2][4][6][4] = {}, gs_lead[2][4] = {}, gs_miss[2] = {};
    uint64_t hs_fwd = 0;  // stbl_head_screen_stats: screened forwards
    // the last forward's positions, and the log of the slots it overwrote (position j, saved copy)
    struct UndoRec {
        float *dst, *saved;
        size_t n;
        int j;
    };
    StateList state;  // the recipe's state list (core/state_list.h)
    // kRecurrent (core/state_list.h): positions of the last forward recorded and kept but not yet folded into the committed
    // recurrent states (a rollback lowers it), and the parity of the record buffers that hold them (each forward flips it)
    int rec_pend = 0, rec_par = 0;
    // STBL_SPEC_LOG / STBL_SPEC_CHECK / STBL_SPEC_PF: the rows of the state a guess's front half writes, saved first and put
    // back after (guess_save / guess_restore): the save area and its records (destination, saved copy, floats)
    float *guess_mem = nullptr;
    size_t guess_cap = 0, guess_used = 0;
    std::vector<std::tuple<float *, float *, size_t>> guess_keep;
    int batch_pos0 = 0, batch_n = 0;
    std::vector<UndoRec> undo;
    float *undo_mem = nullptr;
    size_t undo_cap = 0, undo_used = 0;
    // STBL_HEAD_SCREEN: the FP8 head copy (the draft head's, dh.head8, or its own), per-row bounds, scratch, results [kMaxPos][4]; the
    // last screened forward's top logits (top1_n positions, -1: none); candidate counts per position, fallbacks, and
    // (=2) positions where screening and the full head disagree
    int head_screen = 0, top1_n = -1;
    uint8_t *head8 = nullptr, *head8_s = nullptr;
    uint8_t *head6 = nullptr;  // STBL_HEAD_MX6: the MXFP6 copy the screen reads instead of head8
    float *hs_c = nullptr;
    void *hs_scr = nullptr;
    int *hs_dev = nullptr;
    float top1[kMaxPos] = {};
    std::vector<int> hs_counts;
    uint64_t hs_fallback = 0, hs_bad = 0;
    // the draft head (core/drafter.h): the recipe's drafter (STBL_DSPARK) and the core's draft output head
    std::unique_ptr<Drafter> drafter;
    DraftHead dh;
    // STBL_DS_NOWAIT=mask (bit b: the drafter's group b + 1) and K: on for the current draft; its start's snapshot [group -
    // layers][expert] (nw_stride apart; 0: the drafter has no cached experts) of the experts in the cache
    int nowait = 7, nowait_k = 0, nw_stride = 0;
    bool nw_on = false;
    std::vector<char> nw_have;
    bool draft_alt = false, draft_lazy = false;  // STBL_DRAFT_LAZY
    // STBL_CONF_DYN_VER / STBL_CONF_MARGIN: seconds of the draft's blocks, of the first draft's step (output head + markov)
    // and of a later markov step (moving averages), the rounds' tokens and seconds (decaying sums) and the open round's start
    int conf_dyn_ver = 1, draft_vocab = 0;  // and STBL_DRAFT_VOCAB
    bool conf_margin = true;
    double dc_b = 0.0065, dc_hm = 0.0035, dc_m = 0.0004, rt_tok = 3.2, rt_sec = 0.22, fit_a = 0, fit_s = 0;  // + the caller's last fit
    uint64_t conf_rounds = 0;
    bool round_open = false;
    std::chrono::steady_clock::time_point round_t0;
    bool draft_ext = true, ext_next = false;  // STBL_DRAFT_EXT; the next draft takes the long block
    int ext_nv = 0;  // drafts the last stbl_draft_auto gave
    FILE *conf_log = nullptr;  // STBL_CONF_LOG
    std::vector<int> conf_force, conf_force_blk;  // STBL_CONF_FORCE: the draft count and block of round i (-1 / 0: the rule's)
    int alt[kMaxPos] = {};  // STBL_DRAFT_ALT: runner-up of each draft
    FILE *draft_topk = nullptr;  // STBL_DRAFT_TOPK
    FILE *draft_ext_log = nullptr;  // STBL_DRAFT_EXT_LOG
    FILE *hd_draft = nullptr, *hd_main = nullptr;  // STBL_HEAD_DUMP: output head inputs of the drafts / screened forwards
    FILE *dump = nullptr, *dump_routes = nullptr, *dump_moe = nullptr;
    FILE *dump_attn = nullptr;  // STBL_DUMP_ATTN: each layer's attention input (hc_pre, before the norm), as dump_moe
    // STBL_TRACE: events (ms, kind, layer, expert), appended under tr_mu (the reader thread adds L)
    struct TraceEv {
        double t;
        char k;
        int16_t layer, e;
    };
    bool trace = false;
    std::string trace_path;
    std::mutex tr_mu;
    std::vector<TraceEv> tr;
    std::chrono::steady_clock::time_point tr0 = std::chrono::steady_clock::now();
    // STBL_TIMING
    int timing = 0;
    int test_throw = 0;  // STBL_TEST_THROW=K (stbl/test_throw.py): the K-th forward throws right after Recipe::begin
    std::vector<cudaEvent_t> tev;  // STBL_TIMING=2: this forward's section events and their sections
    std::vector<int> tev_cat;
    size_t tev_n = 0;
    int tcat = T_HC;
    double tsum[T_N] = {};
    std::chrono::steady_clock::time_point tlast;
    PfState *lwp = nullptr;  // layer-wise prefill, unless STBL_PREFILL_LAYERWISE=0 (prefill.cuh)
    // generic: experimental (core/nursery.cu). STBL_NURSERY=<slots> (default 0: off; 64 as measured): experts read from the drive land in pinned nursery slots (cudaMallocHost in chunks, counted against
    // the cache's memory) and the expert kernels read them there; while the host waits for reads with the GPU idle, the oldest
    // nursery experts used at least nur_promote times are copied into cache slots (promoted) and the others dropped, so that
    // nur_keep slots stay free. STBL_NURSERY_PF=0: demand reads only; STBL_NURSERY_PROMOTE (1), STBL_NURSERY_FREE (slots / 8),
    // STBL_NURSERY_IDLE=0: promote without waiting for an idle GPU.
    int nur_n = 0, nur_promote = 1, nur_keep = 0;
    bool nur_pf = true, nur_idle = true;
    int expert_early = 2;  // STBL_EXPERT_EARLY
    // STBL_DIRECT_SLOT (default off; STBL_DIRECT_SLOT=1 turns it on): the expert cache is host NUMA memory (cuMemCreate, mapped for the GPU and the CPU)
    // and the drive reads experts straight into their slots (O_DIRECT; per range the dio_align-aligned middle in place, the
    // unaligned head and tail blocks through the stage, copied by the CPU); a piece has landed at its last completion. The
    // prefill buffers get device memory of their own (pf_dev) instead of borrowed slots. Checked at load (O_DIRECT memory
    // alignment <= 4, every expert's codes and scales at the slot's phase mod 4, MX split layout, no nursery); else off.
    bool dslot = false;
    uint64_t dio_align = 512;
    uint8_t *pf_dev = nullptr;
    uint64_t pf_dev_bytes = 0;
    // generic: experimental (core/nursery.cu): STBL_NURSERY's slots, maps and counters, through nur_stat below
    uint64_t nur_slot_bytes = 0;
    std::vector<std::pair<uint8_t *, size_t>> nur_chunk;  // the pinned chunks (16 slots each)
    std::vector<NurSlot> nur;
    std::unordered_map<uint64_t, int> nur_where;
    std::unordered_map<const void *, const uint8_t *> nur_sc;  // codes of a nursery expert's matrix -> its scales
    std::vector<int> nur_free;
    std::deque<std::pair<int, uint32_t>> nur_age;  // (slot, gen) in the order filled
    std::vector<int> nur_freed;  // pf_mu: slots of abandoned nursery prefetches whose last piece has landed
    std::vector<int> nur_hold;   // promoted experts that this moe() call routed (its kernels may read them): free at the next
    uint32_t nur_tick = 0;
    // Per cache slot, the ds_tick of the last moe() / ds_moe() call whose kernels read it; take_slot skips a slot of the
    // current call (its kernels may still be queued, and the read that refills a slot is outside the stream order: a direct
    // read, or a staged read's copy on its reader stream). The touch-to-front of the call's experts alone is not enough
    // once the eviction scan (STBL_EVICT_TAIL / STBL_EVICT_LONG's tail) reaches the front of the LRU list.
    std::vector<uint32_t> ds_use;
    uint32_t ds_tick = 1;
    uint64_t ds_skip = 0;                   // take_slot: candidates skipped as read by the current call
    MemGuard *mg = nullptr;                 // STBL_MEMGUARD (core/memguard.cu): the running memory guard, when on
    std::unordered_map<int, int> cc_fd;     // STBL_CACHE_CHECK=1: O_DIRECT descriptor -> buffered one
    std::atomic<uint64_t> cc_n{0}, cc_bad{0};  // STBL_CACHE_CHECK: direct pieces compared, differing
    int nur_copying = -1;  // the slot whose promotion copy is queued on nur_st (one at a time)
    cudaStream_t nur_st = nullptr;
    cudaEvent_t nur_ev = nullptr, nur_cev = nullptr;  // the GPU's work before a read wait; the promotion copy's end
    // demand reads, prefetch reads into the nursery, nursery hits, promoted, dropped unused, dropped below nur_promote, reads
    // that found no free slot (to the cache), promoted at a prefill's start
    uint64_t nur_stat[8] = {};
    // the recipe's state (core/engine_types.h RecipeState; made at LoadStep::kConfig), destroyed right after the recipe, before
    // every other member (DeepSeek's Engram read future waits while the rest is still there)
    std::unique_ptr<RecipeState> rs;
    std::unique_ptr<Recipe> recipe;  // the model's recipe (core/registry.cu), made at the start of load
    // The derived expert stores (core/derived_decl.h; at most one a load): new members go after these, in the order they are merged
    EntStore *ent = nullptr;  // STBL_ENT (core/ent_store.cu): the experts read entropy-coded and decoded as they land
    F12Store *f12 = nullptr;  // STBL_F12 (core/f12_store.cu): the experts' f12 form, when the load took it
    // The contiguous copy of the LRU order the eviction scan reads (core/evict_scan.cu; take_slot's choices unchanged): made at
    // the load; every change of ec.lru is followed by evs_front / evs_back / evs_drop
    struct EvScan *evs = nullptr;
    GdecStore *gdec = nullptr;  // STBL_GDEC (core/gdec_store.cu): an x64 directory's store (its demand pieces on the GPU with STBL_GDEC=1)
    // STBL_GDEC_P7 (core/gdec_store.cu gdec_p7_open): the recipe's experts' arithmetic on 7-bit slots (its load puts it here, on the heap)
    // and the arithmetic it stands in for
    const ExpertOp *p7_xop = nullptr, *p7_of = nullptr;
    // STBL_DRAFT_FORGET (core/spec.cu draft()): what the rule's first-draft gate reads keeps 0.9 of its weight a round, as the
    // draft prices' moving averages do; a round the gate skips moves the prices toward the drafter's priors (DraftCalib) and
    // the drafter's online calibration fades the same way (Drafter::round_start), so a skipped head can be tried again
    bool draft_forget = false;
    // The draft rule's prices at the load's end (dc_b, dc_hm, dc_m, rt_tok, rt_sec; the recipe's priors): stbl_reset goes back to them
    double rule0[5] = {};
    std::unique_ptr<DraftCal> dcal;  // STBL_DRAFT_CAL (core/draft_cal.h): the rule's acceptance curve fitted on the request, when on
    // The draft head's runner-up as a leaf of the verify forward (core/leaf.h): made by a recipe that keeps a leaf's path state, when
    // its switch is on; null: the rule and the forward as before
    StblLeaf *leaf = nullptr;
    // STBL_PF_COLDCAP=1 (default 0): a guess's count (STBL_PREFETCH / STBL_PREFETCH_VERIFY) counts the uncached experts it reads,
    // instead of its first entries (cached ones too)
    int pf_coldcap = 0;
    // STBL_PF_DEVTMP=1 (Recipe::pf_devtmp_default, else off; core/pf_devtmp.cu): with STBL_DIRECT_SLOT, the prefill buffers in device memory a prefill,
    // in the room of the cache's last slots (unmapped meanwhile), instead of pf_dev for the whole run
    PfTmp *pft = nullptr;
    // how dslot_alloc made the expert cache's memory, for stbl_close (not dslot, which a load clears when the reads go through the
    // stage): 0 not (cudaMalloc, the ledger's), 1 one host NUMA mapping of ec_map_bytes, 2 STBL_PF_DEVTMP's (pft), 3 STBL_MEMGUARD's
    // bands (mg), 4 STBL_CACHE_BANDS's bands (cb: host NUMA or device memory)
    int ec_map = 0;
    size_t ec_map_bytes = 0;
    uint64_t seq_epoch = 0;  // cluster support: grows whenever the sequence in the engine is replaced (stbl_reset, a state load, a slot switch): a split prefill continues only the sequence the worker followed
    std::vector<uint64_t> use_cnt;  // cluster support, STBL_USAGE_FILE: forwards that routed each main expert [layers][experts]
    std::string use_path;
    Cluster *cl = nullptr;  // cluster support: the link to the expert worker (head), or this worker's own state
    // --parallel (core/conc.cu): the slot handles stbl_conc_open made on this model (a list through stbl_conc::next) and what deletes
    // them at stbl_close (their device buffers are the ledger's); null: none
    void *concs = nullptr;
    void (*concs_free)(stbl_model *m) = nullptr;
    CacheBands *cb = nullptr;  // STBL_CACHE_BANDS (core/lend.cu): the cache's bands and their leases (stbl_mem_borrow)
    SlotPools *sp = nullptr;   // STBL_SLOT_POOLS (core/slot_pools.h): the cache's pools by slot size (nullptr: one size)
    // a forward that failed past its input checks left the sequence half written (a sliding window's ring rows, a recurrent state's
    // fold, a compressor's slots): its forwards, prefills and state saves are refused until stbl_reset or a state load
    // (core/engine_api.cu seq_forward; a slot's own: core/conc.cu). STBL_SEQ_GUARD=0: not refused (a diagnostic).
    bool seq_bad = false, seq_guard = true;
    int test_throw_after = 0;  // STBL_TEST_THROW_AFTER=K: the K-th forward of an entry point runs whole, then fails as if it had thrown
    int test_read_fail = 0, test_read_fail_n = 0;  // STBL_TEST_READ_FAIL=K[:N] (core/read_fail.cu): the calls to go to the last one failed, N
    // cache slots in no list because a read may still write into them after its expert left the cache (core/read_fail.cu): free again once
    // no read is in flight
    std::vector<int> late_slots;
    int pf_reading = 0;  // pf_mu: prefetch_worker's pieces taken off the queue and not done (with io_uring: Uring::pf_busy / bg_busy)
    // what a call points elsewhere for a while and back at its end (the stall-time guess: its stream and buffers), each entry the load's
    // values again: run when a call failed in between (core/read_fail.cu)
    std::vector<std::function<void()>> put_back;
};

// The contiguous copy of the LRU order the eviction scan reads (core/evict_scan.cu), and its counts; plain arrays.
struct EvEnt {
    uint64_t key;
    int32_t slot;
    uint32_t mt;  // == EvScan::tick: in wave_pin or pf_jobs at this scan's start
};

struct EvScan {
    EvEnt *ent = nullptr, *tmp = nullptr;
    int cap = 0, lo = 0, hi = 0, live = 0;
    int32_t *pos = nullptr;  // [group * experts + e]: its place in ent, -1 none
    size_t npos = 0;
    uint64_t E = 0;
    uint32_t tick = 0;
    bool built = false, check = false;
    uint64_t scans = 0, builds = 0, compactions = 0, hooks = 0, tombs = 0;
    uint64_t chk = 0, chk_bad = 0, chk_rejudge = 0, chk_full = 0;
    // STBL_EVICT_PHASE (core/evict_scan.cu, after evs_close; default off): set at the load, read by evs_scan's first test
    int phase = 0, ng = 0;     // on; the expert groups read through the cache
    int32_t *ord = nullptr;    // [group]: its place in a forward's order of those groups, -1 none
    int64_t ph_clk = -1;       // the eviction clock at the last scan, and its steps (one forward's positions each)
    uint64_t ph_fw = 0, ph_scans = 0, ph_known = 0;
    double ph_adv = 0;
};

// The eviction decay clock (see ev_off).
inline int64_t ev_clock(const stbl_model *m) { return m->pos + m->ev_off; }

// STBL_EVICT_LONG: switches the eviction parameters (on: the long-output ones), the counts first decayed to the current clock
// with the half-life in force, so that the uses before and after the switch stay comparable.
void ev_long_set(stbl_model *m, bool on) {
    if (m->ev_long <= 0 || m->ev_long_on == on) return;
    const double f = exp(-(ev_clock(m) - m->ev_pos0) / m->ev_half);
    for (double &v : m->ev_freq) v *= f;
    m->ev_pos0 = ev_clock(m);
    m->ev_long_on = on;
    m->ev_tail = on ? m->ev_long_tail : m->ev_tail0;
    m->ev_half = on ? m->ev_long_half : m->ev_half0;
    m->ev_long_switches += on;
}

// STBL_LOAD_FAIL=<point> (a test of the load's error path, default off): the load throws at that point as a failed step there
// would: files (the checkpoint's files open, the recipe's config read), cache (the expert cache made, the readers' stages and
// descriptors), uring (the io_uring reader made, its thread not started), readers (the reader threads started), end (the whole
// load, the memory guard's sampler started). alloc:K: the load's K-th device or pinned buffer is refused (core/close_ledger.cpp).
inline void load_fail_at(const char *point) {
    const char *v = getenv("STBL_LOAD_FAIL");
    if (v && !strcmp(v, point)) throw std::runtime_error(std::string("STBL_LOAD_FAIL: the load stopped at ") + point);
}

// Private extension entry points used by load, open and close (declarations only).
#include "kc10_api.h"
