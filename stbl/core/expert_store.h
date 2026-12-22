// split_engine.py: stbl/model.cu lines 371-391, moved verbatim (S1 of the generic-engine migration).
// The expert cache, and (S4) the expert segment table; stbl/model.cu includes it inside the anonymous namespace, before
// core/engine_types.h (Layer holds an ExpertLayout).

// The expert segment table (S4 of the generic-engine migration; design 3.5): where each routed expert of a layer (or of a
// draft block) is in the checkpoint and where its bytes go in a cache slot. The checkpoint's layout is kept: the bytes a
// slot holds are the bytes on the drive, and the expert kernels read them there. A segment is one stretch of the slot
// read from one place of one shard, with or without its scales: with them (sdiv > 0) every piece of codes reads the
// codes' scales too (code bytes / sdiv, at the scale offset), so a piece is at most two reads. The recipe fills the
// table at load (DeepSeek-V4.1: expert_srcs, three matrices of MXFP4 codes + E8M0 scales in one shard; Hy4-flash would
// give two segments without scales in two shards, GLM-5.3 its FP8 weights and their 128 x 128 block scales as segments
// of their own). Every expert of a layer has the same segments; only the file offsets differ (src).
constexpr int kExpSegs = 6;

struct ExpSeg {
    uint64_t at = 0;        // the codes' offset in the slot
    uint64_t bytes = 0;     // code bytes
    uint64_t scale_at = 0;  // the scales' offset in the slot (sdiv > 0)
    uint32_t sdiv = 0;      // code bytes per scale byte (16: MXFP4, 32 values per E8M0 byte); 0: no scales. At least 16
                            // (a piece's scales fit the reader stage's kPiece / 16)
    int8_t mat = 0;         // the matrix it belongs to (STBL_EXPERT_EARLY: gate / up before down)
    // Resident companion scales (GLM-5.3: FP8 128 x 128 block scales, stored far from their codes in the shard): cs_bytes per
    // expert from the host table ExpertLayout::cs_host[segment] (pinned, [experts][cs_bytes]), copied to the slot at cs_at
    // when the segment's first piece lands (the reads take the codes only). 0: none.
    uint64_t cs_at = 0;
    uint32_t cs_bytes = 0;
};

struct ExpSrc {
    int shard;
    uint64_t w, s;  // file offsets of a segment's codes and of their scales
};

struct ExpertLayout {
    int nseg = 0, matrices = 0;
    ExpSeg seg[kExpSegs];
    std::vector<ExpSrc> src[kExpSegs];  // [segment][expert]
    uint64_t mat_at[3] = {};            // each matrix's offset in the slot (the expert kernels read matrix k at slot + mat_at[k])
    uint64_t slot = 0;                  // bytes of an expert in the slot
    uint64_t piece_read = 0;            // bytes a full piece reads (codes and scales; STBL_SPEC_WAIT's estimate)
    const uint8_t *cs_host[kExpSegs] = {};  // the segments' resident companion scales (ExpSeg::cs_bytes), [expert][cs_bytes]
};

// An expert group (design 3.5): the experts the cache keys under one number (key = group << 32 | expert): the main model's
// layers 0 .. layers - 1, then the draft head's (DeepSeek's DSpark blocks: layers + block). The core's table of them
// (stbl_model::xg, built at load) gives each group's segment table and expert count; a drafter's experts kept resident
// (STBL_DRAFT_RESIDENT) are never read into the cache.
struct ExpertGroup {
    const ExpertLayout *xs = nullptr;
    int experts = 0;
    bool resident = false;
};
#define STBL_EXPERT_GROUPS 1  // (host-only checks tell the trees apart by it)

// A group of the layer-wise prefill's routed experts (ExpertOp::batch; core/prefill_pass.cu): expert g, in slot[g], has the
// pairs q0[g] .. q0[g] + cnt[g] - 1 of the pair arrays the core filled on the device (PfState xi / yi / wts: each pair's row of
// the experts' input p.xq, its row of the outputs p.eo, position * topk + rank, and its routing weight); q pairs in all,
// widest the most pairs of one item. An expert of more than 2048 pairs comes as several items: tot[g] is all the pairs item g's
// expert has in the pass (null: not given).
struct ExpertBatch {
    int ne = 0, widest = 0, q = 0;
    const uint8_t *const *slot = nullptr;
    const int *q0 = nullptr, *cnt = nullptr;
    const int *tot = nullptr;
};

// The routed experts' arithmetic (S4 of the generic-engine migration; design 3.2): a function table per layer that the
// recipe gives at load (Recipe::expert_op, kept in Layer::xop) and the core's MoE loops call directly (moe's run_set,
// wave_launch, the stall-time guess's sum; DeepSeek's draft head too). The core batches the routed (position, rank) pairs
// by expert as columns; every op computes each column as a one-column call would, so the batching never changes a value.
// Matrix k of an expert is at its slot + ExpertLayout::mat_at[k].
// The experts work at width Cfg::xw (their input and output; the model width but for LatentMoE, Recipe::expert_width).
// Forms (design 3.2; the core's MoE loop moe() has the branches, the load refuses what the other loops lack, see load):
//   matrices 3: gate, up, down (the core runs gate and up of ne experts as 2 ne matrices of one launch);
//            2: gate and up merged in one matrix of 2 inter rows (gate, then up; Hy4-flash), act2 reads its halves.
//   at kInAct: act multiplies the routing weights in; kOnOutput: act gets none, sum multiplies them onto the outputs.
//   sum_ids: sum takes the routed expert ids (Hy4-flash's reference adds by expert id, each output rounded to BF16 first).
//   sum_order: kRecipe, the recipe's sum and pf_sum; kTorchTopk, the core's (core/moe_sched.cu op_sum, sum and pf_sum null).

// The order the routed experts' outputs are added in (ExpertOp::sum_order).
enum class SumOrder : uint8_t {
    kRecipe,     // the recipe's ExpertOp::sum / pf_sum (DeepSeek-V4.1: fp32, rank order, its own kernels)
    kTorchTopk,  // the core's: per position the terms in topk_hand_order (core/router.h; the order torch.topk(sorted=False)
                 // hands them over, as Transformers' grouped_mm experts add them), eo * w (kOnOutput, sum_ids) in sum_lanes
                 // accumulators with sum_flags (stbl_moe_sum_wx), shared added last; Hy4-flash, GLM-5.3-Flash
};

struct ExpertOp {
    int matrices;
    WeightAt at;
    bool early_ok;  // STBL_EXPERT_EARLY: an expert's gate / up may run once their pieces are in, down once all are
    bool sum_ids;   // sum (and pf_sum) get the routed ids
    // the experts' input from the FFN input x (count values), out of place (DeepSeek: FP8 per 32)
    void (*in_quant)(float *dst, const float *x, int count, cudaStream_t st);
    // n <= kMxBatch matrices of rows x k at w[j], matrix j with nc[j] <= 8 columns x[j * 8 + c] -> y[j * 8 + c]
    void (*gemv)(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y,
                 int n, int rows, int k);
    // cnt <= kMxBatch consecutive pairs of `inter` values: mid = act(g, u) times the pair's weight w[c]; with q also
    // quantized as the down projection reads it (STBL_FUSE bit 2), else mid_quant follows
    void (*act)(float *mid, const float *g, const float *u, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st);
    void (*mid_quant)(float *mid, int count, cudaStream_t st);
    // matrices 2: cnt pairs' merged gate / up rows gu [cnt][2 inter] -> mid, as act
    void (*act2)(float *mid, const float *gu, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st);
    // out [n][dim] = shared [n][dim] + the pairs' outputs eo [n][K][dim] (DeepSeek: fp32, added in rank order); w: kOnOutput's
    // routing weights [n][K] (host; else null); ids: with sum_ids the routed experts [n][K] in rank order (host; else null).
    // LatentMoE (dim = Cfg::xw below the model width): shared is null, the recipe's expert_combine adds it (core moe_sum).
    void (*sum)(float *out, const float *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim,
                cudaStream_t st);
    // The layer-wise prefill's form (core/prefill_pass.cu), bit for bit the decode path's: a group of experts over many pairs
    // (ExpertBatch), each pair's output into its row of p.eo (bf16: the values the decode path's sum adds); and that sum,
    // out [n][dim] = shared + eo [n][K][dim] (bf16)
    void (*batch)(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);
    // (kOnOutput: batch leaves the weights out, pf_sum gets them as sum does, w host [n][K]; LatentMoE: shared null, the
    // recipe's pf_combine adds it)
    void (*pf_sum)(float *out, const void *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim,
                   cudaStream_t st);
    SumOrder sum_order = SumOrder::kRecipe;
    // kTorchTopk: the accumulators torch's sum(dim=1) keeps on the GPU (Hy4-flash, GLM-5.3-Flash: 4, measured by
    // test_hy4_ops.py / test_glm_ops.py) and stbl_moe_sum_wx's flags (1 BF16 terms, 2 the sum in BF16 before the shared FFN)
    int sum_lanes = 1, sum_flags = 0;
    // The same arithmetic on f12 blocks (STBL_F12, stbl_model::f12 set: every MoE layer's slot holds f12 blocks): the load takes
    // it; null, the recipe has none (STBL_F12 refused). gemv's w then points at f12 blocks, the escape list at stbl_model::f12.
    const ExpertOp *f12 = nullptr;
};

struct ExpertCache {
    int slots = 0;
    uint64_t slot_bytes = 0;
    uint8_t *mem = nullptr;
    std::unordered_map<uint64_t, std::pair<int, std::list<uint64_t>::iterator>> where;
    std::list<uint64_t> lru;
    uint64_t hits = 0, misses = 0;
};

// STBL_NURSERY: a pinned slot that an expert is read into and computed from. Its codes keep the cache slot's offsets (matrix
// p at base + the codes' offset in a cache slot) with base at the file's offset within the 4 KiB page, so that O_DIRECT reads
// land in place; the scales are in their own areas, likewise. key ~0: free (or held while abandoned reads land).
struct NurSlot {
    uint64_t key = ~0ull;
    uint8_t *start = nullptr, *base = nullptr, *scale[3] = {};
    int uses = 0;         // routed lookups (a prefetch starts at 0, a demand read at 1)
    uint32_t tick = 0;    // the moe() call that last routed it (its kernels may still run while that call lasts)
    uint32_t gen = 0;     // assignments (nur_age entries of an earlier one are stale)
    int cslot = -1;       // being copied into this cache slot (promotion)
};
