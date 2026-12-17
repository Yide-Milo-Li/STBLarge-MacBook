// Hy4-flash state: the fields of stbl_model, Cfg and Layer that only this model has, behind the core's recipe pointers
// (core/engine_types.h RecipeState): stbl_model::rs is the HyState (made at LoadStep::kConfig), Cfg::rc its HyCfg, Layer::rl a
// HyLayer; hy_of gives each typed (models/hy_v4_flash/access.h). Not a compile unit: stbl/model.cu includes it inside the
// anonymous namespace, after core/recipe.h.

struct HyCfg {
    int heads_sparse = 0, heads_swa = 0;  // num_attention_heads, swa_num_attention_heads
    int nope = 0, rope = 0, vdim = 0;     // qk_nope_head_dim, qk_rope_head_dim, v_head_dim (the SWA layers' are the same)
    int q_rank = 0, kv_rank = 0;          // q_lora_rank, kv_lora_rank
    int window = 0;                       // sliding_window (the SWA layers attend to the window - 1 keys before and their own)
    int idx_heads = 0, idx_dim = 0;       // compressed_indexer_num_attention_heads / _head_dim
    int ratio = 0, group_topk = 0;        // compressed_indexer_compress_ratio / _group_topk
    int dense_max = 0;                    // candidate_topk = group_topk * ratio: the indexer runs once the keys outnumber it
    int dense_inter = 0;                  // intermediate_size (layer 0's dense FFN)
    int xw = 0;                           // routed_expert_hidden_size: the routed experts' (latent) width
    float hc_eps = 0, hc_mag = 0;         // hc_eps, hc_magnitude
    std::vector<char> sparse;             // per layer: indexed attention (layer_types), else sliding
    std::vector<char> dense;              // per layer: a dense FFN (mlp_layer_types "dense")
    // Engram
    std::vector<int> eng_layers;          // 0-based layers
    int eng_heads = 0, eng_ngram = 0, eng_hd = 0, eng_pad = 0, eng_fp8 = 0;  // 16 hash heads, n-grams up to 3, 96 per head
    std::vector<uint64_t> eng_primes, eng_mult;  // [layer][2 (ngram - 1)... heads], [layer][ngram]
    std::vector<float> inv_swa, inv_idx;  // the RoPE frequencies (fp32, as the reference computes them)
};

// An MXFP4 copy of a BF16 matrix (stbl_hy_quant_mx4): codes [rows][k / 2], E8M0 scales [rows][k / 32]; w null: none.
struct HyMx4 {
    uint8_t *w = nullptr, *s = nullptr;
    int rows = 0, k = 0;
};
// The matrices the scout's 4-bit front half and step read (STBL_HY_SCOUT_Q4).
enum HyQ4Mat { kQ4Gate, kQ4Qa, kQ4KVa, kQ4Qb, kQ4KVb, kQ4O, kQ4Sh1, kQ4Sh3, kQ4Sh2, kQ4Down, kQ4Up, kQ4Mats };

// Linear::type of a resident matrix in its wv12 form (STBL_F12_RES; models/hy_v4_flash/load.cu): w the dense part, s the row
// records with the escapes after them. Only hy_gemv (res_copy.cu) reads such a Linear.
constexpr uint32_t kHyWv12 = 0x31327677;

struct HyLayer {
    bool sparse = false, dense = false;
    int heads = 0;
    float *hc_fn[2] = {}, *hc_scale[2] = {}, *hc_base[2] = {};  // [0] attention, [1] ffn: F32 [2 hc][hc dim], [2], [2 hc]
    float *in_norm = nullptr, *post_norm = nullptr;             // input_layernorm, post_attention_layernorm
    Linear q_a, q_b, kv_a, kv_b, gate, o;                        // BF16; gate: the output gate (linear_gate)
    float *q_a_norm = nullptr, *kv_a_norm = nullptr, *proj_norm = nullptr, *sinks = nullptr;
    // the compressed indexer (sparse layers)
    Linear idx_q, idx_tk, idx_hw;
    float *idx_kvp = nullptr, *idx_kgp = nullptr, *idx_ape = nullptr, *idx_knorm = nullptr, *idx_tknorm = nullptr;
    // LatentMoE (the router, shared expert and routed experts are the core's: Layer::gate16 / gate_b / bias_h, sh_w*, xs)
    Linear lat_down, lat_up;
    float *combine_norm = nullptr;
    // the dense FFN (layer 0)
    Linear d_gate, d_up, d_down;
    float *fc2_norm = nullptr;
    // Engram
    int engram = -1;
    RowTable eng_rows;  // BF16 rows of eng_hd values (192 bytes)
    Linear eng_key[4], eng_value;
    float *eng_key_b[4] = {}, *eng_value_b = nullptr, *eng_hnorm = nullptr;  // biases; per-head norms [heads][hd]
    float *eng_nkey = nullptr, *eng_nquery = nullptr, *eng_scales = nullptr;  // [hc][dim] each
    float *eng_gamma = nullptr;
    // state: sparse layers: kv [ctx][576] BF16, the index keys tk [ctx][128] BF16, the pooled group keys gk [ctx / ratio + 1][128];
    // sliding layers: kv [window][576] (a ring)
    uint16_t *kv = nullptr, *tk = nullptr;
    float *gk = nullptr;
    float *undo_ring = nullptr;  // sliding layers: the ring's undo rows [kMaxPos][la / 2] (the core places them; stbl_win_write)
    // the indexer's picks of this forward's positions [kMaxPos][group_topk - 1] and per position: whether it used them (else
    // it attended to every key before it); the draft head reads the last kept position's (DFly)
    int *picks = nullptr;
    bool picked[kMaxPos] = {};
    HyMx4 q4[kQ4Mats];  // STBL_HY_SCOUT_Q4: the MXFP4 copies (MoE layers)
};

// The layer-wise prefill's buffers (HyRecipe::pf_alloc in the prefill's memory, core/prefill.h PfAlloc): per position of a pass
// and per sub-chunk; models/hy_v4_flash/prefill.cu.
struct HyPf {
    float *S = nullptr;     // [cap][hc dim]: the pass's streams (after a layer's attention: its res, which pf_back completes)
    float *post = nullptr;  // [cap][hc]: ffn_hc's post coefficients of the layer
    float *dg = nullptr, *du = nullptr, *up = nullptr;  // per sub-chunk: the dense FFN's [sub][dense_inter], the combine's [sub][dim]
    float *gu = nullptr, *dout = nullptr;               // per pair: the experts' gate_up [pairs][2 inter], down [pairs][xw]
    uint8_t *eng_stage = nullptr;                       // pinned [engram layer][cap][heads][hd] BF16: the pass's Engram rows
    std::vector<char> mask;                             // per position: not the padding token (Engram)
    std::unique_ptr<std::atomic<uint8_t>[]> eng_done;   // [engram layer][n]: 1 once the rows are in, 2 failed
    std::future<void> eng_read;
    int n = 0;
};

struct HyState : RecipeState {
    ~HyState() override;  // its Engram ring's descriptor (models/hy_v4_flash/engram.cu)
    HyCfg c;
    std::vector<HyLayer> layer;
    float *rope_swa = nullptr, *rope_idx = nullptr;  // [ctx][rope / 2][cos, sin] (BF16 values)
    float *hc_head_fn = nullptr, *hc_head_scale = nullptr, *hc_head_base = nullptr;
    // per position [kMaxPos][...]: iHC coefficients; the attention's
    float *pre = nullptr, *post = nullptr;
    float *mix_scr = nullptr, *sp_mix_scr = nullptr;     // the split iHC mixes' scratch: the main stream's, the guess's (sp_st)
    bool post_def = false;  // back left ffn_hc's post (h = post * sub + res) to the next layer's mixes (hy_post_defer)
    float *x = nullptr;                                  // the sublayer input (hc_pre + norm) [dim]
    float *qa = nullptr, *qr = nullptr, *q = nullptr;     // q_a out [q_rank], its norm, q_b out [heads][qk]
    float *kv = nullptr;                                 // kv_a out [kv_rank + rope], then the row (norm, RoPE)
    uint16_t *kvs = nullptr;                             // this forward's rows, BF16 [kMaxPos][kv_rank + rope]
    float *gatev = nullptr, *qab = nullptr, *olat = nullptr, *ao = nullptr;  // gate [heads vdim], absorbed q, latent out, output
    float *scores = nullptr;                             // [kMaxPos][heads][dense_max + 8]
    size_t lds = 0;
    // the indexer's
    float *iq = nullptr, *ihw = nullptr, *itk = nullptr, *gscore = nullptr;  // queries [16][128], head weights, token keys, scores
    size_t glds = 0;                                     // gscore's row: ctx / ratio + 8
    // MoE / dense FFN
    float *lat = nullptr, *up = nullptr, *dg = nullptr, *du = nullptr;
    bool eager = false;
    bool guess_check = false;            // STBL_HY_GUESS_CHECK: a graph-form guess checked against the plain one
    long long guess_checks[2] = {};      // compared, differing
    // STBL_LENS (default on): the next layer's router input from the stream after this layer's attention, through the next
    // layer's FFN-site iHC mix and its FFN norm (Recipe::lookahead_input; recipe.cu)
    bool lens = true;
    float *lens_pre = nullptr, *lens_post = nullptr, *lens_t0 = nullptr, *lens_xn = nullptr;  // STBL_HY_EAGER=1 (diagnostic, slow): the reference's unabsorbed eager attention in the forwards
    // the stall-time guess's own (it runs on sp_st beside the main stream's experts, sum and back): iHC coefficients, t0, the
    // attention's output, the stream after it, o_proj's scratch (up), the experts' latent input (STBL_WAVE's expert_input)
    float *sp_pre = nullptr, *sp_post = nullptr, *sp_t0 = nullptr, *sp_sub = nullptr, *sp_res = nullptr, *sp_up = nullptr, *sp_lat = nullptr;
    // STBL_HY_SCOUT_Q4 (default 0: off, no copies): the MXFP4 copies of the attention matrices, the shared expert and the
    // LatentMoE projections (HyLayer::q4, made at load); bit 2: the stall-time guess's front half reads them (bit 1 unused). q4_now: the attention helpers in the current call take the copies (hy_guess_front).
    int scout_q4 = 0;
    bool q4_now = false;
    uint8_t *q4_mem = nullptr;
    size_t q4_bytes = 0;
    int *sc_picks = nullptr;  // the indexer's picks of a call that writes nothing (hy_attention_mid's write false)
    // Engram: the token history (raw ids; core state list hist), the rows read at the forward's start
    std::vector<int64_t> history;
    std::vector<int32_t> lookup;  // engram_layer.lookup_table (the checkpoint's)
    std::vector<uint64_t> eng_off;  // per layer and head: its first row
    uint8_t *eng_stage = nullptr;   // pinned [kMaxPos][engram layer][heads][hd] BF16
    uint16_t *eng_raw = nullptr;    // [kMaxPos][heads][hd] on the device
    float *eng_emb = nullptr, *eng_k = nullptr, *eng_kn = nullptr, *eng_qn = nullptr, *eng_v = nullptr, *eng_main = nullptr;
    std::future<void> eng_read;     // the threads' reads (STBL_ENGRAM_URING=0)
    // STBL_ENGRAM_URING (default on): a forward's rows in one io_uring batch submitted after layer 0's front half is queued
    // (begin_late), a group per Engram layer reaped where the layer needs them; STBL_ENG_DIRECT (default 3; 0 off) bit 1: the
    // layer-wise prefill's rows through the shards' O_DIRECT descriptors, bit 2: the forwards' ring reads likewise (no page
    // cache: random 192-byte rows, each on a page of its own, piled up page cache over a generation, as DeepSeek's did)
    RowRing eng_ring;
    int eng_direct = 3;
    std::vector<char> eng_mask;     // per position of the forward: not the padding token
    int n_last = 0;                 // positions of the last forward (the picks' rows)
    HyPf pf;                        // the layer-wise prefill's
    // --parallel (models/hy_v4_flash/conc.cu): slots: sequence slots are open (from stbl_conc_open): every attention as plain launches
    // in front part 1, in each slot's forwards and the batched ones (hy_graph_attn false, the graph variant 3's segments: no captured
    // graph holds one slot's cache addresses); conc: a batched forward runs (its begin to the next slot load): its Engram rows read by
    // the batch's begin
    bool slots = false, conc = false;
};
