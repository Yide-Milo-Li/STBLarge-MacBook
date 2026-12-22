// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano's state (the mistral_large5 recipe): the fields only this model has, behind the core's recipe pointers
// (core/engine_types.h RecipeState): stbl_model::rs is the Ml5State, Cfg::rc its Ml5Cfg. Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/recipe.h.
//
// The core's layers are the model's 28 MoE blocks (hybrid_layer_pattern's 'E'); the blocks without one (a GDP or attention
// mixer with a dense FFN or none) run in the front half of the next MoE block's layer, and those after the last MoE block in
// final_hidden. The three residual streams are the core's h ([kMaxPos][hc 3][dim]).

struct Ml5Cfg {
    int D = 0, gH = 0, gK = 0, gV = 0, gN = 0, C = 0;  // dim; GDP heads, key and value dims, Householder steps, conv channels
    int aH = 0, aD = 0, iH = 0, iD = 0, topk = 0;      // attention heads and dim; DSA indexer heads, dim, top k
    int dense_inter = 0, sh_inter = 0, xw = 0;         // dense FFN's and shared expert's hidden width, the latent width
    float eps = 0, ieps = 0;                           // RMSNorm's, the indexer's LayerNorm's
    int R = 0;                                         // the convolution ring's rows (3 + kMaxPos at least)
    int gin_rows = 0;                                  // GDP's merged input projection: q k v (C) | wo_gate | w_decay | w_beta
};

enum class Ml5Ffn : uint8_t { kNone, kDense, kMoE };

struct Ml5Block {
    bool attn = false;  // the mixer: sparse MQA, else GDP
    Ml5Ffn ffn = Ml5Ffn::kNone;
    int s = 0, fs = 0;  // the mixer's sublayer index; the FFN's tensors' (a dense FFN's own '-', an MoE's the mixer's)
    int core = -1;      // an MoE block: its core layer
    int gidx = -1;      // a GDP block: its index among them (the record buffers)
    Ml5F3 ar{}, aw{}, aret{};  // attention_connection: read factors bf16(sigmoid(rho)), write 2 sigmoid(w), retention
    Ml5F3 fr{}, fw{}, fret{};  // ffn_connection
    Ml5F3 sr{};                // shortcut_moe_reader
    const float *an = nullptr, *fn = nullptr, *sn = nullptr;  // attention_norm, ffn_norm, shortcut_moe_pre_norm
    // GDP
    const void *gin = nullptr;  // BF16 [gin_rows][D]
    float *cw = nullptr;        // conv [C][4]
    float *A_log = nullptr, *dt_bias = nullptr, *onorm = nullptr;
    const void *gwo = nullptr;  // BF16 [D][gH gV]
    float *S = nullptr;         // the committed recurrent state [gH][gV][gK] fp32
    float *ring = nullptr;      // the last raw convolution inputs [R][C]
    // sparse MQA and its indexer. The MXFP8 weights (qkv, iqb, awo, f1, f2): their served values' e4m3 codes [rows][k] and E8M0
    // exponents *_e [rows][k / 32] (load.cu); *_e null: the served values in BF16
    const void *qkv = nullptr, *iqb = nullptr, *ikw = nullptr, *awo = nullptr;
    const uint8_t *qkv_e = nullptr, *iqb_e = nullptr, *awo_e = nullptr;
    float *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr;
    uint16_t *kv = nullptr;  // [ctx][2 aD] BF16: k | v
    float *ik = nullptr;     // [ctx][132]: the index key's fp8 codes, its scale
    // dense FFN / shared expert (MXFP8, as above); the MoE's latent projections (BF16) and norm
    const void *f1 = nullptr, *f2 = nullptr;
    const uint8_t *f1_e = nullptr, *f2_e = nullptr;
    int inter = 0;
    const void *down = nullptr, *up = nullptr;
    float *rnorm = nullptr;
};

// The scratch rows of a forward ([kMaxPos][...]) or of a layer-wise prefill's sub-chunk ([PfState::sub][...]), the streams and the
// device words they run on: the forward steps (recipe.cu) take one of these, so that the prefill runs the decode path's steps.
struct Ml5Work {
    bool pf = false;            // the prefill's: products through stbl_pf_strided (any count of columns), GDP states committed
    float *S = nullptr;         // the streams [n][3][dim] (a forward: the core's h; the prefill: its rows of the pass)
    float *xn = nullptr;        // an MoE block's x_sc (a forward: the core's xn; the prefill: PfState::xn)
    int *dv = nullptr;          // device words (kernels.h)
    float *rec[2] = {};         // GDP records per parity: [gdp block][kMaxPos][gH][kRec] (the prefill: one [sub][gH][kRec] for both)
    size_t rec_blk = 0;         // floats per GDP block in a record buffer (the prefill: 0, every block the same rows)
    int ga = 0;                 // the prefill: the rows of an indexer selection (isc holds ga rows of ctx scores)
    float *xa = nullptr, *xq = nullptr, *g = nullptr, *conv = nullptr, *qn = nullptr, *o = nullptr, *y = nullptr, *u = nullptr;
    float *aq = nullptr, *iqin = nullptr, *iq = nullptr, *ikwo = nullptr, *iqq = nullptr, *wq = nullptr, *isc = nullptr, *ao = nullptr;
    int *sel = nullptr;
    float *h = nullptr, *hq = nullptr, *xf = nullptr, *lat = nullptr, *rn = nullptr, *upo = nullptr;
};

struct Ml5State : RecipeState {
    Ml5Cfg c;
    std::vector<Ml5Block> blk;
    std::vector<int> moe_blk;   // core layer -> its block
    std::vector<int> first;     // core layer -> the first block its front runs (the blocks before the MoE block without one)
    int tail = 0;               // the first block final_hidden runs
    int ngdp = 0;
    float rd_final[3] = {};     // wide_residual_readout
    Ml5Work w;                  // a forward's (dv, rec and the rows allocated at load)
    Ml5Work pw;                 // the layer-wise prefill's (prefill.cu: allocated per prefill in the borrowed slots)
    float *pf_S = nullptr;      // the prefill: the pass's streams [ncap][3][dim]
    float *pf_eo = nullptr;     // the prefill: the routed experts' weighted outputs fl(w y) [ncap][topk][xw] (fp32, as k_xsum adds them)
    int pf_n = 0;               // the prefill: the pass's positions
    // the prefill's routed experts on the tensor cores (kernels_ml5_xtc.cu): w1's input limbs [pairs][3][xw] and t [pairs][xw / 32],
    // w2's t [pairs][inter / 32] (w2's limbs go into PfState::g, free once act2 has read it)
    int8_t *pf_xl = nullptr;
    float *pf_xt1 = nullptr, *pf_xt2 = nullptr;
    float *pf_mtp = nullptr;    // the prefill with the MTP draft head: its rows, 6 sub dim floats (mtp.cu pf_end), else null
    std::vector<int> tokens;    // the last forward's tokens, the prefill pass's (the MTP draft head's inputs: mtp.cu)
    std::vector<int> pf_tokens;
    FILE *dump = nullptr;  // STBL_ML5_DUMP (diagnostic): each block's streams after it, position 0 of one-position forwards
    double dense_bytes = 0;  // the trunk's resident weights (load.cu ml5_weights): what a forward reads besides the routed experts
    std::vector<std::string> env_keep;  // the draft rule's defaults this load set (load.cu ml5_rule_defaults), unset when it is freed
    ~Ml5State() override {
        for (const std::string &k : env_keep) unsetenv(k.c_str());
    }
};
