// The model recipe (S3 of the generic-engine migration; design 3.2): what a model gives the core's forward. The core
// runs the forward loop, the CUDA graph segments (graph_part, gkey), the MoE (routing, expert cache and reads) and the
// output head; a recipe queues the model's own steps of each layer around them. One subclass per model
// (models/<model_type>/recipe.cu), found by core/registry.cu from config.json. Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/moe_sched.h.
//
// The calls are host-side and a few per layer (about ten, so some hundreds of virtual calls per forward); nothing in a hot
// loop (the per-piece reads, take_slot's scan, the per-position top-k, the experts' columns) goes through a recipe.
//
// A layer, as the core runs it (forward, block_front / block_back in core/engine_graph.cu):
//   layer_input(il)         host, before the front half (DeepSeek: the layer's Engram, the draft head's inputs)
//   front(il, part 0)       graph segment gkey(il, n, 0): may only queue work on m->st (no host sync, no host branch on
//                           the position: graph replays read it from m->d_pos)
//   front(il, part 1)       host, between the segments (DeepSeek: the attention's candidate blocks)
//   front(il, part 2)       graph segment gkey(il, n, 1), as part 0; it leaves the FFN input in m->xn and the stream the
//                           back half adds to in m->res; the core's moe_front follows in the same segment: the routers,
//                           lookahead_input(il) for the next layer's router, shared_ffn(il)
//   front_end(il)           host, after the segments
//   back(il)                after the core's moe (the experts' sum in m->sub): the stream for the next layer
// The layer-wise prefill (S7) has hooks of its own (pf_*, below); the draft head is a Drafter of its own (core/drafter.h, S8).
// The load's steps (core/engine_load.cu), in order. The core does the generic part (the shards, config.json, the recipe's
// steps, the resident bytes' account, the expert cache sized from what is left, the calibration and the derived switches, its
// own buffers); Recipe::load does the model's at each step. A recipe may allocate everything at kWeights; DeepSeek's buffers
// are spread over the steps so that each keeps its place in the allocation order of the load before the recipes (the same
// addresses, so the same CUDA Graph captures, and the same memory account; a host-only check compares them).
enum class LoadStep : uint8_t {
    kConfig,     // config.json into m->c: the core's fields (vocab .. swiglu_limit, scratch) and the recipe's own; no CUDA yet
    kWeights,    // m->ctx, the compute stream and m->L (c.layers entries) exist: the resident weights (upload / upload_f32 count
                 // them), each layer's router (gate16 / gate_w, gate_b, bias_h), shared FFN (sh_w*) and routed experts' segment
                 // table (xs), the embedding (embed_open), the output head and norm, the recipe's per-layer state buffers
    kFiles,      // the expert cache and the expert reads' descriptors (m->rfd, m->direct) exist
    kRows,       // the calibration and the derived switches are in: the recipe's row reads (staging, rings)
    kStream,     // after the stream buffers h, h2, res, xn, sub and the scratch xq
    kScratch,    // after the scratch t0
    kSwitches,   // after the core's MoE buffers and switches, before d_pos
    kLookahead,  // after STBL_LOOKAHEAD / STBL_PREFETCH: the look-ahead input's buffers (Recipe::lookahead decides after it)
    kLate,       // after the read threads, before the logits
    kLate2,      // after the logits
    kGuess0,     // the stall-time guess (STBL_SPEC_PF / STBL_SPEC_LOG): after its stream sp_h
    kGuess1,     // after its sums sp_sub0 and input sp_xn
    kGuess2,     // after its saved state guess_mem
};

class Recipe {
   public:
    virtual ~Recipe() = default;
    virtual const char *name() const = 0;  // the config.json model_type
    // After config.json's records (CkptMeta::open), before the load: the recipe's own records from its files next to the
    // checkpoint or the library (throws when one is missing or does not fit the config).
    virtual void meta(CkptMeta &g, const std::string &dir) const {}
    // The load (core/engine_load.cu) calls load(m, g, step) at each step of LoadStep, in its order; g: config.json's records.
    virtual void load(stbl_model *m, const CkptMeta &g, LoadStep step) = 0;
    // Layer il's FFN (core/engine_types.h): kMoE (the core's routers, experts and shared FFN) or kDense (dense_ffn). The core
    // runs dense layers only before the first MoE layer (the look-ahead and the guesses target the next MoE layer; load
    // refuses other layouts); in the layer-wise prefill through pf_dense.
    virtual LayerKind layer_kind(const stbl_model *m, int il) const { return LayerKind::kMoE; }
    // A dense layer's FFN on its FFN input x (in block_front's second graph segment, where moe_front would run: may only
    // queue work on m->st): its output [n][dim] into m->sub, which back reads.
    virtual void dense_ffn(stbl_model *m, int il, const float *x, int n) {
        throw std::runtime_error(std::string(name()) + ": no dense FFN");
    }
    // The routed experts' width (Cfg::xw; LatentMoE: the latent width) and their input [n][xw] from the FFN input x
    // (LatentMoE: its down-projection, queued on m->st; called before ExpertOp::in_quant).
    virtual int expert_width(const stbl_model *m) const { return 0; }  // 0: the model width
    virtual const float *expert_input(stbl_model *m, int il, const float *x, int n) { return x; }
    // LatentMoE (expert_width() not the model width): the layer's routed experts' sum routed [n][xw] (ExpertOp::sum without the
    // shared FFN) to the layer's FFN output out [n][dim]: its up-projection, the shared FFN's output shared [n][dim] added, and
    // the recipe's norm of the result (Hy4-flash's combine_norm); queued on m->st (also on the guess's stream, as m->st).
    virtual void expert_combine(stbl_model *m, int il, const float *routed, const float *shared, float *out, int n) {
        throw std::runtime_error(std::string(name()) + ": experts at another width than the model's need expert_combine");
    }
    // True when front (part 2) already left the routed experts' input of this forward's layer il in m->moe_xq, as
    // ExpertOp::in_quant would (DeepSeek: STBL_FUSE bit 2, the ffn norm's fused FP8 quantization); the core skips in_quant.
    virtual bool expert_input_ready(const stbl_model *m, int il) const { return false; }
    // The MoE layers' routing rule (core/router.h), from the checkpoint's config.
    virtual RouterSpec router(const CkptMeta &g) const = 0;
    // A forward's start (after the core's checks and undo log reset): embedding, row lookups, the stream's initial value.
    virtual void begin(stbl_model *m, const int *tokens, int n) = 0;
    virtual void layer_input(stbl_model *m, int il, int n) {}
    // STBL_DUMP (diagnostic): true, the stream after layer il is written before layer il + 1's layer_input (a reference's layer
    // output, when layer_input adds to the stream: Hy4-flash's Engram); false (DeepSeek-V4.1's dumps), after it.
    virtual bool dump_before_input() const { return false; }
    virtual void front(stbl_model *m, int il, int n, int part) = 0;
    virtual void front_end(stbl_model *m, int il, int n) {}
    // Host work once layer 0's front half is queued.
    virtual void begin_late(stbl_model *m, int n) {}
    // The next layer's router input [n][dim] from res, the stream after layer il's attention (moe_front, in the second
    // graph segment, when lookahead() and the guesses are on): queued on m->st, returns the buffer. Without one the next
    // layer's router reads this layer's FFN input (router2 beside the router).
    virtual bool lookahead(const stbl_model *m) const { return false; }
    virtual const float *lookahead_input(stbl_model *m, int il, const float *res, int n) { return nullptr; }
    // The shared FFN of layer il on its FFN input x (moe_front, after the router scores' event, in the second graph
    // segment; it runs on the GPU while the host routes): its output [n][dim] into m->moe_out, which the experts' sum adds.
    virtual void shared_ffn(stbl_model *m, int il, const float *x, int n) = 0;
    // The stall-time guess (core/moe_guess.cu; STBL_SPEC_PF, STBL_SPEC_LOG / _CHECK) when guesses(): guess_back puts the stream
    // after layer il into m->sp_h from a sum of its experts (sum [n][dim]; the guess's: without the missing experts' outputs),
    // as back would (queued on m->st); guess_front runs layer t's front half on m->sp_h as front does, on scratch buffers (the
    // state it writes saved and put back with the core's guess_save / guess_restore of the state list, its undo records
    // dropped), and leaves the FFN input in m->sp_xn, which the core's routers score. Without guesses() the load turns the
    // guess off (STBL_SPEC_PF) or refuses it (STBL_SPEC_LOG / _CHECK).
    virtual bool guesses() const { return false; }
    virtual void guess_back(stbl_model *m, int il, const float *sum, int n) {
        throw std::runtime_error(std::string(name()) + ": no stall-time guess");
    }
    virtual void guess_front(stbl_model *m, int t, int n) {
        throw std::runtime_error(std::string(name()) + ": no stall-time guess");
    }
    // Every buffer later positions read (core/state_list.h), in session order: called once at load, after the buffers exist.
    virtual void state(stbl_model *m, StateList &s) const = 0;
    // kRecurrent states (core/state_list.h): queue on m->st the fold of the last forward's kept positions (m->rec_pend of them,
    // in the record buffers of parity m->rec_par) into the committed states, as the recipe's next forward would; the core
    // calls it before a session save and then sets rec_pend to 0.
    virtual void state_fold(stbl_model *m) {
        throw std::runtime_error(std::string(name()) + ": recurrent state without state_fold");
    }
    // The routed experts' arithmetic of layer il (core/expert_store.h), taken once at load into Layer::xop.
    virtual const ExpertOp &expert_op(int il) const = 0;
    virtual void back(stbl_model *m, int il, int n) = 0;
    // After the last layer: the output head's input [n][dim] into m->xn.
    virtual void final_hidden(stbl_model *m, int n) = 0;
    // Part of gkey (0..3): the graph segments' buffers that alternate between forwards.
    virtual uint32_t graph_variant(const stbl_model *m, int il) const { return 0; }
    // The layer-wise prefill (core/prefill_pass.cu): the buffers of the recipe's dense part, allocated through a (whose
    // p.ncap / p.sub give the positions of a pass / of a sub-chunk); called once at load to count them, then per prefill.
    virtual void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {}
    // A pass of n positions from m->pos (m->pos stays there until the pass ends), in the arithmetic of the recipe's decode path
    // (the prefill must be bit for bit the decode path's). pf_begin: the stream's initial value (p.tok_dev holds the tokens),
    // the row reads started; pf_end (ok false: after an exception) waits for them. Per layer: pf_layer, then per sub-chunk of
    // rows j0 .. j0 + sn - 1 (sn <= p.sub) pf_input, the drafter's pf_layer_input, pf_front, which leaves the FFN input in p.xn [sn][dim] (the core's routers read it),
    // and pf_shared: the routed experts' input (ExpertOp::in_quant of p.xn) into p.xq rows j0.., the shared FFN's output
    // into p.shared rows j0..; then the core writes the state the layer leaves after the pass's last position (pf_rows), routes and
    // computes the routed experts, and per sub-chunk pf_back takes their sum with the shared FFN (p.sub_out [sn][dim]) into
    // the stream; pf_layer_end. pf_final: the output head's input of row j into p.xn.
    virtual void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) = 0;
    virtual void pf_layer(stbl_model *m, PfState &p, int il, int n) {}
    virtual void pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {}  // as layer_input
    virtual void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) = 0;
    virtual void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) = 0;
    // The pass's rows of layer il's state entry s (kRing / kSlot): row j = position m->pos + j, or nullptr (not written by the
    // pass); the core writes the last positions' rows into the entry after the layer (pf_write_state).
    virtual const float *pf_rows(stbl_model *m, PfState &p, int il, const StateEntry &s) { return nullptr; }
    virtual void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) = 0;
    // A dense layer (layer_kind kDense) in the layer-wise prefill, when pf_dense_layers(): per sub-chunk after pf_front, its FFN
    // on p.xn [sn][dim] into p.shared rows j0.. (bit for bit dense_ffn's); no routers, no routed experts; the core copies the
    // rows into p.sub_out for pf_back. Without pf_dense_layers() the load refuses the prefill for a model with dense layers.
    virtual bool pf_dense_layers() const { return false; }
    virtual void pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) {
        throw std::runtime_error(std::string(name()) + ": no dense layers in the layer-wise prefill");
    }
    // LatentMoE (expert_width() not the model width) in the layer-wise prefill, when pf_combines(): per sub-chunk the routed
    // experts' sum p.lat [sn][xw] (ExpertOp::pf_sum without the shared FFN) with the shared FFN's output (p.shared rows j0..)
    // into p.sub_out [sn][dim], bit for bit expert_combine's. Without pf_combines() the load refuses the prefill for such a model.
    virtual bool pf_combines() const { return false; }
    virtual void pf_combine(stbl_model *m, PfState &p, int il, int j0, int sn) {
        throw std::runtime_error(std::string(name()) + ": no LatentMoE combine in the layer-wise prefill");
    }
    // false: the recipe has no layer-wise prefill; the load leaves it off and stbl_prefill runs forwards of kMaxPos positions.
    virtual bool pf_layerwise() const { return true; }
    virtual void pf_layer_end(stbl_model *m, PfState &p, int il) {}
    virtual void pf_final(stbl_model *m, PfState &p, int j) = 0;
    virtual void pf_end(stbl_model *m, PfState &p, bool ok) {}
    // Before a forward or a prefill pass touches the host history: wait for the recipe's background work of a forward that
    // threw (DeepSeek: the Engram row read of STBL_ENGRAM_URING=0), so that it does not race the history being cut back.
    virtual void quiesce(stbl_model *m) {}
    // The draft head (STBL_DSPARK at open; core/drafter.h), made once the main layers are loaded, before the expert cache is
    // sized (its resident weights count): nullptr when the model has none. slot: the bytes of a cache slot.
    virtual std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) { return nullptr; }
    // stbl_close, once the core's read threads have stopped: the recipe's own rings and threads.
    virtual void close(stbl_model *m) {}
    // stbl_block_test: one layer at position pos on the caller's stream (its layout is the recipe's); returns 0.
    virtual int block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in, float *h_out,
                           float *pre_out, int stage) {
        throw std::runtime_error(std::string(name()) + ": no layer test (stbl_block_test)");
    }
    // The layer-wise prefill at image positions (stbl_dsv_prefill's): layer il's host-side MoE routing bias there, or nullptr
    // (the text bias). Last of the class, so that the virtual functions above keep their places in the table.
    virtual const std::vector<float> *pf_bias_vl(const stbl_model *m, int il) const { return nullptr; }
    // Cluster support (core/cluster_pf.cu): the layer-wise prefill split by position between two machines, when pf_split().
    // The head: pf_split_export queues the copies of every row's layer input (and what else the worker's rows need of the
    // pass) into dst and returns the bytes; pf_split_unpack takes the worker's rows [M, n) from src; pf_split_xq is
    // pf_shared's first step (the routed experts' input of rows j0.. from p.xn). The worker: pf_split_load, then per
    // sub-chunk pf_split_input (the rows' input, as pf_input leaves it) and, for the head's rows, pf_split_ctx (only what the
    // later rows need of them); pf_split_pack queues its rows' results into dst and returns the bytes.
    virtual bool pf_split() const { return false; }
    virtual size_t pf_split_export(stbl_model *m, PfState &p, int il, int n, uint8_t *dst, int *f32) { return 0; }
    virtual size_t pf_split_load(stbl_model *m, PfState &p, int il, const uint8_t *src, int n) { return 0; }
    virtual void pf_split_input(stbl_model *m, PfState &p, int il, int j0, int sn, const uint8_t *src, bool f32) {}
    virtual void pf_split_ctx(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {}
    virtual size_t pf_split_pack(stbl_model *m, PfState &p, int il, int M, int n, uint8_t *dst) { return 0; }
    virtual void pf_split_unpack(stbl_model *m, PfState &p, int il, int M, int n, const uint8_t *src) {}
    virtual void pf_split_xq(stbl_model *m, PfState &p, int il, int j0, int sn) {}
    // GiB the load keeps out of the expert cache for what the recipe allocates after it (GLM-5.3-Flash: its vision tower, opened at
    // the first image, when the caller asks for images at the load). Last of the class, as pf_bias_vl.
    virtual double load_reserve_gib(const stbl_model *m, const std::string &dir) const { return 0; }
    // The layer-wise prefill's cone (STBL_PF_PARTS C, core/prefill_pass.cu pf_cone_plan): given q, the trailing positions of a prefill request
    // whose layer-il output a later layer, the state or a head reads, the trailing positions whose layer-il input they read (what the layer's
    // rows reach back to, what its state keeps); -1, every position (the default: the layer runs every row). Last of the class, as pf_bias_vl.
    virtual int pf_cone(const stbl_model *m, int il, int q) const { return -1; }
    // Whether the prefill's routed-expert groups (ExpertOp::batch) may run without the host sync before each group (STBL_PF_PARTS X,
    // core/prefill_pass.cu): true only for a batch that keeps no host buffer of its own across groups (the pairs then go through a ring of
    // their own for the layer). False by default: the sync as before. Last of the class, as pf_bias_vl.
    virtual bool pf_group_async(const stbl_model *m) const { return false; }
    // The truncated prefill (STBL_PF_PARTS Z, core/prefill_pass.cu pf_cone_plan; changes the output): t > 0, layer il computes only a request's
    // last t positions and its window starts at the first of them; 0, the layer is not truncated (the default). mode: STBL_PF_CED's (1 or 2, the
    // recipe's two places to start). Last of the class, as pf_bias_vl.
    virtual int pf_trunc(const stbl_model *m, int il, int mode) const { return 0; }
    // Whether the layer-wise prefill takes its slots and reads from one order and one queue by default (core/prefill_pass.cu pf_sched; only
    // which experts are read and kept change, never what is computed); false: the expert pool, its leftovers and the kept rows' experts, as
    // before. Last of the class, as pf_bias_vl.
    virtual bool pf_sched_default(const stbl_model *m) const { return false; }
    // Whether STBL_PF_DEVTMP (core/pf_devtmp.cu) is on where the environment does not set it: with STBL_DIRECT_SLOT the prefill's buffers in
    // the room of the cache's last slots, which the cache keeps while it decodes. Last of the class, as pf_bias_vl.
    virtual bool pf_devtmp_default() const { return false; }
    // Whether the layer-wise prefill's router and read-ahead router take one BF16 conversion of their input (STBL_PF_PARTS E,
    // core/prefill_pass.cu; the same bits): true for a recipe it was run on. Last of the class, as pf_bias_vl.
    virtual bool pf_routers_x16() const { return false; }
    // Whether STBL_PREFILL_MAX is auto (core/pf_auto.cu) where the environment does not set it; false: passes of 16384 positions, as a
    // number. Last of the class, as pf_bias_vl.
    virtual bool pf_auto_default() const { return false; }
};
