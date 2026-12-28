// Hy4-flash's part of the load (core/recipe.h LoadStep; core/engine_load.cu calls HyRecipe::load at each step): config.json
// through ckpt_meta.py's hy4_records, the resident weights, the routed experts' segment table, the Engram tables and the
// state buffers. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after models/hy_v4_flash/recipe.cu.

// A list of floats as ckpt_meta.py wrote them (repr: each value's double exactly).
std::vector<float> hy_floats(const CkptMeta &g, const std::string &key) {
    std::vector<float> v;
    for (const std::string &s : g.strs(key)) {
        char *e;
        const double x = strtod(s.c_str(), &e);
        if (*e) throw std::runtime_error("config: " + key + " = " + s + " is not a number");
        v.push_back((float)x);
    }
    return v;
}

// Hy4-flash's records after config.json's text_config (core: CkptMeta::open), all from config.json itself: what open drops
// (nested lists, the top level) through CkptMeta::add_json, then the records the recipe reads: engram.layer_ids (0-based),
// engram.primes [layer][n-gram size 2, 3][head] (engram_layer_head_vocab_sizes), rope_inv_freq.sliding / .indexed (the
// RoPE frequencies as the reference computes them: 1 / theta ** (arange(0, dim, 2) / dim) in fp32), and the DFly fields of
// the top level under their names (dfly_*, dfly.num_speculative_tokens). The Engram hash multipliers need the checkpoint's
// lookup_table (its compressed vocabulary): hy_weights draws them.
void HyRecipe::meta(CkptMeta &g, const std::string &dir) const {
    g.add_json(dir + "/config.json", "text_config", "");
    g.add_json(dir + "/config.json", "", "top.");
    std::vector<std::string> ids, primes;
    for (uint64_t id : g.uints("engram_layer_ids")) {  // 1-based
        ids.push_back(std::to_string(id - 1));
        for (const std::string &p : g.strs("engram_layer_head_vocab_sizes." + std::to_string(id))) primes.push_back(p);
    }
    g.kv["engram.layer_ids"] = ids, g.kv["engram.primes"] = primes;
    for (auto &kv : std::map<std::string, std::vector<std::string>>(g.kv)) {  // rope_parameters.<layer type>.rope_theta
        const std::string &k = kv.first;
        const std::string pre = "rope_parameters.", suf = ".rope_theta";
        if (k.compare(0, pre.size(), pre) || k.size() <= pre.size() + suf.size() || k.compare(k.size() - suf.size(), suf.size(), suf)) continue;
        const std::string lt = k.substr(pre.size(), k.size() - pre.size() - suf.size());
        const std::string kind = lt == "sliding_attention" ? "sliding" : "indexed";  // legacy name of indexed: deepseek_sparse_attention
        if (g.kv.count(pre + lt + ".rope_type") && g.strs(pre + lt + ".rope_type")[0] != "default")
            throw std::runtime_error("hy_v4_flash: rope_type of " + lt + " is not supported");
        const int dim = (int)g.u32(kind == "sliding" ? "swa_qk_rope_head_dim" : "qk_rope_head_dim");
        const float base = g.f32(k);
        std::vector<std::string> inv;
        for (int i = 0; i < dim; i += 2) {  // torch: base ** (arange(0, dim, 2, float) / dim), then 1.0 / that, fp32
            char b[32];
            snprintf(b, sizeof b, "%.9g", (double)(1.0f / powf(base, (float)i / (float)dim)));
            inv.push_back(b);
        }
        g.kv["rope_inv_freq." + kind] = inv;
    }
    for (auto &kv : std::map<std::string, std::vector<std::string>>(g.kv))
        if (!kv.first.compare(0, 9, "top.dfly_")) g.kv[kv.first.substr(4)] = kv.second;
    if (g.kv.count("top.speculative_config.num_speculative_tokens"))
        g.kv["dfly.num_speculative_tokens"] = g.strs("top.speculative_config.num_speculative_tokens");
}

// config.json (CkptMeta, with meta's records): the core's fields of Cfg and HyCfg.
void hy_config(stbl_model *m, const CkptMeta &g) {
    // STBL_DIRECT_SLOT: this recipe's default is 1 (the expert cache in host NUMA memory, the reads landing in the slots; =0 turns it
    // off), set as the environment's default so that an explicit setting stays. In time: hy_config runs at LoadStep::kConfig,
    // before the only read of the switch (core/engine_load.cu, at the expert cache's allocation) and STBL_ENT's refusal of it
    // (core/ent_store.cu, ent_late), and before the load starts any thread of the engine (the calibration, the readers, the
    // prefill, the memory guard), as load()'s own setenv of CUDA_MODULE_LOADING (stbl.h: stbl_open not while another thread uses
    // the environment).
    setenv("STBL_DIRECT_SLOT", "1", 0);
    fprintf(stderr, "stbl: hy_v4_flash: STBL_DIRECT_SLOT %s (the recipe's default 1 unless set)\n", getenv("STBL_DIRECT_SLOT"));
    stbl_pf_hy4_defaults();  // STBL_PF_XBATCH=1, STBL_PF_XBATCH_MASK=7 unless set (stbl/hy4_xbatch.cu); read in the layer-wise prefill
    // STBL_F12 not set: the directory beside the checkpoint (its path + ".f12") when it has f12.manifest, set the same way (before
    // gdec_decide and f12_open read it); else its off line (res_io.cpp, hy_res_io_f12_auto). =0 off; =1 or a directory as before.
    hy_res_io_f12_auto(&m->f);
    m->rs = std::make_unique<HyState>();
    if (const char *e = getenv("STBL_HY_GUESS_CHECK"); e && e[0] && atoi(e)) hy_of(m)->guess_check = true;
    if (const char *e = getenv("STBL_HY_SCOUT_Q4"); e && e[0]) hy_of(m)->scout_q4 = atoi(e) & 3;
    if (const char *e = getenv("STBL_HY_EAGER"); e && e[0] && atoi(e)) {
        hy_of(m)->eager = true;
        fprintf(stderr, "stbl: hy_v4_flash: STBL_HY_EAGER: unabsorbed eager attention in the forwards (diagnostic; the prefill keeps the absorbed form)\n");
    }
    m->c.rc = &hy_of(m)->c;
    Cfg &c = m->c;
    HyCfg &h = *hy_of(c);
    c.vocab = g.u32("vocab_size");
    c.dim = g.u32("hidden_size");
    c.inter = g.u32("moe_intermediate_size");
    c.layers = g.u32("num_hidden_layers");
    c.experts = g.u32("n_routed_experts");
    c.topk = g.u32("num_experts_per_tok");
    c.hc = g.u32("hc_mult");
    c.eps = g.f32("rms_norm_eps");
    c.swiglu_limit = g.f32("swiglu_limit");
    h.heads_sparse = g.u32("num_attention_heads");
    h.heads_swa = g.u32("swa_num_attention_heads");
    h.nope = g.u32("qk_nope_head_dim");
    h.rope = g.u32("qk_rope_head_dim");
    h.vdim = g.u32("v_head_dim");
    if (g.u32("swa_qk_nope_head_dim") != (uint32_t)h.nope || g.u32("swa_qk_rope_head_dim") != (uint32_t)h.rope ||
        g.u32("swa_v_head_dim") != (uint32_t)h.vdim)
        throw std::runtime_error("Hy4-flash: sliding and indexed layers of different head shapes are not supported");
    h.q_rank = g.u32("q_lora_rank");
    h.kv_rank = g.u32("kv_lora_rank");
    h.window = g.u32("sliding_window");
    h.idx_heads = g.u32("compressed_indexer_num_attention_heads");
    h.idx_dim = g.u32("compressed_indexer_head_dim");
    h.ratio = g.u32("compressed_indexer_compress_ratio");
    h.group_topk = g.u32("compressed_indexer_group_topk");
    h.dense_max = h.group_topk * h.ratio;  // HYV4FlashTextConfig.candidate_topk
    h.dense_inter = g.u32("intermediate_size");
    h.xw = g.u32("routed_expert_hidden_size");
    h.hc_eps = g.f32("hc_eps");
    h.hc_mag = g.f32("hc_magnitude");
    for (const std::string &t : g.strs("layer_types")) h.sparse.push_back(t != "sliding_attention");  // legacy name of indexed:
    for (const std::string &t : g.strs("mlp_layer_types")) h.dense.push_back(t == "dense");          // deepseek_sparse_attention
    if ((int)h.sparse.size() < c.layers || (int)h.dense.size() < c.layers) throw std::runtime_error("Hy4-flash: short layer_types");
    h.sparse.resize(c.layers), h.dense.resize(c.layers);
    for (uint64_t v : g.uints("engram.layer_ids")) h.eng_layers.push_back((int)v);
    h.eng_heads = g.u32("engram_n_head_per_ngram");
    h.eng_ngram = g.u32("engram_max_ngram_size");
    h.eng_hd = g.u32("engram_n_embed_per_ngram") / h.eng_heads;
    h.eng_pad = g.u32("engram_pad_id");
    h.eng_fp8 = g.u32("engram_fp8_embedding");
    h.eng_primes = g.uints("engram.primes");
    const size_t nl = h.eng_layers.size(), per = (size_t)(h.eng_ngram - 1) * h.eng_heads;
    if (h.eng_primes.size() != nl * per || h.eng_ngram > 8 || per > 16 || h.eng_hd > 128)
        throw std::runtime_error("Hy4-flash: unexpected Engram layout");
    h.inv_swa = hy_floats(g, "rope_inv_freq.sliding");
    h.inv_idx = hy_floats(g, "rope_inv_freq.indexed");
    if ((int)h.inv_swa.size() * 2 != h.rope || (int)h.inv_idx.size() * 2 != h.rope) throw std::runtime_error("Hy4-flash: RoPE widths");
    if (c.hc != 4) throw std::runtime_error("hc_mult must be 4");
    if (h.idx_dim != 128 || h.ratio != 4) throw std::runtime_error("Hy4-flash: the IndexPool kernels take 128-wide keys in groups of 4");
    if (h.kv_rank + h.rope > 576 || h.heads_swa > 64 || h.heads_sparse > 64) throw std::runtime_error("Hy4-flash: attention shape");
    c.scratch = std::max(h.heads_swa, h.heads_sparse) * h.vdim;
    hy_mm_make(m, g);  // the images' records: the image / video ids, mrope_section (images.cu)
}

// The routed experts' segment table (core/expert_store.h): each MoE layer's gate_up [experts][2 inter][xw] and down
// [experts][xw][inter] are one 3-D BF16 tensor each, in shards of their own; expert e's slices lie at the tensors' data
// offsets + e times their size. Two segments without scales; a cache slot holds gate_up then down.
uint64_t hy_expert_srcs(const StDir &f, Layer &l, const std::string &pre, int experts, int inter, int xw) {
    const StTensor &gu = need(f, pre + "gate_up_proj"), &dn = need(f, pre + "down_proj");
    if (gu.type != DT_BF16 || dn.type != DT_BF16 || gu.dims.size() != 3 || dn.dims.size() != 3 || gu.dims[2] != (uint64_t)experts ||
        dn.dims[2] != (uint64_t)experts || gu.dims[1] != 2 * (uint64_t)inter || gu.dims[0] != (uint64_t)xw || dn.dims[1] != (uint64_t)xw ||
        dn.dims[0] != (uint64_t)inter)
        throw std::runtime_error("unexpected expert tensors " + pre + "{gate_up,down}_proj");
    const uint64_t sg = gu.nbytes / experts, sd = dn.nbytes / experts;
    ExpertLayout &xs = l.xs;
    xs.nseg = xs.matrices = 2;
    xs.seg[0] = {0, sg, 0, 0, 0};
    xs.seg[1] = {sg, sd, 0, 0, 1};
    for (int p = 0; p < 2; p++) xs.src[p].resize(experts);
    for (int e = 0; e < experts; e++) {
        xs.src[0][e] = {gu.shard, gu.offset + (uint64_t)e * sg, 0};
        xs.src[1][e] = {dn.shard, dn.offset + (uint64_t)e * sd, 0};
    }
    xs.mat_at[0] = 0, xs.mat_at[1] = sg;
    xs.slot = sg + sd;
    xs.piece_read = kPiece;
    return xs.slot;
}

// A BF16 linear layer's weight NAME.weight, checked [rows][k].
Linear hy_linear(const StDir &f, const std::string &name, int rows, int k) {
    Linear l = load_linear(f, name);
    if (l.type != DT_BF16 || l.rows != rows || l.k != k) throw std::runtime_error(name + ": unexpected shape or dtype");
    return l;
}

// Several tensors (F32 or BF16, widened) one after another in one device buffer.
float *hy_concat_f32(const StDir &f, const std::vector<std::string> &names) {
    std::vector<float> all;
    for (const std::string &n : names) {
        const std::vector<float> v = host_f32(f, n);
        all.insert(all.end(), v.begin(), v.end());
    }
    g_uploaded += all.size() * 4;
    float *d;
    CK(cudaMalloc(&d, all.size() * 4));
    CK(cudaMemcpy(d, all.data(), all.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

// An F32 tensor as the reference's BF16 parameter holds it (a module the PR keeps in the model dtype: the checkpoint's F32
// values rounded to BF16 by the load's copy, round to nearest even).
float *hy_upload_as_bf16(const StDir &f, const std::string &name) {
    std::vector<float> v = host_f32(f, name);
    for (float &x : v) {
        uint32_t u;
        memcpy(&u, &x, 4);
        u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        memcpy(&x, &u, 4);
    }
    g_uploaded += v.size() * 4;
    float *d;
    CK(cudaMalloc(&d, v.size() * 4));
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

float *hy_rope_table(const std::vector<float> &inv, int rope, int ctx) {
    float *dinv, *table = dalloc((size_t)ctx * rope);
    CK(cudaMalloc(&dinv, inv.size() * 4));
    CK(cudaMemcpy(dinv, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice));
    stbl_rope_table_il(table, dinv, rope, ctx, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(dinv));
    return table;
}

// The RoPE tables, the embedding, output head and norm, hc_head, the Engram map, then every layer's weights and state.
// ---------------------------------------------------------------- STBL_F12_RES
// STBL_F12_RES (default: on when the directory beside the checkpoint is there; 0: off): every layer's linear_gate, q_b_proj and o_proj resident in their wv12 form (core/wv12_format.h;
// stbl/f12resconv.cpp wrote res.bin and, last, res.manifest), computed by stbl_gemv_wv_f12 bit for bit as the BF16 matrices
// (hy_gemv in HyResRecipe's copies of the attention, res_copy.cu). 1: the directory beside the checkpoint (its path + ".f12res"); else that directory; not set: the one beside the checkpoint if it has res.manifest, else off. STBL_F12_RES_SAMPLE matrices (default 4) are decoded at load and compared with the checkpoint's bytes. The manifest
// must name this checkpoint (core/derived_store.cu's derived_identity: model_type, config.json's CRC32C, the source shards'
// sizes and header CRC32Cs) and each of its matrices be the very tensor, shard, offset and shape the load reads, named once, its
// block 4 KiB aligned and apart from the others, the total line their count and bytes, and every one of them must be used (a matrix
// of a shape the converter left BF16, its --skip-shape, is named on a skip line instead and taken BF16, only that one); every
// block's row records and CRC32C are checked as it is read; anything else stops the load (no quiet fall back to the BF16 matrices). With STBL_HY_SCOUT_Q4 (its
// MXFP4 copies are made from the BF16 matrices) the load refuses it.
std::vector<std::string> derived_identity(const stbl_model *m, const std::string &ckpt, const std::string &dir, const char *sw,
                                          const char *file, const char *magic, unsigned version, std::string *tag);  // core/derived_store.cu

// derived_identity for res_io.cpp (it is inside this compile unit's anonymous namespace): the manifest's own lines, returned
// straight into res_io.cpp's object.
std::vector<std::string> hy_res_identity(const stbl_model *m, const std::string &ckpt, const std::string &dir, std::string *tag) {
    return derived_identity(m, ckpt, dir, "STBL_F12_RES", "res.manifest", "stbl-f12res", wv12::kVersion, tag);
}

// The STBL_F12_RES directory checked against the checkpoint (its reading and checks in res_io.cpp); nullptr when the switch is off.
// Not set: the directory beside the checkpoint when it has its manifest, else off (hy_res_io_auto prints the line).
// The switch's code here builds no std::string and calls no std template of its own (its strings are res_io.cpp's; HY_RES_CK for
// CK), so the rest of model.cu compiles as without it.
HyResIo *hy_res_open(stbl_model *m) {
    const char *v = getenv("STBL_F12_RES");
    if (!v || !v[0]) v = hy_res_io_auto(&m->f);
    if (!v || !strcmp(v, "0")) return nullptr;
    char err[1024];
    HyResIo *r = hy_res_io_open(v, &m->f, hy_of(m)->scout_q4, m, hy_res_identity, err, sizeof err);
    if (!r) throw std::runtime_error(err);
    return r;
}

// name's matrix (rows x k): its wv12 form when STBL_F12_RES is on (r), else hy_linear's BF16 one.
Linear hy_res_linear(HyResIo *r, const StDir &f, const std::string &name, int rows, int k) {
    if (!r) return hy_linear(f, name, rows, k);
    char err[1024];
    HyResMat x;
    const int got = hy_res_io_find(r, &f, name.c_str(), rows, k, &x, err, sizeof err);
    if (got < 0) throw std::runtime_error(err);
    if (!got) return hy_linear(f, name, rows, k);  // left BF16 by the converter's scope (a skip line names this very tensor)
    const void *blk = hy_res_io_read(r, &x, err, sizeof err);
    if (!blk) throw std::runtime_error(err);
    void *d;
    g_uploaded += x.bytes;
    HY_RES_CK(cudaMalloc(&d, x.bytes));
    g_up_list.emplace_back(d, x.bytes);
    HY_RES_CK(cudaMemcpy(d, blk, x.bytes, cudaMemcpyHostToDevice));
    Linear l;
    l.type = kHyWv12, l.w = d, l.s = (uint8_t *)d + wv12::dense_bytes(rows, k), l.rows = rows, l.k = k;
    return l;
}

// After the layers: every manifest matrix taken, STBL_F12_RES_SAMPLE of them read again, decoded and compared with the
// checkpoint's bytes; the log line.
void hy_res_close(stbl_model *m, HyResIo *r) {
    if (!r) return;
    char err[1024];
    if (!hy_res_io_close(r, &m->f, err, sizeof err)) throw std::runtime_error(err);
}

// The first batch of the rest (models/hy_v4_flash/res2_copy.cu): the matrix in its wv12 form when the manifest names it, else
// BF16; after the layers the manifest checked (the draft head's left to its load) and, with any of the batch packed, the recipe
// that reads them. A manifest without them: hy_linear and hy_res_close, as before.
Linear hy_res2_linear(HyResIo *r, const StDir &f, const std::string &name, int rows, int k);
void hy_res2_close(stbl_model *m, HyResIo *r);

void hy_weights(stbl_model *m, const CkptMeta &g) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const int ctx = m->ctx, la = h.kv_rank + h.rope, qk = h.nope + h.rope;
    const std::unique_ptr<HyResIo, void (*)(HyResIo *)> res(hy_res_open(m), hy_res_io_free);  // STBL_F12_RES (nullptr: off)
    s.rope_swa = hy_rope_table(h.inv_swa, h.rope, ctx);
    s.rope_idx = hy_rope_table(h.inv_idx, h.rope, ctx);
    embed_open(m, need(f, "model.embed_tokens.weight"));
    const StTensor &head = need(f, "lm_head.weight");
    if (head.type != DT_BF16 || head.dims[0] != (uint64_t)c.dim || head.dims[1] != (uint64_t)c.vocab) throw std::runtime_error("unexpected lm_head");
    m->head = upload(f, head);  // used in fp32 (the reference's fp32 head): the BF16 GEMV's fp32 products and sums
    m->out_norm = upload_f32(f, "model.norm.weight");
    s.hc_head_fn = upload_f32(f, "model.hc_head.hc_head_fn");
    s.hc_head_scale = upload_f32(f, "model.hc_head.hc_head_scale");
    s.hc_head_base = upload_f32(f, "model.hc_head.hc_head_base");
    if (!h.eng_layers.empty()) {  // engram_layer.lookup_table: I32, the same in every Engram layer (ckpt_meta.py checks)
        const StTensor &t = need(f, "model.layers." + std::to_string(h.eng_layers[0]) + ".engram_layer.lookup_table");
        if (t.nbytes % 4 || t.dims.size() != 1 || t.dims[0] * 4 != t.nbytes || t.dims[0] <= (uint64_t)h.eng_pad)
            throw std::runtime_error("unexpected Engram lookup_table");
        s.lookup.resize(t.nbytes / 4);
        memcpy(s.lookup.data(), f.data(t), t.nbytes);
        // the hash multipliers, drawn from the compressed vocabulary the map spans (the reference's _init_weights after the load)
        const int64_t vocab = (int64_t)*std::max_element(s.lookup.begin(), s.lookup.end()) + 1;
        const std::vector<uint64_t> ids = g.uints("engram_layer_ids");
        for (uint64_t id : ids)
            for (uint64_t x : hy_hash_multipliers((int64_t)g.u32("engram_seed"), (int64_t)id, h.eng_ngram, vocab)) s.c.eng_mult.push_back(x);
        const size_t per = (size_t)(h.eng_ngram - 1) * h.eng_heads;
        for (size_t li = 0; li < h.eng_layers.size(); li++) {
            uint64_t at = 0;
            for (size_t i = 0; i < per; i++) s.eng_off.push_back(at), at += h.eng_primes[li * per + i];
        }
    }
    s.layer.resize(c.layers);
    for (int il = 0; il < c.layers; il++) m->L[il].rl = &s.layer[il];
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        HyLayer &y = s.layer[il];
        const std::string b = "model.layers." + std::to_string(il) + ".";
        y.sparse = h.sparse[il], y.dense = h.dense[il];
        y.heads = y.sparse ? h.heads_sparse : h.heads_swa;
        const char *site[2] = {"hc_attn_layer", "hc_mlp_layer"};
        for (int q = 0; q < 2; q++) {
            y.hc_fn[q] = upload_f32(f, b + site[q] + ".hc_pre.hc_fn");
            y.hc_scale[q] = upload_f32(f, b + site[q] + ".hc_pre.hc_scale");
            y.hc_base[q] = upload_f32(f, b + site[q] + ".hc_pre.hc_base");
        }
        y.in_norm = upload_f32(f, b + "input_layernorm.weight");
        y.post_norm = upload_f32(f, b + "post_attention_layernorm.weight");
        const std::string a = b + "self_attn.";
        y.q_a = hy_linear(f, a + "q_a_proj", h.q_rank, c.dim);
        y.q_a_norm = upload_f32(f, a + "q_a_layernorm.weight");
        y.q_b = hy_res_linear(res.get(), f, a + "q_b_proj", y.heads * qk, h.q_rank);
        y.kv_a = hy_linear(f, a + "kv_a_proj_with_mqa", la, c.dim);
        y.kv_a_norm = upload_f32(f, a + "kv_a_layernorm.weight");
        y.kv_b = hy_linear(f, a + "kv_b_proj", y.heads * (h.nope + h.vdim), h.kv_rank);
        y.gate = hy_res_linear(res.get(), f, a + "linear_gate", y.heads * h.vdim, c.dim);
        y.o = hy_res_linear(res.get(), f, a + "o_proj", c.dim, y.heads * h.vdim);
        y.proj_norm = upload_f32(f, a + "post_proj_norm.weight");
        y.sinks = upload_f32(f, a + "learnable_sink_param");
        if (y.sparse) {
            const std::string x = a + "compressed_indexer.";
            y.idx_q = hy_linear(f, x + "query_projection", h.idx_heads * h.idx_dim, h.q_rank);
            y.idx_tk = hy_linear(f, x + "token_key_projection", h.idx_dim, c.dim);
            y.idx_hw = hy_linear(f, x + "head_weight_projection", h.idx_heads, c.dim);
            y.idx_kvp = upload_f32(f, x + "key_value_projection.weight");  // kept in fp32 (_keep_in_fp32_modules_strict)
            y.idx_kgp = upload_f32(f, x + "key_gate_projection.weight");
            y.idx_ape = upload_f32(f, x + "intra_group_ape");
            y.idx_knorm = hy_upload_as_bf16(f, x + "key_norm.weight");  // F32 in the checkpoint, a BF16 parameter in the reference
            y.idx_tknorm = upload_f32(f, x + "token_key_norm.weight");
            CK(cudaMalloc(&y.picks, (size_t)kMaxPos * (h.group_topk - 1) * sizeof(int)));
        }
        if (y.dense) {
            y.d_gate = hy_res2_linear(res.get(), f, b + "mlp.gate_proj", h.dense_inter, c.dim);
            y.d_up = hy_res2_linear(res.get(), f, b + "mlp.up_proj", h.dense_inter, c.dim);
            y.d_down = hy_linear(f, b + "mlp.down_proj", c.dim, h.dense_inter);
            y.fc2_norm = upload_f32(f, b + "mlp.post_fc2_norm.weight");
        } else {
            const int xw = c.xw;
            gate_bf16(l, f, b + "mlp.gate.weight", c.experts, c.dim);  // used in fp32 (the reference's fp32 router)
            l.gate_b = upload_f32(f, b + "mlp.gate.e_score_correction_bias");
            l.bias_h = host_f32(f, b + "mlp.gate.e_score_correction_bias");
            l.sh_w1 = hy_res2_linear(res.get(), f, b + "mlp.shared_experts.gate_proj", c.inter, c.dim);
            l.sh_w3 = hy_res2_linear(res.get(), f, b + "mlp.shared_experts.up_proj", c.inter, c.dim);
            l.sh_w2 = hy_res2_linear(res.get(), f, b + "mlp.shared_experts.down_proj", c.dim, c.inter);
            y.lat_down = hy_res2_linear(res.get(), f, b + "mlp.routed_expert_down_proj", xw, c.dim);
            y.lat_up = hy_res2_linear(res.get(), f, b + "mlp.routed_expert_up_proj", c.dim, xw);
            y.combine_norm = upload_f32(f, b + "mlp.combine_output_norm.weight");
            hy_expert_srcs(f, l, b + "mlp.experts.", c.experts, c.inter, xw);
        }
        auto eit = std::find(h.eng_layers.begin(), h.eng_layers.end(), il);
        if (eit != h.eng_layers.end()) {
            const std::string e = b + "engram_layer.";
            y.engram = (int)(eit - h.eng_layers.begin());
            const int width = (h.eng_ngram - 1) * h.eng_heads * h.eng_hd;
            std::vector<std::string> hn, nk, nq, sc;
            for (int q = 0; q < c.hc; q++) {
                y.eng_key[q] = hy_res2_linear(res.get(), f, e + "key_projs." + std::to_string(q), c.dim, width);
                y.eng_key_b[q] = upload_f32(f, e + "key_projs." + std::to_string(q) + ".bias");
                nk.push_back(e + "norm_key." + std::to_string(q) + ".weight");
                nq.push_back(e + "norm_query." + std::to_string(q) + ".weight");
                sc.push_back(e + "unified_per_hc_scales." + std::to_string(q));
            }
            for (int q = 0; q < (h.eng_ngram - 1) * h.eng_heads; q++) hn.push_back(e + "lookup_per_head_norms." + std::to_string(q) + ".weight");
            y.eng_value = hy_res2_linear(res.get(), f, e + "value_proj", c.dim, width);
            y.eng_value_b = upload_f32(f, e + "value_proj.bias");
            y.eng_hnorm = hy_concat_f32(f, hn);
            y.eng_nkey = hy_concat_f32(f, nk);
            y.eng_nquery = hy_concat_f32(f, nq);
            y.eng_scales = hy_concat_f32(f, sc);
            y.eng_gamma = upload_f32(f, e + "unified_pre_gamma");
            const StTensor &t = need(f, e + "multi_head_embedding.embedding.weight");
            const size_t per = (size_t)(h.eng_ngram - 1) * h.eng_heads;
            uint64_t rows = 0;
            for (size_t i = 0; i < per; i++) rows += h.eng_primes[(size_t)y.engram * per + i];
            if (t.type != DT_BF16 || t.dims[0] != (uint64_t)h.eng_hd || t.dims[1] != rows)
                throw std::runtime_error("unexpected Engram table in layer " + std::to_string(il));
            RowTable &r = y.eng_rows;  // BF16 rows of eng_hd values
            r.off[0] = t.offset, r.bytes[0] = (uint32_t)h.eng_hd * 2, r.fd[0] = f.fd[t.shard], r.shard[0] = t.shard;
        }
        if (y.sparse) {  // the whole context: latent KV, index keys (BF16), pooled group keys
            y.kv = (uint16_t *)dalloc((size_t)ctx * la / 2);
            y.tk = (uint16_t *)dalloc((size_t)ctx * h.idx_dim / 2);
            y.gk = dalloc(((size_t)ctx / h.ratio + 1) * h.idx_dim);
        } else {  // the window's ring
            y.kv = (uint16_t *)dalloc((size_t)h.window * la / 2);
        }
    }
    hy_res2_close(m, res.get());
}

// STBL_HY_SCOUT_Q4: the MXFP4 copies of every MoE layer's attention matrices, shared expert and LatentMoE projections, in one
// allocation made before the expert cache is sized from the memory left (so its slots leave the copies their room).
void hy_q4_copies(stbl_model *m) {
    HyState &s = *hy_of(m);
    const auto t0 = std::chrono::steady_clock::now();
    auto mats = [&](int il, int i) -> const Linear & {
        const HyLayer &W = s.layer[il];
        const Layer &l = m->L[il];
        const Linear *a[kQ4Mats] = {&W.gate, &W.q_a, &W.kv_a, &W.q_b, &W.kv_b, &W.o, &l.sh_w1, &l.sh_w3, &l.sh_w2, &W.lat_down, &W.lat_up};
        return *a[i];
    };
    auto up16 = [](size_t b) { return (b + 15) / 16 * 16; };
    size_t total = 0;
    for (int il = 0; il < m->c.layers; il++)
        for (int i = 0; !s.layer[il].dense && i < kQ4Mats; i++) {
            const Linear &L = mats(il, i);
            total += up16((size_t)L.rows * L.k / 2) + up16((size_t)L.rows * L.k / 32);
        }
    CK(cudaMalloc(&s.q4_mem, total));
    size_t at = 0;
    for (int il = 0; il < m->c.layers; il++)
        for (int i = 0; !s.layer[il].dense && i < kQ4Mats; i++) {
            const Linear &L = mats(il, i);
            HyMx4 &q = s.layer[il].q4[i];
            q.rows = L.rows, q.k = L.k, q.w = s.q4_mem + at;
            at += up16((size_t)L.rows * L.k / 2);
            q.s = s.q4_mem + at;
            at += up16((size_t)L.rows * L.k / 32);
            if (L.type != DT_BF16 || !stbl_hy_quant_mx4(q.w, q.s, L.w, L.rows, L.k, m->st))
                throw std::runtime_error("STBL_HY_SCOUT_Q4: layer " + std::to_string(il) + ": no MXFP4 copy of a matrix");
        }
    CK(cudaStreamSynchronize(m->st));
    s.q4_bytes = total;
    fprintf(stderr, "stbl: hy_v4_flash: STBL_HY_SCOUT_Q4=%d: the scout's MXFP4 copies %.3f GiB in %.0f ms\n", s.scout_q4,
            total / (double)(1 << 30), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// The eviction's LRU tail and long-output switch point scaled to the expert uses a position (topk x MoE layers; DeepSeek-V4.1-Flash's
// 240): tail 1024 x uses / 240 to a multiple of 128 (2816; ab4 11-19: 4 of 4 samples faster than the core's L E / 15 = 1408),
// the switch after 1024 x 240 / uses positions to a multiple of 64 (384; ab3 11-19), each unless STBL_EVICT_TAIL /
// STBL_EVICT_LONG is set; the long tail is the core's. Set over the core's derived values (core/knobs.cu) at kLate.
void hy_evict_switches(stbl_model *m) {
    int layers = 0;
    for (const Layer &l : m->L) layers += l.kind == LayerKind::kMoE;
    const double uses = (double)m->c.topk * layers;
    const char *t = getenv("STBL_EVICT_TAIL"), *lg = getenv("STBL_EVICT_LONG");
    if (!t || !t[0]) m->ev_tail = m->ev_tail0 = std::max(128, (int)std::lround(1024.0 * uses / 240 / 128) * 128);
    if (m->ev_tail > 0 && (!lg || !lg[0])) m->ev_long = std::max(64, (int)std::lround(1024.0 * 240 / uses / 64) * 64);
    fprintf(stderr, "stbl: hy_v4_flash: EVICT_TAIL %d, EVICT_LONG after %d positions, tail %d (Hy4-flash's, each unless set)\n", m->ev_tail,
            m->ev_long, m->ev_long_tail);
}

void HyRecipe::load(stbl_model *m, const CkptMeta &g, LoadStep step) {
    if (step == LoadStep::kConfig) return hy_config(m, g);  // makes the state (m->rs) the other steps read
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const size_t NP = kMaxPos, la = h.kv_rank + h.rope, H = std::max(h.heads_sparse, h.heads_swa);
    switch (step) {
    case LoadStep::kWeights:
        hy_weights(m, g);
        if (s.scout_q4) hy_q4_copies(m);
        break;
    case LoadStep::kFiles:  // STBL_ENG_DIRECT: the Engram rows through the shards' O_DIRECT descriptors
        if (const char *ed = getenv("STBL_ENG_DIRECT"); ed && ed[0]) s.eng_direct = atoi(ed);
        if (s.eng_direct && m->direct)
            for (int il : h.eng_layers) s.layer[il].eng_rows.dfd[0] = m->rfd[s.layer[il].eng_rows.shard[0]];
        break;
    case LoadStep::kRows: {  // the Engram rows: pinned staging [engram layer][kMaxPos][heads][hd], the device rows, the ring
        const size_t per = (size_t)(h.eng_ngram - 1) * h.eng_heads * h.eng_hd, rows = (size_t)(h.eng_ngram - 1) * h.eng_heads;
        if (!h.eng_layers.empty()) {
            CK(cudaMallocHost(&s.eng_stage, h.eng_layers.size() * NP * per * 2));
            s.eng_raw = (uint16_t *)dalloc(NP * per / 2);
            const char *eu = getenv("STBL_ENGRAM_URING");
            if (!eu || !eu[0] || atoi(eu)) {
                RowRing &rr = s.eng_ring;
                const size_t reads = NP * h.eng_layers.size() * rows;  // one per row (no companion table)
                rr.ur = std::make_unique<Uring>();
                ring_setup(*rr.ur, (unsigned)(2 * reads));
                rr.left.assign(h.eng_layers.size(), 0);
                if ((s.eng_direct & 2) && m->direct && m->dio_align >= (uint64_t)h.eng_hd * 2) {  // a row spans at most 2 blocks
                    rr.cp.resize(2 * reads);
                    rr.dio = (uint8_t *)aligned_alloc(4096, (rr.cp.size() * 2 * m->dio_align + 4095) / 4096 * 4096);
                }
            }
        }
        break;
    }
    case LoadStep::kStream:  // iHC's coefficients
        s.pre = dalloc(NP * c.hc), s.post = dalloc(NP * c.hc);
        for (float **scr : {&s.mix_scr, &s.sp_mix_scr}) {  // their counters start at zero
            *scr = dalloc(stbl_hy_ihc_mix_scratch());
            CK(cudaMemset(*scr, 0, (size_t)stbl_hy_ihc_mix_scratch() * 4));
        }
        break;
    case LoadStep::kScratch: {  // the attention's and the indexer's
        s.x = dalloc(NP * c.dim);
        s.qa = dalloc(NP * h.q_rank), s.qr = dalloc(NP * h.q_rank), s.q = dalloc(NP * H * (h.nope + h.rope));
        s.kv = dalloc(NP * la), s.kvs = (uint16_t *)dalloc(NP * la / 2);
        s.gatev = dalloc(NP * H * h.vdim), s.qab = dalloc(NP * H * la), s.olat = dalloc(NP * H * h.kv_rank);
        s.ao = dalloc(NP * H * h.vdim);
        s.lds = (size_t)std::max(h.dense_max, h.window) + 8;
        s.scores = dalloc(NP * H * s.lds);
        s.iq = dalloc(NP * h.idx_heads * h.idx_dim), s.ihw = dalloc(NP * h.idx_heads), s.itk = dalloc(NP * h.idx_dim);
        s.glds = (size_t)m->ctx / h.ratio + 8;
        s.gscore = dalloc(NP * s.glds);
        hy_mm_alloc(m);  // STBL_HY_IMAGES=1: the images' RoPE rows (images.cu)
        break;
    }
    case LoadStep::kLate: {  // the MoE's latent buffers, the dense FFN's, Engram's; Hy4-flash's eviction switches
        hy_evict_switches(m);
        s.lat = dalloc(NP * std::max(c.xw, c.dim)), s.up = dalloc(NP * c.dim);
        m->put_back.push_back([&s, pre = s.pre, post = s.post, up = s.up] { s.pre = pre, s.post = post, s.up = up, s.q4_now = false; });
        s.dg = dalloc(NP * h.dense_inter), s.du = dalloc(NP * h.dense_inter);
        if (!h.eng_layers.empty()) {
            const size_t width = (size_t)(h.eng_ngram - 1) * h.eng_heads * h.eng_hd;
            s.eng_emb = dalloc(NP * width), s.eng_v = dalloc(NP * c.dim), s.eng_main = dalloc(NP * c.dim);
            s.eng_k = dalloc(NP * c.hc * c.dim), s.eng_kn = dalloc(NP * c.hc * c.dim), s.eng_qn = dalloc(NP * c.hc * c.dim);
        }
        break;
    }
    case LoadStep::kLookahead:  // STBL_LENS (default on): the lens's buffers
        if (const char *ln = getenv("STBL_LENS"); ln && ln[0]) s.lens = atoi(ln) != 0;
        if (s.lens) {
            s.lens_pre = dalloc(NP * c.hc), s.lens_post = dalloc(NP * c.hc);
            s.lens_t0 = dalloc(NP * c.dim), s.lens_xn = dalloc(NP * c.dim);
        }
        break;
    case LoadStep::kGuess0:
        s.sp_pre = dalloc(NP * c.hc), s.sp_post = dalloc(NP * c.hc), s.sp_t0 = dalloc(NP * c.dim);
        s.sp_sub = dalloc(NP * c.dim), s.sp_res = dalloc(NP * c.hc * c.dim), s.sp_up = dalloc(NP * c.dim);
        s.sp_lat = dalloc(NP * std::max(c.xw, c.dim));
        break;
    default:
        break;
    }
}

// STBL_HY_IMAGES=1 at the load (the caller will send images): the vision tower's open (its weights on the device, its position
// table on the host) and one encode of the largest image (processor_config.json image_processor.max_pixels / patch_size^2 patches)
// kept out of the expert cache, so that the tower opened at the first image finds its memory (stbl_hv_need_bytes, vision_tower.cpp:
// under the tower switches the environment gives). Unset or 0: nothing (a text-only load as before).
double HyRecipe::load_reserve_gib(const stbl_model *m, const std::string &dir) const {
    const char *e = getenv("STBL_HY_IMAGES");
    if (!e || !e[0] || !atoi(e)) return 0;
    CkptMeta g;
    g.add_json(dir + "/processor_config.json", "image_processor", "p.");
    const uint64_t ps = g.u32("p.patch_size");
    const long patches = (long)((uint64_t)g.u32("p.max_pixels") / (ps * ps));
    long long need[2] = {0, 0};
    char err[512] = {0};
    if (stbl_hv_need_bytes(dir.c_str(), patches, need, err, (int)sizeof err))
        throw std::runtime_error(std::string("STBL_HY_IMAGES: ") + err);
    fprintf(stderr, "stbl: hy_v4_flash: STBL_HY_IMAGES: the vision tower %lld B, one encode of %ld patches %lld B\n", need[0], patches, need[1]);
    return (double)(need[0] + need[1]) / (double)(1LL << 30);
}
