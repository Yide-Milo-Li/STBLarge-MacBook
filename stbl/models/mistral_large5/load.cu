// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano's part of the load (core/recipe.h LoadStep): params.json's records (flattened by CkptMeta: "dim", "moe.num_experts",
// "gdp.n_qk_heads", ...), the blocks from hybrid_layer_pattern, the resident weights, the routed experts' segment tables, the state
// and scratch buffers. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after recipe.cu.

// bf16 round to nearest even of a finite float (host)
float ml5_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}
float ml5_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

std::string ml5_str(const CkptMeta &g, const std::string &k) {
    const std::vector<std::string> &v = g.strs(k);
    if (v.size() != 1) throw std::runtime_error("params.json: " + k + " is not one string");
    return v[0];
}

void ml5_need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("mistral_large5: params.json: " + what + " is not supported");
}

void ml5_config(stbl_model *m, const CkptMeta &g) {
    m->rs = std::make_unique<Ml5State>();
    Ml5State &s = *ml5_of(m);
    Ml5Cfg &k = s.c;
    Cfg &c = m->c;
    c.rc = &k;
    k.D = c.dim = (int)g.u32("dim");
    c.vocab = (int)g.u32("vocab_size");
    c.eps = k.eps = g.f32("norm_eps");
    c.experts = (int)g.u32("moe.num_experts");
    c.topk = (int)g.u32("moe.num_experts_per_tok");
    c.inter = k.sh_inter = (int)g.u32("moe.expert_hidden_dim");
    k.xw = (int)g.u32("moe.expert_latent_dim");
    k.dense_inter = (int)g.u32("hidden_dim");
    c.hc = (int)g.u32("residual.wide_residual.num_residuals");
    c.swiglu_limit = g.f32("squared_relu_tanh_clamp_scale");
    k.gH = (int)g.u32("gdp.n_qk_heads"), k.gK = (int)g.u32("gdp.qk_head_dim"), k.gV = (int)g.u32("gdp.v_head_dim");
    k.gN = (int)g.u32("gdp.num_householder");
    k.aH = (int)g.u32("n_heads"), k.aD = (int)g.u32("head_dim");
    k.iH = (int)g.u32("dsa.n_heads"), k.iD = (int)g.u32("dsa.head_dim"), k.topk = (int)g.u32("dsa.topk");
    k.ieps = g.f32("dsa.norm_eps");
    k.C = k.gH * k.gK + k.gH * k.gN * k.gK + k.gH * k.gN * k.gV;
    k.gin_rows = k.C + k.gH * k.gV + k.gH + k.gH * k.gN;
    k.R = 16;
    static_assert(16 >= 3 + kMaxPos, "the convolution ring holds the 3 inputs before a forward's positions");
    // the shapes the kernels (kernels_ml5.cu) are written for, and the official's switches this recipe follows
    ml5_need(k.D == 3072 && k.gH == 24 && k.gK == 128 && k.gV == 64 && k.gN == 3 && g.u32("gdp.n_v_heads") == 24 &&
                 g.u32("gdp.conv_kernel_size") == 4, "a GDP shape other than 24 heads of 128 / 64, 3 Householder steps, conv 4, dim 3072");
    ml5_need(k.aH == 16 && k.aD == 256 && g.u32("n_kv_heads") == 1 && k.iH == 4 && k.iD == 128 && k.topk <= 2048,
             "an attention shape other than 16 heads of 256, one kv head, a 4 x 128 indexer, top k up to 2048");
    ml5_need(c.hc == 3 && fabsf(g.f32("residual.wide_residual.retention.max_forget") - 0.1f) < 1e-7f, "wide residual other than 3 streams, max_forget 0.1");
    ml5_need(ml5_str(g, "nope") == "nope", "nope");
    ml5_need(ml5_str(g, "moe.renorm_strategy") == "NORMALIZED_SIGMOID" && ml5_str(g, "moe.router_bias_space") == "score" &&
                 g.u32("moe.shortcut_moe_pos1") && g.u32("moe.expert_latent_rms_norm") && g.u32("moe.num_shared_experts") == 1,
             "an MoE other than NORMALIZED_SIGMOID, bias in score space, shortcut_moe_pos1, latent RMSNorm, one shared expert");
    ml5_need(ml5_str(g, "ffn_type") == "squared_relu" && c.swiglu_limit == 16.f, "ffn_type other than squared_relu with clamp 16");
    ml5_need(g.u32("unemb_logits_in_fp32") && !g.u32("tied_embeddings"), "tied or non-fp32 output head");
    ml5_need(ml5_str(g, "quantization.qformat_weight") == "fp8_e4m3" && g.u32("quantization.block_size_in") == 32 &&
                 g.u32("quantization.block_size_out") == 1 && g.u32("quantization.use_ue8m0_for_qscales") &&
                 g.u32("converted.PackMxfp4RoutedExperts"),
             "quantization other than MXFP8 1 x 32 trunk with packed MXFP4 routed experts");
    // the blocks
    const std::string pat = ml5_str(g, "hybrid_layer_pattern");
    if ((int)pat.size() != (int)g.u32("n_layers")) throw std::runtime_error("params.json: hybrid_layer_pattern is not n_layers long");
    std::vector<std::string> share;
    {
        const std::string sh = ml5_str(g, "dsa.sharing");
        for (size_t a = 0; a <= sh.size();) {
            const size_t e = std::min(sh.find(',', a), sh.size());
            share.push_back(sh.substr(a, e - a));
            a = e + 1;
        }
    }
    for (int i = 0; i < (int)pat.size(); i++) {
        const char ch = pat[i];
        if (ch == 'M' || ch == '*') {
            Ml5Block b;
            b.attn = ch == '*', b.s = b.fs = i;
            if (b.attn && (i >= (int)share.size() || share[i] != "full"))
                throw std::runtime_error("mistral_large5: params.json dsa.sharing: an attention sublayer without its own indexer (\"full\")");
            s.blk.push_back(b);
        } else if (ch == '-' || ch == 'E') {
            if (s.blk.empty() || s.blk.back().ffn != Ml5Ffn::kNone)
                throw std::runtime_error("params.json: hybrid_layer_pattern has an FFN without a mixer before it");
            s.blk.back().ffn = ch == '-' ? Ml5Ffn::kDense : Ml5Ffn::kMoE;
            if (ch == '-') s.blk.back().fs = i;  // a dense FFN's tensors on its own sublayer, an MoE's on the mixer's
        } else {
            throw std::runtime_error(std::string("params.json: hybrid_layer_pattern: unknown character ") + ch);
        }
    }
    int prev = 0;
    for (int b = 0; b < (int)s.blk.size(); b++) {
        Ml5Block &B = s.blk[b];
        if (!B.attn) B.gidx = s.ngdp++;
        if (B.ffn != Ml5Ffn::kMoE) continue;
        B.core = (int)s.moe_blk.size();
        s.moe_blk.push_back(b);
        s.first.push_back(prev);
        prev = b + 1;
    }
    s.tail = prev;
    c.layers = (int)s.moe_blk.size();
    if (!c.layers) throw std::runtime_error("mistral_large5: no MoE block in hybrid_layer_pattern");
    c.scratch = c.dim;
    g_ml5_inter = c.inter;
}

// upload helpers ----------------------------------------------------------------------------------------------------------

float *ml5_f32(const StDir &f, const std::string &name, size_t want) {
    const StTensor &t = need(f, name);
    const size_t n = t.nbytes / (t.type == DT_F32 ? 4 : 2);
    if (n != want) throw std::runtime_error(name + ": " + std::to_string(n) + " values, not " + std::to_string(want));
    return upload_f32(f, name);
}
float *ml5_lf32(const StDir &f, int s, const std::string &rest, size_t want) {
    return ml5_f32(f, "layers." + std::to_string(s) + "." + rest, want);
}
float *ml5_lf32(const StDir &f, const std::string &pre, const std::string &rest, size_t want) { return ml5_f32(f, pre + rest, want); }
Ml5F3 ml5_f3(const StDir &f, int s, const std::string &rest) {
    const std::vector<float> v = host_f32(f, "layers." + std::to_string(s) + "." + rest);
    if (v.size() != 3) throw std::runtime_error("layers." + std::to_string(s) + "." + rest + ": not 3 values");
    return Ml5F3{{v[0], v[1], v[2]}};
}
Ml5F3 ml5_reader(const StDir &f, int s, const std::string &pre) {  // bf16(sigmoid(rho)) per stream
    Ml5F3 r = ml5_f3(f, s, pre + ".read_logit");
    for (float &x : r.v) x = ml5_bf16(ml5_sigmoid(x));
    return r;
}
void ml5_writer(const StDir &f, int s, const std::string &pre, Ml5F3 &w, Ml5F3 &ret) {  // 2 sigmoid(w), sigmoid(-k) * -0.1 + 1
    w = ml5_f3(f, s, pre + ".writer.write_logit");
    ret = ml5_f3(f, s, pre + ".writer.discount.retention_logit");
    for (int i = 0; i < 3; i++) {
        w.v[i] = 2.f * ml5_sigmoid(w.v[i]);
        volatile float t = ml5_sigmoid(-ret.v[i]) * -0.1f;  // two roundings, as torch's two operations
        ret.v[i] = t + 1.f;
    }
}

// The matrices names[i] ([rows_i][k] BF16 each, as stored) one after another in one device buffer. mx: trunk weights with a
// qscale_weight, all of them or none: each turned into its served value (stbl_ml5_mx_weight; see recipe.cu), then kept as the
// e4m3 codes [rows][k] (the returned buffer) with E8M0 exponents [rows][k / 32] (*exps), unless the codes do not give every served
// value back bit for bit: then the served values stay BF16 (*exps null). ls: the tensors' name prefix ("layers.<s>.", the MTP
// head's "mtp_layers.0." or "").
const void *ml5_mats(const StDir &f, const std::string &ls, const std::vector<std::string> &names, int k, bool mx, int *rows_out,
                     const uint8_t **exps = nullptr) {
    size_t rows = 0;
    std::vector<const StTensor *> ts;
    for (const std::string &n : names) {
        const StTensor &t = need(f, ls + n + ".weight");
        if (t.type != DT_BF16 || t.dims.size() != 2 || t.dims[0] != (uint64_t)k)
            throw std::runtime_error(ls + n + ".weight: not BF16 [rows][" + std::to_string(k) + "]");
        ts.push_back(&t);
        rows += t.dims[1];
        if (!mx && f.tensor(ls + n + ".qscale_weight")) throw std::runtime_error(ls + n + ": a qscale_weight where none is expected");
    }
    if (rows_out) *rows_out = (int)rows;
    if (exps) *exps = nullptr;
    const size_t bytes = rows * k * 2;
    uint8_t *d;
    CK(cudaMalloc(&d, bytes));
    std::vector<float> q;  // mx: the scales [rows][k / 32]
    size_t r0 = 0;
    for (size_t i = 0; i < ts.size(); i++) {
        const StTensor &t = *ts[i];
        stbl_upload_tensor(d + r0 * k * 2, f, t);
        if (mx) {
            const std::string qn = ls + names[i] + ".qscale_weight";
            const std::vector<float> qi = host_f32(f, qn);
            if (qi.size() != t.dims[1] * (k / 32)) throw std::runtime_error(qn + ": not [rows][k / 32]");
            for (float v : qi) {
                uint32_t u;
                memcpy(&u, &v, 4);
                if ((u & 0x807fffffu) || !(u >> 23) || (u >> 23) == 0xff) throw std::runtime_error(qn + ": a scale that is not a power of two");
            }
            q.insert(q.end(), qi.begin(), qi.end());
        }
        r0 += t.dims[1];
    }
    if (!mx) {
        g_uploaded += bytes;
        g_up_list.emplace_back(d, bytes);
        return d;
    }
    float *qd;
    CK(cudaMalloc(&qd, q.size() * 4));
    CK(cudaMemcpy(qd, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    stbl_ml5_mx_weight(d, qd, (int)rows, k, 0);
    uint8_t *codes, *e;
    CK(cudaMalloc(&codes, rows * k));
    CK(cudaMalloc(&e, rows * (k / 32)));
    const unsigned bad = stbl_ml5_mx_pack(codes, e, d, qd, (int)rows, k, 0);
    CK(cudaFree(qd));
    if (bad) {  // e.g. a served value below BF16's normal range: keep the BF16 values
        fprintf(stderr, "stbl: mistral_large5: %s%s: %u served values not given back by e4m3 codes, kept as BF16\n", ls.c_str(),
                names[0].c_str(), bad);
        CK(cudaFree(codes));
        CK(cudaFree(e));
        g_uploaded += bytes;
        g_up_list.emplace_back(d, bytes);
        return d;
    }
    CK(cudaFree(d));
    g_uploaded += rows * k + rows * (k / 32);
    g_up_list.emplace_back(codes, rows * k);
    g_up_list.emplace_back(e, rows * (k / 32));
    if (exps) *exps = e;
    return codes;
}
const void *ml5_mats(const StDir &f, int s, const std::vector<std::string> &names, int k, bool mx, int *rows_out,
                     const uint8_t **exps = nullptr) {
    return ml5_mats(f, "layers." + std::to_string(s) + ".", names, k, mx, rows_out, exps);
}
const void *ml5_mat(const StDir &f, const std::string &ls, const std::string &name, int rows, int k, bool mx,
                    const uint8_t **exps = nullptr) {
    int r = 0;
    const void *d = ml5_mats(f, ls, {name}, k, mx, &r, exps);
    if (r != rows) throw std::runtime_error(ls + name + ".weight: " + std::to_string(r) + " rows, not " + std::to_string(rows));
    return d;
}
const void *ml5_mat(const StDir &f, int s, const std::string &name, int rows, int k, bool mx, const uint8_t **exps = nullptr) {
    return ml5_mat(f, "layers." + std::to_string(s) + ".", name, rows, k, mx, exps);
}

template <class T>
T *ml5_zeros(size_t n) {
    T *p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

// floats of a GDP head's record (kernels_ml5.cu kRec): keys, values, decay, betas
size_t ml5_rec_floats(const Ml5Cfg &k) { return (size_t)k.gN * k.gK + k.gN * k.gV + 1 + k.gN; }

// The scratch rows of N positions (w's buffers but dv and rec), from f (floats) and fi (ints); the index scores for w.ga rows
// (the forward's: N).
template <class F, class FI>
void ml5_rows(stbl_model *m, Ml5Work &w, size_t N, F f, FI fi) {
    const Ml5Cfg &k = ml5_of(m)->c;
    const size_t D = k.D, GV = (size_t)k.gH * k.gV, Q = (size_t)k.aH * k.aD;
    const size_t wide = std::max({D, Q, (size_t)k.dense_inter, (size_t)k.sh_inter});
    const size_t hid = std::max(k.dense_inter, k.sh_inter);
    if (!w.ga) w.ga = (int)N;
    w.xa = f(N * D), w.xq = f(N * wide), w.g = f(N * k.gin_rows), w.conv = f(N * k.C);
    w.qn = f(N * k.gH * k.gK), w.o = f(N * GV), w.y = f(N * GV), w.u = f(N * D);
    w.aq = f(N * (Q + 2 * k.aD)), w.iqin = f(N * D), w.iq = f(N * k.iH * k.iD), w.ikwo = f(N * (k.iD + k.iH));
    w.iqq = f(N * k.iH * k.iD), w.wq = f(N * k.iH), w.isc = f((size_t)w.ga * std::max(m->ctx, 1)), w.ao = f(N * Q);
    w.sel = fi(N * k.topk);
    w.h = f(N * hid), w.hq = f(N * hid), w.xf = f(N * D), w.lat = f(N * k.xw), w.rn = f(N * k.xw);
    w.upo = f(N * D);
}

void ml5_weights(stbl_model *m) {
    const StDir &f = m->f;
    Cfg &c = m->c;
    Ml5State &s = *ml5_of(m);
    const Ml5Cfg &k = s.c;
    const int D = k.D, GV = k.gH * k.gV, Q = k.aH * k.aD;
    const size_t NP = kMaxPos;
    const size_t up0 = g_uploaded;
    embed_open(m, need(f, "tok_embeddings.weight"));
    {  // the output head, BF16 [vocab][dim] as stored (fp32 products: the core's head GEMV)
        const StTensor &t = need(f, "output.weight");
        if (t.type != DT_BF16 || t.dims.size() != 2 || t.dims[0] != (uint64_t)D || t.dims[1] != (uint64_t)c.vocab)
            throw std::runtime_error("output.weight: not BF16 [vocab][dim]");
        m->head = upload(f, t);
    }
    m->out_norm = ml5_f32(f, "norm.weight", D);
    {
        const std::vector<float> v = host_f32(f, "wide_residual_readout.read_logit");
        if (v.size() != 3) throw std::runtime_error("wide_residual_readout.read_logit: not 3 values");
        for (int i = 0; i < 3; i++) s.rd_final[i] = ml5_bf16(ml5_sigmoid(v[i]));
    }
    for (Ml5Block &B : s.blk) {
        const int bs = B.s;
        B.ar = ml5_reader(f, bs, "attention_connection.reader");
        ml5_writer(f, bs, "attention_connection", B.aw, B.aret);
        B.an = ml5_lf32(f, bs, "attention_norm.weight", D);
        if (B.ffn != Ml5Ffn::kNone) {
            B.fr = ml5_reader(f, B.fs, "ffn_connection.reader");
            ml5_writer(f, B.fs, "ffn_connection", B.fw, B.fret);
            B.fn = ml5_lf32(f, B.fs, "ffn_norm.weight", D);
        }
        if (B.attn) {
            int r = 0;
            B.qkv = ml5_mats(f, bs, {"attention.wq", "attention.wk", "attention.wv"}, D, true, &r, &B.qkv_e);
            if (r != Q + 2 * k.aD) throw std::runtime_error("layers." + std::to_string(bs) + ": attention wq / wk / wv rows");
            B.awo = ml5_mat(f, bs, "attention.wo", D, Q, true, &B.awo_e);
            B.iqb = ml5_mat(f, bs, "attention.indexer.wq_b", k.iH * k.iD, D, true, &B.iqb_e);
            B.ikw = ml5_mats(f, bs, {"attention.indexer.wk", "attention.indexer.weights_proj"}, D, false, &r);
            if (r != k.iD + k.iH) throw std::runtime_error("layers." + std::to_string(bs) + ": indexer wk / weights_proj rows");
            B.iqn_w = ml5_lf32(f, bs, "attention.indexer.q_input_norm.weight", D);
            B.iqn_b = ml5_lf32(f, bs, "attention.indexer.q_input_norm.bias", D);
            B.ikn_w = ml5_lf32(f, bs, "attention.indexer.k_norm.weight", k.iD);
            B.ikn_b = ml5_lf32(f, bs, "attention.indexer.k_norm.bias", k.iD);
            B.kv = ml5_zeros<uint16_t>((size_t)m->ctx * 2 * k.aD);
            B.ik = ml5_zeros<float>((size_t)m->ctx * 132);
        } else {
            int r = 0;
            B.gin = ml5_mats(f, bs, {"attention.wq", "attention.wk", "attention.wv", "attention.wo_gate", "attention.w_decay", "attention.w_beta"},
                             D, false, &r);
            if (r != k.gin_rows) throw std::runtime_error("layers." + std::to_string(bs) + ": GDP projection rows");
            {  // conv [C][4]: q, k, v
                std::vector<float> w;
                for (const char *n : {"q", "k", "v"}) {
                    const std::vector<float> v = host_f32(f, "layers." + std::to_string(bs) + ".attention." + n + "_conv1d.weight");
                    w.insert(w.end(), v.begin(), v.end());
                }
                if (w.size() != (size_t)k.C * 4) throw std::runtime_error("layers." + std::to_string(bs) + ": conv1d weights not [channels][4]");
                CK(cudaMalloc(&B.cw, w.size() * 4));
                CK(cudaMemcpy(B.cw, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
                g_uploaded += w.size() * 4;
            }
            B.A_log = ml5_lf32(f, bs, "attention.decay.A_log", k.gH);
            B.dt_bias = ml5_lf32(f, bs, "attention.decay.dt_bias", k.gH);
            B.onorm = ml5_lf32(f, bs, "attention.o_norm.weight", GV);
            B.gwo = ml5_mat(f, bs, "attention.wo", D, GV, false);
            B.S = ml5_zeros<float>((size_t)k.gH * k.gV * k.gK);
            B.ring = ml5_zeros<float>((size_t)k.R * k.C);
        }
        if (B.ffn == Ml5Ffn::kDense) {
            B.inter = k.dense_inter;
            B.f1 = ml5_mat(f, B.fs, "ffn.ffn.w1", B.inter, D, true, &B.f1_e);
            B.f2 = ml5_mat(f, B.fs, "ffn.ffn.w2", D, B.inter, true, &B.f2_e);
        } else if (B.ffn == Ml5Ffn::kMoE) {
            B.sr = ml5_reader(f, bs, "shortcut_moe_reader");
            B.sn = ml5_lf32(f, bs, "shortcut_moe_pre_norm.weight", D);
            B.inter = k.sh_inter;
            B.f1 = ml5_mat(f, bs, "shared_experts.w1", B.inter, D, true, &B.f1_e);
            B.f2 = ml5_mat(f, bs, "shared_experts.w2", D, B.inter, true, &B.f2_e);
            B.down = ml5_mat(f, bs, "routed_expert_down_proj", k.xw, D, false);
            B.up = ml5_mat(f, bs, "routed_expert_up_proj", D, k.xw, false);
            B.rnorm = ml5_lf32(f, bs, "routed_expert_norm.weight", k.xw);
            Layer &l = m->L[B.core];
            gate_bf16(l, f, "layers." + std::to_string(bs) + ".gate.weight", c.experts, D);
            l.bias_h = host_f32(f, "layers." + std::to_string(bs) + ".router_biases");
            if ((int)l.bias_h.size() != c.experts) throw std::runtime_error("layers." + std::to_string(bs) + ".router_biases: not one per expert");
            l.gate_b = ml5_lf32(f, bs, "router_biases", c.experts);
            ml5_expert_srcs(f, l, "layers." + std::to_string(bs) + ".", c.experts, c.inter, k.xw);
        }
    }
    s.dense_bytes = (double)(g_uploaded - up0);
    // the forward's device words, the GDP records, the scratch rows
    Ml5Work &w = s.w;
    w.dv = ml5_zeros<int>(4);
    w.rec_blk = NP * k.gH * ml5_rec_floats(k);
    for (float *&r : w.rec) r = ml5_zeros<float>(std::max<size_t>(1, s.ngdp * w.rec_blk));
    ml5_rows(m, w, NP, [](size_t n) { return dalloc(n); }, [](size_t n) { return ml5_zeros<int>(n); });
}

// With the draft head (STBL_DSPARK), the host's verify-cost model (stbl/run.py VerifyCost) gets its shape from this model's bytes
// over the read rate measured at load (core/calib.h): a forward reads the trunk's resident weights, each further position its
// routed experts (top k of each MoE layer). Its prior then holds the slope until the passes span three widths and is scaled to
// the level they measure (STBL_VPRIOR_HOLD, STBL_VPRIOR_SCALE): without them the first wide passes, which also read cold experts,
// tilt the fitted slope (a position priced at 56 ms instead of about 7 on prompts_train.json), and the rule stops drafting. Each is
// set only when unset, while this model is loaded (Ml5State::env_keep), with one line.
void ml5_rule_defaults(stbl_model *m) {
    Ml5State &s = *ml5_of(m);
    const double bw = m->calib.b_dev_gbps * 1e9;
    double expert = 0;
    for (const Layer &l : m->L)
        if (l.kind == LayerKind::kMoE) expert += (double)m->c.topk * l.xs.slot;
    auto keep = [&](const char *k, const std::string &v, const char *why) {
        if (const char *e = getenv(k); e && e[0]) return;
        setenv(k, v.c_str(), 1);
        s.env_keep.push_back(k);
        fprintf(stderr, "stbl: %s: %s (mistral_large5's default with the draft head, not set%s; a value set is used as is)\n", k, v.c_str(), why);
    };
    if (!(bw > 0) || !(expert > 0)) return;
    char v[64], why[200];
    snprintf(v, sizeof v, "%.6f,%.6f", s.dense_bytes / bw, expert / bw);
    snprintf(why, sizeof why, ": a forward's resident reads %.2f GB and a further position's experts %.2f GB over the read rate %.0f GB/s",
             s.dense_bytes / 1e9, expert / 1e9, bw / 1e9);
    keep("STBL_VPRIOR_AS", v, why);
    keep("STBL_VPRIOR_SCALE", "1", "");
    keep("STBL_VPRIOR_HOLD", "1", "");
}

void Ml5Recipe::load(stbl_model *m, const CkptMeta &g, LoadStep step) {
    if (step == LoadStep::kLate2 && m->drafter) return ml5_rule_defaults(m);
    if (step == LoadStep::kConfig) return ml5_config(m, g);
    if (step == LoadStep::kWeights) return ml5_weights(m);
    if (step == LoadStep::kSwitches) {
        if (const char *d = getenv("STBL_ML5_DUMP"); d && d[0]) {
            Ml5State &s = *ml5_of(m);
            if (!(s.dump = fopen(d, "wb"))) throw std::runtime_error("cannot open STBL_ML5_DUMP");
            m->graphs = false;  // the dump reads the streams back after each block
            fprintf(stderr, "stbl: mistral_large5: STBL_ML5_DUMP: each block's streams (one-position forwards), CUDA graphs off\n");
        }
    }
}
