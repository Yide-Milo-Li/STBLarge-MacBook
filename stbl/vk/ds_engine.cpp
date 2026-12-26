#include "ds_engine.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace stbl_vk {

namespace {

inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
inline size_t align_up(size_t v, size_t a) { return ((v + a - 1) / a) * a; }

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16u;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

const StTensor *need_tensor(const StDir &f, const std::string &name) {
    const StTensor *t = f.tensor(name);
    if (!t) throw std::runtime_error("Missing checkpoint tensor: " + name);
    return t;
}

std::vector<char> candidate_mask_cpu(const float *s, int n, int blocks, int block) {
    const int nb = (n + block - 1) / block;
    std::vector<float> bs(nb, -std::numeric_limits<float>::infinity());
    for (int i = 0; i < n; i++) bs[i / block] = std::max(bs[i / block], s[i]);
    bs[(n - 1) / block] = std::numeric_limits<float>::infinity();
    std::vector<int> o(nb);
    std::iota(o.begin(), o.end(), 0);
    const int k = std::min(blocks, nb);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) {
        return bs[a] > bs[b] || (bs[a] == bs[b] && a < b);
    });
    std::vector<char> keep(n, 0);
    for (int j = 0; j < k; j++) {
        if (bs[o[j]] > -std::numeric_limits<float>::infinity()) {
            for (int i = o[j] * block; i < std::min(n, (o[j] + 1) * block); i++) keep[i] = 1;
        }
    }
    return keep;
}

inline void pack_u8(uint32_t &lo, uint32_t &hi, uint32_t c, uint32_t val) {
    if (c < 4u) lo |= ((val & 0xffu) << (c * 8u));
    else hi |= ((val & 0xffu) << ((c - 4u) * 8u));
}

}  // namespace

// ---- DraftCal (exact match to stbl/core/draft_cal.h) ----

void DraftCal::start(double a, double b) {
    *this = DraftCal();
    p1 = w1 = a;
    p2 = w2 = b;
}

void DraftCal::add(double margin, bool ok) {
    if (!(margin >= 0.0)) margin = 0.0;
    const int b = std::min(kBins - 1, (int)(margin / kBinW));
    right[b] += ok ? 1.0 : 0.0;
    total[b] += 1.0;
    msum[b] += margin;
    labels += 1.0;
}

double DraftCal::loss(double a, double b) const {
    auto sp = [](double z) { return z > 0.0 ? z + std::log1p(std::exp(-z)) : std::log1p(std::exp(z)); };
    double l = 0.0;
    for (int j = 0; j < 5; j++) {
        const double z = a + b * 2.0 * j;
        l += (kPrior / 5.0) * (sp(z) - z / (1.0 + std::exp(-(p1 + p2 * 2.0 * j))));
    }
    for (int i = 0; i < kBins; i++) {
        if (total[i] > 0.0) {
            const double z = a + b * (msum[i] / total[i]);
            l += total[i] * sp(z) - right[i] * z;
        }
    }
    return l;
}

void DraftCal::fit() {
    for (int it = 0; it < 4; it++) {
        double g0 = 0.0, g1 = 0.0, h00 = 0.0, h01 = 0.0, h11 = 0.0;
        auto pt = [&](double x, double y, double w) {
            const double p = 1.0 / (1.0 + std::exp(-(w1 + w2 * x)));
            const double d = w * p * (1.0 - p);
            g0 += w * (y - p);
            g1 += w * (y - p) * x;
            h00 += d;
            h01 += d * x;
            h11 += d * x * x;
        };
        for (int j = 0; j < 5; j++) {
            pt(2.0 * j, 1.0 / (1.0 + std::exp(-(p1 + p2 * 2.0 * j))), kPrior / 5.0);
        }
        for (int b = 0; b < kBins; b++) {
            if (total[b] > 0.0) pt(msum[b] / total[b], right[b] / total[b], total[b]);
        }
        const double det = h00 * h11 - h01 * h01;
        if (!(det > 1e-12)) return;
        const double d1 = (h11 * g0 - h01 * g1) / det;
        const double d2 = (h00 * g1 - h01 * g0) / det;
        const double l0 = loss(w1, w2);
        double t = 1.0;
        while (t > 1e-9 && !(loss(w1 + t * d1, w2 + t * d2) <= l0)) t *= 0.5;
        if (!(t > 1e-9)) return;
        w1 += t * d1;
        w2 += t * d2;
    }
}

// ---- DsEngine ----

DsEngine::~DsEngine() { close(); }

VkBuf DsEngine::upload_f32(const std::string &name) {
    const StTensor &t = *need_tensor(f_, name);
    const uint8_t *src = f_.data(t);
    size_t count = 1;
    for (uint64_t d : t.dims) count *= (size_t)d;
    VkBuf b = ctx_.alloc_buffer(count * sizeof(float), false);
    float *dst = (float *)b.mapped;
    if (t.type == DT_F32) {
        std::memcpy(dst, src, count * sizeof(float));
    } else if (t.type == DT_BF16) {
        const uint16_t *s16 = (const uint16_t *)src;
        for (size_t i = 0; i < count; i++) dst[i] = bf16_to_f32(s16[i]);
    } else {
        ctx_.free_buffer(b);
        throw std::runtime_error("upload_f32: unsupported dtype for " + name);
    }
    ctx_.flush(b);
    resident_bytes_ += count * sizeof(float);
    return b;
}

VkBuf DsEngine::upload_raw(const std::string &name, uint32_t expected_type) {
    const StTensor &t = *need_tensor(f_, name);
    if (t.type != expected_type) {
        throw std::runtime_error("upload_raw: unexpected dtype for " + name);
    }
    VkBuf b = ctx_.alloc_buffer((size_t)t.nbytes, false);
    std::memcpy(b.mapped, f_.data(t), (size_t)t.nbytes);
    ctx_.flush(b);
    resident_bytes_ += (size_t)t.nbytes;
    return b;
}

LinearW DsEngine::load_linear(const std::string &prefix) {
    const StTensor *tw = need_tensor(f_, prefix + ".weight");
    LinearW lw{};
    lw.type = tw->type;
    lw.k = (uint32_t)tw->dims[0];
    lw.rows = (uint32_t)tw->dims[1];
    lw.w = upload_raw(prefix + ".weight", tw->type);
    if (tw->type == DT_F8_E4M3) {
        lw.s = upload_raw(prefix + ".scale", DT_F8_E8M0);
    }
    return lw;
}

void DsEngine::free_linear(LinearW &lw) {
    ctx_.free_buffer(lw.w);
    ctx_.free_buffer(lw.s);
    lw = LinearW{};
}

int DsEngine::owner_of(int il) const {
    int o = -1;
    for (int s : c_.kv_source) {
        if (s <= il) o = s;
    }
    return o;
}

int DsEngine::open_dio_fd(int shard) {
    if (dio_fds_[shard] < 0) {
        int fd = ::open(f_.paths[shard].c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) throw std::runtime_error("open(O_DIRECT) failed for " + f_.paths[shard]);
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("fstat failed for " + f_.paths[shard]);
        }
        dio_fds_[shard] = fd;
        dio_sizes_[shard] = (uint64_t)st.st_size;
    }
    return dio_fds_[shard];
}

void DsEngine::build_rope_tables(const CkptMeta &g) {
    auto make_table = [&](double orig, double base, double factor, double fast, double slow) {
        const uint32_t dim = c_.rope;
        std::vector<float> freqs(dim / 2);
        for (uint32_t i = 0; i < dim / 2; i++) {
            freqs[i] = 1.0f / std::pow((float)base, (float)(2 * i) / (float)dim);
        }
        if (orig > 0.0) {
            auto corr = [&](double rot) { return dim * std::log(orig / (rot * 2.0 * M_PI)) / (2.0 * std::log(base)); };
            const int low = std::max((int)std::floor(corr(fast)), 0);
            const int high = std::min((int)std::ceil(corr(slow)), (int)dim - 1);
            const float span = (float)std::max((double)(high - low), 1e-3);
            for (uint32_t i = 0; i < dim / 2; i++) {
                const float ramp = std::min(std::max(((float)i - (float)low) / span, 0.0f), 1.0f);
                const float smooth = 1.0f - ramp;
                freqs[i] = freqs[i] / (float)factor * (1.0f - smooth) + freqs[i] * smooth;
            }
        }
        VkBuf b = ctx_.alloc_buffer((size_t)ctx_len_ * dim * sizeof(float), false);
        float *t = (float *)b.mapped;
        for (uint32_t p = 0; p < ctx_len_; p++) {
            for (uint32_t i = 0; i < dim / 2; i++) {
                float a = (float)p * freqs[i];
                t[((size_t)p * (dim / 2) + i) * 2 + 0] = std::cos(a);
                t[((size_t)p * (dim / 2) + i) * 2 + 1] = std::sin(a);
            }
        }
        ctx_.flush(b);
        resident_bytes_ += (size_t)ctx_len_ * dim * sizeof(float);
        return b;
    };

    rope_plain_ = make_table(0.0, g.u32("rope_theta"), 1.0, 0.0, 0.0);
    rope_comp_ = make_table(g.f32("rope_scaling.original_max_position_embeddings"),
                            g.u32("compress_rope_theta"),
                            g.f32("rope_scaling.factor"),
                            g.f32("rope_scaling.beta_fast"),
                            g.f32("rope_scaling.beta_slow"));
}

void DsEngine::load_dspark_weights(const CkptMeta &g) {
    if (!g.kv.count("num_nextn_predict_layers") || !f_.tensor("mtp.0.main_proj.weight")) {
        dc_.enabled = false;
        return;
    }
    dc_.block = (int)g.u32("dspark_block_size");
    dc_.noise = (int)g.u32("dspark_noise_token_id");
    dc_.targets.clear();
    for (uint64_t v : g.uints("dspark_target_layer_ids")) dc_.targets.push_back((int)v);
    dc_.experts = (int)g.u32("dspark_n_routed_experts");
    dc_.topk = (int)g.u32("dspark_num_experts_per_tok");
    dc_.blocks = (int)g.u32("num_nextn_predict_layers");
    dc_.rank = (int)g.u32("dspark_markov_rank");
    if (dc_.block < 1 || dc_.block + 1 > kMaxPos || dc_.blocks < 1 || dc_.targets.empty() ||
        dc_.experts > (int)c_.experts) {
        throw std::runtime_error("Unexpected dspark_* config");
    }

    draft_layers_.resize((size_t)dc_.blocks);
    const char *wn[3] = {"w1", "w3", "w2"};
    for (int s = 0; s < dc_.blocks; s++) {
        DsLayer &l = draft_layers_[s];
        const std::string b = "mtp." + std::to_string(s) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int k = 0; k < 2; k++) {
            l.hc_fn[k] = upload_f32(b + "hc_" + site[k] + "_fn");
            l.hc_scale[k] = upload_f32(b + "hc_" + site[k] + "_scale");
            l.hc_base[k] = upload_f32(b + "hc_" + site[k] + "_base");
            l.norm[k] = upload_f32(b + site[k] + "_norm.weight");
        }
        l.sinks = upload_f32(b + "attn.attn_sink");
        l.q_norm = upload_f32(b + "attn.q_norm.weight");
        l.kv_norm = upload_f32(b + "attn.kv_norm.weight");
        l.wq_a = load_linear(b + "attn.wq_a");
        l.wq_b = load_linear(b + "attn.wq_b");
        l.wkv = load_linear(b + "attn.wkv");
        l.wo_a = load_linear(b + "attn.wo_a");
        l.wo_b = load_linear(b + "attn.wo_b");

        l.gate_w = upload_raw(b + "ffn.gate.weight", DT_BF16);
        const StTensor *gb = need_tensor(f_, b + "ffn.gate.bias");
        l.gate_bias.resize((size_t)dc_.experts);
        if (gb->type == DT_F32) {
            std::memcpy(l.gate_bias.data(), f_.data(*gb), (size_t)dc_.experts * sizeof(float));
        } else {
            const uint16_t *s16 = (const uint16_t *)f_.data(*gb);
            for (int i = 0; i < dc_.experts; i++) l.gate_bias[i] = bf16_to_f32(s16[i]);
        }
        l.sh_w1 = load_linear(b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(b + "ffn.shared_experts.w2");
        l.win_kv = ctx_.alloc_buffer((size_t)c_.window * c_.head_dim * 4, false);
        resident_bytes_ += (size_t)c_.window * c_.head_dim * 4;

        l.experts.resize((size_t)dc_.experts);
        for (int e = 0; e < dc_.experts; e++) {
            for (int p = 0; p < 3; p++) {
                const std::string en = b + "ffn.experts." + std::to_string(e) + "." + wn[p];
                const StTensor *tw = need_tensor(f_, en + ".weight");
                const StTensor *ts = need_tensor(f_, en + ".scale");
                if (tw->type != DT_I8 || ts->type != DT_F8_E8M0 || tw->shard != ts->shard ||
                    (size_t)tw->nbytes != seg_bytes_w_[p] || (size_t)ts->nbytes != seg_bytes_s_[p]) {
                    throw std::runtime_error("Unexpected DSpark expert format: " + en);
                }
                if (p == 0) l.experts[e].shard = tw->shard;
                else if (l.experts[e].shard != tw->shard) {
                    throw std::runtime_error("DSpark expert segments split across shards: " + en);
                }
                l.experts[e].w_off[p] = tw->offset;
                l.experts[e].s_off[p] = ts->offset;
            }
        }
    }

    ds_proj_ = load_linear("mtp.0.main_proj");
    ds_main_norm_ = upload_f32("mtp.0.main_norm.weight");
    const std::string last = "mtp." + std::to_string(dc_.blocks - 1) + ".";
    ds_norm_ = upload_f32(last + "norm.weight");
    ds_mk_embd_ = upload_raw(last + "markov_head.embed.weight", DT_BF16);
    ds_mk_head_ = upload_raw(last + "markov_head.head.weight", DT_BF16);

    const StTensor *cf = need_tensor(f_, last + "confidence_head.proj.weight");
    const size_t cf_len = (size_t)c_.dim + (size_t)dc_.rank;
    ds_conf_.resize(cf_len);
    if (cf->type == DT_F32) {
        std::memcpy(ds_conf_.data(), f_.data(*cf), cf_len * sizeof(float));
    } else {
        const uint16_t *s16 = (const uint16_t *)f_.data(*cf);
        for (size_t i = 0; i < cf_len; i++) ds_conf_[i] = bf16_to_f32(s16[i]);
    }

    auto alloc_ds = [&](size_t bytes) {
        resident_bytes_ += bytes;
        return ctx_.alloc_buffer(bytes, false);
    };
    b_mh_ = alloc_ds((size_t)kMaxPos * dc_.targets.size() * c_.dim * 4);
    b_ds_mx_ = alloc_ds((size_t)kMaxPos * c_.dim * 4);
    b_ds_emb_ = alloc_ds((size_t)dc_.rank * 4);
    b_ds_bias_ = alloc_ds((size_t)c_.vocab * 4);

    // Markov bias LRU cache matching STBL_DS_MK_CACHE=1 (rank / 2 vectors)
    mk_cap_ = std::max(1, dc_.rank / 2);
    b_mk_cache_ = alloc_ds((size_t)mk_cap_ * c_.vocab * 4);
    mk_slot_of_.assign(c_.vocab, -1);
    mk_tok_of_.assign((size_t)mk_cap_, -1);
    mk_used_.assign((size_t)mk_cap_, 0);
    mk_clock_ = 0;

    dc_.enabled = true;
}

void DsEngine::open(const std::string &model_dir, const std::string &spv_dir,
                    const std::string &engram_meta_dir, uint32_t ctx_len,
                    double headroom_gib, size_t max_cache_slots,
                    bool load_dspark, double max_cache_gib) {
    close();
    ctx_len_ = ctx_len;

    std::string err;
    std::string model_type;
    std::vector<std::string> architectures;
    if (!ckpt_arch(model_dir, model_type, architectures, err)) {
        throw std::runtime_error("cannot read model architecture: " + err);
    }
    if (model_type != "deepseek_v41") {
        throw std::runtime_error(
            "unsupported model_type '" + (model_type.empty() ? std::string("<missing>") : model_type) +
            "': the Vulkan backend runs deepseek_v41 only");
    }

    ctx_.init(0);

    if (!f_.open(model_dir, err)) throw std::runtime_error("StDir::open failed: " + err);
    CkptMeta g;
    if (!g.open(model_dir, err)) throw std::runtime_error("CkptMeta::open failed: " + err);

    // Load Engram layout metadata matching stbl/models/deepseek_v41/load.cu (skipped if checkpoint has no engram layers)
    eng_layers_.clear();
    if (g.kv.count("engram_layer_ids") && !g.uints("engram_layer_ids").empty()) {
        const std::string tok_sha = sha256_hex(slurp(model_dir + "/tokenizer.json"));
        const std::string eng_meta_path = engram_meta_dir + "/" + tok_sha.substr(0, 16) + ".engram";
        const std::vector<uint8_t> raw = slurp(eng_meta_path);
        CkptMeta em;
        std::istringstream in(std::string(raw.begin(), raw.end()));
        for (std::string line; std::getline(in, line);) {
            std::istringstream ls(line);
            std::string key;
            if (!(ls >> key) || key[0] == '#') continue;
            std::vector<std::string> &x = em.kv[key];
            for (std::string t; ls >> t;) x.push_back(t);
        }
        auto sit = em.kv.find("tokenizer.sha256");
        if (sit == em.kv.end() || sit->second.size() != 1 || sit->second[0] != tok_sha) {
            throw std::runtime_error(eng_meta_path + ": tokenizer.sha256 mismatch (expected " + tok_sha + ")");
        }
        for (const char *key : {"engram.layer_ids", "engram.primes", "engram.multipliers", "engram.pad_id", "engram.token_map"}) {
            if (!em.kv.count(key)) throw std::runtime_error(eng_meta_path + ": missing " + key);
            g.kv[key] = em.kv[key];
        }
    }

    c_.vocab = g.u32("vocab_size");
    c_.dim = g.u32("hidden_size");
    c_.inter = g.u32("moe_intermediate_size");
    c_.layers = g.u32("num_hidden_layers");
    c_.heads = g.u32("num_attention_heads");
    c_.head_dim = g.u32("head_dim");
    c_.rope = g.u32("qk_rope_head_dim");
    c_.q_rank = g.u32("q_lora_rank");
    c_.o_rank = g.u32("o_lora_rank");
    c_.o_groups = g.u32("o_groups");
    c_.experts = g.u32("n_routed_experts");
    c_.topk = g.u32("num_experts_per_tok");
    c_.window = g.u32("sliding_window");
    c_.ih = g.u32("index_n_heads");
    c_.idim = g.u32("index_head_dim");
    c_.index_topk = g.u32("index_topk");
    c_.cand_layer = (int)g.u32("candidate_source_layer_id");
    c_.cand_blocks = g.u32("candidate_topk_blocks");
    c_.cand_block = g.u32("candidate_block_size");
    c_.hc = g.u32("hc_mult");
    c_.sinkhorn = g.u32("hc_sinkhorn_iters");
    c_.eps = g.f32("rms_norm_eps");
    c_.hc_eps = g.f32("hc_eps");
    c_.swiglu_limit = g.f32("swiglu_limit");
    c_.routed_scale = g.f32("routed_scaling_factor");

    auto raw_ratios = g.uints("compress_ratios");
    c_.ratio.assign(c_.layers, 0);
    for (uint32_t i = 0; i < c_.layers && i < raw_ratios.size(); i++) c_.ratio[i] = (int)raw_ratios[i];
    c_.kv_source.clear();
    for (uint64_t v : g.uints("kv_source_layer_ids")) c_.kv_source.push_back((int)v);
    c_.index_source.clear();
    for (uint64_t v : g.uints("index_source_layer_ids")) c_.index_source.push_back((int)v);

    eng_layers_.clear();
    if (g.kv.count("engram.layer_ids")) {
        for (uint64_t v : g.uints("engram.layer_ids")) eng_layers_.push_back((int)v);
    }
    if (!eng_layers_.empty()) {
        token_map_ = g.uints("engram.token_map");
        primes_ = g.uints("engram.primes");
        mult_ = g.uints("engram.multipliers");
        eng_pad_ = g.u32("engram.pad_id");
        const size_t n_eng = eng_layers_.size();
        if (mult_.size() < n_eng * 2 || (mult_.size() % n_eng) != 0) {
            throw std::runtime_error("Invalid engram.multipliers metadata");
        }
        eng_ngram_ = (int)(mult_.size() / n_eng);
        if (eng_ngram_ <= 1 || primes_.empty() || (primes_.size() % (n_eng * (size_t)(eng_ngram_ - 1))) != 0) {
            throw std::runtime_error("Invalid engram.primes metadata");
        }
        eng_heads_ = (int)(primes_.size() / n_eng / (size_t)(eng_ngram_ - 1));
        if (token_map_.size() < c_.vocab) {
            throw std::runtime_error("engram.token_map size (" + std::to_string(token_map_.size()) +
                                     ") is smaller than vocab (" + std::to_string(c_.vocab) + ")");
        }
    } else {
        token_map_.resize(c_.vocab);
        std::iota(token_map_.begin(), token_map_.end(), 0);
        primes_.clear();
        mult_.clear();
        eng_pad_ = 2;
        eng_ngram_ = 4;
        eng_heads_ = 8;
    }

    // Load all Vulkan SPIR-V pipelines
    p_mxfp4_     = ctx_.load_pipeline(spv_dir + "/gemv_mxfp4.spv", 4, 16);
    p_mxfp4_idx_ = ctx_.load_pipeline(spv_dir + "/gemv_mxfp4_indexed.spv", 4, 32);
    p_fp8_       = ctx_.load_pipeline(spv_dir + "/gemv_fp8_block.spv", 4, 24);
    p_bf16_      = ctx_.load_pipeline(spv_dir + "/gemv_bf16.spv", 3, 16);
    for (uint32_t nc = 1u; nc <= 8u; nc++) {
        p_mxfp4_idx_nc_[nc - 1u] = ctx_.load_pipeline_spec(spv_dir + "/gemv_mxfp4_indexed.spv", 4, 32, nc);
        p_bf16_nc_[nc - 1u]      = ctx_.load_pipeline_spec(spv_dir + "/gemv_bf16.spv", 3, 16, nc);
    }
    p_actq8_     = ctx_.load_pipeline(spv_dir + "/act_quant_fp8.spv", 2, 4);
    p_actq4_     = ctx_.load_pipeline(spv_dir + "/act_quant_fp4.spv", 1, 12);
    p_rms_       = ctx_.load_pipeline(spv_dir + "/rms_norm.spv", 3, 12);
    p_swiglu_    = ctx_.load_pipeline(spv_dir + "/swiglu.spv", 4, 12);
    p_swiglu_q8_idx_ = ctx_.load_pipeline(spv_dir + "/swiglu_actq8_indexed.spv", 4, 20);
    p_rope_      = ctx_.load_pipeline(spv_dir + "/rope.spv", 2, 24);
    p_router_    = ctx_.load_pipeline(spv_dir + "/router_sqrt_softplus.spv", 2, 4);
    p_hc_        = ctx_.load_pipeline(spv_dir + "/hc_sinkhorn.spv", 7, 20);
    p_hc_app_    = ctx_.load_pipeline(spv_dir + "/hc_apply.spv", 5, 12);
    p_hc_mean_   = ctx_.load_pipeline(spv_dir + "/hc_mean.spv", 2, 16);
    p_erows_     = ctx_.load_pipeline(spv_dir + "/engram_rows.spv", 2, 4);
    p_egate_     = ctx_.load_pipeline(spv_dir + "/engram_gate.spv", 4, 16);
    p_idx_sc_    = ctx_.load_pipeline(spv_dir + "/dsa_index_score.spv", 4, 12);
    p_idx_tk_    = ctx_.load_pipeline(spv_dir + "/dsa_index_topk.spv", 2, 12);
    p_dsa_att_   = ctx_.load_pipeline(spv_dir + "/dsa_sparse_attn.spv", 6, 20);
    p_aidx_bld_  = ctx_.load_pipeline(spv_dir + "/attn_idx_build.spv", 2, 16);
    p_moe_sum_   = ctx_.load_pipeline(spv_dir + "/moe_sum.spv", 3, 8);
    p_comp_pool_ = ctx_.load_pipeline(spv_dir + "/compress_pool.spv", 3, 8);
    p_scale_     = ctx_.load_pipeline(spv_dir + "/scale_bf16.spv", 1, 8);
    p_embed_     = ctx_.load_pipeline(spv_dir + "/embed_replicate.spv", 2, 8);

    // 1. Allocate ALL resident weights & KV caches FIRST
    build_rope_tables(g);
    const StTensor *emb = need_tensor(f_, "embed.weight");
    embed_shard_ = emb->shard;
    embed_off_ = emb->offset;
    if (f_.tensor("head.weight")) {
        head_w_ = upload_raw("head.weight", DT_BF16);
        out_norm_ = upload_f32("norm.weight");
    }

    dio_fds_.assign(f_.paths.size(), -1);
    dio_sizes_.assign(f_.paths.size(), 0);
    layers_.resize(c_.layers);

    for (uint32_t il = 0; il < c_.layers; il++) {
        DsLayer &l = layers_[il];
        const std::string b = "layers." + std::to_string(il) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int s = 0; s < 2; s++) {
            l.hc_fn[s] = upload_f32(b + "hc_" + site[s] + "_fn");
            l.hc_scale[s] = upload_f32(b + "hc_" + site[s] + "_scale");
            l.hc_base[s] = upload_f32(b + "hc_" + site[s] + "_base");
            l.norm[s] = upload_f32(b + site[s] + "_norm.weight");
        }
        l.sinks = upload_f32(b + "attn.attn_sink");
        l.q_norm = upload_f32(b + "attn.q_norm.weight");
        l.kv_norm = upload_f32(b + "attn.kv_norm.weight");
        l.wq_a = load_linear(b + "attn.wq_a");
        l.wq_b = load_linear(b + "attn.wq_b");
        l.wkv = load_linear(b + "attn.wkv");
        l.wo_a = load_linear(b + "attn.wo_a");
        l.wo_b = load_linear(b + "attn.wo_b");

        l.kv_source = std::find(c_.kv_source.begin(), c_.kv_source.end(), (int)il) != c_.kv_source.end();
        l.index_source = std::find(c_.index_source.begin(), c_.index_source.end(), (int)il) != c_.index_source.end();
        const int ratio = c_.ratio[il];
        if (l.kv_source) {
            l.comp_wkv = load_linear(b + "attn.compressor.wkv");
            l.comp_norm = upload_f32(b + "attn.compressor.norm.weight");
            l.idx_wk = load_linear(b + "attn.indexer.wk");
            l.idx_k_norm = upload_f32(b + "attn.indexer.k_norm.weight");
            if (ratio > 1) {
                l.comp_gate = load_linear(b + "attn.compressor.wgate");
                l.comp_state_kv = ctx_.alloc_buffer((size_t)ratio * c_.head_dim * 4, false);
                l.comp_state_sc = ctx_.alloc_buffer((size_t)ratio * c_.head_dim * 4, false);
                float *sc = (float *)l.comp_state_sc.mapped;
                for (size_t i = 0; i < (size_t)ratio * c_.head_dim; i++) sc[i] = -std::numeric_limits<float>::infinity();
                resident_bytes_ += (size_t)ratio * c_.head_dim * 8;
            }
            const size_t comp_rows = ctx_len_ / std::max(1, ratio) + 1;
            l.comp_kv = ctx_.alloc_buffer(comp_rows * c_.head_dim * 4, false);
            l.idx_k = ctx_.alloc_buffer(comp_rows * c_.idim * 4, false);
            resident_bytes_ += comp_rows * (c_.head_dim + c_.idim) * 4;
        }
        if (l.index_source) {
            l.idx_wq_b = load_linear(b + "attn.indexer.wq_b");
            l.idx_proj = load_linear(b + "attn.indexer.weights_proj");
        }

        auto eit = std::find(eng_layers_.begin(), eng_layers_.end(), (int)il);
        if (eit != eng_layers_.end()) {
            l.engram_idx = (int)(eit - eng_layers_.begin());
            l.eng_wkv = load_linear(b + "engram.wkv");
            l.eng_q = upload_f32(b + "engram.q_weight");
            l.eng_k = upload_f32(b + "engram.k_weight");
            const StTensor *ew = need_tensor(f_, b + "engram.embed.weight");
            const StTensor *es = need_tensor(f_, b + "engram.embed.scale");
            l.eng_w_shard = ew->shard;
            l.eng_w_off = ew->offset;
            l.eng_s_shard = es->shard;
            l.eng_s_off = es->offset;
        }

        l.gate_w = upload_raw(b + "ffn.gate.weight", DT_BF16);
        const StTensor *gb = need_tensor(f_, b + "ffn.gate.bias");
        l.gate_bias.resize(c_.experts);
        if (gb->type == DT_F32) {
            std::memcpy(l.gate_bias.data(), f_.data(*gb), c_.experts * sizeof(float));
        } else {
            const uint16_t *s16 = (const uint16_t *)f_.data(*gb);
            for (uint32_t i = 0; i < c_.experts; i++) l.gate_bias[i] = bf16_to_f32(s16[i]);
        }

        l.sh_w1 = load_linear(b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(b + "ffn.shared_experts.w2");
        l.win_kv = ctx_.alloc_buffer((size_t)c_.window * c_.head_dim * 4, false);
        resident_bytes_ += (size_t)c_.window * c_.head_dim * 4;

        // Index routed expert disk offsets
        l.experts.resize(c_.experts);
        const char *wn[3] = {"w1", "w3", "w2"};
        for (uint32_t e = 0; e < c_.experts; e++) {
            for (int p = 0; p < 3; p++) {
                const std::string en = b + "ffn.experts." + std::to_string(e) + "." + wn[p];
                const StTensor *tw = need_tensor(f_, en + ".weight");
                const StTensor *ts = need_tensor(f_, en + ".scale");
                if (tw->type != DT_I8 || ts->type != DT_F8_E8M0 || tw->shard != ts->shard) {
                    throw std::runtime_error("Unexpected expert tensor format: " + en);
                }
                if (p == 0) l.experts[e].shard = tw->shard;
                else if (l.experts[e].shard != tw->shard) {
                    throw std::runtime_error("Expert segments split across shards: " + en);
                }
                l.experts[e].w_off[p] = tw->offset;
                l.experts[e].s_off[p] = ts->offset;
                if (il == 0 && e == 0) {
                    seg_bytes_w_[p] = (size_t)tw->nbytes;
                    seg_bytes_s_[p] = (size_t)ts->nbytes;
                }
            }
        }
    }

    // Optional DSpark draft head (resident weights allocated BEFORE sizing expert cache!)
    if (load_dspark) {
        load_dspark_weights(g);
    }

    // 2. Allocate multi-position scratch buffers (kMaxPos = 8) BEFORE sizing expert cache
    const uint32_t qd = c_.heads * c_.head_dim;
    const size_t NP = (size_t)kMaxPos;
    const size_t eng_per = (size_t)(eng_ngram_ - 1) * eng_heads_;
    const size_t align256 = std::max<size_t>(256, ctx_.min_ssbo_offset_align());
    auto alloc_scratch = [&](size_t bytes) {
        resident_bytes_ += bytes;
        return ctx_.alloc_buffer(bytes, false);
    };
    b_emb_row_  = alloc_scratch(NP * c_.dim * 2);
    b_h_        = alloc_scratch(NP * c_.hc * c_.dim * 4);
    b_res_      = alloc_scratch(NP * c_.hc * c_.dim * 4);
    b_t0_       = alloc_scratch(NP * std::max<size_t>(qd, c_.dim) * 4);
    b_xn_       = alloc_scratch(NP * c_.dim * 4);
    const size_t max_xq_row = std::max<size_t>({(size_t)qd, (size_t)c_.o_groups * c_.o_rank,
                                                eng_per * 256, (size_t)c_.dim * 3});
    b_xq_       = alloc_scratch(NP * max_xq_row * 4);
    b_qr_       = alloc_scratch(NP * c_.q_rank * 4);
    b_xq2_      = alloc_scratch(NP * c_.q_rank * 4);
    b_q_        = alloc_scratch(NP * qd * 4);
    b_kvs_      = alloc_scratch(NP * c_.head_dim * 4);
    b_o_        = alloc_scratch(NP * qd * 4);
    b_low_      = alloc_scratch(NP * c_.o_groups * c_.o_rank * 4);
    b_sub_      = alloc_scratch(NP * c_.dim * 4);
    b_compk_    = alloc_scratch(NP * c_.head_dim * 4);
    b_compg_    = alloc_scratch(NP * c_.head_dim * 4);
    b_idx_q_    = alloc_scratch(NP * c_.ih * c_.idim * 4);
    b_idx_w_    = alloc_scratch(NP * c_.ih * 4);
    b_idx_sc_   = alloc_scratch((size_t)(ctx_len_ + 8) * 4);
    const size_t pick_stride = align_up(c_.index_topk + 8, 64);  // 256B aligned SSBO slice stride
    const size_t aidx_stride = align_up(c_.window + c_.index_topk + 16, 64);
    b_picks_    = alloc_scratch(NP * pick_stride * 4);
    b_aidx_     = alloc_scratch(NP * aidx_stride * 4);
    b_pre_mix_  = alloc_scratch(NP * c_.hc * 4);
    b_pre_attn_ = alloc_scratch(NP * c_.hc * 4);
    b_pre_ffn_  = alloc_scratch(NP * c_.hc * 4);
    b_post_     = alloc_scratch(NP * c_.hc * 4);
    b_comb_     = alloc_scratch(NP * c_.hc * c_.hc * 4);
    b_rlog_     = alloc_scratch(NP * c_.experts * 4);
    b_rsc_      = alloc_scratch(NP * c_.experts * 4);
    b_rw_       = alloc_scratch(NP * c_.topk * 4);
    b_moe_g_    = alloc_scratch(NP * c_.topk * c_.inter * 4);
    b_moe_u_    = alloc_scratch(NP * c_.topk * c_.inter * 4);
    if (b_moe_g_.mapped) std::memset(b_moe_g_.mapped, 0, NP * c_.topk * c_.inter * 4);
    if (b_moe_u_.mapped) std::memset(b_moe_u_.mapped, 0, NP * c_.topk * c_.inter * 4);
    b_moe_mid_  = alloc_scratch(NP * c_.topk * c_.inter * 4);
    b_moe_midq_ = alloc_scratch(NP * c_.topk * c_.inter * 4);
    b_moe_eo_   = alloc_scratch(NP * c_.topk * c_.dim * 4);
    b_sh_g_     = alloc_scratch(NP * c_.inter * 4);
    b_sh_u_     = alloc_scratch(NP * c_.inter * 4);
    b_sh_mid_   = alloc_scratch(NP * c_.inter * 4);
    b_sh_midq_  = alloc_scratch(NP * c_.inter * 4);
    b_sh_out_   = alloc_scratch(NP * c_.dim * 4);
    b_sh_one_   = alloc_scratch(NP * 4);
    for (size_t i = 0; i < NP; i++) ((float *)b_sh_one_.mapped)[i] = 1.0f;
    b_ffn_out_  = alloc_scratch(NP * c_.dim * 4);
    b_eng_raw_  = alloc_scratch(NP * eng_per * 264);
    b_eng_vals_ = alloc_scratch(NP * eng_per * 256 * 4);
    b_eng_kv_   = alloc_scratch(NP * (c_.hc + 1) * c_.dim * 4);
    b_logits_   = alloc_scratch(NP * c_.vocab * 4);

    // Lens lookahead scratch (tiny, isolated from active layer buffers)
    b_lens_pre_  = alloc_scratch(NP * c_.hc * 4);
    b_lens_post_ = alloc_scratch(NP * c_.hc * 4);
    b_lens_comb_ = alloc_scratch(NP * c_.hc * c_.hc * 4);
    b_lens_t0_   = alloc_scratch(NP * c_.dim * 4);
    b_lens_xn_   = alloc_scratch(NP * c_.dim * 4);
    b_lens_rlog_ = alloc_scratch(NP * c_.experts * 4);
    b_lens_rsc_  = alloc_scratch(NP * c_.experts * 4);

    eng_host_stage_.resize(NP * std::max<size_t>(eng_layers_.size(), 1) * eng_per * 264);

    // 3. Layout expert slot & allocate sharded <4GiB VkExpertPool from LIVE remaining budget!
    // Reserve contiguous [w_region | s_region] with +8 KiB page-alignment padding each so real
    // safetensors experts (100% contiguous [w1,w2,w3] + [s1,s2,s3]) stream 100% zero-copy O_DIRECT!
    const size_t align_fb = std::max<size_t>(256, align256);
    const size_t w_sum = seg_bytes_w_[0] + seg_bytes_w_[1] + seg_bytes_w_[2];
    const size_t s_sum = seg_bytes_s_[0] + seg_bytes_s_[1] + seg_bytes_s_[2];
    slot_w_base_ = 0;
    size_t cur_w = 0;
    for (int p = 0; p < 3; p++) {
        seg_off_w_[p] = align_up(cur_w, align_fb);
        cur_w = seg_off_w_[p] + seg_bytes_w_[p];
    }
    const size_t w_region = align_up(std::max(cur_w, w_sum + 8192), 4096);
    slot_s_base_ = w_region;
    size_t cur_s = slot_s_base_;
    for (int p = 0; p < 3; p++) {
        seg_off_s_[p] = align_up(cur_s, align_fb);
        cur_s = seg_off_s_[p] + seg_bytes_s_[p];
    }
    const size_t s_region = align_up(std::max(cur_s - slot_s_base_, s_sum + 8192), 4096);
    const size_t slot_payload = slot_s_base_ + s_region;
    const size_t headroom_bytes = (size_t)(headroom_gib * 1024.0 * 1024.0 * 1024.0);
    size_t eff_max_slots = max_cache_slots;
    if (eff_max_slots == 0 && max_cache_gib > 0.0) {
        const size_t align = std::max<size_t>(4096, ctx_.min_ssbo_offset_align());
        const size_t slot_stride = align_up(slot_payload, align);
        const size_t max_bytes = (size_t)(max_cache_gib * 1024.0 * 1024.0 * 1024.0);
        eff_max_slots = std::max<size_t>((size_t)c_.topk, max_bytes / std::max<size_t>(slot_stride, 1));
    }
    pool_.init(ctx_, slot_payload, headroom_bytes, eff_max_slots, (size_t)3584 * 1024 * 1024, true);

    const size_t total_layer_slots = (size_t)(c_.layers + (dc_.enabled ? (uint32_t)dc_.blocks : 0u));
    slot_of_.assign(total_layer_slots * c_.experts, -1);
    slot_owner_.assign(pool_.num_slots(), -1);
    slot_tick_.assign(pool_.num_slots(), 0);
    slot_heat_.assign(pool_.num_slots(), 0.0f);
    lru_prev_.assign(pool_.num_slots(), -1);
    lru_next_.assign(pool_.num_slots(), -1);
    lru_in_.assign(pool_.num_slots(), 0);
    lru_head_ = -1;
    lru_tail_ = -1;
    next_free_slot_ = 0;

    // Calibrated upstream STBL_EVICT_TAIL = round(L * E / 15 / 128) * 128 (40*384/15 = 1024)
    int default_tail = std::max(128, (int)std::lround((double)c_.layers * (double)c_.experts / 15.0 / 128.0) * 128);
    ev_tail0_ = default_tail;
    ev_half0_ = 128.0;
    ev_long_ = 1024;
    ev_long_tail_ = 4 * default_tail;
    ev_long_half_ = 256.0;
    ev_soft_ = 0.5;
    ev_soft_k_ = 12;
    if (const char *v = std::getenv("STBL_EVICT_TAIL"); v && v[0]) ev_tail0_ = std::max(0, std::atoi(v));
    if (const char *v = std::getenv("STBL_EVICT_HALF"); v && v[0]) ev_half0_ = std::max(1.0, std::atof(v));
    if (const char *v = std::getenv("STBL_HEAT_SOFT"); v && v[0]) ev_soft_ = std::max(0.0, std::atof(v));
    if (const char *v = std::getenv("STBL_EVICT_LONG"); v && v[0]) ev_long_ = std::max(0, std::atoi(v));
    ev_tail_ = ev_tail0_;
    ev_half_ = ev_half0_;
    ev_long_on_ = false;
    ev_pos0_ = 0;
    ev_off_ = 0;
    ev_freq_.assign(total_layer_slots * c_.experts, 0.0);

    slot_job_.assign(pool_.num_slots(), nullptr);
    slot_w_off_.assign(pool_.num_slots(), {seg_off_w_[0], seg_off_w_[1], seg_off_w_[2]});
    slot_s_off_.assign(pool_.num_slots(), {seg_off_s_[0], seg_off_s_[1], seg_off_s_[2]});
    cache_clock_ = 1;

    io_coord_.start();
    reset_state();
}

void DsEngine::close() {
    for (auto &fut : eng_futures_) {
        if (fut.valid()) {
            try { fut.get(); } catch (...) {}
        }
    }
    eng_futures_.clear();
    cancel_stale_prefetches(-1);
    io_coord_.stop();
    inflight_pf_.clear();
    slot_job_.clear();

    for (int fd : dio_fds_) {
        if (fd >= 0) ::close(fd);
    }
    dio_fds_.clear();
    dio_sizes_.clear();
    slot_w_off_.clear();
    slot_s_off_.clear();

    pool_.destroy();

    auto free_layer = [&](DsLayer &l) {
        for (int s = 0; s < 2; s++) {
            ctx_.free_buffer(l.hc_fn[s]);
            ctx_.free_buffer(l.hc_scale[s]);
            ctx_.free_buffer(l.hc_base[s]);
            ctx_.free_buffer(l.norm[s]);
        }
        ctx_.free_buffer(l.sinks);
        ctx_.free_buffer(l.q_norm);
        ctx_.free_buffer(l.kv_norm);
        free_linear(l.wq_a);
        free_linear(l.wq_b);
        free_linear(l.wkv);
        free_linear(l.wo_a);
        free_linear(l.wo_b);
        free_linear(l.comp_wkv);
        free_linear(l.comp_gate);
        free_linear(l.idx_wk);
        free_linear(l.idx_wq_b);
        free_linear(l.idx_proj);
        ctx_.free_buffer(l.comp_norm);
        ctx_.free_buffer(l.idx_k_norm);
        ctx_.free_buffer(l.comp_state_kv);
        ctx_.free_buffer(l.comp_state_sc);
        ctx_.free_buffer(l.comp_kv);
        ctx_.free_buffer(l.idx_k);
        free_linear(l.eng_wkv);
        ctx_.free_buffer(l.eng_q);
        ctx_.free_buffer(l.eng_k);
        ctx_.free_buffer(l.gate_w);
        free_linear(l.sh_w1);
        free_linear(l.sh_w3);
        free_linear(l.sh_w2);
        ctx_.free_buffer(l.win_kv);
    };
    for (auto &l : layers_) free_layer(l);
    layers_.clear();
    for (auto &l : draft_layers_) free_layer(l);
    draft_layers_.clear();

    free_linear(ds_proj_);
    ctx_.free_buffer(ds_main_norm_);
    ctx_.free_buffer(ds_norm_);
    ctx_.free_buffer(ds_mk_embd_);
    ctx_.free_buffer(ds_mk_head_);
    ctx_.free_buffer(b_mh_);
    ctx_.free_buffer(b_ds_mx_);
    ctx_.free_buffer(b_ds_emb_);
    ctx_.free_buffer(b_ds_bias_);
    ctx_.free_buffer(b_mk_cache_);
    dc_ = DsDraftCfg{};

    ctx_.free_buffer(head_w_);
    ctx_.free_buffer(out_norm_);
    ctx_.free_buffer(rope_plain_);
    ctx_.free_buffer(rope_comp_);

    VkBuf *scratches[] = {
        &b_emb_row_, &b_h_, &b_res_, &b_t0_, &b_xn_, &b_xq_, &b_qr_, &b_xq2_,
        &b_q_, &b_kvs_, &b_o_, &b_low_, &b_sub_, &b_compk_, &b_compg_,
        &b_idx_q_, &b_idx_w_, &b_idx_sc_, &b_picks_, &b_aidx_,
        &b_pre_mix_, &b_pre_attn_, &b_pre_ffn_, &b_post_, &b_comb_,
        &b_rlog_, &b_rsc_, &b_rw_, &b_moe_g_, &b_moe_u_, &b_moe_mid_, &b_moe_midq_, &b_moe_eo_,
        &b_sh_g_, &b_sh_u_, &b_sh_mid_, &b_sh_midq_, &b_sh_out_, &b_sh_one_, &b_ffn_out_,
        &b_eng_raw_, &b_eng_vals_, &b_eng_kv_, &b_logits_,
        &b_lens_pre_, &b_lens_post_, &b_lens_comb_, &b_lens_t0_, &b_lens_xn_, &b_lens_rlog_, &b_lens_rsc_
    };
    for (VkBuf *b : scratches) ctx_.free_buffer(*b);

    VkPipelineHandle *pipes[] = {
        &p_mxfp4_, &p_mxfp4_idx_, &p_fp8_, &p_bf16_, &p_actq8_, &p_actq4_,
        &p_rms_, &p_swiglu_, &p_swiglu_q8_idx_, &p_rope_, &p_router_, &p_hc_, &p_hc_app_, &p_hc_mean_,
        &p_erows_, &p_egate_, &p_idx_sc_, &p_idx_tk_, &p_dsa_att_, &p_aidx_bld_,
        &p_moe_sum_, &p_comp_pool_, &p_scale_, &p_embed_
    };
    for (VkPipelineHandle *p : pipes) ctx_.destroy_pipeline(*p);
    for (int i = 0; i < 8; i++) {
        ctx_.destroy_pipeline(p_mxfp4_idx_nc_[i]);
        ctx_.destroy_pipeline(p_bf16_nc_[i]);
    }

    ctx_.destroy();
    resident_bytes_ = 0;
    pos_ = 0;
    batch_pos0_ = 0;
    batch_n_ = 0;
    ds_pos_ = 0;
}

void DsEngine::reset_state() {
    for (auto &fut : eng_futures_) {
        if (fut.valid()) {
            try { fut.get(); } catch (...) {}
        }
    }
    eng_futures_.clear();
    if (pos_ > 0) ev_off_ += (int64_t)pos_;
    if (ev_long_on_) ev_set_long(false);
    pos_ = 0;
    batch_pos0_ = 0;
    batch_n_ = 0;
    ds_pos_ = 0;
    history_.clear();
    undo_win_.clear();
    undo_comp_.clear();
    undo_heat_.clear();
    for (int j = 0; j < kMaxPos; j++) {
        cur_npick_[j] = 0;
        cand_mask_[j].clear();
    }
    for (uint32_t il = 0; il < layers_.size(); il++) {
        DsLayer &l = layers_[il];
        if (l.comp_state_sc.mapped) {
            float *sc = (float *)l.comp_state_sc.mapped;
            size_t n = (size_t)c_.ratio[il] * c_.head_dim;
            for (size_t i = 0; i < n; i++) sc[i] = -std::numeric_limits<float>::infinity();
        }
    }
    // Reset dynamic speculative rule calibration to official DSpark priors
    mg_w_[0] = 0.6607;
    mg_w_[1] = -0.8429;
    mg_w_[2] = 0.4208;
    dc_b_ = 0.0065;
    dc_hm_ = 0.0035;
    dc_m_ = 0.0004;
    fit_a_ = 0.05;
    fit_s_ = 0.025;
    dcal_.start(mg_w_[1], mg_w_[2]);
    last_nv_ = 0;
    last_alt_n_ = 0;
    round_open_ = false;
    for (int j = 0; j < kMaxPos; j++) {
        last_margins_[j] = 0.0;
        last_alt_[j] = -1;
    }
}

void DsEngine::clear_undo() {
    if (dc_.enabled && ds_pos_ < pos_) {
        ds_flush();
    }
    batch_pos0_ = pos_;
    batch_n_ = 0;
    undo_win_.clear();
    undo_comp_.clear();
    undo_heat_.clear();
    round_open_ = false;
}

void DsEngine::dispatch_linear(const LinearW &lw, const VkBuf &x, const VkBuf &y,
                               uint32_t ncol, bool round_out, bool x_already_quantized,
                               uint32_t group_rows, uint32_t x_stride) {
    if (lw.type == DT_F8_E4M3) {
        const VkBuf *xin = &x;
        if (!x_already_quantized) {
            uint32_t row_elems = (x_stride > 0) ? x_stride : lw.k;
            uint32_t nb = (ncol * row_elems) / 32u;
            ctx_.dispatch(p_actq8_, {&x, &b_xq_}, &nb, sizeof(nb), div_up(nb, 8));
            ctx_.barrier();
            xin = &b_xq_;
        }
        struct { uint32_t rows, k, ncol, round_out, group_rows, x_stride; } pc = {
            lw.rows, lw.k, ncol, round_out ? 1u : 0u, group_rows, x_stride
        };
        ctx_.dispatch(fp8_pipe(ncol), {&lw.w, &lw.s, xin, &y}, &pc, sizeof(pc), div_up(lw.rows, 8));
    } else if (lw.type == DT_BF16) {
        struct { uint32_t rows, k, ncol, round_out; } pc = {lw.rows, lw.k, ncol, round_out ? 1u : 0u};
        ctx_.dispatch(bf16_pipe(ncol), {&lw.w, &x, &y}, &pc, sizeof(pc), div_up(lw.rows, 8));
    } else {
        throw std::runtime_error("Unsupported linear weight dtype");
    }
}

void DsEngine::start_engram_reads(int n) {
    if (eng_layers_.empty()) return;
    const int nl = (int)eng_layers_.size();
    const int per_layer = (eng_ngram_ - 1) * eng_heads_;
    const int hist_end = (int)history_.size();
    const int hist_start = hist_end - n;

    // Drain any prior futures (e.g. if an earlier forward threw)
    for (auto &fut : eng_futures_) {
        if (fut.valid()) {
            try { fut.get(); } catch (...) {}
        }
    }
    eng_futures_.resize((size_t)nl);

    // Launch one parallel reader per Engram layer so Layer 1 only waits for li=0
    // while li=1 (Layer 14) finishes in the background across Layers 1..13!
    for (int li = 0; li < nl; li++) {
        struct EngRowTask {
            uint8_t *dst;
            uint64_t row;
        };
        const DsLayer &l = layers_[eng_layers_[li]];
        const int wfd = f_.fd[l.eng_w_shard];
        const int sfd = f_.fd[l.eng_s_shard];
        const uint64_t w_off = l.eng_w_off;
        const uint64_t s_off = l.eng_s_off;

        auto tasks = std::make_shared<std::vector<EngRowTask>>();
        tasks->reserve((size_t)n * (size_t)per_layer);
        for (int pos_j = 0; pos_j < n; pos_j++) {
            const int p = hist_start + pos_j;
            uint64_t rolling = 0;
            uint8_t *dst_base = eng_host_stage_.data() + ((size_t)li * n + pos_j) * per_layer * 264;
            for (int shift = 0; shift < eng_ngram_; shift++) {
                int64_t tok = (int64_t)eng_pad_;
                if (p >= shift) tok = history_[p - shift];
                const uint64_t prod = (uint64_t)tok * mult_[(size_t)li * eng_ngram_ + shift];
                rolling = (shift == 0) ? prod : (rolling ^ prod);
                if (shift == 0) continue;
                for (int h = 0; h < eng_heads_; h++) {
                    const int j = (shift - 1) * eng_heads_ + h;
                    const uint64_t pr = primes_[(size_t)li * per_layer + j];
                    uint64_t off = 0;
                    for (int q = 0; q < j; q++) off += primes_[(size_t)li * per_layer + q];
                    tasks->push_back({dst_base + (size_t)j * 264, rolling % pr + off});
                }
            }
        }

        eng_futures_[li] = std::async(std::launch::async, [tasks, wfd, sfd, w_off, s_off]() {
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
            const size_t total = tasks->size();
            const size_t nthr = std::min<size_t>(16, total);
            auto work = [&]() {
                for (size_t idx; ok.load(std::memory_order_relaxed) && (idx = next.fetch_add(1)) < total;) {
                    const EngRowTask &t = (*tasks)[idx];
                    if (::pread(wfd, t.dst, 256, (off_t)(w_off + t.row * 256ULL)) != 256 ||
                        ::pread(sfd, t.dst + 256, 8, (off_t)(s_off + t.row * 8ULL)) != 8) {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(nthr > 0 ? nthr - 1 : 0);
            for (size_t t = 1; t < nthr; t++) pool.emplace_back(work);
            work();
            for (auto &th : pool) th.join();
            if (!ok.load()) throw std::runtime_error("Engram pread failed");
        });
    }
}

void DsEngine::run_engram(int il, int n) {
    DsLayer &l = layers_[il];
    const int li = l.engram_idx;
    const int per_layer = (eng_ngram_ - 1) * eng_heads_;

    if (li >= 0 && (size_t)li < eng_futures_.size() && eng_futures_[li].valid()) {
        auto te0 = std::chrono::steady_clock::now();
        eng_futures_[li].get();
        auto te1 = std::chrono::steady_clock::now();
        stats_.engram_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();
    }
    const size_t bytes = (size_t)n * per_layer * 264;
    std::memcpy(b_eng_raw_.mapped,
                eng_host_stage_.data() + (size_t)li * bytes,
                bytes);
    ctx_.flush(b_eng_raw_);

    auto tg0 = std::chrono::steady_clock::now();
    uint32_t n_rows = (uint32_t)(n * per_layer);
    struct { uint32_t dim, hc; float eps, inv_sqd; } g_pc = {
        c_.dim, c_.hc, c_.eps, (float)(1.0 / std::sqrt((double)c_.dim))
    };
    ctx_.begin_cmd();
    ctx_.dispatch(p_erows_, {&b_eng_raw_, &b_eng_vals_}, &n_rows, sizeof(n_rows), div_up(n_rows * 256u, 256u));
    ctx_.barrier();
    dispatch_linear(l.eng_wkv, b_eng_vals_, b_eng_kv_, (uint32_t)n, true, false);
    ctx_.barrier();
    ctx_.dispatch(p_egate_, {&b_h_, &b_eng_kv_, &l.eng_q, &l.eng_k}, &g_pc, sizeof(g_pc), c_.hc, (uint32_t)n);
    ctx_.barrier();
    ctx_.end_and_wait();
    auto tg1 = std::chrono::steady_clock::now();
    stats_.gpu_ms += std::chrono::duration<double, std::milli>(tg1 - tg0).count();
}

void DsEngine::run_attention(int il, int n, bool save_undo) {
    DsLayer &l = layers_[il];
    const int ratio = c_.ratio[il];
    const uint32_t qd = c_.heads * c_.head_dim;
    const VkBuf &rope_tbl = ratio ? rope_comp_ : rope_plain_;

    // Snapshot pre-batch win_kv & comp_state before recording the single command buffer
    std::vector<float> pre_comp_kv, pre_comp_sc;
    if (save_undo) {
        for (int j = 0; j < n; j++) {
            const int win_slot = (pos_ + j) % (int)c_.window;
            const float *win_src = (const float *)l.win_kv.mapped + (size_t)win_slot * c_.head_dim;
            UndoWin u;
            u.layer = (j << 16) | il;
            u.slot = win_slot;
            u.prev.resize(c_.head_dim);
            if (l.win_kv.mapped) std::memcpy(u.prev.data(), win_src, c_.head_dim * sizeof(float));
            undo_win_.push_back(std::move(u));
        }
        if (ratio > 1 && l.kv_source) {
            const size_t total = (size_t)ratio * c_.head_dim;
            pre_comp_kv.resize(total);
            pre_comp_sc.resize(total);
            if (l.comp_state_kv.mapped) std::memcpy(pre_comp_kv.data(), l.comp_state_kv.mapped, total * sizeof(float));
            if (l.comp_state_sc.mapped) std::memcpy(pre_comp_sc.data(), l.comp_state_sc.mapped, total * sizeof(float));
        }
    }

    auto tg0 = std::chrono::steady_clock::now();
    ctx_.begin_cmd();
    // Fused DSpark target capture (avoids separate GPU round-trip on layers 37/38/39)
    if (dc_.enabled) {
        for (size_t t = 0; t < dc_.targets.size(); t++) {
            if (il == dc_.targets[t]) {
                struct { uint32_t dim, hc, out_stride, out_offset; } mpc = {
                    c_.dim, c_.hc, (uint32_t)(dc_.targets.size() * c_.dim), (uint32_t)(t * c_.dim)
                };
                ctx_.dispatch(p_hc_mean_, {&b_h_, &b_mh_}, &mpc, sizeof(mpc), div_up(c_.dim, 256), (uint32_t)n);
            }
        }
    }
    struct { uint32_t hc, dim, iters; float neps, heps; } hpc = {c_.hc, c_.dim, c_.sinkhorn, c_.eps, c_.hc_eps};
    struct { uint32_t dim, hc, mode; } pre_pc = {c_.dim, c_.hc, 0u};
    struct { uint32_t rows, dim; float eps; } rms_d = {(uint32_t)n, c_.dim, c_.eps};
    struct { uint32_t rows, dim; float eps; } rms_q = {(uint32_t)n, c_.q_rank, c_.eps};
    struct { uint32_t rows, dim; float eps; } rms_kv = {(uint32_t)n, c_.head_dim, c_.eps};
    struct { uint32_t rows, dim; float eps; } rms_kv1 = {1u, c_.head_dim, c_.eps};

    ctx_.dispatch(p_hc_, {&b_h_, &l.hc_fn[0], &l.hc_scale[0], &l.hc_base[0], &b_pre_attn_, &b_post_, &b_comb_},
                  &hpc, sizeof(hpc), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_hc_app_, {&b_h_, &b_t0_, &b_pre_mix_, &b_comb_, &b_t0_},
                  &pre_pc, sizeof(pre_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_rms_, {&b_t0_, &l.norm[0], &b_xn_}, &rms_d, sizeof(rms_d), (uint32_t)n);
    ctx_.barrier();

    if (l.wq_a.type == DT_F8_E4M3 || l.wkv.type == DT_F8_E4M3) {
        uint32_t nb_d = ((uint32_t)n * c_.dim) / 32u;
        ctx_.dispatch(p_actq8_, {&b_xn_, &b_xq_}, &nb_d, sizeof(nb_d), div_up(nb_d, 8));
        ctx_.barrier();
    }
    dispatch_linear(l.wq_a, l.wq_a.type == DT_F8_E4M3 ? b_xq_ : b_xn_, b_t0_, (uint32_t)n, true, l.wq_a.type == DT_F8_E4M3);
    dispatch_linear(l.wkv, l.wkv.type == DT_F8_E4M3 ? b_xq_ : b_xn_, b_kvs_, (uint32_t)n, true, l.wkv.type == DT_F8_E4M3);
    ctx_.barrier();

    ctx_.dispatch(p_rms_, {&b_t0_, &l.q_norm, &b_qr_}, &rms_q, sizeof(rms_q), (uint32_t)n);
    ctx_.dispatch(p_rms_, {&b_kvs_, &l.kv_norm, &b_kvs_}, &rms_kv, sizeof(rms_kv), (uint32_t)n);
    ctx_.barrier();

    struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_kv = {
        1u, c_.head_dim, c_.rope, 0u, c_.head_dim, (uint32_t)pos_
    };
    ctx_.dispatch(p_rope_, {&b_kvs_, &rope_tbl}, &rp_kv, sizeof(rp_kv), div_up(c_.rope / 2, 256), (uint32_t)n);
    ctx_.barrier();
    uint32_t nb_kv = ((uint32_t)n * c_.head_dim) / 32u;
    ctx_.dispatch(p_actq8_, {&b_kvs_, &b_kvs_}, &nb_kv, sizeof(nb_kv), div_up(nb_kv, 8));

    if (l.wq_b.type == DT_F8_E4M3 || (l.index_source && l.idx_wq_b.type == DT_F8_E4M3)) {
        uint32_t nb_qr = ((uint32_t)n * c_.q_rank) / 32u;
        ctx_.dispatch(p_actq8_, {&b_qr_, &b_xq2_}, &nb_qr, sizeof(nb_qr), div_up(nb_qr, 8));
        ctx_.barrier();
    }
    dispatch_linear(l.wq_b, l.wq_b.type == DT_F8_E4M3 ? b_xq2_ : b_qr_, b_q_, (uint32_t)n, true, l.wq_b.type == DT_F8_E4M3);
    ctx_.barrier();
    struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_q = {
        c_.heads, c_.head_dim, c_.rope, 0u, qd, (uint32_t)pos_
    };
    ctx_.dispatch(p_rope_, {&b_q_, &rope_tbl}, &rp_q, sizeof(rp_q), div_up(c_.heads * (c_.rope / 2), 256), (uint32_t)n);

    if (ratio > 0) {
        if (l.kv_source) {
            dispatch_linear(l.comp_wkv, b_xn_, b_compk_, (uint32_t)n, ratio == 1, false);
            if (ratio > 1) dispatch_linear(l.comp_gate, b_xn_, b_compg_, (uint32_t)n, false, false);
        }
        if (l.index_source) {
            dispatch_linear(l.idx_wq_b, l.idx_wq_b.type == DT_F8_E4M3 ? b_xq2_ : b_qr_, b_idx_q_, (uint32_t)n, true, l.idx_wq_b.type == DT_F8_E4M3);
            dispatch_linear(l.idx_proj, b_xn_, b_idx_w_, (uint32_t)n, true, false);
            ctx_.barrier();
            struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_iq = {
                c_.ih, c_.idim, c_.rope, 0u, c_.ih * c_.idim, (uint32_t)pos_
            };
            ctx_.dispatch(p_rope_, {&b_idx_q_, &rope_tbl}, &rp_iq, sizeof(rp_iq), div_up(c_.ih * (c_.rope / 2), 256), (uint32_t)n);
            ctx_.barrier();
            struct { uint32_t n_el, blk, e4m3; } aq4_iq = {(uint32_t)n * c_.ih * c_.idim, 32u, 0u};
            ctx_.dispatch(p_actq4_, {&b_idx_q_}, &aq4_iq, sizeof(aq4_iq), div_up(aq4_iq.n_el, 256));
            struct { uint32_t n_el; float fac; } sc_iw = {
                (uint32_t)n * c_.ih, (float)(1.0 / std::sqrt((double)c_.idim) * (1.0 / std::sqrt((double)c_.ih)))
            };
            ctx_.dispatch(p_scale_, {&b_idx_w_}, &sc_iw, sizeof(sc_iw), div_up(sc_iw.n_el, 256));
        }
    }
    ctx_.barrier();

    // Per-position causal KV window update + compressor + indexer + sparse attention (ALL IN ONE CMD BUF!)
    const VkBuf &comp_kv_buf = (ratio > 0) ? layers_[owner_of(il)].comp_kv : l.win_kv;
    const size_t pick_stride = align_up(c_.index_topk + 8, 64);
    const size_t aidx_stride = align_up(c_.window + c_.index_topk + 16, 64);

    for (int j = 0; j < n; j++) {
        const int cur_pos = pos_ + j;
        const int win_slot = cur_pos % (int)c_.window;
        ctx_.copy_buffer(b_kvs_, (VkDeviceSize)j * c_.head_dim * 4,
                         l.win_kv, (VkDeviceSize)win_slot * c_.head_dim * 4,
                         (VkDeviceSize)c_.head_dim * 4);
        ctx_.barrier();

        const int nwin = std::min<int>((int)c_.window, cur_pos + 1);
        bool have_latent = false;
        if (ratio > 0) {
            const int comp_len = (cur_pos + 1) / ratio;
            const size_t lat_row = (size_t)(cur_pos / ratio);
            if (l.kv_source) {
                if (ratio == 1) {
                    have_latent = true;
                    VkBufSlice ck_sl = {&b_compk_, (VkDeviceSize)j * c_.head_dim * 4, (VkDeviceSize)c_.head_dim * 4};
                    VkBufSlice lat_sl = {&l.comp_kv, lat_row * c_.head_dim * 4, c_.head_dim * 4};
                    ctx_.dispatch_slices(p_rms_, {ck_sl, {&l.comp_norm, 0, VK_WHOLE_SIZE}, lat_sl},
                                         &rms_kv1, sizeof(rms_kv1), 1);
                    ctx_.barrier();
                } else {
                    const int slot = cur_pos % ratio;
                    ctx_.copy_buffer(b_compk_, (VkDeviceSize)j * c_.head_dim * 4,
                                     l.comp_state_kv, (VkDeviceSize)slot * c_.head_dim * 4,
                                     (VkDeviceSize)c_.head_dim * 4);
                    ctx_.copy_buffer(b_compg_, (VkDeviceSize)j * c_.head_dim * 4,
                                     l.comp_state_sc, (VkDeviceSize)slot * c_.head_dim * 4,
                                     (VkDeviceSize)c_.head_dim * 4);
                    ctx_.barrier();
                    if ((cur_pos + 1) % ratio == 0) {
                        have_latent = true;
                        struct { uint32_t ratio, width; } cp_pc = {(uint32_t)ratio, c_.head_dim};
                        ctx_.dispatch(p_comp_pool_, {&l.comp_state_kv, &l.comp_state_sc, &b_t0_},
                                      &cp_pc, sizeof(cp_pc), div_up(c_.head_dim, 256));
                        ctx_.barrier();
                        VkBufSlice lat_sl = {&l.comp_kv, lat_row * c_.head_dim * 4, c_.head_dim * 4};
                        ctx_.dispatch_slices(p_rms_, {{&b_t0_, 0, VK_WHOLE_SIZE}, {&l.comp_norm, 0, VK_WHOLE_SIZE}, lat_sl},
                                             &rms_kv1, sizeof(rms_kv1), 1);
                        ctx_.barrier();
                    }
                }
            }

            const uint32_t lat_pos = (uint32_t)(cur_pos + 1 - ratio);
            if (l.index_source) {
                if (have_latent) {
                    VkBufSlice lat_sl = {&l.comp_kv, lat_row * c_.head_dim * 4, c_.head_dim * 4};
                    VkBufSlice key_sl = {&l.idx_k, lat_row * c_.idim * 4, c_.idim * 4};
                    struct { uint32_t rows, k, ncol, round_out; } wk_pc = {l.idx_wk.rows, l.idx_wk.k, 1u, 1u};
                    ctx_.dispatch_slices(bf16_pipe(1u), {{&l.idx_wk.w, 0, VK_WHOLE_SIZE}, lat_sl, {&b_t0_, 0, VK_WHOLE_SIZE}},
                                         &wk_pc, sizeof(wk_pc), div_up(l.idx_wk.rows, 8));
                    ctx_.barrier();
                    struct { uint32_t rows, dim; float eps; } rms_id = {1u, c_.idim, c_.eps};
                    ctx_.dispatch_slices(p_rms_, {{&b_t0_, 0, VK_WHOLE_SIZE}, {&l.idx_k_norm, 0, VK_WHOLE_SIZE}, key_sl},
                                         &rms_id, sizeof(rms_id), 1);
                    ctx_.barrier();
                    struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_ik = {
                        1u, c_.idim, c_.rope, 0u, c_.idim, lat_pos
                    };
                    ctx_.dispatch_slices(p_rope_, {key_sl, {&rope_comp_, 0, VK_WHOLE_SIZE}},
                                         &rp_ik, sizeof(rp_ik), div_up(c_.rope / 2, 256), 1);
                    ctx_.barrier();
                    struct { uint32_t n_el, blk, e4m3; } aq4_ik = {c_.idim, 32u, 0u};
                    ctx_.dispatch_slices(p_actq4_, {key_sl}, &aq4_ik, sizeof(aq4_ik), div_up(c_.idim, 256));
                    ctx_.barrier();
                }

                const int kpick = std::min<int>((int)c_.index_topk, comp_len);
                cur_npick_[j] = kpick;
                const size_t pick_off_el = (size_t)j * pick_stride;
                VkBufSlice pk_sl = {&b_picks_, pick_off_el * 4, (VkDeviceSize)pick_stride * 4};
                if (comp_len > 0) {
                    const DsLayer &owner = layers_[owner_of(il)];
                    const bool host_cand = (c_.cand_layer >= 0 && (int64_t)(cur_pos + 1) > (int64_t)c_.cand_blocks * c_.cand_block);
                    if (comp_len > kpick || host_cand) {
                        VkBufSlice iq_sl = {&b_idx_q_, (VkDeviceSize)j * c_.ih * c_.idim * 4, (VkDeviceSize)c_.ih * c_.idim * 4};
                        VkBufSlice iw_sl = {&b_idx_w_, (VkDeviceSize)j * c_.ih * 4, (VkDeviceSize)c_.ih * 4};
                        struct { uint32_t n, heads, d; } is_pc = {(uint32_t)comp_len, c_.ih, c_.idim};
                        ctx_.dispatch_slices(p_idx_sc_, {iq_sl, {&owner.idx_k, 0, VK_WHOLE_SIZE}, iw_sl, {&b_idx_sc_, 0, VK_WHOLE_SIZE}},
                                             &is_pc, sizeof(is_pc), div_up((uint32_t)comp_len, 8));
                        ctx_.barrier();
                        if (!host_cand) {
                            struct { uint32_t n, k; int offset; } tk_pc = {(uint32_t)comp_len, (uint32_t)kpick, (int)c_.window};
                            ctx_.dispatch_slices(p_idx_tk_, {{&b_idx_sc_, 0, VK_WHOLE_SIZE}, pk_sl}, &tk_pc, sizeof(tk_pc), 1);
                            ctx_.barrier();
                        } else {
                            // Break command buffer ONLY past 16K context for host candidate block mask
                            ctx_.end_and_wait();
                            std::vector<float> s((const float *)b_idx_sc_.mapped,
                                                 (const float *)b_idx_sc_.mapped + comp_len);
                            if (il == c_.cand_layer) {
                                cand_mask_[j] = candidate_mask_cpu(s.data(), comp_len, c_.cand_blocks, c_.cand_block);
                            } else if (il > c_.cand_layer && (int)cand_mask_[j].size() == comp_len) {
                                for (int i = 0; i < comp_len; i++) {
                                    if (!cand_mask_[j][i]) s[i] = -std::numeric_limits<float>::infinity();
                                }
                            }
                            std::vector<int> ord(comp_len);
                            std::iota(ord.begin(), ord.end(), 0);
                            std::partial_sort(ord.begin(), ord.begin() + kpick, ord.end(), [&](int a, int b) {
                                return s[a] > s[b] || (s[a] == s[b] && a < b);
                            });
                            ord.resize(kpick);
                            std::sort(ord.begin(), ord.end());
                            int *pk = (int *)b_picks_.mapped + pick_off_el;
                            for (int i = 0; i < kpick; i++) pk[i] = ord[i] + (int)c_.window;
                            ctx_.begin_cmd();
                        }
                    } else {
                        // Fill b_picks_[j] with [window..window+comp_len-1] directly on GPU
                        struct { uint32_t nwin, npick, window, use_picks; } bp_pc = {0u, (uint32_t)comp_len, c_.window, 0u};
                        ctx_.dispatch_slices(p_aidx_bld_, {pk_sl, pk_sl}, &bp_pc, sizeof(bp_pc), div_up((uint32_t)comp_len, 256));
                        ctx_.barrier();
                    }
                }
            }

            if (have_latent) {
                VkBufSlice lat_sl = {&l.comp_kv, lat_row * c_.head_dim * 4, c_.head_dim * 4};
                struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_lat = {
                    1u, c_.head_dim, c_.rope, 0u, c_.head_dim, lat_pos
                };
                ctx_.dispatch_slices(p_rope_, {lat_sl, {&rope_comp_, 0, VK_WHOLE_SIZE}},
                                     &rp_lat, sizeof(rp_lat), div_up(c_.rope / 2, 256), 1);
                ctx_.barrier();
                struct { uint32_t n_el, blk, e4m3; } aq4_lat = {c_.head_dim, 16u, 1u};
                ctx_.dispatch_slices(p_actq4_, {lat_sl}, &aq4_lat, sizeof(aq4_lat), div_up(c_.head_dim, 256));
                ctx_.barrier();
            }
        }

        const int npick = (ratio > 0) ? cur_npick_[j] : 0;
        VkBufSlice pk_sl = {&b_picks_, (VkDeviceSize)j * pick_stride * 4, (VkDeviceSize)pick_stride * 4};
        VkBufSlice ai_sl = {&b_aidx_, (VkDeviceSize)j * aidx_stride * 4, (VkDeviceSize)aidx_stride * 4};
        struct { uint32_t nwin, npick, window, use_picks; } ab_pc = {
            (uint32_t)nwin, (uint32_t)npick, c_.window, 1u
        };
        ctx_.dispatch_slices(p_aidx_bld_, {pk_sl, ai_sl}, &ab_pc, sizeof(ab_pc), div_up((uint32_t)(nwin + npick), 256));
        ctx_.barrier();

        VkBufSlice q_sl = {&b_q_, (VkDeviceSize)j * qd * 4, (VkDeviceSize)qd * 4};
        VkBufSlice o_sl = {&b_o_, (VkDeviceSize)j * qd * 4, (VkDeviceSize)qd * 4};
        struct { uint32_t heads, d, n1, n_idx; float scale; } att_pc = {
            c_.heads, c_.head_dim, c_.window, (uint32_t)(nwin + npick), (float)(1.0 / std::sqrt((double)c_.head_dim))
        };
        ctx_.dispatch_slices(p_dsa_att_, {q_sl, {&l.win_kv, 0, VK_WHOLE_SIZE}, {&comp_kv_buf, 0, VK_WHOLE_SIZE},
                                          ai_sl, {&l.sinks, 0, VK_WHOLE_SIZE}, o_sl},
                             &att_pc, sizeof(att_pc), c_.heads);
        ctx_.barrier();
    }

    // Batched post-attention: InvRoPE -> grouped wo_a -> wo_b -> hc_post -> FFN HC + RMSNorm + Router!
    struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_inv = {
        c_.heads, c_.head_dim, c_.rope, 1u, qd, (uint32_t)pos_
    };
    ctx_.dispatch(p_rope_, {&b_o_, &rope_tbl}, &rp_inv, sizeof(rp_inv), div_up(c_.heads * (c_.rope / 2), 256), (uint32_t)n);
    ctx_.barrier();

    dispatch_linear(l.wo_a, b_o_, b_low_, (uint32_t)n, true, false, c_.o_rank, qd);
    ctx_.barrier();
    dispatch_linear(l.wo_b, b_low_, b_sub_, (uint32_t)n, true, false);
    ctx_.barrier();

    struct { uint32_t dim, hc, mode; } post_pc = {c_.dim, c_.hc, 1u};
    ctx_.dispatch(p_hc_app_, {&b_h_, &b_sub_, &b_post_, &b_comb_, &b_res_},
                  &post_pc, sizeof(post_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();

    ctx_.dispatch(p_hc_, {&b_res_, &l.hc_fn[1], &l.hc_scale[1], &l.hc_base[1], &b_pre_ffn_, &b_post_, &b_comb_},
                  &hpc, sizeof(hpc), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_hc_app_, {&b_res_, &b_t0_, &b_pre_attn_, &b_comb_, &b_t0_},
                  &pre_pc, sizeof(pre_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_rms_, {&b_t0_, &l.norm[1], &b_xn_}, &rms_d, sizeof(rms_d), (uint32_t)n);
    ctx_.barrier();

    struct { uint32_t rows, k, ncol, round_out; } rt_pc = {c_.experts, c_.dim, (uint32_t)n, 0u};
    ctx_.dispatch(bf16_pipe((uint32_t)n), {&l.gate_w, &b_xn_, &b_rlog_}, &rt_pc, sizeof(rt_pc), div_up(c_.experts, 8));
    ctx_.barrier();
    uint32_t n_exp = (uint32_t)n * c_.experts;
    ctx_.dispatch(p_router_, {&b_rlog_, &b_rsc_}, &n_exp, sizeof(n_exp), div_up(n_exp, 256));
    ctx_.barrier();
    ctx_.end_and_wait();

    // Reconstruct exact per-position UndoComp records from pre-batch snapshot + completed b_compk_/b_compg_
    if (save_undo && ratio > 1 && l.kv_source) {
        const float *ck = (const float *)b_compk_.mapped;
        const float *cg = (const float *)b_compg_.mapped;
        for (int j = 0; j < n; j++) {
            const int slot = (pos_ + j) % ratio;
            const size_t off = (size_t)slot * c_.head_dim;
            UndoComp uc;
            uc.layer = (j << 16) | il;
            uc.slot = slot;
            uc.prev_kv.assign(pre_comp_kv.begin() + off, pre_comp_kv.begin() + off + c_.head_dim);
            uc.prev_sc.assign(pre_comp_sc.begin() + off, pre_comp_sc.begin() + off + c_.head_dim);
            undo_comp_.push_back(std::move(uc));
            std::memcpy(pre_comp_kv.data() + off, ck + (size_t)j * c_.head_dim, c_.head_dim * sizeof(float));
            std::memcpy(pre_comp_sc.data() + off, cg + (size_t)j * c_.head_dim, c_.head_dim * sizeof(float));
        }
    }

    auto tg1 = std::chrono::steady_clock::now();
    double dt_attn = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
    stats_.gpu_ms += dt_attn;
    stats_.attn_ms += dt_attn;
}

void DsEngine::lru_remove(int s) {
    if (s < 0 || !lru_in_[s]) return;
    int p = lru_prev_[s];
    int nx = lru_next_[s];
    if (p >= 0) lru_next_[p] = nx;
    else lru_head_ = nx;
    if (nx >= 0) lru_prev_[nx] = p;
    else lru_tail_ = p;
    lru_prev_[s] = -1;
    lru_next_[s] = -1;
    lru_in_[s] = 0;
}

void DsEngine::lru_push_front(int s) {
    if (s < 0) return;
    if (lru_in_[s]) {
        if (lru_head_ == s) return;
        lru_remove(s);
    }
    lru_prev_[s] = -1;
    lru_next_[s] = lru_head_;
    if (lru_head_ >= 0) lru_prev_[lru_head_] = s;
    else lru_tail_ = s;
    lru_head_ = s;
    lru_in_[s] = 1;
}

void DsEngine::lru_push_back(int s) {
    if (s < 0) return;
    if (lru_in_[s]) {
        if (lru_tail_ == s) return;
        lru_remove(s);
    }
    lru_next_[s] = -1;
    lru_prev_[s] = lru_tail_;
    if (lru_tail_ >= 0) lru_next_[lru_tail_] = s;
    else lru_head_ = s;
    lru_tail_ = s;
    lru_in_[s] = 1;
}

void DsEngine::ev_maybe_renorm() {
    const int64_t clk = ev_clock();
    if (ev_half_ > 0.0 && (double)(clk - ev_pos0_) / ev_half_ > 600.0) {
        const double f = std::exp(-(double)(clk - ev_pos0_) / ev_half_);
        for (double &v : ev_freq_) v *= f;
        ev_pos0_ = clk;
    }
}

void DsEngine::ev_set_long(bool on) {
    if (ev_long_on_ == on) return;
    const int64_t clk = ev_clock();
    if (ev_half_ > 0.0 && clk != ev_pos0_) {
        const double f = std::exp(-(double)(clk - ev_pos0_) / ev_half_);
        for (double &v : ev_freq_) v *= f;
        ev_pos0_ = clk;
    }
    ev_long_on_ = on;
    ev_tail_ = on ? ev_long_tail_ : ev_tail0_;
    ev_half_ = on ? ev_long_half_ : ev_half0_;
}

int DsEngine::evict_slot(const std::vector<uint8_t> &pinned_slots) {
    const size_t n = pool_.num_slots();
    // 1. O(1) fast path during initial cold fill
    while (next_free_slot_ < n) {
        size_t i = next_free_slot_++;
        if (!pinned_slots[i] && slot_owner_[i] < 0) {
            if (!slot_job_[i] || slot_job_[i]->state.load(std::memory_order_acquire) != (int)IoJobState::Reading) {
                return (int)i;
            }
        }
    }
    // 2. Upstream STBL_EVICT_TAIL: scan up to ev_tail_ least-recently-used unpinned slots
    //    and evict the one with the lowest persistent decayed frequency ev_freq_[key].
    int victim = -1;
    double best_f = 1e300;
    int seen = 0;
    const int tail_lim = (ev_tail_ > 0) ? ev_tail_ : 1;
    for (int s = lru_tail_; s >= 0; s = lru_prev_[s]) {
        if (pinned_slots[s]) continue;
        if (slot_job_[s]) {
            int st = slot_job_[s]->state.load(std::memory_order_acquire);
            if (st == (int)IoJobState::Queued || st == (int)IoJobState::Reading) continue;
        }
        int key = slot_owner_[s];
        if (key < 0) {
            victim = s;
            break;
        }
        const double f = (ev_tail_ > 0) ? ev_freq_[key] : 0.0;
        if (victim < 0 || f < best_f) {
            best_f = f;
            victim = s;
        }
        if (++seen >= tail_lim || f == 0.0) break;
    }
    if (victim < 0) {
        // Fallback: scan any empty or unpinned slot (e.g. if all LRU entries are pinned)
        for (size_t i = 0; i < n; i++) {
            if (pinned_slots[i]) continue;
            if (slot_job_[i]) {
                io_coord_.cancel_job(slot_job_[i]);
                io_coord_.wait_quiesced(slot_job_[i]);
            }
            victim = (int)i;
            break;
        }
    }
    if (victim < 0) throw std::runtime_error("VkExpertPool exhausted: all slots pinned");

    lru_remove(victim);
    int old_key = slot_owner_[victim];
    if (old_key >= 0) {
        slot_of_[old_key] = -1;
        inflight_pf_.erase(old_key);
    }
    slot_owner_[victim] = -1;
    slot_heat_[victim] = 0.0f;
    slot_job_[victim].reset();
    return victim;
}

std::shared_ptr<ExpertIoJob> DsEngine::make_expert_job(int layer_id, int eid, int slot_idx,
                                                       const ExpertDiskSrc &src) {
    auto job = std::make_shared<ExpertIoJob>();
    job->key = layer_id * (int)c_.experts + eid;
    job->layer = layer_id;
    job->slot = slot_idx;
    int fd = open_dio_fd(src.shard);
    const uint64_t fsz = dio_sizes_[src.shard];
    ExpertSlotRef sref = pool_.slot((size_t)slot_idx);
    job->pieces.reserve(6);

    auto add_group = [&](const uint64_t offs[3], const size_t lens[3],
                         size_t base_off, const size_t fb_offs[3],
                         std::array<size_t, 3> &out_offs, size_t ssbo_align) {
        std::array<int, 3> ord = {0, 1, 2};
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return offs[a] < offs[b]; });
        bool contig = (offs[ord[0]] + lens[ord[0]] == offs[ord[1]]) &&
                      (offs[ord[1]] + lens[ord[1]] == offs[ord[2]]);
        bool aligned = ((offs[ord[0]] % ssbo_align) == 0) &&
                       ((lens[0] % ssbo_align) == 0) &&
                       ((lens[1] % ssbo_align) == 0) &&
                       ((lens[2] % ssbo_align) == 0);
        if (contig && aligned) {
            uint64_t min_off = offs[ord[0]];
            uint64_t aoff = min_off & ~4095ULL;
            size_t lead = (size_t)(min_off - aoff);
            size_t sum_len = lens[0] + lens[1] + lens[2];
            size_t alen = align_up(lead + sum_len, 4096);
            if (aoff + alen <= fsz && (((uintptr_t)(sref.host_ptr + base_off) & 4095ULL) == 0ULL)) {
                job->pieces.push_back({fd, aoff, alen, sref.host_ptr + base_off});
                for (int p = 0; p < 3; p++) {
                    out_offs[p] = base_off + lead + (size_t)(offs[p] - min_off);
                }
                return;
            }
        }
        for (int p = 0; p < 3; p++) {
            out_offs[p] = fb_offs[p];
            job->pieces.push_back({fd, offs[p], lens[p], sref.host_ptr + fb_offs[p]});
        }
    };

    const size_t w_align = std::max<size_t>(8, ctx_.min_ssbo_offset_align());
    const size_t s_align = std::max<size_t>(4, ctx_.min_ssbo_offset_align());
    add_group(src.w_off, seg_bytes_w_, slot_w_base_, seg_off_w_, slot_w_off_[slot_idx], w_align);
    add_group(src.s_off, seg_bytes_s_, slot_s_base_, seg_off_s_, slot_s_off_[slot_idx], s_align);
    return job;
}

void DsEngine::cancel_stale_prefetches(int keep_layer) {
    for (auto it = inflight_pf_.begin(); it != inflight_pf_.end();) {
        auto &job = it->second;
        if (job->layer == keep_layer) {
            ++it;
            continue;
        }
        int st = job->state.load(std::memory_order_acquire);
        if (st == (int)IoJobState::Done) {
            it = inflight_pf_.erase(it);
            continue;
        }
        io_coord_.cancel_job(job);
        // If it had not finished, clear slot_of_ so demand won't see partial data!
        if (job->state.load(std::memory_order_acquire) != (int)IoJobState::Done) {
            if (slot_of_[job->key] == job->slot) {
                lru_remove(job->slot);
                slot_of_[job->key] = -1;
                slot_owner_[job->slot] = -1;
            }
        }
        it = inflight_pf_.erase(it);
    }
}

void DsEngine::submit_demand_experts(int layer_id, const std::vector<int> &eids,
                                     const std::vector<ExpertDiskSrc> &srcs,
                                     std::vector<std::shared_ptr<ExpertIoJob>> &wait_list,
                                     bool is_draft, const std::vector<int> *min_pos) {
    cache_clock_++;
    if (!is_draft && ev_long_ > 0 && !ev_long_on_ && pos_ >= ev_long_) {
        ev_set_long(true);
    }
    ev_maybe_renorm();
    const double heat_w = (ev_tail_ > 0) ? std::exp((double)(ev_clock() - ev_pos0_) / ev_half_) : 0.0;
    std::vector<uint8_t> pinned(pool_.num_slots(), 0);
    std::vector<std::shared_ptr<ExpertIoJob>> new_demand_jobs;
    new_demand_jobs.reserve(eids.size());

    // 1. Protect already-cached or in-flight-prefetched experts for this layer FIRST
    for (size_t idx = 0; idx < eids.size(); idx++) {
        int eid = eids[idx];
        int key = layer_id * (int)c_.experts + eid;
        int sl = slot_of_[key];
        if (sl >= 0) {
            pinned[sl] = 1;
            slot_tick_[sl] = cache_clock_;
            slot_heat_[sl] = slot_heat_[sl] * 0.9f + 1.0f;
            lru_push_front(sl);
            if (ev_tail_ > 0) {
                ev_freq_[key] += heat_w;
                if (!is_draft && min_pos && (*min_pos)[idx] > 0) {
                    undo_heat_.push_back({(*min_pos)[idx], key, heat_w, false});
                }
            }
            auto pf_it = inflight_pf_.find(key);
            if (pf_it != inflight_pf_.end()) {
                auto job = pf_it->second;
                inflight_pf_.erase(pf_it);
                int st = job->state.load(std::memory_order_acquire);
                if (st == (int)IoJobState::Done) {
                    stats_.prefetch_hits++;
                    if (is_draft) stats_.draft_cache_hits++;
                    else stats_.cache_hits++;
                } else if (st == (int)IoJobState::Queued || st == (int)IoJobState::Reading) {
                    io_coord_.promote_to_demand(job);
                    wait_list.push_back(job);
                    stats_.prefetch_hits++;
                    if (is_draft) stats_.draft_cache_misses++;
                    else stats_.cache_misses++;
                } else {
                    // Cancelled/failed: re-issue fresh demand read into the same slot
                    io_coord_.wait_quiesced(job);
                    auto njob = make_expert_job(layer_id, eid, sl, srcs[eid]);
                    slot_job_[sl] = njob;
                    new_demand_jobs.push_back(njob);
                    wait_list.push_back(njob);
                    if (is_draft) stats_.draft_cache_misses++;
                    else stats_.cache_misses++;
                }
            } else {
                if (is_draft) stats_.draft_cache_hits++;
                else stats_.cache_hits++;
            }
        }
    }

    // Cancel any unhit prefetches for this layer immediately so NVMe serves real demand misses!
    for (auto it = inflight_pf_.begin(); it != inflight_pf_.end();) {
        auto &job = it->second;
        if (job->layer == layer_id) {
            io_coord_.cancel_job(job);
            if (job->state.load(std::memory_order_acquire) != (int)IoJobState::Done) {
                if (slot_of_[job->key] == job->slot) {
                    lru_remove(job->slot);
                    slot_of_[job->key] = -1;
                    slot_owner_[job->slot] = -1;
                }
            }
            it = inflight_pf_.erase(it);
        } else {
            ++it;
        }
    }

    // 2. Evict & prepare demand reads for true misses, then submit ALL misses atomically in one batch!
    for (size_t idx = 0; idx < eids.size(); idx++) {
        int eid = eids[idx];
        int key = layer_id * (int)c_.experts + eid;
        if (slot_of_[key] < 0) {
            if (is_draft) stats_.draft_cache_misses++;
            else stats_.cache_misses++;
            int sl = evict_slot(pinned);
            pinned[sl] = 1;
            slot_of_[key] = sl;
            slot_owner_[sl] = key;
            slot_tick_[sl] = cache_clock_;
            slot_heat_[sl] = 1.0f;
            lru_push_front(sl);
            if (ev_tail_ > 0) {
                ev_freq_[key] += heat_w;
                if (!is_draft && min_pos && (*min_pos)[idx] > 0) {
                    undo_heat_.push_back({(*min_pos)[idx], key, heat_w, true});
                }
            }
            auto job = make_expert_job(layer_id, eid, sl, srcs[eid]);
            slot_job_[sl] = job;
            new_demand_jobs.push_back(job);
            wait_list.push_back(job);
        }
    }
    if (!new_demand_jobs.empty()) {
        io_coord_.submit_demand_batch(new_demand_jobs);
    }
}

void DsEngine::dispatch_lens_into_cmd(int il, int n) {
    if (!enable_lookahead_ || il + 1 >= (int)c_.layers) return;
    const DsLayer &t = layers_[il + 1];
    // Lightweight lens prediction using fresh post-FFN b_h_ fused into FFN cmdbuf (zero extra GPU sync!)
    struct { uint32_t hc, dim, iters; float neps, heps; } hpc = {c_.hc, c_.dim, c_.sinkhorn, c_.eps, c_.hc_eps};
    struct { uint32_t dim, hc, mode; } pre_pc = {c_.dim, c_.hc, 0u};
    struct { uint32_t rows, dim; float eps; } rms_d = {(uint32_t)n, c_.dim, c_.eps};
    ctx_.dispatch(p_hc_, {&b_h_, &t.hc_fn[0], &t.hc_scale[0], &t.hc_base[0],
                          &b_lens_pre_, &b_lens_post_, &b_lens_comb_},
                  &hpc, sizeof(hpc), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_hc_app_, {&b_h_, &b_lens_t0_, &b_lens_pre_, &b_lens_comb_, &b_lens_t0_},
                  &pre_pc, sizeof(pre_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_rms_, {&b_lens_t0_, &t.norm[1], &b_lens_xn_}, &rms_d, sizeof(rms_d), (uint32_t)n);
    ctx_.barrier();
    struct { uint32_t rows, k, ncol, round_out; } rt_pc = {c_.experts, c_.dim, (uint32_t)n, 0u};
    ctx_.dispatch(bf16_pipe((uint32_t)n), {&t.gate_w, &b_lens_xn_, &b_lens_rlog_}, &rt_pc, sizeof(rt_pc), div_up(c_.experts, 8));
    ctx_.barrier();
    uint32_t n_exp = (uint32_t)n * c_.experts;
    ctx_.dispatch(p_router_, {&b_lens_rlog_, &b_lens_rsc_}, &n_exp, sizeof(n_exp), div_up(n_exp, 256));
    ctx_.barrier();
}

void DsEngine::enqueue_lens_prefetches(int il, int n) {
    if (!enable_lookahead_ || il + 1 >= (int)c_.layers) return;
    auto tl0 = std::chrono::steady_clock::now();
    const int nxt = il + 1;
    const DsLayer &t = layers_[nxt];

    // Collect top-K predicted misses for layer nxt ranked by best lens score across batch
    const float *sc = (const float *)b_lens_rsc_.mapped;
    std::vector<std::pair<float, int>> pred_misses;
    std::vector<int> ord(c_.experts);
    for (int j = 0; j < n; j++) {
        const float *row = sc + (size_t)j * c_.experts;
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + c_.topk, ord.end(), [&](int a, int b) {
            float va = row[a] + t.gate_bias[a];
            float vb = row[b] + t.gate_bias[b];
            return va > vb || (va == vb && a < b);
        });
        // Rank 0..3 carry highest lens accuracy; rank 4..5 have low hit probability on single tokens
        const uint32_t per_pos = (n == 1) ? std::min<uint32_t>(c_.topk, 3u) : c_.topk;
        for (uint32_t r = 0; r < per_pos; r++) {
            int eid = ord[r];
            int key = nxt * (int)c_.experts + eid;
            if (slot_of_[key] < 0) {
                float score = row[eid] + t.gate_bias[eid];
                auto it = std::find_if(pred_misses.begin(), pred_misses.end(),
                                       [&](const auto &p) { return p.second == eid; });
                if (it == pred_misses.end()) pred_misses.push_back({score, eid});
                else if (score > it->first) it->first = score;
            }
        }
    }
    if (pred_misses.empty()) {
        auto tl1 = std::chrono::steady_clock::now();
        stats_.lens_ms += std::chrono::duration<double, std::milli>(tl1 - tl0).count();
        return;
    }
    std::sort(pred_misses.begin(), pred_misses.end(), [](const auto &a, const auto &b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });

    // Protect all slots currently owned by active layer `il` or with active I/O
    std::vector<uint8_t> pinned(pool_.num_slots(), 0);
    for (size_t s = 0; s < pool_.num_slots(); s++) {
        if (slot_owner_[s] >= 0 && (slot_owner_[s] / (int)c_.experts) == il) pinned[s] = 1;
        if (slot_job_[s]) {
            int st = slot_job_[s]->state.load(std::memory_order_acquire);
            if (st == (int)IoJobState::Queued || st == (int)IoJobState::Reading) pinned[s] = 1;
        }
    }

    const size_t cap = (n == 1) ? 2u : 3u;
    const size_t max_pf = std::min(pred_misses.size(), cap);
    for (size_t i = 0; i < max_pf; i++) {
        int eid = pred_misses[i].second;
        int key = nxt * (int)c_.experts + eid;
        if (slot_of_[key] >= 0) continue;
        // Only prefetch into an empty or genuinely cold unpinned slot (never evict a hot expert for a guess!)
        int best_sl = -1;
        double best_score = 1e30;
        for (size_t s = 0; s < pool_.num_slots(); s++) {
            if (pinned[s]) continue;
            if (slot_owner_[s] < 0) {
                best_sl = (int)s;
                best_score = -1.0;
                break;
            }
            double age = (double)(cache_clock_ - slot_tick_[s]);
            double score = (double)slot_heat_[s] / (1.0 + age * 0.005);
            if (score < best_score) {
                best_score = score;
                best_sl = (int)s;
            }
        }
        if (best_sl < 0 || best_score >= 1.2) break;
        int sl = best_sl;
        int old_key = slot_owner_[sl];
        if (old_key >= 0) {
            slot_of_[old_key] = -1;
            inflight_pf_.erase(old_key);
        }
        pinned[sl] = 1;
        slot_of_[key] = sl;
        slot_owner_[sl] = key;
        slot_tick_[sl] = cache_clock_;
        slot_heat_[sl] = 0.5f;
        lru_push_front(sl);
        auto job = make_expert_job(nxt, eid, sl, t.experts[eid]);
        slot_job_[sl] = job;
        inflight_pf_[key] = job;
        io_coord_.submit_prefetch(job);
        stats_.prefetch_submitted++;
    }
    auto tl1 = std::chrono::steady_clock::now();
    stats_.lens_ms += std::chrono::duration<double, std::milli>(tl1 - tl0).count();
}

void DsEngine::run_moe_grouped(int il, const std::vector<ExpertDiskSrc> &expert_srcs,
                               uint32_t E, uint32_t K, const LinearW &sh_w1,
                               const LinearW &sh_w3, const LinearW &sh_w2,
                               const std::vector<float> &gate_bias, const VkBuf &gate_w,
                               int n, bool is_draft) {
    if (is_draft) {
        // Compute router scores for DSpark block (main layers already computed router at end of run_attention)
        ctx_.begin_cmd();
        struct { uint32_t rows, k, ncol, round_out; } rt_pc = {E, c_.dim, (uint32_t)n, 0u};
        ctx_.dispatch(bf16_pipe((uint32_t)n), {&gate_w, &b_xn_, &b_rlog_}, &rt_pc, sizeof(rt_pc), div_up(E, 8));
        ctx_.barrier();
        uint32_t n_exp = (uint32_t)n * E;
        ctx_.dispatch(p_router_, {&b_rlog_, &b_rsc_}, &n_exp, sizeof(n_exp), div_up(n_exp, 256));
        ctx_.barrier();
        ctx_.end_and_wait();
    }

    // 1. Top-K selection per position + collect unique experts (and soft-heat near-misses) across all n positions
    const float *sc = (const float *)b_rsc_.mapped;
    std::vector<int> pos_eids((size_t)n * K);
    float *rw_dst = (float *)b_rw_.mapped;
    std::vector<int> unique_eids;
    std::vector<int> unique_min_pos;
    unique_eids.reserve((size_t)n * K);
    unique_min_pos.reserve((size_t)n * K);

    const bool do_soft = (!is_draft && ev_tail_ > 0 && ev_soft_ > 0.0 && (uint32_t)ev_soft_k_ > K);
    const uint32_t sort_k = do_soft ? std::min<uint32_t>(E, (uint32_t)ev_soft_k_) : K;
    std::vector<std::pair<int, double>> soft_heat;
    if (do_soft) soft_heat.reserve((size_t)n * (sort_k - K));

    std::vector<int> ord(E);
    for (int j = 0; j < n; j++) {
        const float *row = sc + (size_t)j * E;
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + sort_k, ord.end(), [&](int a, int b) {
            float va = row[a] + gate_bias[a];
            float vb = row[b] + gate_bias[b];
            return va > vb || (va == vb && a < b);
        });
        float sum = 1e-20f;
        for (uint32_t r = 0; r < K; r++) sum += row[ord[r]];
        for (uint32_t r = 0; r < K; r++) {
            int eid = ord[r];
            pos_eids[(size_t)j * K + r] = eid;
            rw_dst[(size_t)j * K + r] = (row[eid] / sum) * c_.routed_scale;
            auto uit = std::find(unique_eids.begin(), unique_eids.end(), eid);
            if (uit == unique_eids.end()) {
                unique_eids.push_back(eid);
                unique_min_pos.push_back(j);
            }
        }
        if (do_soft) {
            double v = 1.0;
            for (uint32_t r = K; r < sort_k; r++) {
                v *= ev_soft_;
                int eid = ord[r];
                auto sit = std::find_if(soft_heat.begin(), soft_heat.end(),
                                        [&](const auto &q) { return q.first == eid; });
                if (sit == soft_heat.end()) soft_heat.emplace_back(eid, v);
                else if (v > sit->second) sit->second = v;
            }
        }
    }

    // 2. Cancel stale prefetches from earlier layers, submit demand misses via priority io_uring
    if (!is_draft) cancel_stale_prefetches(il);

    std::vector<std::shared_ptr<ExpertIoJob>> wait_list;
    submit_demand_experts(il, unique_eids, expert_srcs, wait_list, is_draft, &unique_min_pos);
    if (do_soft && !soft_heat.empty()) {
        const double hw = std::exp((double)(ev_clock() - ev_pos0_) / ev_half_);
        for (const auto &kv : soft_heat) {
            if (std::find(unique_eids.begin(), unique_eids.end(), kv.first) != unique_eids.end()) continue;
            ev_freq_[il * (int)c_.experts + kv.first] += kv.second * hw;
        }
    }

    // 3. Partition unique experts into already-resident HIT groups vs in-flight MISS groups
    //    so GPU executes shared expert + all HIT experts CONCURRENTLY with NVMe reading MISSes,
    //    and streams each arriving MISS expert onto the Vulkan queue as soon as its CQEs land!
    struct ExpertGroupRun {
        size_t slot;
        uint32_t ncol;
        uint32_t x_lo, x_hi;
        uint32_t y_lo, y_hi;
    };
    auto find_waiting_job = [&](size_t sl) -> std::shared_ptr<ExpertIoJob> {
        for (const auto &j : wait_list) {
            if ((size_t)j->slot == sl) return j;
        }
        return nullptr;
    };

    std::vector<ExpertGroupRun> hit_groups, miss_groups;
    std::vector<std::shared_ptr<ExpertIoJob>> miss_jobs;
    hit_groups.reserve(unique_eids.size());
    miss_groups.reserve(unique_eids.size());
    miss_jobs.reserve(wait_list.size());
    for (int eid : unique_eids) {
        size_t sl = (size_t)slot_of_[il * (int)c_.experts + eid];
        ExpertGroupRun gr{sl, 0u, 0u, 0u, 0u, 0u};
        for (int j = 0; j < n; j++) {
            for (uint32_t r = 0; r < K; r++) {
                if (pos_eids[(size_t)j * K + r] == eid) {
                    uint32_t yslot = (uint32_t)j * K + r;
                    pack_u8(gr.x_lo, gr.x_hi, gr.ncol, (uint32_t)j);
                    pack_u8(gr.y_lo, gr.y_hi, gr.ncol, yslot);
                    gr.ncol++;
                }
            }
        }
        auto wj = find_waiting_job(sl);
        if (wj) {
            miss_groups.push_back(gr);
            miss_jobs.push_back(std::move(wj));
        } else {
            hit_groups.push_back(gr);
        }
        if (!is_draft && gr.ncol >= 1u && gr.ncol <= 8u) {
            stats_.ncol_hist[gr.ncol - 1u]++;
        }
    }
    if (!is_draft) {
        size_t mb = std::min<size_t>(miss_groups.size(), 7u);
        stats_.miss_cnt_hist[mb]++;
    }

    auto dispatch_w13 = [&](const std::vector<ExpertGroupRun> &gs) {
        for (const auto &gr : gs) {
            struct { uint32_t rows, k, ncol, round_out, x_lo, x_hi, y_lo, y_hi; } pc = {
                c_.inter, c_.dim, gr.ncol, 1u, gr.x_lo, gr.x_hi, gr.y_lo, gr.y_hi
            };
            const VkPipelineHandle &mp = mxfp4_idx_pipe(gr.ncol);
            ctx_.dispatch_slices(mp, {pool_.subslice(gr.slot, slot_w_off_[gr.slot][0], seg_bytes_w_[0]),
                                      pool_.subslice(gr.slot, slot_s_off_[gr.slot][0], seg_bytes_s_[0]),
                                      {&b_xq_, 0, VK_WHOLE_SIZE}, {&b_moe_g_, 0, VK_WHOLE_SIZE}},
                                 &pc, sizeof(pc), div_up(c_.inter, 8));
            ctx_.dispatch_slices(mp, {pool_.subslice(gr.slot, slot_w_off_[gr.slot][1], seg_bytes_w_[1]),
                                      pool_.subslice(gr.slot, slot_s_off_[gr.slot][1], seg_bytes_s_[1]),
                                      {&b_xq_, 0, VK_WHOLE_SIZE}, {&b_moe_u_, 0, VK_WHOLE_SIZE}},
                                 &pc, sizeof(pc), div_up(c_.inter, 8));
        }
    };
    const uint32_t inter_blks_wg = div_up(c_.inter / 32u, 8u);
    auto dispatch_swiglu_q8 = [&](const std::vector<ExpertGroupRun> &gs) {
        for (const auto &gr : gs) {
            struct { uint32_t n_el, ncol, y_lo, y_hi; float limit; } spc = {
                c_.inter, gr.ncol, gr.y_lo, gr.y_hi, c_.swiglu_limit
            };
            ctx_.dispatch(p_swiglu_q8_idx_, {&b_moe_g_, &b_moe_u_, &b_rw_, &b_moe_midq_},
                          &spc, sizeof(spc), inter_blks_wg, gr.ncol);
        }
    };
    auto dispatch_w2 = [&](const std::vector<ExpertGroupRun> &gs) {
        for (const auto &gr : gs) {
            struct { uint32_t rows, k, ncol, round_out, x_lo, x_hi, y_lo, y_hi; } pc = {
                c_.dim, c_.inter, gr.ncol, 1u, gr.y_lo, gr.y_hi, gr.y_lo, gr.y_hi
            };
            ctx_.dispatch_slices(mxfp4_idx_pipe(gr.ncol), {pool_.subslice(gr.slot, slot_w_off_[gr.slot][2], seg_bytes_w_[2]),
                                                           pool_.subslice(gr.slot, slot_s_off_[gr.slot][2], seg_bytes_s_[2]),
                                                           {&b_moe_midq_, 0, VK_WHOLE_SIZE}, {&b_moe_eo_, 0, VK_WHOLE_SIZE}},
                                 &pc, sizeof(pc), div_up(c_.dim, 8));
        }
    };

    const uint32_t nb_d = ((uint32_t)n * c_.dim) / 32u;
    const uint32_t nb_sm = ((uint32_t)n * c_.inter) / 32u;
    struct { uint32_t n_el, count; float limit; } sw_s = {c_.inter, (uint32_t)n, c_.swiglu_limit};
    struct { uint32_t dim, K_val; } ms_pc = {c_.dim, K};
    struct { uint32_t dim, hc, mode; } post_pc = {c_.dim, c_.hc, 1u};
    const bool do_lens = (!is_draft && enable_lookahead_ && il + 1 < (int)c_.layers);

    // 4. Phase A: run shared expert + all HIT experts on GPU (asynchronously when misses exist!)
    auto tf0 = std::chrono::steady_clock::now();
    ctx_.begin_cmd();
    ctx_.dispatch(p_actq8_, {&b_xn_, &b_xq_}, &nb_d, sizeof(nb_d), div_up(nb_d, 8));
    ctx_.barrier();

    dispatch_w13(hit_groups);
    dispatch_linear(sh_w1, sh_w1.type == DT_F8_E4M3 ? b_xq_ : b_xn_, b_sh_g_, (uint32_t)n, true, sh_w1.type == DT_F8_E4M3);
    dispatch_linear(sh_w3, sh_w3.type == DT_F8_E4M3 ? b_xq_ : b_xn_, b_sh_u_, (uint32_t)n, true, sh_w3.type == DT_F8_E4M3);
    ctx_.barrier();

    if (!hit_groups.empty()) {
        dispatch_swiglu_q8(hit_groups);
    }
    ctx_.dispatch(p_swiglu_, {&b_sh_g_, &b_sh_u_, &b_sh_one_, &b_sh_mid_}, &sw_s, sizeof(sw_s),
                  div_up(c_.inter, 256), (uint32_t)n);
    ctx_.barrier();

    if (sh_w2.type == DT_F8_E4M3) {
        ctx_.dispatch(p_actq8_, {&b_sh_mid_, &b_sh_midq_}, &nb_sm, sizeof(nb_sm), div_up(nb_sm, 8));
        ctx_.barrier();
    }

    dispatch_w2(hit_groups);
    dispatch_linear(sh_w2, sh_w2.type == DT_F8_E4M3 ? b_sh_midq_ : b_sh_mid_, b_sh_out_,
                    (uint32_t)n, true, sh_w2.type == DT_F8_E4M3);
    ctx_.barrier();

    if (miss_groups.empty()) {
        // 100% cache hit: finish moe_sum + hc_post + fused next-layer lens in the SAME command buffer!
        ctx_.dispatch(p_moe_sum_, {&b_moe_eo_, &b_sh_out_, &b_ffn_out_}, &ms_pc, sizeof(ms_pc),
                      div_up(c_.dim, 256), (uint32_t)n);
        ctx_.barrier();
        ctx_.dispatch(p_hc_app_, {&b_res_, &b_ffn_out_, &b_post_, &b_comb_, &b_h_},
                      &post_pc, sizeof(post_pc), div_up(c_.dim, 256), (uint32_t)n);
        ctx_.barrier();
        if (do_lens) dispatch_lens_into_cmd(il, n);
        ctx_.end_and_wait();
        auto tf1 = std::chrono::steady_clock::now();
        if (!is_draft) {
            double dt = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
            stats_.gpu_ms += dt;
            stats_.moe_hit_ms += dt;
        }
    } else {
        // Non-blocking submit of Phase A so CPU immediately streams arriving MISS experts to GPU
        // while NVMe reads the remaining misses in parallel!
        ctx_.end_submit();
        auto tf1 = std::chrono::steady_clock::now();
        if (!is_draft) {
            double dt = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
            stats_.gpu_ms += dt;
            stats_.moe_hit_ms += dt;
        }

        std::vector<uint8_t> launched(miss_groups.size(), 0);
        size_t remaining = miss_groups.size();
        std::vector<ExpertGroupRun> ready_batch;
        ready_batch.reserve(miss_groups.size());

        while (remaining > 0) {
            auto ts0 = std::chrono::steady_clock::now();
            int first_ready = io_coord_.wait_any_done(miss_jobs, launched);
            auto ts1 = std::chrono::steady_clock::now();
            stats_.ssd_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            if (first_ready < 0) break;

            ready_batch.clear();
            for (size_t i = 0; i < miss_jobs.size(); i++) {
                if (launched[i]) continue;
                int st = miss_jobs[i]->state.load(std::memory_order_acquire);
                if (st == (int)IoJobState::Failed) {
                    ctx_.wait_all();
                    throw std::runtime_error("VkIoCoord: expert O_DIRECT read failed errno=" +
                                             std::to_string(miss_jobs[i]->err));
                }
                if (st == (int)IoJobState::Done) {
                    launched[i] = 1;
                    ready_batch.push_back(miss_groups[i]);
                    remaining--;
                }
            }

            auto tf2 = std::chrono::steady_clock::now();
            ctx_.begin_cmd();
            ctx_.barrier();  // ensure Phase A b_xq_ + host DMA writes for ready_batch are visible
            dispatch_w13(ready_batch);
            ctx_.barrier();
            dispatch_swiglu_q8(ready_batch);
            ctx_.barrier();
            dispatch_w2(ready_batch);
            ctx_.barrier();

            if (remaining == 0) {
                ctx_.dispatch(p_moe_sum_, {&b_moe_eo_, &b_sh_out_, &b_ffn_out_}, &ms_pc, sizeof(ms_pc),
                              div_up(c_.dim, 256), (uint32_t)n);
                ctx_.barrier();
                ctx_.dispatch(p_hc_app_, {&b_res_, &b_ffn_out_, &b_post_, &b_comb_, &b_h_},
                              &post_pc, sizeof(post_pc), div_up(c_.dim, 256), (uint32_t)n);
                ctx_.barrier();
                if (do_lens) dispatch_lens_into_cmd(il, n);
                ctx_.end_and_wait();
            } else {
                ctx_.end_submit();
            }
            auto tf3 = std::chrono::steady_clock::now();
            if (!is_draft) {
                double dt = std::chrono::duration<double, std::milli>(tf3 - tf2).count();
                stats_.gpu_ms += dt;
                stats_.moe_miss_ms += dt;
            }
        }
    }

    // Advance pre_mix <- pre_ffn for next layer/block
    std::memcpy(b_pre_mix_.mapped, b_pre_ffn_.mapped, (size_t)n * c_.hc * sizeof(float));

    // Enqueue fresh next-layer prefetches immediately so NVMe runs in parallel with run_attention(il+1)!
    if (do_lens) enqueue_lens_prefetches(il, n);
}

void DsEngine::forward_batch(const int *tokens, int n, int *greedy_out,
                             bool compute_logits_all, bool compute_logits_last,
                             float *logits_out) {
    if (n < 1 || n > kMaxPos) throw std::runtime_error("forward_batch: invalid n");
    if (pos_ + n > (int)ctx_len_) throw std::runtime_error("Context length exceeded");

    // Lazily flush any previously committed positions into DSpark before overwriting b_mh_!
    if (dc_.enabled && ds_pos_ < pos_) {
        ds_flush();
    }

    batch_pos0_ = pos_;
    batch_n_ = n;
    const bool save_undo = (n > 1);
    undo_win_.clear();
    undo_comp_.clear();
    undo_heat_.clear();

    for (int j = 0; j < n; j++) {
        if (tokens[j] < 0 || tokens[j] >= (int)c_.vocab) throw std::runtime_error("Token ID out of range");
        if ((size_t)tokens[j] >= token_map_.size()) throw std::runtime_error("Token ID exceeds engram token_map");
        history_.push_back((int64_t)token_map_[(size_t)tokens[j]]);
    }

    // Launch background Engram disk reads immediately while layer 0 runs!
    start_engram_reads(n);

    // 1. Read embedding rows + replicate into h[n, hc, dim], initialize pre_mix[n, hc] = [1,0,0,0]
    uint8_t *emb_dst = (uint8_t *)b_emb_row_.mapped;
    float *pm = (float *)b_pre_mix_.mapped;
    for (int j = 0; j < n; j++) {
        if (::pread(f_.fd[embed_shard_], emb_dst + (size_t)j * c_.dim * 2, c_.dim * 2,
                    (off_t)(embed_off_ + (uint64_t)tokens[j] * c_.dim * 2)) != (ssize_t)(c_.dim * 2)) {
            throw std::runtime_error("embed pread failed");
        }
        pm[j * c_.hc + 0] = 1.0f;
        for (uint32_t k = 1; k < c_.hc; k++) pm[j * c_.hc + k] = 0.0f;
    }

    auto tg0 = std::chrono::steady_clock::now();
    struct { uint32_t dim, hc; } emb_pc = {c_.dim, c_.hc};
    ctx_.begin_cmd();
    ctx_.dispatch(p_embed_, {&b_emb_row_, &b_h_}, &emb_pc, sizeof(emb_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.end_and_wait();
    auto tg1 = std::chrono::steady_clock::now();
    stats_.gpu_ms += std::chrono::duration<double, std::milli>(tg1 - tg0).count();

    // 2. All layers (DSpark hc_mean capture fused directly into run_attention!)
    for (uint32_t il = 0; il < c_.layers; il++) {
        DsLayer &l = layers_[il];
        if (l.engram_idx >= 0) run_engram((int)il, n);
        run_attention((int)il, n, save_undo);
        run_moe_grouped((int)il, l.experts, c_.experts, c_.topk,
                        l.sh_w1, l.sh_w3, l.sh_w2, l.gate_bias, l.gate_w, n, false);
    }

    pos_ += n;
    stats_.tokens += (uint64_t)n;

    if (!compute_logits_all && !compute_logits_last) return;
    if (!head_w_.buffer) throw std::runtime_error("head.weight not loaded in checkpoint");

    // 3. Final hc_pre -> out_norm -> BF16 head.weight -> argmax
    auto th0 = std::chrono::steady_clock::now();
    ctx_.begin_cmd();
    struct { uint32_t dim, hc, mode; } pre_pc = {c_.dim, c_.hc, 0u};
    if (compute_logits_all) {
        struct { uint32_t rows, dim; float eps; } rms_d = {(uint32_t)n, c_.dim, c_.eps};
        struct { uint32_t rows, k, ncol, round_out; } hd_pc = {c_.vocab, c_.dim, (uint32_t)n, 0u};
        ctx_.dispatch(p_hc_app_, {&b_h_, &b_t0_, &b_pre_mix_, &b_comb_, &b_t0_},
                      &pre_pc, sizeof(pre_pc), div_up(c_.dim, 256), (uint32_t)n);
        ctx_.barrier();
        ctx_.dispatch(p_rms_, {&b_t0_, &out_norm_, &b_xn_}, &rms_d, sizeof(rms_d), (uint32_t)n);
        ctx_.barrier();
        ctx_.dispatch(bf16_pipe((uint32_t)n), {&head_w_, &b_xn_, &b_logits_}, &hd_pc, sizeof(hd_pc), div_up(c_.vocab, 8));
    } else {
        // Compute logits for last position (n - 1) only!
        const VkDeviceSize last_h_off = (VkDeviceSize)(n - 1) * c_.hc * c_.dim * 4;
        const VkDeviceSize last_pm_off = (VkDeviceSize)(n - 1) * c_.hc * 4;
        struct { uint32_t rows, dim; float eps; } rms_d = {1u, c_.dim, c_.eps};
        struct { uint32_t rows, k, ncol, round_out; } hd_pc = {c_.vocab, c_.dim, 1u, 0u};
        ctx_.dispatch_slices(p_hc_app_, {{&b_h_, last_h_off, (VkDeviceSize)c_.hc * c_.dim * 4},
                                         {&b_t0_, 0, VK_WHOLE_SIZE},
                                         {&b_pre_mix_, last_pm_off, (VkDeviceSize)c_.hc * 4},
                                         {&b_comb_, 0, VK_WHOLE_SIZE},
                                         {&b_t0_, 0, VK_WHOLE_SIZE}},
                             &pre_pc, sizeof(pre_pc), div_up(c_.dim, 256), 1);
        ctx_.barrier();
        ctx_.dispatch(p_rms_, {&b_t0_, &out_norm_, &b_xn_}, &rms_d, sizeof(rms_d), 1);
        ctx_.barrier();
        ctx_.dispatch(bf16_pipe(1u), {&head_w_, &b_xn_, &b_logits_}, &hd_pc, sizeof(hd_pc), div_up(c_.vocab, 8));
    }
    ctx_.barrier();
    ctx_.end_and_wait();
    auto th1 = std::chrono::steady_clock::now();
    double dt_hd = std::chrono::duration<double, std::milli>(th1 - th0).count();
    stats_.gpu_ms += dt_hd;
    stats_.head_ms += dt_hd;

    const int count = compute_logits_all ? n : 1;
    ctx_.invalidate(b_logits_, 0, (size_t)count * c_.vocab * sizeof(float));
    const float *lg = (const float *)b_logits_.mapped;
    if (logits_out) {
        std::memcpy(logits_out, lg, (size_t)count * c_.vocab * sizeof(float));
    }

    if (greedy_out) {
        for (int j = 0; j < count; j++) {
            const float *row = lg + (size_t)j * c_.vocab;
            if (!compute_logits_all && samp_temp_ > 0.0f) {
                greedy_out[j] = sample_from_logits(row, nullptr, nullptr);
            } else {
                int best = 0;
                float best_v = row[0];
                for (uint32_t i = 1; i < c_.vocab; i++) {
                    if (row[i] > best_v) {
                        best_v = row[i];
                        best = (int)i;
                    }
                }
                greedy_out[j] = best;
            }
        }
    }
}

int DsEngine::forward_token(int token_id, bool compute_logits, float *logits_out) {
    int out = 0;
    forward_batch(&token_id, 1, compute_logits ? &out : nullptr, false, compute_logits, logits_out);
    return out;
}

void DsEngine::rollback(int keep_n) {
    if (keep_n < 0 || keep_n > batch_n_) {
        throw std::runtime_error("rollback: invalid keep_n");
    }
    if (keep_n == batch_n_) return;

    // Restore win_kv and compressor state in reverse chronological order for all j >= keep_n
    for (auto it = undo_win_.rbegin(); it != undo_win_.rend(); ++it) {
        int j = it->layer >> 16;
        int il = it->layer & 0xffff;
        if (j >= keep_n) {
            std::memcpy((float *)layers_[il].win_kv.mapped + (size_t)it->slot * c_.head_dim,
                        it->prev.data(), c_.head_dim * sizeof(float));
            ctx_.flush(layers_[il].win_kv, (size_t)it->slot * c_.head_dim * sizeof(float),
                       c_.head_dim * sizeof(float));
        }
    }
    for (auto it = undo_comp_.rbegin(); it != undo_comp_.rend(); ++it) {
        int j = it->layer >> 16;
        int il = it->layer & 0xffff;
        if (j >= keep_n) {
            std::memcpy((float *)layers_[il].comp_state_kv.mapped + (size_t)it->slot * c_.head_dim,
                        it->prev_kv.data(), c_.head_dim * sizeof(float));
            std::memcpy((float *)layers_[il].comp_state_sc.mapped + (size_t)it->slot * c_.head_dim,
                        it->prev_sc.data(), c_.head_dim * sizeof(float));
            ctx_.flush(layers_[il].comp_state_kv, (size_t)it->slot * c_.head_dim * sizeof(float),
                       c_.head_dim * sizeof(float));
            ctx_.flush(layers_[il].comp_state_sc, (size_t)it->slot * c_.head_dim * sizeof(float),
                       c_.head_dim * sizeof(float));
        }
    }
    undo_win_.clear();
    undo_comp_.clear();

    // Speculative rejection awareness (STBL_ACCEPT_HEAT): undo frequency heat added by rejected
    // draft positions j >= keep_n and demote rejected-only newly-loaded experts to the LRU tail!
    for (const auto &uh : undo_heat_) {
        if (uh.min_j >= keep_n && uh.key >= 0 && (size_t)uh.key < ev_freq_.size()) {
            ev_freq_[uh.key] = std::max(0.0, ev_freq_[uh.key] - uh.delta);
            if (uh.was_miss) {
                int sl = slot_of_[uh.key];
                if (sl >= 0) lru_push_back(sl);
            }
        }
    }
    undo_heat_.clear();

    const int dropped = batch_n_ - keep_n;
    pos_ = batch_pos0_ + keep_n;
    batch_n_ = keep_n;
    history_.resize((size_t)pos_);
    if (stats_.tokens >= (uint64_t)dropped) stats_.tokens -= (uint64_t)dropped;
}

void DsEngine::draft_finish_round(int keep_n) {
    if (!round_open_) return;
    round_open_ = false;
    const int accepted = std::max(0, std::min(last_nv_, keep_n - 1));
    stats_.spec_rounds++;
    stats_.spec_drafted += (uint64_t)last_nv_;
    stats_.spec_accepted += (uint64_t)accepted;
    for (int k = 0; k < accepted; k++) dcal_.add(last_margins_[k], true);
    if (accepted < last_nv_) dcal_.add(last_margins_[accepted], false);
    if (last_nv_ > 0) {
        dcal_.fit();
        mg_w_[1] = dcal_.w1;
        mg_w_[2] = dcal_.w2;
    }
}

void DsEngine::draft_alt(int *alt) const {
    if (!alt) return;
    for (int k = 0; k < last_alt_n_; k++) alt[k] = last_alt_[k];
}

// ---- Official DSpark 3-Block Dynamic Speculative Decoder ----

void DsEngine::ds_flush() {
    if (!dc_.enabled || ds_pos_ >= pos_) return;
    const int j0 = ds_pos_ - batch_pos0_;
    const int cnt = pos_ - ds_pos_;
    if (j0 < 0 || cnt <= 0 || j0 + cnt > kMaxPos) {
        throw std::runtime_error("ds_flush: draft window gap");
    }

    auto t0 = std::chrono::steady_clock::now();
    ctx_.begin_cmd();
    const VkDeviceSize mh_off = (VkDeviceSize)j0 * dc_.targets.size() * c_.dim * 4;
    const VkDeviceSize mh_sz = (VkDeviceSize)cnt * dc_.targets.size() * c_.dim * 4;
    if (ds_proj_.type == DT_F8_E4M3) {
        uint32_t nb = ((uint32_t)cnt * ds_proj_.k) / 32u;
        ctx_.dispatch_slices(p_actq8_, {{&b_mh_, mh_off, mh_sz}, {&b_xq_, 0, VK_WHOLE_SIZE}},
                             &nb, sizeof(nb), div_up(nb, 8));
        ctx_.barrier();
        struct { uint32_t rows, k, ncol, round_out, gr, xs; } pc = {
            ds_proj_.rows, ds_proj_.k, (uint32_t)cnt, 1u, 0u, 0u
        };
        ctx_.dispatch(fp8_pipe((uint32_t)cnt), {&ds_proj_.w, &ds_proj_.s, &b_xq_, &b_t0_}, &pc, sizeof(pc), div_up(ds_proj_.rows, 8));
    } else {
        struct { uint32_t rows, k, ncol, round_out; } pc = {ds_proj_.rows, ds_proj_.k, (uint32_t)cnt, 1u};
        ctx_.dispatch_slices(bf16_pipe((uint32_t)cnt), {{&ds_proj_.w, 0, VK_WHOLE_SIZE}, {&b_mh_, mh_off, mh_sz}, {&b_t0_, 0, VK_WHOLE_SIZE}},
                             &pc, sizeof(pc), div_up(ds_proj_.rows, 8));
    }
    ctx_.barrier();
    struct { uint32_t rows, dim; float eps; } rms_d = {(uint32_t)cnt, c_.dim, c_.eps};
    struct { uint32_t rows, dim; float eps; } rms_kv = {(uint32_t)cnt, c_.head_dim, c_.eps};
    ctx_.dispatch(p_rms_, {&b_t0_, &ds_main_norm_, &b_ds_mx_}, &rms_d, sizeof(rms_d), (uint32_t)cnt);
    ctx_.barrier();
    ctx_.end_and_wait();

    for (int s = 0; s < dc_.blocks; s++) {
        DsLayer &l = draft_layers_[s];
        ctx_.begin_cmd();
        dispatch_linear(l.wkv, b_ds_mx_, b_t0_, (uint32_t)cnt, true, false);
        ctx_.barrier();
        ctx_.dispatch(p_rms_, {&b_t0_, &l.kv_norm, &b_kvs_}, &rms_kv, sizeof(rms_kv), (uint32_t)cnt);
        ctx_.barrier();
        struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp = {
            1u, c_.head_dim, c_.rope, 0u, c_.head_dim, (uint32_t)ds_pos_
        };
        ctx_.dispatch(p_rope_, {&b_kvs_, &rope_plain_}, &rp, sizeof(rp), div_up(c_.rope / 2, 256), (uint32_t)cnt);
        ctx_.barrier();
        uint32_t nb_kv = ((uint32_t)cnt * c_.head_dim) / 32u;
        ctx_.dispatch(p_actq8_, {&b_kvs_, &b_kvs_}, &nb_kv, sizeof(nb_kv), div_up(nb_kv, 8));
        ctx_.barrier();
        ctx_.end_and_wait();

        ctx_.invalidate(b_kvs_, 0, (size_t)cnt * c_.head_dim * sizeof(float));
        for (int j = 0; j < cnt; j++) {
            int slot = (ds_pos_ + j) % (int)c_.window;
            std::memcpy((float *)l.win_kv.mapped + (size_t)slot * c_.head_dim,
                        (const float *)b_kvs_.mapped + (size_t)j * c_.head_dim,
                        c_.head_dim * sizeof(float));
        }
        ctx_.flush(l.win_kv);
    }
    ds_pos_ = pos_;
    auto t1 = std::chrono::steady_clock::now();
    stats_.draft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DsEngine::run_dspark_attention(int b_idx, int i_end, int n, int r0) {
    DsLayer &l = draft_layers_[b_idx];
    const uint32_t qd = c_.heads * c_.head_dim;

    ctx_.begin_cmd();
    struct { uint32_t rows, dim; float eps; } rms_q = {(uint32_t)n, c_.q_rank, c_.eps};
    struct { uint32_t rows, dim; float eps; } rms_kv = {(uint32_t)n, c_.head_dim, c_.eps};

    if (l.wq_a.type == DT_F8_E4M3 || l.wkv.type == DT_F8_E4M3) {
        uint32_t nb_d = ((uint32_t)n * c_.dim) / 32u;
        ctx_.dispatch(p_actq8_, {&b_xn_, &b_xq_}, &nb_d, sizeof(nb_d), div_up(nb_d, 8));
        ctx_.barrier();
    }
    dispatch_linear(l.wq_a, l.wq_a.type == DT_F8_E4M3 ? b_xq_ : b_xn_, b_t0_, (uint32_t)n, true, l.wq_a.type == DT_F8_E4M3);
    dispatch_linear(l.wkv, l.wkv.type == DT_F8_E4M3 ? b_xq_ : b_xn_, b_kvs_, (uint32_t)n, true, l.wkv.type == DT_F8_E4M3);
    ctx_.barrier();

    ctx_.dispatch(p_rms_, {&b_t0_, &l.q_norm, &b_qr_}, &rms_q, sizeof(rms_q), (uint32_t)n);
    ctx_.dispatch(p_rms_, {&b_kvs_, &l.kv_norm, &b_kvs_}, &rms_kv, sizeof(rms_kv), (uint32_t)n);
    ctx_.barrier();

    struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_kv = {
        1u, c_.head_dim, c_.rope, 0u, c_.head_dim, (uint32_t)r0
    };
    ctx_.dispatch(p_rope_, {&b_kvs_, &rope_plain_}, &rp_kv, sizeof(rp_kv), div_up(c_.rope / 2, 256), (uint32_t)n);
    ctx_.barrier();
    uint32_t nb_kv = ((uint32_t)n * c_.head_dim) / 32u;
    ctx_.dispatch(p_actq8_, {&b_kvs_, &b_kvs_}, &nb_kv, sizeof(nb_kv), div_up(nb_kv, 8));

    dispatch_linear(l.wq_b, b_qr_, b_q_, (uint32_t)n, true, false);
    ctx_.barrier();
    struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_q = {
        c_.heads, c_.head_dim, c_.rope, 0u, qd, (uint32_t)r0
    };
    ctx_.dispatch(p_rope_, {&b_q_, &rope_plain_}, &rp_q, sizeof(rp_q), div_up(c_.heads * (c_.rope / 2), 256), (uint32_t)n);
    ctx_.barrier();

    // Bidirectional attention over [0..min(window, i_end+1)-1] + [window..window+n-1] (in b_kvs_)
    const int nwin = std::min<int>((int)c_.window, i_end + 1);
    int *aidx = (int *)b_aidx_.mapped;
    for (int s = 0; s < nwin; s++) aidx[s] = s;
    for (int j = 0; j < n; j++) aidx[nwin + j] = (int)c_.window + j;

    struct { uint32_t heads, d, n1, n_idx; float scale; } att_pc = {
        c_.heads, c_.head_dim, c_.window, (uint32_t)(nwin + n), (float)(1.0 / std::sqrt((double)c_.head_dim))
    };
    for (int j = 0; j < n; j++) {
        VkBufSlice q_sl = {&b_q_, (VkDeviceSize)j * qd * 4, (VkDeviceSize)qd * 4};
        VkBufSlice o_sl = {&b_o_, (VkDeviceSize)j * qd * 4, (VkDeviceSize)qd * 4};
        ctx_.dispatch_slices(p_dsa_att_, {q_sl, {&l.win_kv, 0, VK_WHOLE_SIZE}, {&b_kvs_, 0, VK_WHOLE_SIZE},
                                          {&b_aidx_, 0, VK_WHOLE_SIZE}, {&l.sinks, 0, VK_WHOLE_SIZE}, o_sl},
                             &att_pc, sizeof(att_pc), c_.heads);
    }
    ctx_.barrier();

    struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_inv = {
        c_.heads, c_.head_dim, c_.rope, 1u, qd, (uint32_t)r0
    };
    ctx_.dispatch(p_rope_, {&b_o_, &rope_plain_}, &rp_inv, sizeof(rp_inv), div_up(c_.heads * (c_.rope / 2), 256), (uint32_t)n);
    ctx_.barrier();
    dispatch_linear(l.wo_a, b_o_, b_low_, (uint32_t)n, true, false, c_.o_rank, qd);
    ctx_.barrier();
    dispatch_linear(l.wo_b, b_low_, b_sub_, (uint32_t)n, true, false);
    ctx_.barrier();
    ctx_.end_and_wait();
}

void DsEngine::run_dspark_block(int b_idx, int i_end, int n, int r0) {
    DsLayer &l = draft_layers_[b_idx];
    struct { uint32_t hc, dim, iters; float neps, heps; } hpc = {c_.hc, c_.dim, c_.sinkhorn, c_.eps, c_.hc_eps};
    struct { uint32_t dim, hc, mode; } pre_pc = {c_.dim, c_.hc, 0u};
    struct { uint32_t dim, hc, mode; } post_pc = {c_.dim, c_.hc, 1u};
    struct { uint32_t rows, dim; float eps; } rms_d = {(uint32_t)n, c_.dim, c_.eps};

    ctx_.begin_cmd();
    ctx_.dispatch(p_hc_, {&b_h_, &l.hc_fn[0], &l.hc_scale[0], &l.hc_base[0], &b_pre_attn_, &b_post_, &b_comb_},
                  &hpc, sizeof(hpc), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_hc_app_, {&b_h_, &b_t0_, &b_pre_mix_, &b_comb_, &b_t0_},
                  &pre_pc, sizeof(pre_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_rms_, {&b_t0_, &l.norm[0], &b_xn_}, &rms_d, sizeof(rms_d), (uint32_t)n);
    ctx_.barrier();
    ctx_.end_and_wait();

    run_dspark_attention(b_idx, i_end, n, r0);

    ctx_.begin_cmd();
    ctx_.dispatch(p_hc_app_, {&b_h_, &b_sub_, &b_post_, &b_comb_, &b_res_},
                  &post_pc, sizeof(post_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_hc_, {&b_res_, &l.hc_fn[1], &l.hc_scale[1], &l.hc_base[1], &b_pre_ffn_, &b_post_, &b_comb_},
                  &hpc, sizeof(hpc), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_hc_app_, {&b_res_, &b_t0_, &b_pre_attn_, &b_comb_, &b_t0_},
                  &pre_pc, sizeof(pre_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_rms_, {&b_t0_, &l.norm[1], &b_xn_}, &rms_d, sizeof(rms_d), (uint32_t)n);
    ctx_.barrier();
    ctx_.end_and_wait();

    run_moe_grouped((int)c_.layers + b_idx, l.experts, (uint32_t)dc_.experts, (uint32_t)dc_.topk,
                    l.sh_w1, l.sh_w3, l.sh_w2, l.gate_bias, l.gate_w, n, true);
}

void DsEngine::build_topk_dist(const float *logits, const float *bias,
                               std::vector<std::pair<int, float>> &dist) const {
    const uint32_t V = c_.vocab;
    const uint32_t K = (samp_topk_ > 0 && (uint32_t)samp_topk_ < V) ? (uint32_t)samp_topk_ : V;
    dist.clear();
    if (K < V) {
        // O(V log K) min-heap of (logit, id)
        std::vector<std::pair<float, int>> heap;
        heap.reserve(K);
        auto cmp = [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        for (uint32_t i = 0; i < V; i++) {
            float v = bias ? (logits[i] + bias[i]) : logits[i];
            if (heap.size() < K) {
                heap.push_back({v, (int)i});
                if (heap.size() == K) std::make_heap(heap.begin(), heap.end(), cmp);
            } else if (v > heap[0].first) {
                std::pop_heap(heap.begin(), heap.end(), cmp);
                heap.back() = {v, (int)i};
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
        float mx = -std::numeric_limits<float>::infinity();
        for (const auto &p : heap) mx = std::max(mx, p.first);
        double sum = 0.0;
        const double inv_t = 1.0 / std::max<double>(samp_temp_, 1e-6);
        dist.reserve(heap.size());
        for (const auto &p : heap) {
            double w = std::exp(((double)p.first - (double)mx) * inv_t);
            sum += w;
            dist.push_back({p.second, (float)w});
        }
        const float inv_s = (float)(1.0 / std::max(sum, 1e-30));
        for (auto &p : dist) p.second *= inv_s;
    } else {
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < V; i++) {
            float v = bias ? (logits[i] + bias[i]) : logits[i];
            mx = std::max(mx, v);
        }
        double sum = 0.0;
        const double inv_t = 1.0 / std::max<double>(samp_temp_, 1e-6);
        dist.resize(V);
        for (uint32_t i = 0; i < V; i++) {
            float v = bias ? (logits[i] + bias[i]) : logits[i];
            double w = std::exp(((double)v - (double)mx) * inv_t);
            sum += w;
            dist[i] = {(int)i, (float)w};
        }
        const float inv_s = (float)(1.0 / std::max(sum, 1e-30));
        for (auto &p : dist) p.second *= inv_s;
    }
}

int DsEngine::sample_from_logits(const float *logits, const float *bias,
                                 std::vector<std::pair<int, float>> *out_dist) {
    if (samp_temp_ <= 0.0f) {
        int best = 0;
        float best_v = bias ? (logits[0] + bias[0]) : logits[0];
        for (uint32_t i = 1; i < c_.vocab; i++) {
            float v = bias ? (logits[i] + bias[i]) : logits[i];
            if (v > best_v) { best_v = v; best = (int)i; }
        }
        return best;
    }
    std::vector<std::pair<int, float>> local_dist;
    auto &dist = out_dist ? *out_dist : local_dist;
    build_topk_dist(logits, bias, dist);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double r = u01(rng_);
    double cdf = 0.0;
    for (const auto &p : dist) {
        cdf += p.second;
        if (r <= cdf) return p.first;
    }
    return dist.empty() ? 0 : dist.back().first;
}

const float *DsEngine::dspark_mk_bias(int ctx_tok, std::vector<float> &out_emb) {
    // Unpack BF16 markov embedding row for ctx_tok into host out_emb & device b_ds_emb_
    const uint16_t *emb_src = (const uint16_t *)ds_mk_embd_.mapped + (size_t)ctx_tok * dc_.rank;
    out_emb.resize((size_t)dc_.rank);
    float *emb_dev = (float *)b_ds_emb_.mapped;
    for (int d = 0; d < dc_.rank; d++) {
        float v = bf16_to_f32(emb_src[d]);
        out_emb[d] = v;
        emb_dev[d] = v;
    }

    int sl = mk_slot_of_[ctx_tok];
    if (sl >= 0) {
        stats_.mk_cache_hits++;
        mk_used_[sl] = ++mk_clock_;
        return (const float *)b_mk_cache_.mapped + (size_t)sl * c_.vocab;
    }
    stats_.mk_cache_misses++;
    sl = (int)(std::min_element(mk_used_.begin(), mk_used_.end()) - mk_used_.begin());
    if (mk_tok_of_[sl] >= 0) mk_slot_of_[mk_tok_of_[sl]] = -1;
    mk_tok_of_[sl] = ctx_tok;
    mk_slot_of_[ctx_tok] = sl;
    mk_used_[sl] = ++mk_clock_;

    ctx_.begin_cmd();
    VkBufSlice y_sl = {&b_mk_cache_, (VkDeviceSize)sl * c_.vocab * 4, (VkDeviceSize)c_.vocab * 4};
    struct { uint32_t rows, k, ncol, round_out; } pc = {c_.vocab, (uint32_t)dc_.rank, 1u, 0u};
    ctx_.dispatch_slices(bf16_pipe(1u), {{&ds_mk_head_, 0, VK_WHOLE_SIZE}, {&b_ds_emb_, 0, VK_WHOLE_SIZE}, y_sl},
                         &pc, sizeof(pc), div_up(c_.vocab, 8));
    ctx_.barrier();
    ctx_.end_and_wait();
    return (const float *)b_mk_cache_.mapped + (size_t)sl * c_.vocab;
}

int DsEngine::ds_draft_round(int token, int *out_ids, float *out_conf, int fixed_n,
                             const DraftRuleParams *rule) {
    if (!dc_.enabled) return 0;
    for (int k = 0; k < dc_.block && k < kMaxPos; k++) {
        if (out_ids) out_ids[k] = -1;
        if (out_conf) out_conf[k] = std::numeric_limits<float>::quiet_NaN();
        last_alt_[k] = -1;
    }
    last_alt_n_ = 0;
    last_nv_ = 0;
    round_open_ = false;
    if (pos_ < 1 || pos_ + 1 >= (int)ctx_len_) return 0;

    auto t_start = std::chrono::steady_clock::now();
    ds_flush();

    const int avail = std::max(0, (int)ctx_len_ - pos_);
    const int n = std::min(avail, (fixed_n > 0) ? std::min(fixed_n, dc_.block) : dc_.block);
    if (n <= 0) return 0;
    const int i_end = pos_ - 1;
    const int r0 = pos_;

    // 1. Embed [token, noise, ..., noise] into b_h_, init pre_mix = [1,0,0,0]
    uint8_t *emb_dst = (uint8_t *)b_emb_row_.mapped;
    float *pm = (float *)b_pre_mix_.mapped;
    for (int j = 0; j < n; j++) {
        int tok = (j == 0) ? token : dc_.noise;
        if (::pread(f_.fd[embed_shard_], emb_dst + (size_t)j * c_.dim * 2, c_.dim * 2,
                    (off_t)(embed_off_ + (uint64_t)tok * c_.dim * 2)) != (ssize_t)(c_.dim * 2)) {
            throw std::runtime_error("dspark embed pread failed");
        }
        pm[j * c_.hc + 0] = 1.0f;
        for (uint32_t k = 1; k < c_.hc; k++) pm[j * c_.hc + k] = 0.0f;
    }

    ctx_.begin_cmd();
    struct { uint32_t dim, hc; } emb_pc = {c_.dim, c_.hc};
    ctx_.dispatch(p_embed_, {&b_emb_row_, &b_h_}, &emb_pc, sizeof(emb_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.end_and_wait();

    // 2. Run all 3 DSpark blocks
    for (int L = 0; L < dc_.blocks; L++) {
        run_dspark_block(L, i_end, n, r0);
    }

    // 3. Final hc_pre -> b_t0_ (confidence features!), ds_norm -> b_xn_ (head input)
    ctx_.begin_cmd();
    struct { uint32_t dim, hc, mode; } pre_pc = {c_.dim, c_.hc, 0u};
    struct { uint32_t rows, dim; float eps; } rms_d = {(uint32_t)n, c_.dim, c_.eps};
    ctx_.dispatch(p_hc_app_, {&b_h_, &b_t0_, &b_pre_mix_, &b_comb_, &b_t0_},
                  &pre_pc, sizeof(pre_pc), div_up(c_.dim, 256), (uint32_t)n);
    ctx_.barrier();
    ctx_.dispatch(p_rms_, {&b_t0_, &ds_norm_, &b_xn_}, &rms_d, sizeof(rms_d), (uint32_t)n);
    ctx_.barrier();
    ctx_.end_and_wait();

    ctx_.invalidate(b_t0_, 0, (size_t)n * c_.dim * sizeof(float));
    const float *xk = (const float *)b_t0_.mapped;
    auto t_blocks = std::chrono::steady_clock::now();
    const double blocks_sec = std::chrono::duration<double>(t_blocks - t_start).count();
    dc_b_ = 0.9 * dc_b_ + 0.1 * blocks_sec;

    auto compute_conf = [&](int k, const std::vector<float> &emb) {
        double s = 0.0;
        const float *xr = xk + (size_t)k * c_.dim;
        for (uint32_t d = 0; d < c_.dim; d++) s += (double)ds_conf_[d] * xr[d];
        for (int d = 0; d < dc_.rank; d++) s += (double)ds_conf_[c_.dim + d] * emb[d];
        return (float)s;
    };

    bool head_computed = false;
    auto run_head_all = [&]() {
        if (head_computed) return;
        ctx_.begin_cmd();
        struct { uint32_t rows, k, ncol, round_out; } hd_pc = {c_.vocab, c_.dim, (uint32_t)n, 0u};
        ctx_.dispatch(bf16_pipe((uint32_t)n), {&head_w_, &b_xn_, &b_logits_}, &hd_pc, sizeof(hd_pc), div_up(c_.vocab, 8));
        ctx_.barrier();
        ctx_.end_and_wait();
        ctx_.invalidate(b_logits_, 0, (size_t)n * c_.vocab * sizeof(float));
        head_computed = true;
    };

    auto pick_top2 = [&](int k, const float *bias, int &best_id, int &alt_id, double &margin) {
        const float *row = (const float *)b_logits_.mapped + (size_t)k * c_.vocab;
        int b1 = 0;
        int b2 = (c_.vocab > 1) ? 1 : 0;
        float v1 = row[0] + bias[0];
        float v2 = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 1; v < c_.vocab; v++) {
            float x = row[v] + bias[v];
            if (x > v1) {
                v2 = v1;
                b2 = b1;
                v1 = x;
                b1 = (int)v;
            } else if (x > v2) {
                v2 = x;
                b2 = (int)v;
            }
        }
        margin = (double)v1 - (double)v2;
        alt_id = b2;
        if (samp_temp_ > 0.0f) {
            best_id = sample_from_logits(row, bias, &draft_probs_[k]);
        } else {
            best_id = b1;
        }
    };

    std::vector<float> cur_emb;
    int ctx_tok = token;
    int nv = 0;

    if (fixed_n > 0) {
        run_head_all();
        for (int k = 0; k < n; k++) {
            const float *bias = dspark_mk_bias(ctx_tok, cur_emb);
            const float cf = compute_conf(k, cur_emb);
            if (out_conf) out_conf[k] = cf;
            int id = 0, alt = -1;
            double mgn = 0.0;
            pick_top2(k, bias, id, alt, mgn);
            if (out_ids) out_ids[k] = id;
            last_alt_[k] = alt;
            last_margins_[k] = mgn;
            ctx_tok = id;
        }
        nv = n;
    } else {
        // Dynamic verify-count rule (matches stbl/core/spec.cu)
        const double use_a = (rule && (rule->a > 0.0 || rule->s > 0.0)) ? rule->a : fit_a_;
        const double use_s = (rule && (rule->a > 0.0 || rule->s > 0.0)) ? rule->s : fit_s_;
        const double H = std::max(dc_hm_ - dc_m_, 0.0);
        auto score = [&](int cand_nv, double exp_toks) {
            const double draft_s = dc_b_ + (cand_nv ? H + cand_nv * dc_m_ : 0.0);
            const double sec = draft_s + use_a + use_s * (cand_nv + 1);
            return sec / exp_toks;
        };
        auto p_right = [&](float cf, double margin) {
            return 1.0 / (1.0 + std::exp(-(mg_w_[0] * cf + mg_w_[1] + mg_w_[2] * margin)));
        };

        double acc = 1.0, exp_toks = 1.0;
        double best = score(0, exp_toks);

        for (int k = 0; k < n; k++) {
            auto ts_k0 = std::chrono::steady_clock::now();
            // Peek embedding for confidence before running full output head on k == 0
            const uint16_t *emb_src = (const uint16_t *)ds_mk_embd_.mapped + (size_t)ctx_tok * dc_.rank;
            cur_emb.resize((size_t)dc_.rank);
            for (int d = 0; d < dc_.rank; d++) cur_emb[d] = bf16_to_f32(emb_src[d]);

            const float cf = compute_conf(k, cur_emb);
            if (out_conf) out_conf[k] = cf;
            if (k == 0 && !(score(1, 1.0 + p_right(cf, mg_gate_)) < best)) {
                break;  // Early skip: don't even run the output head
            }
            if (k == 0) run_head_all();
            const float *bias = dspark_mk_bias(ctx_tok, cur_emb);
            int id = 0, alt = -1;
            double mgn = 0.0;
            pick_top2(k, bias, id, alt, mgn);
            auto ts_k1 = std::chrono::steady_clock::now();
            const double step_sec = std::chrono::duration<double>(ts_k1 - ts_k0).count();
            if (k == 0) dc_hm_ = 0.9 * dc_hm_ + 0.1 * step_sec;
            else dc_m_ = 0.9 * dc_m_ + 0.1 * step_sec;

            const double p = p_right(cf, mgn);
            acc *= p;
            exp_toks += acc;
            const double v = score(k + 1, exp_toks);
            if (!(v < best)) break;

            best = v;
            if (out_ids) out_ids[k] = id;
            last_alt_[k] = alt;
            last_margins_[k] = mgn;
            nv = k + 1;
            ctx_tok = id;
        }
        if (rule) round_open_ = true;
    }

    last_nv_ = nv;
    last_alt_n_ = nv;
    auto t_end = std::chrono::steady_clock::now();
    stats_.draft_ms += std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return nv;
}

int DsEngine::spec_step(int cur_token, std::vector<int> &emitted, int max_emit, int fixed_n, int eos_id) {
    if (!dc_.enabled || max_emit <= 1 || pos_ < 2) {
        int nxt = forward_token(cur_token, true);
        emitted.push_back(nxt);
        return nxt;
    }

    int draft_ids[kMaxPos] = {};
    float draft_conf[kMaxPos] = {};
    int cap_n = std::min(dc_.block, max_emit - 1);
    int req_fixed = (fixed_n > 0) ? std::min(fixed_n, cap_n) : 0;
    int nv = ds_draft_round(cur_token, draft_ids, draft_conf, req_fixed);
    if (nv > cap_n) nv = cap_n;

    int verify_toks[kMaxPos];
    verify_toks[0] = cur_token;
    for (int k = 0; k < nv; k++) verify_toks[k + 1] = draft_ids[k];

    int greedy_out[kMaxPos] = {};
    auto tv0 = std::chrono::steady_clock::now();
    forward_batch(verify_toks, nv + 1, greedy_out, true, true);
    auto tv1 = std::chrono::steady_clock::now();
    const double ver_sec = std::chrono::duration<double>(tv1 - tv0).count();

    // Verify drafts against main model outputs (greedy or exact lossless speculative rejection sampling)
    int accepted = 0;
    int bonus = 0;
    if (samp_temp_ <= 0.0f) {
        while (accepted < nv && greedy_out[accepted] == draft_ids[accepted]) {
            accepted++;
        }
        bonus = greedy_out[accepted];
    } else {
        const float *lg = (const float *)b_logits_.mapped;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<std::pair<int, float>> p_dist;
        auto lookup_prob = [](const std::vector<std::pair<int, float>> &d, int tok) {
            for (const auto &kv : d) if (kv.first == tok) return kv.second;
            return 0.0f;
        };
        bool rejected = false;
        for (int k = 0; k < nv; k++) {
            build_topk_dist(lg + (size_t)k * c_.vocab, nullptr, p_dist);
            const int dtok = draft_ids[k];
            const float px = lookup_prob(p_dist, dtok);
            const float qx = lookup_prob(draft_probs_[k], dtok);
            if (qx > 0.0f && u01(rng_) * (double)qx <= (double)px) {
                accepted++;
            } else {
                // Sample bonus from normalized residual max(0, p(v) - q(v))
                double rsum = 0.0;
                std::vector<std::pair<int, float>> res_dist;
                res_dist.reserve(p_dist.size());
                for (const auto &kv : p_dist) {
                    float diff = std::max(0.0f, kv.second - lookup_prob(draft_probs_[k], kv.first));
                    if (diff > 0.0f) {
                        res_dist.push_back({kv.first, diff});
                        rsum += diff;
                    }
                }
                if (rsum > 1e-12) {
                    double r = u01(rng_) * rsum, cdf = 0.0;
                    bonus = res_dist.back().first;
                    for (const auto &kv : res_dist) {
                        cdf += kv.second;
                        if (r <= cdf) { bonus = kv.first; break; }
                    }
                } else {
                    bonus = sample_from_logits(lg + (size_t)k * c_.vocab, nullptr, nullptr);
                }
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            bonus = sample_from_logits(lg + (size_t)nv * c_.vocab, nullptr, nullptr);
        }
    }

    // Build exact emitted slice (stopping at eos_id or max_emit) and roll back KV cache
    // to keep_n = emit_count (so verify_toks[0..emit_count-1] stay committed and the final
    // emitted token remains unconsumed, matching 1-token forward_token invariant exactly!).
    std::vector<int> step_emitted;
    step_emitted.reserve((size_t)(accepted + 1));
    for (int k = 0; k < accepted && (int)step_emitted.size() < max_emit; k++) {
        step_emitted.push_back(draft_ids[k]);
        if (eos_id >= 0 && draft_ids[k] == eos_id) break;
    }
    if ((int)step_emitted.size() < max_emit && (step_emitted.empty() || eos_id < 0 || step_emitted.back() != eos_id)) {
        step_emitted.push_back(bonus);
    }
    const int keep_n = (int)step_emitted.size();
    if (keep_n < nv + 1) {
        rollback(keep_n);
    }

    // Update online logistic calibration (DraftCal) & verify cost EMA
    stats_.spec_rounds++;
    stats_.spec_drafted += (uint64_t)nv;
    stats_.spec_accepted += (uint64_t)accepted;
    for (int k = 0; k < accepted; k++) dcal_.add(last_margins_[k], true);
    if (accepted < nv) dcal_.add(last_margins_[accepted], false);
    if (nv > 0) {
        dcal_.fit();
        mg_w_[1] = dcal_.w1;
        mg_w_[2] = dcal_.w2;
    }
    // Lightweight EMA update on per-position verify slope
    const double pred_ver = fit_a_ + fit_s_ * (nv + 1);
    const double err = ver_sec - pred_ver;
    fit_a_ = std::max(0.002, fit_a_ + 0.08 * err);
    fit_s_ = std::max(0.001, fit_s_ + 0.02 * err * (nv + 1));

    for (int t : step_emitted) emitted.push_back(t);
    return step_emitted.back();
}

// ---- Session State Save / Load (STBLSES2 v3) & Expert Cache Manifest / Warm ----

namespace {

static constexpr uint64_t kVkStateMagic = 0x325345534C425453ULL;  // "STBLSES2" little-endian
static constexpr int64_t kVkStateVer = 3;
static constexpr size_t kVkStateHdrWords = 8;
static constexpr size_t kVkStateHdrBytes = kVkStateHdrWords * sizeof(int64_t);

struct VkCalState {
    double mg_w[3];
    double dc_b;
    double dc_hm;
    double dc_m;
    double fit_a;
    double fit_s;
    double right[DraftCal::kBins];
    double total[DraftCal::kBins];
    double msum[DraftCal::kBins];
    double w1;
    double w2;
    double labels;
    double p1;
    double p2;
};

static inline uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        h ^= (v >> (8 * i)) & 0xffu;
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t fnv1a_str(uint64_t h, const char *s) {
    for (; *s; ++s) {
        h ^= (uint8_t)*s;
        h *= 1099511628211ULL;
    }
    return h;
}

}  // namespace

uint64_t DsEngine::state_layout_hash() const {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_str(h, "stbl-vk:deepseek_v41:v3");
    h = fnv1a_u64(h, c_.vocab);
    h = fnv1a_u64(h, c_.dim);
    h = fnv1a_u64(h, c_.layers);
    h = fnv1a_u64(h, c_.window);
    h = fnv1a_u64(h, c_.head_dim);
    h = fnv1a_u64(h, c_.idim);
    for (uint32_t il = 0; il < c_.layers; il++) {
        h = fnv1a_u64(h, (uint64_t)c_.ratio[il]);
        h = fnv1a_u64(h, layers_[il].kv_source ? 1ULL : 0ULL);
    }
    h = fnv1a_u64(h, dc_.enabled ? 1ULL : 0ULL);
    h = fnv1a_u64(h, (uint64_t)(dc_.enabled ? dc_.blocks : 0));
    return h;
}

size_t DsEngine::state_size_for(int pos) const {
    size_t sz = kVkStateHdrBytes;
    sz += (size_t)pos * sizeof(int64_t);  // Engram mapped token history
    const size_t win_bytes = (size_t)c_.window * c_.head_dim * sizeof(float);
    for (uint32_t il = 0; il < c_.layers; il++) {
        sz += win_bytes;
        const DsLayer &l = layers_[il];
        const int ratio = c_.ratio[il];
        if (l.kv_source && ratio > 0) {
            const size_t comp_rows = (size_t)(pos / ratio);
            sz += comp_rows * c_.head_dim * sizeof(float);  // comp_kv
            sz += comp_rows * c_.idim * sizeof(float);      // idx_k
            if (ratio > 1) {
                sz += (size_t)ratio * c_.head_dim * sizeof(float) * 2;  // comp_state_kv + comp_state_sc
            }
        }
    }
    if (dc_.enabled) {
        sz += (size_t)dc_.blocks * win_bytes;
    }
    sz += sizeof(VkCalState);
    return sz;
}

size_t DsEngine::state_size() const {
    return state_size_for(pos_);
}

size_t DsEngine::state_save(void *dst, size_t cap) {
    if (pos_ < 0 || pos_ > (int)ctx_len_) {
        throw std::runtime_error("state_save: invalid sequence position");
    }
    if (history_.size() != (size_t)pos_) {
        throw std::runtime_error("state_save: history length mismatch");
    }
    for (auto &fut : eng_futures_) {
        if (fut.valid()) fut.get();
    }
    eng_futures_.clear();
    if (dc_.enabled && ds_pos_ < pos_) {
        ds_flush();
    }
    ctx_.wait_all();

    const size_t need = state_size_for(pos_);
    if (!dst || cap < need) {
        throw std::runtime_error("state_save: buffer too small (" + std::to_string(cap) +
                                 " < " + std::to_string(need) + ")");
    }

    uint8_t *p = (uint8_t *)dst;
    auto write_bytes = [&](const void *src, size_t n) {
        if (n > 0) {
            std::memcpy(p, src, n);
            p += n;
        }
    };

    int64_t hdr[kVkStateHdrWords] = {};
    hdr[0] = (int64_t)kVkStateMagic;
    hdr[1] = kVkStateVer;
    hdr[2] = (int64_t)pos_;
    hdr[3] = (int64_t)state_layout_hash();
    hdr[4] = (int64_t)need;
    hdr[5] = dc_.enabled ? 1 : 0;
    hdr[6] = 0;
    hdr[7] = 0;
    write_bytes(hdr, kVkStateHdrBytes);

    if (pos_ > 0) {
        write_bytes(history_.data(), (size_t)pos_ * sizeof(int64_t));
    }

    const size_t win_bytes = (size_t)c_.window * c_.head_dim * sizeof(float);
    for (uint32_t il = 0; il < c_.layers; il++) {
        const DsLayer &l = layers_[il];
        ctx_.invalidate(l.win_kv, 0, win_bytes);
        write_bytes(l.win_kv.mapped, win_bytes);
        const int ratio = c_.ratio[il];
        if (l.kv_source && ratio > 0) {
            const size_t comp_rows = (size_t)(pos_ / ratio);
            const size_t ckv_bytes = comp_rows * c_.head_dim * sizeof(float);
            const size_t ik_bytes = comp_rows * c_.idim * sizeof(float);
            if (ckv_bytes > 0) {
                ctx_.invalidate(l.comp_kv, 0, ckv_bytes);
                write_bytes(l.comp_kv.mapped, ckv_bytes);
            }
            if (ik_bytes > 0) {
                ctx_.invalidate(l.idx_k, 0, ik_bytes);
                write_bytes(l.idx_k.mapped, ik_bytes);
            }
            if (ratio > 1) {
                const size_t st_bytes = (size_t)ratio * c_.head_dim * sizeof(float);
                ctx_.invalidate(l.comp_state_kv, 0, st_bytes);
                ctx_.invalidate(l.comp_state_sc, 0, st_bytes);
                write_bytes(l.comp_state_kv.mapped, st_bytes);
                write_bytes(l.comp_state_sc.mapped, st_bytes);
            }
        }
    }

    if (dc_.enabled) {
        for (int s = 0; s < dc_.blocks; s++) {
            const DsLayer &l = draft_layers_[s];
            ctx_.invalidate(l.win_kv, 0, win_bytes);
            write_bytes(l.win_kv.mapped, win_bytes);
        }
    }

    VkCalState cal{};
    for (int i = 0; i < 3; i++) cal.mg_w[i] = mg_w_[i];
    cal.dc_b = dc_b_;
    cal.dc_hm = dc_hm_;
    cal.dc_m = dc_m_;
    cal.fit_a = fit_a_;
    cal.fit_s = fit_s_;
    for (int i = 0; i < DraftCal::kBins; i++) {
        cal.right[i] = dcal_.right[i];
        cal.total[i] = dcal_.total[i];
        cal.msum[i] = dcal_.msum[i];
    }
    cal.w1 = dcal_.w1;
    cal.w2 = dcal_.w2;
    cal.labels = dcal_.labels;
    cal.p1 = dcal_.p1;
    cal.p2 = dcal_.p2;
    write_bytes(&cal, sizeof(cal));

    return (size_t)(p - (uint8_t *)dst);
}

void DsEngine::state_load(const void *src, size_t len) {
    if (!src || len < kVkStateHdrBytes) {
        throw std::runtime_error("state_load: truncated or null state buffer");
    }
    int64_t hdr[kVkStateHdrWords] = {};
    std::memcpy(hdr, src, kVkStateHdrBytes);
    if ((uint64_t)hdr[0] != kVkStateMagic) {
        throw std::runtime_error("state_load: incompatible state magic (expected STBLSES2)");
    }
    if (hdr[1] != kVkStateVer) {
        throw std::runtime_error("state_load: unsupported state version " + std::to_string(hdr[1]));
    }
    const int64_t new_pos = hdr[2];
    if (new_pos < 0 || new_pos > (int64_t)ctx_len_) {
        throw std::runtime_error("state_load: state position " + std::to_string(new_pos) +
                                 " exceeds ctx " + std::to_string(ctx_len_));
    }
    if ((uint64_t)hdr[3] != state_layout_hash()) {
        throw std::runtime_error("state_load: layout mismatch (different engine, model, or draft config)");
    }
    const size_t expect = state_size_for((int)new_pos);
    if (len != expect || hdr[4] != (int64_t)expect) {
        throw std::runtime_error("state_load: state byte length mismatch");
    }

    for (auto &fut : eng_futures_) {
        if (fut.valid()) {
            try { fut.get(); } catch (...) {}
        }
    }
    eng_futures_.clear();
    ctx_.wait_all();

    const uint8_t *p = (const uint8_t *)src + kVkStateHdrBytes;
    auto read_bytes = [&](void *dst, size_t n) {
        if (n > 0) {
            std::memcpy(dst, p, n);
            p += n;
        }
    };

    if (pos_ > 0) ev_off_ += (int64_t)pos_;
    if (ev_long_on_) ev_set_long(false);

    history_.resize((size_t)new_pos);
    if (new_pos > 0) {
        read_bytes(history_.data(), (size_t)new_pos * sizeof(int64_t));
    }

    const size_t win_bytes = (size_t)c_.window * c_.head_dim * sizeof(float);
    for (uint32_t il = 0; il < c_.layers; il++) {
        DsLayer &l = layers_[il];
        read_bytes(l.win_kv.mapped, win_bytes);
        ctx_.flush(l.win_kv, 0, win_bytes);
        const int ratio = c_.ratio[il];
        if (l.kv_source && ratio > 0) {
            const size_t comp_rows = (size_t)(new_pos / ratio);
            const size_t ckv_bytes = comp_rows * c_.head_dim * sizeof(float);
            const size_t ik_bytes = comp_rows * c_.idim * sizeof(float);
            if (ckv_bytes > 0) {
                read_bytes(l.comp_kv.mapped, ckv_bytes);
                ctx_.flush(l.comp_kv, 0, ckv_bytes);
            }
            if (ik_bytes > 0) {
                read_bytes(l.idx_k.mapped, ik_bytes);
                ctx_.flush(l.idx_k, 0, ik_bytes);
            }
            if (ratio > 1) {
                const size_t st_bytes = (size_t)ratio * c_.head_dim * sizeof(float);
                read_bytes(l.comp_state_kv.mapped, st_bytes);
                read_bytes(l.comp_state_sc.mapped, st_bytes);
                ctx_.flush(l.comp_state_kv, 0, st_bytes);
                ctx_.flush(l.comp_state_sc, 0, st_bytes);
            }
        }
    }

    if (dc_.enabled) {
        for (int s = 0; s < dc_.blocks; s++) {
            DsLayer &l = draft_layers_[s];
            read_bytes(l.win_kv.mapped, win_bytes);
            ctx_.flush(l.win_kv, 0, win_bytes);
        }
    }

    VkCalState cal{};
    read_bytes(&cal, sizeof(cal));
    for (int i = 0; i < 3; i++) mg_w_[i] = cal.mg_w[i];
    dc_b_ = cal.dc_b;
    dc_hm_ = cal.dc_hm;
    dc_m_ = cal.dc_m;
    fit_a_ = cal.fit_a;
    fit_s_ = cal.fit_s;
    for (int i = 0; i < DraftCal::kBins; i++) {
        dcal_.right[i] = cal.right[i];
        dcal_.total[i] = cal.total[i];
        dcal_.msum[i] = cal.msum[i];
    }
    dcal_.w1 = cal.w1;
    dcal_.w2 = cal.w2;
    dcal_.labels = cal.labels;
    dcal_.p1 = cal.p1;
    dcal_.p2 = cal.p2;

    pos_ = (int)new_pos;
    ds_pos_ = (int)new_pos;
    batch_pos0_ = (int)new_pos;
    batch_n_ = 0;
    undo_win_.clear();
    undo_comp_.clear();
    undo_heat_.clear();
    round_open_ = false;
    last_nv_ = 0;
    last_alt_n_ = 0;
    for (int j = 0; j < kMaxPos; j++) {
        cur_npick_[j] = 0;
        cand_mask_[j].clear();
    }
}

int DsEngine::cache_keys(uint64_t *keys, int cap) const {
    struct Entry {
        double freq;
        uint64_t tick;
        uint64_t key;
    };
    std::vector<Entry> out;
    out.reserve(pool_.num_slots());
    for (size_t s = 0; s < pool_.num_slots(); s++) {
        const int flat = slot_owner_[s];
        if (flat < 0) continue;
        if (slot_of_[flat] != (int)s) continue;
        if (inflight_pf_.find(flat) != inflight_pf_.end()) continue;
        const uint32_t layer_id = (uint32_t)(flat / (int)c_.experts);
        const uint32_t eid = (uint32_t)(flat % (int)c_.experts);
        const uint64_t ext_key = ((uint64_t)layer_id << 32) | (uint64_t)eid;
        out.push_back({ev_freq_[flat], slot_tick_[s], ext_key});
    }
    std::sort(out.begin(), out.end(), [](const Entry &a, const Entry &b) {
        if (a.freq != b.freq) return a.freq > b.freq;
        if (a.tick != b.tick) return a.tick > b.tick;
        return a.key < b.key;
    });
    if (keys && cap > 0) {
        const size_t ncopy = std::min<size_t>(out.size(), (size_t)cap);
        for (size_t i = 0; i < ncopy; i++) keys[i] = out[i].key;
    }
    return (int)out.size();
}

int DsEngine::cache_free_slots() const {
    int nfree = 0;
    for (size_t s = 0; s < pool_.num_slots(); s++) {
        if (slot_owner_[s] < 0) nfree++;
    }
    return nfree;
}

int DsEngine::cache_warm(const uint64_t *keys, int n) {
    if (!keys || n <= 0) return 0;
    cancel_stale_prefetches(-1);

    std::vector<int> free_slots;
    free_slots.reserve(pool_.num_slots());
    for (size_t s = 0; s < pool_.num_slots(); s++) {
        if (slot_owner_[s] >= 0) continue;
        if (slot_job_[s]) {
            int st = slot_job_[s]->state.load(std::memory_order_acquire);
            if (st == (int)IoJobState::Queued || st == (int)IoJobState::Reading) {
                io_coord_.cancel_job(slot_job_[s]);
                io_coord_.wait_quiesced(slot_job_[s]);
            }
            slot_job_[s].reset();
        }
        free_slots.push_back((int)s);
    }
    if (free_slots.empty()) return 0;

    std::vector<std::shared_ptr<ExpertIoJob>> jobs;
    jobs.reserve(std::min<size_t>((size_t)n, free_slots.size()));
    std::vector<uint8_t> queued_key(slot_of_.size(), 0);
    size_t free_idx = 0;

    for (int i = 0; i < n && free_idx < free_slots.size(); i++) {
        const uint64_t k = keys[i];
        const uint32_t layer_id = (uint32_t)(k >> 32);
        const uint32_t eid = (uint32_t)(k & 0xffffffffu);
        const ExpertDiskSrc *src = nullptr;
        if (layer_id < c_.layers) {
            if (eid < c_.experts) src = &layers_[layer_id].experts[eid];
        } else if (dc_.enabled && layer_id < c_.layers + (uint32_t)dc_.blocks) {
            const uint32_t bi = layer_id - c_.layers;
            if (eid < (uint32_t)dc_.experts) src = &draft_layers_[bi].experts[eid];
        }
        if (!src) continue;

        const int flat = (int)layer_id * (int)c_.experts + (int)eid;
        if (flat < 0 || (size_t)flat >= slot_of_.size() || slot_of_[flat] >= 0 || queued_key[flat]) continue;

        const int sl = free_slots[free_idx++];
        queued_key[flat] = 1;
        jobs.push_back(make_expert_job((int)layer_id, (int)eid, sl, *src));
    }

    if (jobs.empty()) return 0;

    // Never publish warmed slots before their O_DIRECT reads complete. If any read fails,
    // drain and quiesce the entire batch without mutating slot_of_ / slot_owner_ / LRU.
    try {
        io_coord_.submit_demand_batch(jobs);
        io_coord_.wait_jobs(jobs);
    } catch (...) {
        for (const auto &j : jobs) io_coord_.cancel_job(j);
        for (const auto &j : jobs) io_coord_.wait_quiesced(j);
        for (const auto &j : jobs) slot_job_[j->slot].reset();
        throw;
    }

    for (const auto &j : jobs) {
        const int flat = j->key;
        const int sl = j->slot;
        slot_of_[flat] = sl;
        slot_owner_[sl] = flat;
        slot_tick_[sl] = 0;
        slot_heat_[sl] = 0.0f;
        slot_job_[sl] = j;
        lru_push_back(sl);
    }
    return (int)jobs.size();
}

}  // namespace stbl_vk
