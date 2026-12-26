#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "safetensors.h"
#include "vk_expert_pool.h"
#include "vk_io_coord.h"
#include "vk_runtime.h"

namespace stbl_vk {

static constexpr int kMaxPos = 8;

struct LinearW {
    VkBuf w;
    VkBuf s;  // F8_E8M0 scales if type == DT_F8_E4M3
    uint32_t rows = 0;
    uint32_t k = 0;
    uint32_t type = 0;  // DT_F8_E4M3 or DT_BF16
};

struct ExpertDiskSrc {
    int shard = -1;
    uint64_t w_off[3] = {0, 0, 0};  // w1, w3, w2 codes
    uint64_t s_off[3] = {0, 0, 0};  // w1, w3, w2 scales
};

struct DsConfig {
    uint32_t vocab = 0;
    uint32_t dim = 0;
    uint32_t inter = 0;
    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    uint32_t rope = 0;
    uint32_t q_rank = 0;
    uint32_t o_rank = 0;
    uint32_t o_groups = 0;
    uint32_t experts = 0;
    uint32_t topk = 0;
    uint32_t window = 0;
    uint32_t ih = 0;
    uint32_t idim = 0;
    uint32_t index_topk = 0;
    int cand_layer = -1;
    uint32_t cand_blocks = 0;
    uint32_t cand_block = 0;
    uint32_t hc = 4;
    uint32_t sinkhorn = 20;
    float eps = 1e-20f;
    float hc_eps = 1e-6f;
    float swiglu_limit = 10.0f;
    float routed_scale = 1.5f;
    std::vector<int> ratio;
    std::vector<int> kv_source;
    std::vector<int> index_source;
};

struct DsDraftCfg {
    bool enabled = false;
    int block = 0;       // 5
    int noise = 0;       // 128799
    int experts = 0;     // 128
    int topk = 0;        // 3
    int blocks = 0;      // 3
    int rank = 0;        // 256
    std::vector<int> targets;  // [37, 38, 39]
};

struct DsLayer {
    VkBuf hc_fn[2], hc_scale[2], hc_base[2], norm[2];
    VkBuf sinks, q_norm, kv_norm;
    LinearW wq_a, wq_b, wkv, wo_a, wo_b;

    bool kv_source = false;
    bool index_source = false;
    LinearW comp_wkv, comp_gate, idx_wk, idx_wq_b, idx_proj;
    VkBuf comp_norm, idx_k_norm;
    VkBuf comp_state_kv, comp_state_sc;
    VkBuf comp_kv, idx_k;

    int engram_idx = -1;
    LinearW eng_wkv;
    VkBuf eng_q, eng_k;
    int eng_w_shard = -1, eng_s_shard = -1;
    uint64_t eng_w_off = 0, eng_s_off = 0;

    VkBuf gate_w;  // BF16 [experts, dim]
    std::vector<float> gate_bias;
    LinearW sh_w1, sh_w3, sh_w2;

    std::vector<ExpertDiskSrc> experts;
    VkBuf win_kv;  // F32 [window, head_dim]
};

// Online logistic calibration matching stbl/core/draft_cal.h
struct DraftCal {
    static constexpr int kBins = 32;
    static constexpr double kBinW = 0.5;
    static constexpr double kPrior = 10.0;
    double right[kBins] = {}, total[kBins] = {}, msum[kBins] = {};
    double w1 = 0.0, w2 = 0.0, labels = 0.0;
    double p1 = 0.0, p2 = 0.0;

    void start(double a, double b);
    void add(double margin, bool ok);
    void fit();
    double loss(double a, double b) const;
};

struct DsStats {
    uint64_t tokens = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t draft_cache_hits = 0;
    uint64_t draft_cache_misses = 0;
    uint64_t ssd_bytes = 0;
    double ssd_ms = 0.0;
    double lens_ms = 0.0;
    double gpu_ms = 0.0;
    double attn_ms = 0.0;
    double moe_hit_ms = 0.0;
    double moe_miss_ms = 0.0;
    double head_ms = 0.0;
    double engram_ms = 0.0;
    double draft_ms = 0.0;
    uint64_t ncol_hist[8] = {};      // main MoE unique expert ncol (1..8 -> idx 0..7)
    uint64_t miss_cnt_hist[8] = {};  // main layer miss count (0..6, 7+)
    uint64_t spec_rounds = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    uint64_t mk_cache_hits = 0;
    uint64_t mk_cache_misses = 0;
    uint64_t prefetch_submitted = 0;
    uint64_t prefetch_hits = 0;
    uint64_t prefetch_cancelled = 0;
};

struct DraftRuleParams {
    double a = 0.0;
    double s = 0.0;
    double draft_s = 0.0;
};

class DsEngine {
   public:
    DsEngine() = default;
    ~DsEngine();

    DsEngine(const DsEngine &) = delete;
    DsEngine &operator=(const DsEngine &) = delete;

    void open(const std::string &model_dir, const std::string &spv_dir,
              const std::string &engram_meta_dir, uint32_t ctx_len = 4096,
              double headroom_gib = 8.0, size_t max_cache_slots = 0,
              bool load_dspark = true, double max_cache_gib = 0.0);
    void close();

    void reset_state();
    void clear_undo();

    // Single-token forward (convenience wrapper over forward_batch).
    int forward_token(int token_id, bool compute_logits = true, float *logits_out = nullptr);

    // Multi-position batched forward (1 <= n <= kMaxPos) with full undo logging.
    // If compute_logits_all is true, writes greedy argmax for all n positions into greedy_out[0..n-1]
    // and optional [n][vocab] fp32 logits into logits_out.
    // Else if compute_logits_last is true, writes greedy argmax for position n-1 into greedy_out[0]
    // and optional [vocab] fp32 logits into logits_out.
    void forward_batch(const int *tokens, int n, int *greedy_out,
                       bool compute_logits_all = false, bool compute_logits_last = true,
                       float *logits_out = nullptr);

    // Roll back the last forward_batch so only keep_n (0 <= keep_n <= batch_n) positions remain committed.
    void rollback(int keep_n);

    // DSpark speculative decoding helpers
    bool has_dspark() const { return dc_.enabled; }
    void ds_flush();
    // Drafts up to dc_.block tokens following `token`.
    // If fixed_n > 0, drafts exactly min(fixed_n, dc_.block) tokens.
    // If fixed_n == 0, uses STBLarge's dynamic verification rule (DraftCalib + DraftCal).
    // Returns nv (0..dc_.block): number of drafts worth verifying.
    int ds_draft_round(int token, int *out_ids, float *out_conf, int fixed_n = 0,
                       const DraftRuleParams *rule = nullptr);
    void draft_finish_round(int keep_n);
    void draft_alt(int *alt) const;

    // Session state save/load (STBLSES2 v3 with Vulkan layout hash)
    size_t state_size() const;
    size_t state_save(void *dst, size_t cap);
    void state_load(const void *src, size_t len);

    // Expert cache manifest & non-evicting warm
    int cache_keys(uint64_t *keys, int cap) const;
    int cache_warm(const uint64_t *keys, int n);
    int cache_free_slots() const;

    // Full speculative decode step: drafts after cur_token, verifies via forward_batch,
    // rolls back rejected positions (and any positions past eos_id / max_emit), updates
    // calibration, appends confirmed tokens to `emitted`. Returns the newest confirmed token.
    int spec_step(int cur_token, std::vector<int> &emitted, int max_emit, int fixed_n = 0, int eos_id = -1);

    void set_lookahead(bool on) { enable_lookahead_ = on; }
    bool lookahead() const { return enable_lookahead_; }
    void set_sampling(float temp, int top_k, uint64_t seed = 42) {
        samp_temp_ = temp;
        samp_topk_ = top_k;
        rng_.seed(seed);
    }
    float temperature() const { return samp_temp_; }
    int top_k() const { return samp_topk_; }

    const DsConfig &cfg() const { return c_; }
    const DsDraftCfg &draft_cfg() const { return dc_; }
    int pos() const { return pos_; }
    const float *hidden_ptr() const { return (const float *)b_h_.mapped; }
    const float *pre_mix_ptr() const { return (const float *)b_pre_mix_.mapped; }
    size_t resident_bytes() const { return resident_bytes_; }
    size_t cache_slots() const { return pool_.num_slots(); }
    size_t cache_bytes() const { return pool_.total_bytes(); }
    size_t cache_banks() const { return pool_.num_banks(); }
    bool cache_host_imported() const { return pool_.num_slots() > 0 && pool_.slot(0).bank_buf->host_imported; }
    const DsStats &stats() const { return stats_; }
    IoCoordStats io_stats() const { return io_coord_.stats(); }
    void reset_stats() {
        stats_ = DsStats{};
        io_coord_.reset_stats();
    }

   private:
    struct UndoWin {
        int layer = 0;
        int slot = 0;
        std::vector<float> prev;
    };
    struct UndoComp {
        int layer = 0;
        int slot = 0;
        std::vector<float> prev_kv;
        std::vector<float> prev_sc;
    };
    struct UndoHeat {
        int min_j = 0;
        int key = -1;
        double delta = 0.0;
        bool was_miss = false;
    };

    VkBuf upload_f32(const std::string &name);
    VkBuf upload_raw(const std::string &name, uint32_t expected_type);
    LinearW load_linear(const std::string &prefix);
    void free_linear(LinearW &lw);
    void build_rope_tables(const CkptMeta &g);
    void load_dspark_weights(const CkptMeta &g);
    int owner_of(int il) const;
    int open_dio_fd(int shard);

    void dispatch_linear(const LinearW &lw, const VkBuf &x, const VkBuf &y,
                         uint32_t ncol, bool round_out, bool x_already_quantized,
                         uint32_t group_rows = 0, uint32_t x_stride = 0);

    // Async background Engram prefetch + apply
    void start_engram_reads(int n);
    void run_engram(int il, int n);

    void run_attention(int il, int n, bool save_undo);
    void dispatch_lens_into_cmd(int il, int n);
    void enqueue_lens_prefetches(int il, int n);
    void run_moe_grouped(int il, const std::vector<ExpertDiskSrc> &expert_srcs,
                         uint32_t E, uint32_t K, const LinearW &sh_w1,
                         const LinearW &sh_w3, const LinearW &sh_w2,
                         const std::vector<float> &gate_bias, const VkBuf &gate_w,
                         int n, bool is_draft);

    // DSpark internals
    void run_dspark_attention(int b_idx, int i_end, int n, int r0);
    void run_dspark_block(int b_idx, int i_end, int n, int r0);
    const float *dspark_mk_bias(int ctx_tok, std::vector<float> &out_emb);
    int sample_from_logits(const float *logits, const float *bias,
                           std::vector<std::pair<int, float>> *out_dist);
    void build_topk_dist(const float *logits, const float *bias,
                         std::vector<std::pair<int, float>> &dist) const;

    // Expert cache + priority io_uring coordinator management
    void lru_remove(int s);
    void lru_push_front(int s);
    void lru_push_back(int s);
    int64_t ev_clock() const { return (int64_t)pos_ + ev_off_; }
    void ev_maybe_renorm();
    void ev_set_long(bool on);
    int evict_slot(const std::vector<uint8_t> &pinned_slots);
    std::shared_ptr<ExpertIoJob> make_expert_job(int layer_id, int eid, int slot_idx,
                                                 const ExpertDiskSrc &src);
    void cancel_stale_prefetches(int keep_layer);
    void submit_demand_experts(int layer_id, const std::vector<int> &eids,
                               const std::vector<ExpertDiskSrc> &srcs,
                               std::vector<std::shared_ptr<ExpertIoJob>> &wait_list,
                               bool is_draft, const std::vector<int> *min_pos = nullptr);

    VkContext ctx_;
    StDir f_;
    DsConfig c_;
    DsDraftCfg dc_;
    uint32_t ctx_len_ = 4096;
    int pos_ = 0;
    int batch_pos0_ = 0;
    int batch_n_ = 0;
    int ds_pos_ = 0;
    size_t resident_bytes_ = 0;
    bool enable_lookahead_ = true;

    // Pipelines
    VkPipelineHandle p_mxfp4_, p_mxfp4_idx_, p_fp8_, p_bf16_, p_actq8_, p_actq4_;
    VkPipelineHandle p_mxfp4_idx_nc_[8], p_bf16_nc_[8];
    const VkPipelineHandle &mxfp4_idx_pipe(uint32_t ncol) const {
        return (ncol >= 1u && ncol <= 8u) ? p_mxfp4_idx_nc_[ncol - 1u] : p_mxfp4_idx_;
    }
    const VkPipelineHandle &fp8_pipe(uint32_t /*ncol*/) const {
        return p_fp8_;
    }
    const VkPipelineHandle &bf16_pipe(uint32_t ncol) const {
        return (ncol >= 1u && ncol <= 8u) ? p_bf16_nc_[ncol - 1u] : p_bf16_;
    }
    VkPipelineHandle p_rms_, p_swiglu_, p_swiglu_q8_idx_, p_rope_, p_router_, p_hc_, p_hc_app_, p_hc_mean_;
    VkPipelineHandle p_erows_, p_egate_, p_idx_sc_, p_idx_tk_, p_dsa_att_, p_aidx_bld_;
    VkPipelineHandle p_moe_sum_, p_comp_pool_, p_scale_, p_embed_;

    // Global resident weights
    int embed_shard_ = -1;
    uint64_t embed_off_ = 0;
    VkBuf head_w_;
    VkBuf out_norm_;
    VkBuf rope_plain_;
    VkBuf rope_comp_;

    // Engram metadata & async prefetch
    std::vector<int> eng_layers_;
    std::vector<uint64_t> token_map_;
    std::vector<uint64_t> primes_;
    std::vector<uint64_t> mult_;
    uint64_t eng_pad_ = 2;
    int eng_ngram_ = 4;
    int eng_heads_ = 8;
    std::vector<int64_t> history_;
    std::vector<uint8_t> eng_host_stage_;
    std::vector<std::future<void>> eng_futures_;

    std::vector<DsLayer> layers_;
    std::vector<int> dio_fds_;
    std::vector<uint64_t> dio_sizes_;

    // DSpark draft head weights & state
    std::vector<DsLayer> draft_layers_;
    LinearW ds_proj_;
    VkBuf ds_main_norm_;
    VkBuf ds_norm_;
    VkBuf ds_mk_embd_;  // BF16 [vocab, rank]
    VkBuf ds_mk_head_;  // BF16 [vocab, rank]
    std::vector<float> ds_conf_;  // F32 [dim + rank]
    VkBuf b_mh_;        // F32 [kMaxPos * targets * dim]
    VkBuf b_ds_mx_;     // F32 [kMaxPos * dim]
    VkBuf b_ds_emb_;    // F32 [rank]
    VkBuf b_ds_bias_;   // F32 [vocab]

    // Markov bias LRU cache
    int mk_cap_ = 0;
    VkBuf b_mk_cache_;  // F32 [mk_cap, vocab]
    std::vector<int> mk_slot_of_;
    std::vector<int> mk_tok_of_;
    std::vector<uint64_t> mk_used_;
    uint64_t mk_clock_ = 0;

    // DSpark dynamic rule calibration & cost EMA (matches DraftCalib in stbl/core/drafter.h)
    double mg_w_[3] = {0.6607, -0.8429, 0.4208};
    double mg_gate_ = 4.0;
    double dc_b_ = 0.0065, dc_hm_ = 0.0035, dc_m_ = 0.0004;
    double fit_a_ = 0.05, fit_s_ = 0.025;  // EMA verify cost a + s*(nv+1)
    double last_margins_[kMaxPos] = {};
    int last_alt_[kMaxPos] = {};
    int last_alt_n_ = 0;
    int last_nv_ = 0;
    bool round_open_ = false;
    DraftCal dcal_;

    uint64_t state_layout_hash() const;
    size_t state_size_for(int pos) const;

    // Multi-position scratch buffers (sized for kMaxPos = 8)
    VkBuf b_emb_row_, b_h_, b_res_, b_t0_, b_xn_, b_xq_, b_qr_, b_xq2_;
    VkBuf b_q_, b_kvs_, b_o_, b_low_, b_sub_, b_compk_, b_compg_;
    VkBuf b_idx_q_, b_idx_w_, b_idx_sc_, b_picks_, b_aidx_;
    VkBuf b_pre_mix_, b_pre_attn_, b_pre_ffn_, b_post_, b_comb_;
    VkBuf b_rlog_, b_rsc_, b_rw_, b_moe_g_, b_moe_u_, b_moe_mid_, b_moe_midq_, b_moe_eo_;
    VkBuf b_sh_g_, b_sh_u_, b_sh_mid_, b_sh_midq_, b_sh_out_, b_sh_one_, b_ffn_out_;
    VkBuf b_eng_raw_, b_eng_vals_, b_eng_kv_, b_logits_;
    // Lens lookahead scratch (tiny, separate from active layer state)
    VkBuf b_lens_pre_, b_lens_post_, b_lens_comb_, b_lens_t0_, b_lens_xn_, b_lens_rlog_, b_lens_rsc_;

    // Shared sharded <4GiB expert pool + priority io_uring coordinator
    VkExpertPool pool_;
    VkIoCoord io_coord_;
    size_t slot_w_base_ = 0;
    size_t slot_s_base_ = 0;
    size_t seg_off_w_[3] = {0, 0, 0};
    size_t seg_off_s_[3] = {0, 0, 0};
    size_t seg_bytes_w_[3] = {0, 0, 0};
    size_t seg_bytes_s_[3] = {0, 0, 0};
    std::vector<std::array<size_t, 3>> slot_w_off_;
    std::vector<std::array<size_t, 3>> slot_s_off_;
    std::vector<int> slot_of_;         // [total_layers * experts] -> slot index or -1
    std::vector<int> slot_owner_;      // [num_slots] -> key or -1
    std::vector<uint64_t> slot_tick_;  // [num_slots]
    std::vector<float> slot_heat_;     // [num_slots]
    std::vector<int> lru_prev_;        // intrusive doubly-linked LRU by slot index
    std::vector<int> lru_next_;
    std::vector<uint8_t> lru_in_;
    int lru_head_ = -1;
    int lru_tail_ = -1;
    size_t next_free_slot_ = 0;

    // Upstream STBL_EVICT_TAIL + STBL_HEAT_SOFT + STBL_EVICT_LONG persistent decayed use counts
    std::vector<double> ev_freq_;      // [total_layers * experts]
    int ev_tail_ = 1024;
    int ev_tail0_ = 1024;
    double ev_half_ = 128.0;
    double ev_half0_ = 128.0;
    int ev_long_ = 1024;
    int ev_long_tail_ = 4096;
    double ev_long_half_ = 256.0;
    bool ev_long_on_ = false;
    int64_t ev_pos0_ = 0;
    int64_t ev_off_ = 0;
    double ev_soft_ = 0.5;
    int ev_soft_k_ = 12;

    std::vector<std::shared_ptr<ExpertIoJob>> slot_job_;  // active/last job writing into slot
    std::unordered_map<int, std::shared_ptr<ExpertIoJob>> inflight_pf_;  // key -> active prefetch job
    uint64_t cache_clock_ = 0;

    // Attention index state per position in batch
    int cur_npick_[kMaxPos] = {};
    std::vector<char> cand_mask_[kMaxPos];

    // Undo log for rollback()
    std::vector<UndoWin> undo_win_;
    std::vector<UndoComp> undo_comp_;
    std::vector<UndoHeat> undo_heat_;

    // Optional sampling state (temp <= 0 -> exact greedy argmax)
    float samp_temp_ = 0.0f;
    int samp_topk_ = 0;
    std::mt19937_64 rng_{42};
    std::vector<std::pair<int, float>> draft_probs_[kMaxPos];

    DsStats stats_;
};

}  // namespace stbl_vk
