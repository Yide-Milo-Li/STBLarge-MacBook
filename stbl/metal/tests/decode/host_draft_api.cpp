// A test-only stbl.h adapter for running the Python drivers over the CPU
// reference. The product library has its own device state and entry points.
#include <cstddef>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <vector>

#include "stbl.h"
#include "core/f11_format.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/draft_config.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::models::qwen4_moe::metal::reference;
using stbl::metal::engine::VerifyPrice;

struct stbl_model {
    ModelShape s;
    std::unique_ptr<WeightSource> weights;
    HostDecoder decoder;
    DraftEnvironment env;
    // The host holds every expert, so only the first use of one counts as a miss: [main, draft head].
    struct Lookups { uint64_t hits = 0, misses = 0; } lookups[2];
    std::set<uint64_t> seen;
    uint64_t identity = 0;
    int context = 0, drafts = 0;
    bool lazy = false;
    std::vector<DraftPrediction> predictions;
    std::string error;
};

namespace {

// An opening prior for this process only. Host RAM traffic does not
// predict the device bandwidth or time spent executing the reference.
double host_bandwidth() {
    std::vector<uint64_t> buf(2 << 20, 1);
    const auto start = std::chrono::steady_clock::now();
    volatile uint64_t sum = std::accumulate(buf.begin(), buf.end(), uint64_t{0});
    (void)sum;
    return double(buf.size() * sizeof(uint64_t)) /
           std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

template<class F> int checked(stbl_model *m, F f) {
    if (!m) return -1;
    try {
        return f();
    } catch (const std::exception &e) {
        m->error = e.what();
        return -1;
    }
}

void copy_logits(const StepResult &r, float *out) {
    if (out) std::transform(r.logits.begin(), r.logits.end(), out, stbl::metal::compute::bf16_to_f32);
}

int predict(stbl_model *m, int token, int *ids, float *conf, const VerifyPrice *cost) {
    return checked(m, [&] {
        if (!m->drafts || !ids || !conf) throw std::runtime_error("missing draft head or outputs");
        auto &out = m->predictions;
        if (!m->decoder.draft(token, m->drafts, out, m->error, cost)) return -1;
        for (int k = 0; k < m->drafts; ++k) {
            ids[k] = size_t(k) < out.size() ? out[k].token : -1;
            conf[k] = size_t(k) <= out.size() ? 0.0f : std::numeric_limits<float>::quiet_NaN();
        }
        return int(out.size());
    });
}

}  // namespace

stbl_model *stbl_open(const char *path, int ctx, int slots, char *err, int len) {
    try {
        if (!path || ctx < 1 || slots < 0) throw std::invalid_argument("bad host configuration");
        // As stbl_open of the device library.
        if (const char *file = std::getenv("STBL_DRAFT_TOPK"); file && *file)
            throw std::runtime_error("STBL_DRAFT_TOPK is unavailable on Metal: nothing writes the draft candidates to its file");
        CkptMeta meta;
        StDir dir;
        std::string why;
        if (!meta.open(path, why) || !dir.open(path, why)) throw std::runtime_error(why);
        auto m = std::make_unique<stbl_model>();
        auto &s = m->s;
        stbl::metal::compute::ComputeError e;
        if (!config_shape(meta, s, e)) throw std::runtime_error(e.message);
        const auto *t = dir.tensor("model.language_model.layers." + std::to_string(s.ple_layer) +
                                   ".ple.ple_embedding.ngram_embedding.shard_0.weight");
        if (!t || t->dims.size() != 2 || t->dims[0] != s.hidden / 16) throw std::runtime_error("bad n-gram table");
        s.ngram_rows = t->dims[1];
        m->context = ctx;
        m->identity = std::hash<std::string>{}(path);
        m->weights = open_checkpoint(path, why);
        if (!m->weights) throw std::runtime_error(why);
        MtpConfig cfg;
        if (draft_option("STBL_DSPARK", 0)) {
            if (meta.u32("mtp_num_hidden_layers") != 1) throw std::runtime_error("expected one MTP layer");
            const uint64_t slot = f11::expert_block_bytes(2 * s.inter, s.hidden) + f11::expert_block_bytes(s.hidden, s.inter);
            const auto price = draft_bytes(s, slot, s.vocab).price(host_bandwidth());
            cfg = draft_config(price.draft);
            m->drafts = cfg.drafts;
            m->lazy = draft_option("STBL_DRAFT_LAZY", 1) && !draft_option("STBL_DRAFT_ALT", 0);
            m->env.publish(price);
        }
        if (!m->decoder.open(s, *m->weights, 1, why, {}, m->drafts ? &cfg : nullptr)) throw std::runtime_error(why);
        m->decoder.set_route_sink([p = m.get()](uint32_t group, uint32_t layer, const std::vector<uint32_t> &ids) {
            for (uint32_t id : ids) {
                const uint64_t key = uint64_t{group} << 63 | uint64_t{layer} << 32 | id;
                ++(p->seen.insert(key).second ? p->lookups[group].misses : p->lookups[group].hits);
            }
        });
        return m.release();
    } catch (const std::exception &e) {
        if (err && len > 0) std::snprintf(err, len, "%s", e.what());
        return nullptr;
    }
}

int stbl_step_n(stbl_model *m, const int *ids, int n, float *logits, int *next) {
    return checked(m, [&] {
        if (!ids || n < 1 || n > 8 || m->decoder.position() + n > m->context) throw std::runtime_error("bad forward");
        std::vector<int64_t> block(ids, ids + n);
        std::vector<StepResult> rows;
        if (!m->decoder.forward(block.data(), n, rows, nullptr, m->error)) return -1;
        for (int j = 0; j < n; ++j) {
            if (logits) copy_logits(rows[j], logits + j * m->s.vocab);
            if (next) next[j] = rows[j].next;
        }
        return 0;
    });
}

int stbl_step(stbl_model *m, int token, float *logits) {
    return checked(m, [&] {
        if (m->decoder.position() >= m->context) throw std::runtime_error("context full");
        StepResult r;
        if (!m->decoder.step(token, r, nullptr, m->error)) return -1;
        copy_logits(r, logits);
        return r.next;
    });
}

int stbl_prefill(stbl_model *m, const int *ids, int n, float *logits) {
    return checked(m, [&] {
        if (!ids || n < 1 || m->decoder.position() + n > m->context) throw std::runtime_error("bad prefill");
        std::vector<int64_t> tokens(ids, ids + n);
        for (auto id : tokens) if (id < 0 || id >= m->s.vocab) throw std::runtime_error("bad prefill token");
        std::vector<StepResult> rows;
        for (int p = 0; p < n; p += 8)
            if (!m->decoder.forward(tokens.data() + p, std::min(8, n - p), rows, nullptr, m->error)) return -1;
        copy_logits(rows.back(), logits);
        m->decoder.commit();
        return rows.back().next;
    });
}

int stbl_draft(stbl_model *m, int token, int *ids, float *conf) { return predict(m, token, ids, conf, nullptr); }
int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double s, double draft) {
    const VerifyPrice price{a, s, draft};
    return predict(m, token, ids, conf, &price);
}
int stbl_draft_lazy(const stbl_model *m) { return m->lazy; }
void stbl_draft_alt(const stbl_model *m, int *out) {
    for (const auto &p : m->predictions) *out++ = p.alternate;
}
int stbl_rollback(stbl_model *m, int keep) {
    return checked(m, [&] { return m->decoder.rollback(keep, m->error) ? 0 : -1; });
}
int stbl_rollback_path(stbl_model *m, int keep, int leaf, int k, int) {
    return checked(m, [&] {
        if (leaf) throw std::runtime_error("STBL_QW_LEAF is unavailable on Metal");
        return m->decoder.rollback(keep, m->error, size_t(k)) ? 0 : -1;
    });
}

void stbl_reset(stbl_model *m) {
    m->decoder.restart();
    m->predictions.clear();
}
size_t stbl_state_size(stbl_model *m) { return m->decoder.state_size(); }
int64_t stbl_state_save(stbl_model *m, void *dst, size_t cap) {
    try {
        if (!dst || cap < stbl_state_size(m)) throw std::runtime_error("short state buffer");
        const auto bytes = m->decoder.save_state(m->identity);
        std::memcpy(dst, bytes.data(), bytes.size());
        return bytes.size();
    } catch (const std::exception &e) {
        m->error = e.what();
        return -1;
    }
}
int stbl_state_load(stbl_model *m, const void *src, size_t len) {
    return checked(m, [&] {
        if (!src) throw std::runtime_error("missing state");
        const auto *p = static_cast<const uint8_t *>(src);
        m->decoder.load_state(m->identity, std::vector<uint8_t>(p, p + len), m->context);
        m->predictions.clear();
        return 0;
    });
}
void stbl_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = m->lookups[0].hits;
    *misses = m->lookups[0].misses;
}
void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = m->lookups[1].hits;
    *misses = m->lookups[1].misses;
}
int stbl_vocab(const stbl_model *m) { return m->s.vocab; }
int stbl_pos(const stbl_model *m) { return m->decoder.position(); }
const char *stbl_error(const stbl_model *m) { return m->error.c_str(); }
void stbl_close(stbl_model *m) { delete m; }

// These drivers bind the optional device facilities even when disabled.
int stbl_head_screen_mode(const stbl_model *) { return 0; }
int stbl_draft_leaf(const stbl_model *, int *, int *) { return 0; }
int stbl_leaf_stats(const stbl_model *, double *, int) { return 0; }
int stbl_cache_keys(const stbl_model *, uint64_t *, int) { return 0; }
int stbl_cache_free_slots(const stbl_model *) { return 0; }
int stbl_cache_warm(stbl_model *, const uint64_t *, int) { return 0; }
int stbl_timing(const stbl_model *, double *, int) { return 0; }
void stbl_prefetch(const stbl_model *, uint64_t *out) { std::fill_n(out, 4, 0); }
void stbl_lookahead(const stbl_model *, uint64_t *out) { std::fill_n(out, 4, 0); }
