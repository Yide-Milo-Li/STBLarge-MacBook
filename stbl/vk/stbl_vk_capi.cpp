// C API wrapper exporting stbl/stbl.h symbols from stbl/libstbl-vulkan.so.
#include <stddef.h>
#include "stbl.h"
#include "ds_engine.h"

#include <dlfcn.h>
#include <limits.h>
#include <stdlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

struct stbl_model {
    stbl_vk::DsEngine eng;
    std::string err;
    bool draft_lazy = true;
};

namespace {

static void set_err(char *buf, int len, const std::string &msg) {
    if (!buf || len <= 0) return;
    std::snprintf(buf, (size_t)len, "%s", msg.c_str());
}

static std::string resolve_so_dir() {
    Dl_info info{};
    if (!dladdr((const void *)&stbl_open, &info) || !info.dli_fname || !info.dli_fname[0]) {
        throw std::runtime_error("cannot locate libstbl-vulkan.so via dladdr");
    }
    char resolved[PATH_MAX];
    const char *rp = realpath(info.dli_fname, resolved);
    const std::string s = rp ? std::string(rp) : std::string(info.dli_fname);
    const size_t slash = s.rfind('/');
    return (slash == std::string::npos) ? std::string(".") : s.substr(0, slash);
}

static bool env_on(const char *name, bool def_val) {
    const char *v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    return std::strcmp(v, "0") != 0;
}

static double env_double(const char *name, double def_val) {
    const char *v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    return std::atof(v);
}

}  // namespace

extern "C" {

stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen) {
    if (!path || !path[0]) {
        set_err(err, errlen, "stbl_open: empty checkpoint path");
        return nullptr;
    }
    try {
        const std::string so_dir = resolve_so_dir();
        const char *env_spv = std::getenv("STBL_VK_SPV_DIR");
        const char *env_meta = std::getenv("STBL_VK_META_DIR");
        const std::string spv_dir = (env_spv && env_spv[0]) ? std::string(env_spv) : (so_dir + "/vk/build/shaders");
        const std::string meta_dir = (env_meta && env_meta[0]) ? std::string(env_meta) : (so_dir + "/meta");

        const uint32_t ctx_len = (ctx > 0) ? (uint32_t)ctx : 4096u;
        const size_t max_slots = (expert_slots > 0) ? (size_t)expert_slots : 0u;

        // Honor STBL_CACHE_HEADROOM_GIB (default 5.0), STBL_CACHE_RESERVE_GIB, and STBL_CACHE_MAX_GIB.
        const double headroom_gib = std::max(0.0, env_double("STBL_CACHE_HEADROOM_GIB", 5.0)) +
                                    std::max(0.0, env_double("STBL_CACHE_RESERVE_GIB", 0.0));
        const double max_cache_gib = std::max(0.0, env_double("STBL_CACHE_MAX_GIB", 0.0));

        // Match CUDA engine_load.cu: STBL_DSPARK set and not "0" loads the draft head.
        const bool load_dspark = env_on("STBL_DSPARK", false);
        const bool lookahead = env_on("STBL_LOOKAHEAD", false) || env_on("STBL_PREFETCH", false);

        auto m = std::make_unique<stbl_model>();
        m->eng.open(path, spv_dir, meta_dir, ctx_len, headroom_gib, max_slots, load_dspark, max_cache_gib);
        m->eng.set_lookahead(lookahead);
        m->eng.set_sampling(0.0f, 0, 42);

        const bool draft_alt = env_on("STBL_DRAFT_ALT", false);
        m->draft_lazy = env_on("STBL_DRAFT_LAZY", true) && !draft_alt;
        return m.release();
    } catch (const std::exception &e) {
        set_err(err, errlen, e.what());
        return nullptr;
    } catch (...) {
        set_err(err, errlen, "stbl_open: unknown error");
        return nullptr;
    }
}

void stbl_close(stbl_model *m) {
    if (!m) return;
    try {
        m->eng.close();
    } catch (...) {
    }
    delete m;
}

const char *stbl_error(const stbl_model *m) {
    return m ? m->err.c_str() : "";
}

int stbl_vocab(const stbl_model *m) {
    return m ? (int)m->eng.cfg().vocab : 0;
}

int stbl_dim(const stbl_model *m) {
    return m ? (int)m->eng.cfg().dim : 0;
}

int stbl_pos(const stbl_model *m) {
    return m ? m->eng.pos() : 0;
}

void stbl_reset(stbl_model *m) {
    if (!m) return;
    try {
        m->eng.reset_state();
        m->err.clear();
    } catch (const std::exception &e) {
        m->err = e.what();
    }
}

int stbl_step(stbl_model *m, int token, float *logits) {
    if (!m) return -1;
    try {
        int nxt = m->eng.forward_token(token, true, logits);
        m->err.clear();
        return nxt;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    if (!m) return -1;
    if (!tokens || n < 1 || n > stbl_vk::kMaxPos) {
        m->err = "stbl_step_n: invalid tokens or n";
        return -1;
    }
    try {
        m->eng.forward_batch(tokens, n, next, true, true, logits);
        m->err.clear();
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    if (!m) return -1;
    if (!tokens || n < 1) {
        m->err = "stbl_prefill: invalid tokens or n";
        return -1;
    }
    try {
        int nxt = -1;
        for (int i = 0; i < n;) {
            const int cnt = std::min(stbl_vk::kMaxPos, n - i);
            const bool is_last = (i + cnt == n);
            m->eng.forward_batch(tokens + i, cnt, is_last ? &nxt : nullptr,
                                 false, is_last, is_last ? logits : nullptr);
            i += cnt;
        }
        m->eng.clear_undo();
        m->err.clear();
        return nxt;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_rollback(stbl_model *m, int keep) {
    if (!m) return -1;
    try {
        m->eng.draft_finish_round(keep);
        m->eng.rollback(keep);
        m->err.clear();
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_head_screen_mode(const stbl_model * /*m*/) {
    return 0;
}

void stbl_stats(const stbl_model *m, uint64_t *expert_hits, uint64_t *expert_misses) {
    if (!m) return;
    const auto &st = m->eng.stats();
    if (expert_hits) *expert_hits = st.cache_hits;
    if (expert_misses) *expert_misses = st.cache_misses;
}

int stbl_draft(stbl_model *m, int token, int *ids, float *conf) {
    if (!m) return -1;
    try {
        if (!m->eng.has_dspark()) {
            throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
        }
        const int block = m->eng.draft_cfg().block;
        int r = m->eng.ds_draft_round(token, ids, conf, block, nullptr);
        m->err.clear();
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_draft_lazy(const stbl_model *m) {
    return (m && m->eng.has_dspark() && m->draft_lazy) ? 1 : 0;
}

int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double s, double draft_s) {
    if (!m) return -1;
    try {
        if (!m->eng.has_dspark()) {
            throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
        }
        stbl_vk::DraftRuleParams rule{a, s, draft_s};
        int r = m->eng.ds_draft_round(token, ids, conf, 0, &rule);
        m->err.clear();
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_draft_leaf(const stbl_model * /*m*/, int *depth, int *token) {
    if (depth) *depth = 0;
    if (token) *token = -1;
    return 0;
}

int stbl_rollback_path(stbl_model *m, int keep, int /*leaf*/, int /*k*/, int /*miss*/) {
    return stbl_rollback(m, keep);
}

void stbl_draft_alt(const stbl_model *m, int *alt) {
    if (!m || !alt) return;
    m->eng.draft_alt(alt);
}

void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    if (!m) return;
    const auto &st = m->eng.stats();
    if (hits) *hits = st.draft_cache_hits;
    if (misses) *misses = st.draft_cache_misses;
}

int stbl_leaf_stats(const stbl_model * /*m*/, double * /*out*/, int /*n*/) {
    return 0;
}

int stbl_timing(const stbl_model *m, double *sec, int n) {
    // 8 sections: hc/norm, engram, attention, router, expert read, expert compute, shared expert, head
    constexpr int kSections = 8;
    if (m && sec && n > 0) {
        const auto &st = m->eng.stats();
        const double vals[kSections] = {
            0.0,
            st.engram_ms * 1e-3,
            st.attn_ms * 1e-3,
            0.0,
            st.ssd_ms * 1e-3,
            (st.moe_hit_ms + st.moe_miss_ms) * 1e-3,
            0.0,
            st.head_ms * 1e-3,
        };
        const int cnt = std::min(n, kSections);
        for (int i = 0; i < cnt; i++) sec[i] = vals[i];
    }
    return kSections;
}

void stbl_lookahead(const stbl_model * /*m*/, uint64_t *out) {
    if (!out) return;
    for (int i = 0; i < 4; i++) out[i] = 0;
}

void stbl_prefetch(const stbl_model *m, uint64_t *out) {
    if (!out) return;
    if (!m) {
        for (int i = 0; i < 4; i++) out[i] = 0;
        return;
    }
    const auto &st = m->eng.stats();
    out[0] = st.prefetch_submitted;
    out[1] = st.prefetch_hits;
    out[2] = 0;
    out[3] = st.prefetch_cancelled;
}

void stbl_dsguess(const stbl_model *m, uint64_t *out) {
    if (!m || !out) return;
    const size_t cnt = (size_t)m->eng.cfg().layers * 6u;
    std::memset(out, 0, cnt * sizeof(uint64_t));
}

size_t stbl_state_size(stbl_model *m) {
    return m ? m->eng.state_size() : 0u;
}

int64_t stbl_state_save(stbl_model *m, void *dst, size_t cap) {
    if (!m) return -1;
    try {
        const size_t written = m->eng.state_save(dst, cap);
        m->err.clear();
        return (int64_t)written;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_state_load(stbl_model *m, const void *src, size_t len) {
    if (!m) return -1;
    try {
        m->eng.state_load(src, len);
        m->err.clear();
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_cache_keys(const stbl_model *m, uint64_t *keys, int cap) {
    if (!m) return 0;
    return m->eng.cache_keys(keys, cap);
}

int stbl_cache_warm(stbl_model *m, const uint64_t *keys, int n) {
    if (!m) return -1;
    try {
        int loaded = m->eng.cache_warm(keys, n);
        m->err.clear();
        return loaded;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_cache_free_slots(const stbl_model *m) {
    return m ? m->eng.cache_free_slots() : 0;
}

int stbl_dsv_has_vision(const stbl_model * /*m*/) {
    return 0;
}

int stbl_dsv_encode(stbl_model *m, const float * /*patches_f32*/, int /*n_vit_h*/, int /*n_vit_w*/,
                    const int * /*types*/, int /*n_span*/, uint16_t * /*out_bf16*/) {
    if (m) m->err = "vision encoding is not supported by the Linux Vulkan backend";
    return -1;
}

int stbl_dsv_prefill(stbl_model *m, const int *tokens, int n, const uint16_t * /*img_embeds*/,
                     const int * /*img_pos*/, int n_img, float *logits) {
    if (!m) return -1;
    if (n_img == 0) {
        return stbl_prefill(m, tokens, n, logits);
    }
    m->err = "vision prefill is not supported by the Linux Vulkan backend";
    return -1;
}

}  // extern "C"
