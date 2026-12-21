// The C entry points of the engine library on Apple Silicon: the symbols stbl/run.py binds from
// libstbl.so, over the Metal decoder of Qwen4 (models/qwen4_moe/metal/decoder.h). The signatures
// are those of the CUDA engine (core/engine_api.cu), so the Python side runs unchanged.
//
//   stbl_open, stbl_close         the store, the staged weights, the expert cache and the decoder
//   stbl_step, stbl_step_n, stbl_prefill   one position after another; a prompt is not batched
//   stbl_vocab, stbl_error, stbl_stats, stbl_timing, stbl_prefetch, stbl_lookahead
//   stbl_reset, stbl_pos, stbl_state_*, stbl_cache_*, stbl_head_screen_mode
//   stbl_rollback, stbl_rollback_path      accepted only when they keep every position
//   stbl_draft*                   no draft head: the draft calls fail and say so
//
// stbl_open's expert_slots is the capacity of the expert cache (0: kDefaultSlots). At or above
// the model's expert count every expert is loaded before stbl_open returns, and no step reads
// one from the store afterwards; one line on stderr says how long that took.
//
// The checkpoint's stores are read from DIR.f11 and DIR.f11res beside the checkpoint directory.
// The kernel sources are read at open from the directory this library is in (stbl/), or from
// STBL_METAL_ROOT. STBL_METAL_PREFETCH_FILL=1 allows the next layer's
// predicted experts to occupy free cache slots. It can increase I/O.
//
// STBL_DUMP=FILE and STBL_DUMP_ROUTES=FILE write what the CUDA engine writes under those names for
// this model: after every layer of every position the four streams as FP32 (hc x dim), and the
// layer's routed experts as int32 in rank order.

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/compute/dispatcher.h"
#include "stbl.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/decode_weights.h"
#include "models/qwen4_moe/metal/decoder.h"
#include "models/qwen4_moe/metal/f11_policy.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;

// The seconds stbl_timing reports, in the order stbl/run.py names them. A command buffer holds
// a whole layer, so the GPU's work cannot be told apart by part: all of it, with the host's
// encoding, is under kCompute. The parts with no time of their own stay zero.
enum Timing { kNorm = 0, kNgram = 1, kAttention = 2, kRouter = 3, kExpertRead = 4, kCompute = 5, kShared = 6, kHead = 7, kPerPosition = 8, kTimings = 9 };

// Slots of the expert cache when stbl_open is given none: the most the 48 GiB M5 Pro held
// without swapping once the cache had filled (docs/metal/phase4-decode-loop.md).
constexpr int kDefaultSlots = 5120;

}  // namespace

struct stbl_model {
    std::string err;
    // In the order they are made; destroyed last to first.
    std::unique_ptr<Dispatcher> disp;
    std::unique_ptr<weights::WeightStore> store;
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<Qwen4Decoder> decoder;
    int ctx = 0;
    int vocab = 0;
    int last_positions = 0;  // of the last forward
    uint64_t hits = 0, misses = 0;
    double seconds[kTimings] = {};
    FILE *dump = nullptr, *dump_routes = nullptr;

    ~stbl_model() {
        if (dump) fclose(dump);
        if (dump_routes) fclose(dump_routes);
    }
};

namespace {

// The directory of this library: stbl/, which holds the kernel sources at their places.
std::string library_dir() {
    Dl_info info;
    if (!dladdr(reinterpret_cast<const void *>(&library_dir), &info) || !info.dli_fname) return ".";
    const std::string path = info.dli_fname;
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

void open_model(stbl_model *m, const char *path, int ctx, int expert_slots) {
    if (!path || !path[0]) throw std::runtime_error("no checkpoint directory");
    if (ctx < 1) throw std::runtime_error("bad context");
    const char *fill = getenv("STBL_METAL_PREFETCH_FILL");
    if (fill && *fill && strcmp(fill, "0") && strcmp(fill, "1"))
        throw std::runtime_error("STBL_METAL_PREFETCH_FILL must be 0 or 1");
    const bool prefetch_on_fill = fill && !strcmp(fill, "1");
    for (const char *option : {"STBL_QW_LEAF", "STBL_PF_FAST"}) {
        const char *value = getenv(option);
        if (value && *value && strcmp(value, "0")) throw std::runtime_error(std::string(option) + " is unavailable on Metal");
    }
    const char *root_env = getenv("STBL_METAL_ROOT");
    const std::string root = root_env && root_env[0] ? root_env : library_dir();
    const std::string ckpt = path;
    ComputeError err;
    if (!Dispatcher::create(root + "/metal/compute/kernels.metal", "", m->disp, err) ||
        !load_decode_libraries(*m->disp, root + "/metal/compute/kernels_dense.metal", root + "/models/qwen4_moe/metal/kernels_qwen4.metal", err)) {
        throw std::runtime_error("the Metal kernels under " + root + ": " + err.format());
    }

    weights::Error werr;
    DecodeWeights staged;
    bool fixture = false;
#ifdef STBL_DECODE_FIXTURE
    // A host test's small model: the shape of its config.json instead of the pinned one.
    const char *any = getenv("STBL_METAL_ANY_SHAPE");
    fixture = any && any[0] && any[0] != '0';
#endif
    const weights::ExpectedSpec spec = fixture ? weights::qwen4_moe_registry_spec() : weights::qwen4_moe_production_spec();
    if (!weights::WeightStore::open(ckpt, weights::StorePaths{ckpt + ".f11", ckpt + ".f11res"}, spec, m->store, werr)) {
        throw std::runtime_error("the weight store of " + ckpt + ": " + werr.format());
    }
    if (fixture) {
#ifdef STBL_DECODE_FIXTURE
        std::string why;
        CkptMeta meta;
        ModelShape shape;
        StDir files;
        if (!meta.open(ckpt, why) || !files.open(ckpt, why)) throw std::runtime_error(why);
        if (!config_shape(meta, shape, err)) throw std::runtime_error(err.format());
        const StTensor *shard = files.tensor("model.language_model.layers." + std::to_string(shape.ple_layer) +
                                             ".ple.ple_embedding.ngram_embedding.shard_0.weight");
        if (!shard || shard->dims.size() != 2) throw std::runtime_error("unexpected n-gram shard");
        shape.ngram_rows = static_cast<uint32_t>(shard->dims[1]);
        if (!stage_decode_fixture(*m->disp, *m->store, shape, staged, err)) throw std::runtime_error(err.format());
#endif
    } else if (!stage_decode_weights(*m->disp, *m->store, staged, err)) {
        throw std::runtime_error("staging the weights: " + err.format());
    }
    const ModelShape &s = staged.shape;
    m->ctx = ctx;
    m->vocab = static_cast<int>(s.vocab);

    MoeSublayerRequest probe;
    probe.shape.routed.hidden = static_cast<int32_t>(s.hidden), probe.shape.routed.inter = static_cast<int32_t>(s.inter);
    probe.shape.routed.num_experts = s.experts, probe.shape.routed.top_k = s.top_k;
    probe.shape.shared_inter = static_cast<int32_t>(s.shared_inter);
    F11Policy::selected(*m->disp).bind(probe);

    ExpertStreamConfig stream_config;
    stream_config.shape = probe.shape.routed;
    stream_config.prefetch_round = prefetch_on_fill ? s.top_k : 0;
    const uint64_t all = uint64_t{s.experts} * s.qsa.size();
    stream_config.capacity = static_cast<uint32_t>(std::min<uint64_t>(all, expert_slots > 0 ? expert_slots : kDefaultSlots));
    stream_config.sample_store = false;  // the staging has just verified the sample
    std::string why;
    if (!ExpertStream::open(*m->disp, *m->store, stream_config, m->stream, why)) throw std::runtime_error("the expert cache: " + why);
    if (stream_config.capacity == all) {
        LoadAllReport loaded;
        if (!m->stream->load_all(-1, loaded, why)) throw std::runtime_error("loading every expert: " + why);
        fprintf(stderr, "stbl: every expert is resident: %llu slots, %.2f GiB read in %.2f s\n",
                static_cast<unsigned long long>(loaded.slots), static_cast<double>(loaded.read_bytes) / 1073741824.0, loaded.seconds);
    }

    Qwen4DecoderConfig config;
    config.context = static_cast<uint64_t>(ctx);
    config.prefetch_on_fill = prefetch_on_fill;
    config.gate_up_variant = probe.gate_up_variant;
    config.down_variant = probe.down_variant;
    if (!Qwen4Decoder::open(*m->disp, *m->store, *m->stream, std::move(staged), config, m->decoder, why)) {
        throw std::runtime_error("the decoder: " + why);
    }
    const char *dump = getenv("STBL_DUMP");
    if (dump && dump[0] && !(m->dump = fopen(dump, "wb"))) throw std::runtime_error("cannot open STBL_DUMP");
    const char *routes = getenv("STBL_DUMP_ROUTES");
    if (routes && routes[0] && !(m->dump_routes = fopen(routes, "wb"))) throw std::runtime_error("cannot open STBL_DUMP_ROUTES");
}

float bf16_value(uint16_t word) {
    const uint32_t bits = static_cast<uint32_t>(word) << 16;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

// The streams after every layer of the last step, and its routes.
void write_dumps(stbl_model *m) {
    const Qwen4Decoder &d = *m->decoder;
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const size_t layers = s.qsa.size(), all = size_t{s.streams} * s.hidden;
    const uint8_t *work = static_cast<const uint8_t *>(d.work().contents());
    std::vector<float> stream(all);
    for (size_t il = 0; il < layers; ++il) {
        if (m->dump) {
            // A layer's write-back lands in the next layer's streams, the last one's before the mixer.
            const uint16_t *h = reinterpret_cast<const uint16_t *>(work + (il + 1 == layers ? lay.final_h : lay.layers[il + 1].h));
            for (size_t i = 0; i < all; ++i) stream[i] = bf16_value(h[i]);
            if (fwrite(stream.data(), 4, all, m->dump) != all) throw std::runtime_error("short write to STBL_DUMP");
        }
        if (m->dump_routes) {
            int32_t ids[kMaxRoutedExperts];
            for (uint32_t rank = 0; rank < s.top_k; ++rank) ids[rank] = static_cast<int32_t>(d.routes(static_cast<uint32_t>(il)).expert_ids[rank]);
            if (fwrite(ids, 4, s.top_k, m->dump_routes) != s.top_k) throw std::runtime_error("short write to STBL_DUMP_ROUTES");
        }
    }
}

// The output arrays cover the last `rows` positions. A prompt needs only its last prediction.
void forward(stbl_model *m, const int *tokens, int n, int most, float *logits, int rows, int *next) {
    if (!m->decoder) throw std::runtime_error("the model is not open");
    if (n < 1 || n > most) throw std::runtime_error("bad position count");
    if (!tokens) throw std::runtime_error("no tokens");
    if (m->decoder->position() + static_cast<uint64_t>(n) > static_cast<uint64_t>(m->ctx)) throw std::runtime_error("context full");
    for (int j = 0; j < n; ++j) {
        if (tokens[j] < 0 || tokens[j] >= m->vocab) throw std::runtime_error("token out of range");
    }
    Qwen4Decoder::PromptPrefix prefix(*m->decoder);
    for (int j = 0; j < n; ++j) {
        DecodeTokenReport report;
        std::string why;
        int32_t chosen = -1;
        // Only stbl_prefill asks for fewer than n rows. Always compute the
        // final row and the full outputs of stbl_step and stbl_step_n.
        if (n >= 64 && j < n - rows) {
            if (!prefix.step(tokens[j], report, why)) throw std::runtime_error(why);
        } else if (!m->decoder->step(tokens[j], chosen, report, why)) {
            throw std::runtime_error(why);
        }
        m->hits += report.hits + report.prefetch_hits;
        m->misses += report.demand_misses;
        m->seconds[kNgram] += report.row_wait_us * 1e-6;
        m->seconds[kRouter] += (report.select_us + report.lookup_us) * 1e-6;
        m->seconds[kExpertRead] += report.read_wait_us * 1e-6;
        m->seconds[kCompute] += (report.batch_us + report.encode_us) * 1e-6;
        m->seconds[kHead] += report.head_us * 1e-6;
        if (next && j >= n - rows) next[j - (n - rows)] = chosen;
        if (logits && j >= n - rows) {
            float *row = logits + static_cast<size_t>(j - (n - rows)) * m->vocab;
            const uint16_t *words = m->decoder->logits();
            for (int i = 0; i < m->vocab; ++i) row[i] = bf16_value(words[i]);
        }
        if (m->dump || m->dump_routes) write_dumps(m);
    }
    m->last_positions = n;
}

// Runs `call` and turns what it throws into the model's error and -1.
template <class F>
int guarded(stbl_model *m, F call) {
    if (!m) return -1;
    try {
        return call();
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int no_draft(stbl_model *m) {
    if (!m) return -1;
    m->err = "the Metal engine has no draft head: decode without --spec";
    return -1;
}

}  // namespace

extern "C" {

stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen) {
    stbl_model *m = new stbl_model();
    try {
        open_model(m, path, ctx, expert_slots);
        return m;
    } catch (const std::exception &e) {
        if (err && errlen > 0) snprintf(err, static_cast<size_t>(errlen), "%s", e.what());
        fprintf(stderr, "stbl: open failed (%s)\n", e.what());
        delete m;
        return nullptr;
    }
}

void stbl_close(stbl_model *m) { delete m; }

int stbl_step(stbl_model *m, int token, float *logits) {
    return guarded(m, [&] {
        int next = -1;
        forward(m, &token, 1, 1, logits, 1, &next);
        return next;
    });
}

// logits: n rows of vocab values. next: the greedy token after each position.
int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    return guarded(m, [&] {
        forward(m, tokens, n, 1 << 30, logits, n, next);
        return 0;
    });
}

// logits: the last position's. Returns the greedy token after it.
int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    return guarded(m, [&] {
        int next = -1;
        forward(m, tokens, n, 1 << 30, logits, 1, &next);
        return next;
    });
}

// The decoder's state does not go back: a rollback is taken only when it keeps every position of
// the last forward, which is all a greedy decode asks for.
int stbl_rollback(stbl_model *m, int keep) {
    return guarded(m, [&] {
        if (keep != m->last_positions) throw std::runtime_error("the Metal engine cannot drop positions of a forward");
        return 0;
    });
}

int stbl_rollback_path(stbl_model *m, int keep, int leaf, int, int) {
    return guarded(m, [&] {
        if (keep != m->last_positions || leaf) throw std::runtime_error("the Metal engine cannot drop positions of a forward");
        return 0;
    });
}

int stbl_draft(stbl_model *m, int, int *, float *) { return no_draft(m); }
int stbl_draft_auto(stbl_model *m, int, int *, float *, double, double, double) { return no_draft(m); }
int stbl_draft_lazy(const stbl_model *) { return 0; }
int stbl_draft_leaf(const stbl_model *, int *, int *) { return 0; }
void stbl_draft_alt(const stbl_model *, int *) {}
void stbl_draft_stats(const stbl_model *, uint64_t *hits, uint64_t *misses) {
    if (hits) *hits = 0;
    if (misses) *misses = 0;
}
// No leaf state: scripts/bench_suite.py binds this beside stbl_draft_leaf and reads 0 as "none".
int stbl_leaf_stats(const stbl_model *, double *, int) { return 0; }

int stbl_vocab(const stbl_model *m) { return m ? m->vocab : 0; }
int stbl_pos(const stbl_model *m) { return m ? static_cast<int>(m->decoder->position()) : 0; }
int stbl_head_screen_mode(const stbl_model *) { return 0; }

void stbl_reset(stbl_model *m) {
    if (!m) return;
    m->decoder->restart();
    m->last_positions = 0;
}

size_t stbl_state_size(stbl_model *m) {
    if (!m) return 0;
    try {
        return m->decoder->state_size();
    } catch (const std::exception &e) {
        m->err = e.what();
        return 0;
    }
}

int64_t stbl_state_save(stbl_model *m, void *dst, size_t cap) {
    if (!m) return -1;
    try {
        return static_cast<int64_t>(m->decoder->save_state(dst, cap));
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_state_load(stbl_model *m, const void *src, size_t len) {
    return guarded(m, [&] {
        m->decoder->load_state(src, len);
        m->last_positions = 0;
        return 0;
    });
}

int stbl_cache_keys(const stbl_model *m, uint64_t *keys, int cap) {
    if (!m) return 0;
    return static_cast<int>(m->stream->cache().manifest(keys, static_cast<uint32_t>(std::max(0, cap))));
}

int stbl_cache_warm(stbl_model *m, const uint64_t *keys, int n) {
    return guarded(m, [&] { return m->stream->cache().warm(keys, n, m->err); });
}

int stbl_cache_free_slots(const stbl_model *m) { return m ? static_cast<int>(m->stream->cache().free_slots()) : 0; }

const char *stbl_error(const stbl_model *m) { return m ? m->err.c_str() : "null model"; }

void stbl_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    if (hits) *hits = m ? m->hits : 0;
    if (misses) *misses = m ? m->misses : 0;
}

int stbl_timing(const stbl_model *m, double *sec, int n) {
    if (!m) return 0;
    if (sec) {
        for (int i = 0; i < n && i < kTimings; ++i) sec[i] = m->seconds[i];
    }
    return kTimings;
}

// Cumulative counts for the same model, including partial fill rounds.
void stbl_prefetch(const stbl_model *m, uint64_t *out) {
    if (!out) return;
    if (!m || !m->stream) {
        for (int i = 0; i < 4; ++i) out[i] = 0;
        return;
    }
    const auto stats = m->stream->cache().stats();
    out[0] = stats.prefetch_reads;
    out[1] = stats.prefetch_hits - stats.late_prefetch_hits;
    out[2] = stats.late_prefetch_hits;
    out[3] = stats.cancelled_reads;
}

void stbl_lookahead(const stbl_model *m, uint64_t *out) {
    if (!out) return;
    if (!m || !m->stream) {
        for (int i = 0; i < 4; ++i) out[i] = 0;
        return;
    }
    const auto stats = m->stream->cache().stats();
    out[0] = stats.prefetch_reads;
    out[1] = stats.prefetch_hits;
    out[2] = stats.prefetch_hits + stats.missed_guesses;
    out[3] = stats.prefetch_hits;
}

}  // extern "C"
