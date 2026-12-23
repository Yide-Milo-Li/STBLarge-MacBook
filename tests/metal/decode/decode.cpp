// Whole tokens through the Metal decoder (models/qwen4_moe/metal/decoder.h).
//
//   decode KERNELS DENSE QWEN4 --ckpt DIR --ids FILE [options]
//
// KERNELS, DENSE and QWEN4 are kernels.metal, kernels_dense.metal and kernels_qwen4.metal. DIR is
// the checkpoint, with its stores beside it as DIR.f11 and DIR.f11res. FILE holds token IDs, one
// a line: the first --forced of them are fed as they are, later positions take the decoder's
// own prediction. Where FILE holds another implementation's predictions after a prompt
// (--prompt), the decoder's are compared with them and the first difference is reported; that
// comparison is not a failure.
//
//   --mode correct   (default) every --check-every'th position from --check-from on is checked:
//                    each operation of each layer against the ordered host reference computed
//                    from the vectors the device read, under the rules of
//                    docs/metal/numerical-contract.md (dense_checks.h and
//                    tests/metal/compute/sublayer_compare.h). The MoE sublayers run fully traced.
//                    Fails on the first unexplained value. The whole-token host decode
//                    (reference/host_decode.h) runs the same tokens beside it, and the run reports
//                    how many positions gave the same logits and the same prediction: the device's
//                    functions are a few ULP from the host's, so this is a count and not a failure.
//                    Until the two differ, every position is checked and compared vector by
//                    vector, and the first vector that differs is reported with the functions'
//                    distances at that position. --no-host leaves the host decode out.
//   --mode time      no checks and no trace: the wall time of each token and its parts.
//   --forward-profile FILE   new JSONL file for fixed IDs in time mode, serial or --forward
//   --forward N      run blocks of 1..8 positions. In correct mode compare every column with
//                    single steps and the folded state at each block boundary. --no-host
//                    skips the additional host operation checks of those single steps.
//                    With --fault or --stale-binding, feed prompt IDs and name a block start.
//                    Timing requires all input IDs up front to avoid warming the same routes.
//   --rollback none|random
//                    keep every position (default), or replay rejected suffixes at reproducible
//                    random depths, including a complete rejection. Requires --forward.
//   --draft          after --forced prompt positions, print fixed MTP proposals, gaps and
//                    verdicts through --tokens, comparing retained rows with single steps.
//   --tokens N       positions to run (default: every ID of FILE)
//   --forced N       IDs fed as they are (default: all of FILE)
//   --prompt N       the IDs after the first N are another implementation's predictions, which
//                    the decoder's are compared with (default: --forced)
//   --pair gd|scalar the routed experts' kernels (default gd where the device is qualified,
//                    else scalar). A pair that was asked for and is not in effect is refused.
//                    An explicit scalar also keeps the repeated experts of a --forward or --draft
//                    block ungrouped, and those modes then refuse STBL_METAL_F11_COLUMNS=1.
//   --capacity N     slots of the expert cache (default 2048), --readers N (default 8)
//   --slot-crc measured|serial|parallel
//                    how a reader checks a slot's two blocks (default measured: at once only in
//                    the configurations where that was measured, which a comparison of capacities
//                    or readers would mix with its own setting). The open line says which it is.
//   --preload        loads every expert before the first token. The capacity must hold them all,
//                    and the run must then read none on demand. With a read_error, short_read or
//                    flip fault the preload itself must fail at that load and say where
//   --context N      positions the QSA caches are laid out for (default 4096)
//   --passes N       feeds the run's tokens N times, each a new sequence on the cache the pass
//                    before left: the later passes must give the first one's bits and are timed
//                    on their own
//   --window NAME:FROM:TO
//                    reports the first pass's positions FROM up to TO (0: the run's last) on a
//                    line of their own: the token, GPU and slot wait times and what the cache
//                    looked up and read for them. May be given several times, for windows that
//                    overlap too.
//   --digest FILE    writes position, token fed, prediction and a hash of the logits of every
//                    position, for runs that must give the same bits
//   --routes FILE    writes the routes of every position and layer
//   --trace FILE     writes a route trace (metal/cache/route_trace.h, version 2) of the run: the
//                    routes, the next layer's router logits on each layer's MoE input, the token
//                    fed and the token chosen at every position. The first --forced positions are
//                    its prefill records. --workload, --sample and --revision name the run in
//                    its header. The look-ahead projections are part of the run's times.
//   --eos ID[,ID]    tokens that end a reply: the run goes on past them, and reports the first
//                    position that predicted one (a trace's source says so too)
//   --prefetch-fill  use the next layer's projected top_k while a round fits in free slots
//   --oracle FILE    a --routes file of an earlier run of the same IDs: layer L + 1's routes are
//                    hinted to the cache while layer L loads
//   --stale-binding POS:LAYER:COUNT
//                    binds one routed slot of that layer again before the first COUNT commits of
//                    the batch that reads it, at that position. COUNT 1 must end in one rebuilt
//                    batch and the same bits; COUNT 2 must fail the token at its commit.
//   --fault KIND:POS:LAYER[:ARG]
//                    one fault at position POS:
//                      read_error, short_read, flip   in the load of a routed slot of LAYER that
//                                   the cache does not hold (the first such rank of --fault-routes,
//                                   a --routes file of an earlier run): the token must fail at
//                                   its load, with nothing left pinned
//                      stall        that load starts ARG ms late: within --slot-wait the run must
//                                   give the same bits; past it the token must fail, its lease
//                                   released, and the slot must still land
//                      row_error, row_short, row_stall   in the read of the embedding row (LAYER 0)
//                                   or of the first n-gram row (LAYER 1), with --row-wait
//                      early_release  the routed slots of LAYER are released before the batch that
//                                   reads them is committed: refused, and the run goes on
//                      wait         the completion of LAYER's batch is not reported: the slots it
//                                   read are quarantined and the decoder ends
//                      nonfinite    replace a completed head logit with a BF16 NaN
//                      score_nan    corrupt the last column's first score in a split QSA batch
//   --slot-wait MS, --row-wait MS   the decoder's deadlines (defaults 60000 and 30000)
//   --mock           a CPU stand-in of the dispatcher: no qualified pair
//   --any-shape      a small model for the stand-in: the shape of DIR's config.json
//   --write-fixture  writes such a model to DIR (with --any-shape builds only) and exits
//   --write-mtp-fixture  as above, with a wider vocabulary and untied head rows

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

#include "metal/cache/route_trace.h"
#include "metal/compute/benchmark_lock.h"
#include "metal/compute/reference.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/decode_weights.h"
#include "models/qwen4_moe/metal/decoder.h"
#include "models/qwen4_moe/metal/f11_policy.h"
#include "models/qwen4_moe/metal/draft_config.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/qsa_columns.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

#include "dense_checks.h"
#include "forward_profile.h"
#include "sublayer_compare.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace ref = stbl::models::qwen4_moe::metal::reference;
namespace weights = stbl::metal::weights;
namespace fx = stbl::metal::compute::fixtures;
using namespace decode_checks;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static uint64_t profile(Qwen4Decoder &d, ForwardProfile *capture) {
        d.forward_profile_ = capture;
        return d.model_id_;
    }

    // The serial pass and rejected suffixes can leave the exact expected
    // bytes in the cache. Poison only rows this forward must replace.
    static void poison_future(Qwen4Decoder &d, size_t count) {
        const auto &s = d.shape();
        const auto &q = d.layout_.qsa_state;
        const size_t row = size_t{s.kv_heads} * s.head_dim * 2;
        const size_t first = d.position() / s.index_ratio;
        const size_t groups = (d.position() + count) / s.index_ratio - first;
        for (size_t i = 0; i < s.qsa.size(); ++i) {
            if (!s.qsa[i]) continue;
            auto *base = static_cast<uint8_t *>(d.state_.contents()) + d.layout_.state[i];
            for (auto offset : {q.keys, q.values})
                memset(base + offset + d.position() * row, 0x3f, count * row);
            if (groups) memset(base + q.pooled + first * s.index_dim * 2, 0x3f, groups * s.index_dim * 2);
        }
    }

    static void refuse_wrong_lease(Qwen4Decoder &decoder, uint32_t layer) {
        CommandBatch unused;
        ComputeError err;
        if (decoder.encode_routed(layer, unused, err) || err.field != "lease" ||
            err.message.find("no lease of layer") == std::string::npos)
            throw std::runtime_error("encoding without the layer's lease was not refused");
    }

    static void refuse_old_position(Qwen4Decoder &d, uint32_t layer) {
        const auto position = d.lease_position_;
        d.lease_position_ ^= 1;
        CommandBatch unused;
        ComputeError err;
        const bool encoded = d.encode_routed(layer, unused, err);
        d.lease_position_ = position;
        if (encoded || err.field != "lease") throw std::runtime_error("a lease from another position was accepted");
    }

    static void corrupt_head(Qwen4Decoder &decoder, uint32_t count) {
        static_cast<uint16_t *>(decoder.logits_.contents())[size_t{count} * decoder.shape().vocab - 1] = 0x7fc0;
    }

    static void corrupt_score(Qwen4Decoder &d, uint32_t layer, uint32_t count) {
        QsaLayout layout;
        ComputeError error;
        if (!qsa_columns_layout(d.shape(), d.config_.context, layout, error)) throw std::runtime_error(error.format());
        const auto &one = d.layout_.qsa;
        const auto offset = d.layout_.layers[layer].body + layout.scores + (count - 1) * (one.o - one.scores);
        const uint32_t nan = 0x7fc00000;
        memcpy(static_cast<uint8_t *>(d.work_.contents()) + offset, &nan, sizeof nan);
    }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

// Positions [from, to) of the first pass, reported on their own.
struct Window {
    std::string name;
    size_t from = 0, to = 0;
};

struct Args {
    std::vector<Window> windows;
    std::string kernels, dense, qwen4, ckpt, ids, mode = "correct", pair, digest, routes, oracle;
    std::string trace, workload = "unnamed", sample = "unnamed", revision;
    std::vector<int64_t> eos;
    size_t tokens = 0, forced = SIZE_MAX, prompt = SIZE_MAX, check_every = 1, check_from = 0, passes = 1;
    uint32_t capacity = 2048, readers = 8;
    SlotCrc slot_crc = SlotCrc::kMeasured;
    uint64_t context = 4096;
    bool mock = false, any_shape = false, write_fixture = false, host = true, preload = false;
    bool prefetch_fill = false;
    bool draft = false;
    bool wide_fixture = false;
    uint32_t forward = 0;
    std::string rollback;
    std::string forward_profile;
    uint64_t stale_pos = 0;
    uint32_t stale_layer = 0, stale_count = 0;
    std::string fault, fault_routes;
    uint64_t fault_pos = 0, fault_arg = 0;
    uint32_t fault_layer = 0;
    bool fault_has_arg = false;
    int64_t slot_wait = 60000, row_wait = 30000;

    bool slot_fault() const { return fault == "read_error" || fault == "short_read" || fault == "flip" || fault == "stall"; }
    bool row_fault() const { return fault == "row_error" || fault == "row_short" || fault == "row_stall"; }
    // Whether the run goes on past the fault.
    bool fault_survives() const {
        return fault == "early_release" || (fault == "stall" && static_cast<int64_t>(fault_arg) <= slot_wait) ||
               (fault == "row_stall" && static_cast<int64_t>(fault_arg) <= row_wait);
    }
};

const std::string kRoot = "model.language_model.";

std::string layer_name(uint32_t layer) { return kRoot + "layers." + std::to_string(layer) + "."; }

// ---- The checkpoint's words for the reference

struct HostModel {
    ModelShape s;
    ref::WeightSource *source = nullptr;

    const uint16_t *w(const std::string &name, size_t count) const {
        std::string why;
        const uint16_t *p = source->words(name, count, why);
        check(p != nullptr, why);
        return p;
    }
    size_t all() const { return size_t{s.streams} * s.hidden; }

    Site site(const std::string &prefix, bool inject) const {
        Site site;
        site.norm_w = w(prefix + "hc_norm.weight", all());
        site.down_w = w(prefix + "input_mix_weight_down.weight", s.lowrank * all());
        site.up_w = w(prefix + "input_mix_weight_up.weight", all() * s.lowrank);
        if (inject) site.inject_w = w(prefix + "block_inject_weight.weight", s.streams * all());
        return site;
    }
    GdnTensors gdn(uint32_t layer) const {
        const std::string a = layer_name(layer) + "linear_attn.";
        const size_t d = s.hidden, ch = ref::gdn_channels(s), v = size_t{s.value_heads} * s.linear_dim;
        GdnTensors t;
        t.qkv = w(a + "in_proj_qkv.weight", ch * d), t.z = w(a + "in_proj_z.weight", v * d);
        t.a = w(a + "in_proj_a.weight", s.value_heads * d), t.b = w(a + "in_proj_b.weight", s.value_heads * d);
        t.out = w(a + "out_proj.weight", d * v), t.conv = w(a + "conv1d.weight", ch * 4);
        t.a_log = w(a + "A_log", s.value_heads), t.dt_bias = w(a + "dt_bias", s.value_heads), t.norm = w(a + "norm.weight", s.linear_dim);
        return t;
    }
    QsaTensors qsa(uint32_t layer) const {
        const std::string a = layer_name(layer) + "self_attn.";
        const size_t d = s.hidden, hd = s.head_dim, id = s.index_dim;
        QsaTensors t;
        t.q = w(a + "q_proj.weight", 2 * s.heads * hd * d), t.k = w(a + "k_proj.weight", s.kv_heads * hd * d);
        t.v = w(a + "v_proj.weight", s.kv_heads * hd * d), t.o = w(a + "o_proj.weight", d * s.heads * hd);
        t.index_qk = w(a + "indexer.index_qk_proj.weight", (s.index_heads + 1) * id * d);
        t.q_norm = w(a + "q_norm.weight", hd), t.k_norm = w(a + "k_norm.weight", hd);
        t.index_q_norm = w(a + "indexer.q_layernorm.weight", id), t.index_k_norm = w(a + "indexer.k_layernorm.weight", id);
        return t;
    }
    PleTensors ple() const {
        const std::string p = layer_name(s.ple_layer) + "ple.";
        PleTensors t;
        t.key = w(p + "key_proj.weight", all() * s.hidden), t.value = w(p + "value_proj.weight", size_t{s.hidden} * s.hidden);
        t.norm_key = w(p + "norm_key.weight", all()), t.norm_query = w(p + "norm_query.weight", all());
        t.norm_conv = w(p + "norm_conv.weight", all()), t.conv = w(p + "conv1d.weight", all() * 4);
        return t;
    }
};

// ---- What the checks need from before a step

struct Snapshot {
    std::vector<Words> gdn_history;
    std::vector<Floats> gdn_state;
    std::vector<QsaState> qsa;
    Words ple_ring;
};

struct QsaSizes {
    size_t qrow, kvrow, slot;
    explicit QsaSizes(const ModelShape &s)
        : qrow(size_t{s.heads} * s.head_dim), kvrow(size_t{s.kv_heads} * s.head_dim), slot(size_t{s.index_heads + 1} * s.index_dim) {}
};

// The part of a QSA layer's state a step at position `positions` - 1 may have written or read.
QsaState qsa_state(const Qwen4Decoder &d, uint32_t layer, uint64_t positions) {
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const QsaSizes n(s);
    const uint64_t base = lay.state[layer];
    QsaState st;
    st.keys = words(d.state(), base + lay.qsa_state.keys, positions * n.kvrow);
    st.values = words(d.state(), base + lay.qsa_state.values, positions * n.kvrow);
    st.ring = words(d.state(), base + lay.qsa_state.ring, 4 * n.slot);
    st.pooled = words(d.state(), base + lay.qsa_state.pooled, positions / 4 * s.index_dim);
    return st;
}

Snapshot snapshot(const Qwen4Decoder &d) {
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const uint32_t layers = static_cast<uint32_t>(s.qsa.size());
    Snapshot snap;
    snap.gdn_history.resize(layers), snap.gdn_state.resize(layers), snap.qsa.resize(layers);
    for (uint32_t i = 0; i < layers; ++i) {
        if (s.qsa[i]) {
            snap.qsa[i] = qsa_state(d, i, d.position());
        } else {
            snap.gdn_history[i] = words(d.state(), lay.state[i] + lay.gdn_state.history, 3 * size_t{ref::gdn_channels(s)});
            snap.gdn_state[i] = floats(d.state(), lay.state[i] + lay.gdn_state.recurrent,
                                       size_t{s.value_heads} * s.linear_dim * s.linear_dim);
        }
    }
    snap.ple_ring = words(d.state(), lay.ple_ring, size_t{kPleRingRows} * s.streams * s.hidden);
    return snap;
}

// ---- One checked token

struct MoeStats {
    uint64_t flushed_elements = 0;
    uint32_t silu_ulp = 0, sig_ulp = 0, sig_rounds_apart = 0;
};

// What one site left in the work buffer. `out`, `n_next` and `trace_next` are the fused
// write-back's, which is the only form the decoder runs.
SiteResult site_result(const Qwen4Decoder &d, const SiteArea &a, bool inject, uint64_t out, const SiteArea *next) {
    const ModelShape &s = d.shape();
    const HcMixLayout &mix = d.layout().mix;
    const size_t all = size_t{s.streams} * s.hidden;
    const DeviceBuffer &w = d.work();
    SiteResult r;
    r.n = words(w, a.n, all), r.trace = floats(w, a.trace, 8);
    r.down = words(w, a.mix + mix.down, s.lowrank), r.act = words(w, a.mix + mix.act, s.lowrank);
    r.silu = floats(w, a.mix + mix.silu, s.lowrank), r.gate = words(w, a.mix + mix.gate, all);
    r.sig = floats(w, a.mix + mix.sig, all + s.streams), r.x = words(w, a.x, s.hidden);
    if (inject) r.inject = words(w, a.mix + mix.inject, s.streams), r.inj = words(w, a.inj, s.streams);
    if (inject) r.out = r.out_fused = words(w, out, all);
    if (next) {
        r.n_next = r.n_fused = words(w, next->n, all);
        r.trace_next = r.trace_fused = floats(w, next->trace, 8);
    }
    return r;
}

void check_gdn(const Qwen4Decoder &d, const HostModel &m, uint32_t layer, uint64_t pos, const Snapshot &before, Tally &t) {
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const LayerArea &a = lay.layers[layer];
    const GdnLayout &g = lay.gdn;
    const DeviceBuffer &w = d.work();
    const size_t ch = ref::gdn_channels(s), v = size_t{s.value_heads} * s.linear_dim, keys = size_t{s.key_heads} * s.linear_dim;
    GdnResult r;
    r.qkv = words(w, a.body + g.qkv, ch), r.z = words(w, a.body + g.z, v);
    r.a = words(w, a.body + g.a, s.value_heads), r.b = words(w, a.body + g.b, s.value_heads);
    r.conv = words(w, a.body + g.conv, ch), r.silu = floats(w, a.body + g.silu, ch);
    r.q = floats(w, a.body + g.q, keys), r.k = floats(w, a.body + g.k, keys);
    r.inv_norm = floats(w, a.body + g.inv_norm, 2 * s.key_heads);
    r.funcs = floats(w, a.body + g.funcs, size_t{s.value_heads} * kGdnFunctions);
    r.beta = words(w, a.body + g.beta, s.value_heads), r.o = words(w, a.body + g.o, v);
    r.gated = words(w, a.body + g.gated, v), r.inv_rms = floats(w, a.body + g.inv_rms, s.value_heads);
    r.sig = floats(w, a.body + g.sig, v), r.out = words(w, a.att, s.hidden);
    r.history = words(d.state(), lay.state[layer] + lay.gdn_state.history, 3 * ch);
    r.state = floats(d.state(), lay.state[layer] + lay.gdn_state.recurrent, v * s.linear_dim);
    const Words x = words(w, a.attn.x, s.hidden);
    t.add(check_gdn_step(s, m.gdn(layer), x.data(), pos, before.gdn_history[layer], before.gdn_state[layer], r));
}

void check_qsa(const Qwen4Decoder &d, const HostModel &m, uint32_t layer, uint64_t pos, const Snapshot &before, Tally &t) {
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const LayerArea &a = lay.layers[layer];
    const QsaLayout &q = lay.qsa;
    const DeviceBuffer &w = d.work();
    const QsaSizes n(s);
    QsaResult r;
    r.entries = d.qsa_entries(layer);
    r.qraw = words(w, a.body + q.qraw, 2 * n.qrow), r.kraw = words(w, a.body + q.kraw, n.kvrow);
    r.q = words(w, a.body + q.q, n.qrow), r.iq = words(w, a.body + q.iq, size_t{s.index_heads} * s.index_dim);
    r.mean = words(w, a.body + q.mean, s.index_dim);
    r.rope = words(w, a.body + q.rope, s.rotary_dim);
    const Words group_row = words(w, a.body + q.rope + q.rope_stride, s.rotary_dim);
    r.rope.insert(r.rope.end(), group_row.begin(), group_row.end());
    r.inv_rms = floats(w, a.body + q.inv_rms, s.heads + s.kv_heads + s.index_heads + 1);
    r.scores = floats(w, a.body + q.scores, (pos + 1) / 4);
    r.blocks.resize(size_t{r.entries} * kQsaBlockWords);
    if (!r.blocks.empty()) memcpy(r.blocks.data(), static_cast<const uint8_t *>(w.contents()) + a.body + q.blocks, r.blocks.size() * 4);
    r.o = words(w, a.body + q.o, n.qrow), r.out = words(w, a.att, s.hidden);
    r.trace = floats(w, a.body + q.trace, size_t{s.heads} * r.entries * kQsaTraceValues);
    r.sig = floats(w, a.body + q.sig, n.qrow);
    r.closed = floats(w, a.body + q.closed, n.qrow + s.heads);
    r.after = qsa_state(d, layer, pos + 1);
    const Words x = words(w, a.attn.x, s.hidden);
    t.add(check_qsa_step(s, m.qsa(layer), x.data(), pos, before.qsa[layer], r));
}

void check_ple(const Qwen4Decoder &d, const HostModel &m, const std::vector<int64_t> &history, uint64_t pos, const Snapshot &before, Tally &t) {
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const LayerArea &a = lay.layers[s.ple_layer];
    const PleLayout &p = lay.ple;
    const DeviceBuffer &w = d.work();
    const size_t all = size_t{s.streams} * s.hidden, part = s.hidden / kNgramRows;
    const std::string table = layer_name(s.ple_layer) + "ple.ple_embedding.";

    // The rows the reader fetched: the table rows the hash names, and their bytes in the shards.
    std::string why;
    QwNgramHash hash;
    hash.mult = m.source->integers(table + "layer_multipliers", 3, why);
    hash.off = m.source->integers(table + "ngram_heads_offsets", 16, why);
    hash.vsz = m.source->integers(table + "ngram_heads_vocab_sizes", 16, why);
    check(hash.mult && hash.off && hash.vsz, why);
    hash.ngram = 3, hash.heads = 8, hash.eos = s.eos;
    int64_t want_rows[kNgramRows];
    hash.rows(history.data(), static_cast<int64_t>(pos), want_rows);
    const Words rows = words(w, a.rows, s.hidden);
    Words want(s.hidden);
    for (uint32_t i = 0; i < kNgramRows; ++i) {
        ++t.values;
        if (want_rows[i] != d.ngram_rows()[i]) t.fail("n-gram row index", i);
        const uint16_t *shard = m.w(table + "ngram_embedding.shard_" + std::to_string(want_rows[i] / s.ngram_rows) + ".weight",
                                    size_t{s.ngram_rows} * part);
        memcpy(want.data() + i * part, shard + static_cast<size_t>(want_rows[i] % s.ngram_rows) * part, part * 2);
    }
    exact(t, "n-gram rows", rows, want);

    PleResult r;
    r.key = words(w, a.ple + p.key, all), r.value = words(w, a.ple + p.value, s.hidden);
    r.gated = words(w, a.ple + p.gated, all), r.out = words(w, a.ple_out, all);
    r.ring = words(d.state(), lay.ple_ring, size_t{kPleRingRows} * all);
    r.trace = floats(w, a.ple + p.trace, size_t{s.streams} * kPleTraceValues);
    r.conv = floats(w, a.ple + p.conv, all), r.silu = floats(w, a.ple + p.silu, all);
    const Words x = words(w, a.h, all);
    t.add(check_ple_step(s, m.ple(), x.data(), rows.data(), pos, before.ple_ring, r));
}

// The traced MoE sublayer of a layer against its host reference from the checkpoint's words.
void check_moe(const Qwen4Decoder &d, const HostModel &m, uint32_t layer, Tally &t, MoeStats &stats) {
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const LayerArea &a = lay.layers[layer];
    const size_t hidden = s.hidden, inter = s.inter, shared_inter = s.shared_inter;
    const std::string mlp = layer_name(layer) + "mlp.";
    MoeSublayerShape shape;
    shape.routed.hidden = static_cast<int32_t>(hidden), shape.routed.inter = static_cast<int32_t>(inter);
    shape.routed.num_experts = s.experts, shape.routed.top_k = s.top_k, shape.shared_inter = static_cast<int32_t>(shared_inter);

    fx::SublayerImage run;
    run.shape = shape;
    run.layout = lay.moe;
    const uint8_t *scratch = static_cast<const uint8_t *>(d.work().contents()) + a.moe;
    run.scratch.assign(scratch, scratch + lay.moe.total_bytes);
    run.out = words(d.work(), a.moe_out, hidden);
    const float device_sig = fx::traced_sig_f32(run);

    const auto copy = [&](const std::string &name, size_t count, size_t from = 0, size_t total = 0) {
        const uint16_t *p = m.w(name, total ? total : count);
        return Words(p + from, p + from + count);
    };
    const Words router = copy(mlp + "gate.weight", s.experts * hidden);
    fx::SharedExpertWeights shared;
    shared.gate = copy(mlp + "shared_expert.gate_proj.weight", shared_inter * hidden);
    shared.up = copy(mlp + "shared_expert.up_proj.weight", shared_inter * hidden);
    shared.down = copy(mlp + "shared_expert.down_proj.weight", hidden * shared_inter);
    shared.gate_row = copy(mlp + "shared_expert_gate.weight", hidden);
    const RouteSelection &routes = d.routes(layer);
    std::vector<fx::RoutedExpertWeights> experts(s.top_k);
    const size_t gate_up = 2 * inter * hidden, down = hidden * inter;
    for (uint32_t rank = 0; rank < s.top_k; ++rank) {
        const size_t e = routes.expert_ids[rank];
        experts[rank].expert_id = routes.expert_ids[rank];
        experts[rank].gate_up = copy(mlp + "experts.gate_up_proj", gate_up, e * gate_up, s.experts * gate_up);
        experts[rank].down = copy(mlp + "experts.down_proj", down, e * down, s.experts * down);
    }
    const Words x = words(d.work(), a.mlp.x, hidden);

    // The reference routes by its own arithmetic from its own logits. An expert it routes that
    // the device did not is missing from `experts`, and the reference refuses.
    fx::SublayerReference host;
    ++t.values;
    if (!fx::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, host, &device_sig)) {
        t.fail("moe routes of layer " + std::to_string(layer), 0, "the reference routes another expert");
        return;
    }
    for (uint32_t rank = 0; rank < s.top_k; ++rank) {
        ++t.values;
        if (host.routes.expert_ids[rank] != routes.expert_ids[rank] || f32_bits(host.routes.weights[rank]) != f32_bits(routes.weights[rank])) {
            t.fail("moe route of layer " + std::to_string(layer), rank);
        }
    }
    fx::SublayerImage want = fx::reference_image(run, host);
    want.flushed = fx::flushed_tails(shape, host);
    fx::ImageDifference diff;
    fx::ExpStageDistance exp;
    fx::UnderflowFlushes flushes;
    for (const fx::Region &region : fx::sublayer_regions(lay.moe, shape)) t.values += region.values * region.vectors;
    t.values += hidden;
    if (fx::first_image_difference(want, run, {}, {}, diff, &exp, &flushes)) {
        t.fail("moe of layer " + std::to_string(layer), static_cast<size_t>(diff.element), diff.text);
    }
    const uint64_t flushed = flushes.elements_ftz + flushes.elements_ftz_daz;
    t.underflow += flushed, stats.flushed_elements += flushed;
    t.ulp_silu = std::max(t.ulp_silu, exp.silu_max_ulp), t.ulp_sigmoid = std::max(t.ulp_sigmoid, exp.sig_ulp);
    stats.silu_ulp = std::max(stats.silu_ulp, exp.silu_max_ulp), stats.sig_ulp = std::max(stats.sig_ulp, exp.sig_ulp);
    if (exp.sig_rounds_apart) ++t.anchored, ++stats.sig_rounds_apart;
}

// Every operation of the last step, from the vectors the device read.
Tally check_token(const Qwen4Decoder &d, const HostModel &m, const Snapshot &before, const std::vector<int64_t> &history, int32_t next,
                  MoeStats &moe) {
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const DeviceBuffer &w = d.work();
    const uint64_t pos = history.size() - 1;
    const uint32_t layers = static_cast<uint32_t>(s.qsa.size());
    const size_t all = size_t{s.streams} * s.hidden;
    Tally t;

    // The embedding row in each of the four streams.
    const uint16_t *row = m.w(kRoot + "embed_tokens.weight", size_t{s.vocab} * s.hidden) + static_cast<size_t>(history.back()) * s.hidden;
    Words embedded;
    for (uint32_t st = 0; st < s.streams; ++st) embedded.insert(embedded.end(), row, row + s.hidden);
    exact(t, "embedding", words(w, lay.layers[0].h, all), embedded);

    const Site mixer = m.site(kRoot + "hyper_connection_mixer.", false);
    for (uint32_t i = 0; i < layers; ++i) {
        const LayerArea &a = lay.layers[i];
        const bool ple = i == s.ple_layer, last = i + 1 == layers;
        const std::string base = layer_name(i);
        if (ple) check_ple(d, m, history, pos, before, t);
        const Words h = words(w, ple ? a.ple_out : a.h, all), att = words(w, a.att, s.hidden);
        const Words res = words(w, a.res, all), moe_out = words(w, a.moe_out, s.hidden);

        Site attn = m.site(base + "attn_hyper_connection.", true), mlp = m.site(base + "mlp_hyper_connection.", true);
        attn.order = i == 0 || ple ? ref::NormOrder::kColumns : ref::NormOrder::kPacks;
        attn.h = h.data(), attn.o = att.data(), attn.next_norm_w = mlp.norm_w;
        t.add(check_site(s, attn, site_result(d, a.attn, true, a.res, &a.mlp)));
        if (s.qsa[i]) check_qsa(d, m, i, pos, before, t);
        else check_gdn(d, m, i, pos, before, t);

        // The MoE's write-back lands in the next layer's streams and carries that layer's norm,
        // except before the n-gram layer.
        mlp.order = ref::NormOrder::kPacks;
        mlp.h = res.data(), mlp.o = moe_out.data();
        const SiteArea *next = last ? &lay.final_site : i + 1 == s.ple_layer ? nullptr : &lay.layers[i + 1].attn;
        const Site after = last ? mixer : next ? m.site(layer_name(i + 1) + "attn_hyper_connection.", true) : Site{};
        mlp.next_norm_w = next ? after.norm_w : nullptr;
        t.add(check_site(s, mlp, site_result(d, a.mlp, true, last ? lay.final_h : lay.layers[i + 1].h, next)));
        check_moe(d, m, i, t, moe);
    }

    const Words final_h = words(w, lay.final_h, all);
    Site head = mixer;
    head.order = ref::NormOrder::kPacks;
    head.h = final_h.data();
    const SiteResult final_site = site_result(d, lay.final_site, false, 0, nullptr);
    t.add(check_site(s, head, final_site));
    Words logits(s.vocab);
    ref::gemv_rounded(m.w("lm_head.weight", size_t{s.vocab} * s.hidden), s.vocab, s.hidden, final_site.x.data(), logits.data(), 0);
    exact(t, "logits", Words(d.logits(), d.logits() + s.vocab), logits);
    ++t.values;
    if (ref::greedy_token(d.logits(), s.vocab) != next) t.fail("first largest logit", static_cast<size_t>(next));
    return t;
}

// ---- The first vector that differs from the host decode's

// Every BF16 and integer vector of one host step, by layer and name.
struct HostStages : ref::StageSink {
    std::map<std::pair<int, std::string>, Words> words;
    std::map<std::pair<int, std::string>, std::vector<int32_t>> ints;
    void stage(int64_t, int layer, const char *name, ref::StageType type, const void *data, size_t count) override {
        if (type == ref::StageType::kBf16) {
            words[{layer, name}].assign(static_cast<const uint16_t *>(data), static_cast<const uint16_t *>(data) + count);
        } else if (type == ref::StageType::kI32) {
            ints[{layer, name}].assign(static_cast<const int32_t *>(data), static_cast<const int32_t *>(data) + count);
        }
    }
};

// The first vector of the last step, in the order a token computes them, that is not the host
// decode's: its layer, its name in the host decode and how many of its words differ. Empty when
// every compared vector is the same.
std::string first_divergence(const Qwen4Decoder &d, const HostStages &host) {
    const ModelShape &s = d.shape();
    const DecodeLayout &lay = d.layout();
    const DeviceBuffer &w = d.work();
    const uint32_t layers = static_cast<uint32_t>(s.qsa.size());
    const size_t all = size_t{s.streams} * s.hidden, hidden = s.hidden;
    std::string found;
    const auto same = [&](int layer, const std::string &name, uint64_t offset, size_t count) {
        if (!found.empty()) return;
        const auto it = host.words.find({layer, name});
        check(it != host.words.end() && it->second.size() == count, "the host decode has no vector " + name);
        const Words got = words(w, offset, count);
        size_t differing = 0;
        for (size_t i = 0; i < count; ++i) differing += got[i] != it->second[i];
        if (differing) {
            found = "layer " + std::to_string(layer) + " stage " + name + " words " + std::to_string(differing) + " of " + std::to_string(count);
        }
    };
    const auto site = [&](int layer, const std::string &name, const SiteArea &a, bool inject) {
        same(layer, name + "_norm", a.n, all);
        same(layer, name + "_down", a.mix + lay.mix.down, s.lowrank);
        if (inject) same(layer, name + "_inject", a.mix + lay.mix.inject, s.streams);
        same(layer, name + "_act", a.mix + lay.mix.act, s.lowrank);
        same(layer, name + "_gate", a.mix + lay.mix.gate, all);
        same(layer, name + "_x", a.x, hidden);
        if (inject) same(layer, name + "_inj", a.inj, s.streams);
    };
    const QsaSizes n(s);
    const size_t ch = ref::gdn_channels(s), v = size_t{s.value_heads} * s.linear_dim;
    for (uint32_t i = 0; i < layers; ++i) {
        const LayerArea &a = lay.layers[i];
        const int layer = static_cast<int>(i);
        if (i == s.ple_layer) {
            same(layer, "ple_e", a.rows, hidden);
            same(layer, "ple_key", a.ple + lay.ple.key, all);
            same(layer, "ple_value", a.ple + lay.ple.value, hidden);
            same(layer, "ple_stream", a.ple_out, all);
        }
        site(layer, "attn", a.attn, true);
        if (s.qsa[i]) {
            same(layer, "qsa_qraw", a.body + lay.qsa.qraw, 2 * n.qrow);
            same(layer, "qsa_kraw", a.body + lay.qsa.kraw, n.kvrow);
            same(layer, "qsa_q", a.body + lay.qsa.q, n.qrow);
            same(layer, "qsa_iq", a.body + lay.qsa.iq, size_t{s.index_heads} * s.index_dim);
            same(layer, "qsa_o", a.body + lay.qsa.o, n.qrow);
        } else {
            same(layer, "gdn_qkv", a.body + lay.gdn.qkv, ch);
            same(layer, "gdn_z", a.body + lay.gdn.z, v);
            same(layer, "gdn_conv", a.body + lay.gdn.conv, ch);
            same(layer, "gdn_o", a.body + lay.gdn.o, v);
            same(layer, "gdn_gated", a.body + lay.gdn.gated, v);
        }
        same(layer, "attn_out", a.att, hidden);
        same(layer, "attn_stream", a.res, all);
        site(layer, "mlp", a.mlp, true);
        same(layer, "router_logits", a.moe + lay.moe.logits_bf16, s.experts);
        if (found.empty()) {
            const auto it = host.ints.find({layer, "routes"});
            check(it != host.ints.end() && it->second.size() == s.top_k, "the host decode has no routes");
            for (uint32_t rank = 0; rank < s.top_k && found.empty(); ++rank) {
                if (static_cast<uint32_t>(it->second[rank]) != d.routes(i).expert_ids[rank]) found = "layer " + std::to_string(layer) + " routes";
            }
        }
        same(layer, "shared_gate_up", a.moe + lay.moe.shared_gate_up_bf16, 2 * size_t{s.shared_inter});
        same(layer, "shared_mid", a.moe + lay.moe.shared_mid_bf16, s.shared_inter);
        same(layer, "shared_down", a.moe + lay.moe.shared_down_bf16, hidden);
        same(layer, "routed", a.moe + lay.moe.routed_sum_bf16, hidden);
        same(layer, "moe_out", a.moe_out, hidden);
        same(layer, "stream", i + 1 == layers ? lay.final_h : lay.layers[i + 1].h, all);
    }
    site(static_cast<int>(layers), "final", lay.final_site, false);
    if (found.empty()) {
        const auto it = host.words.find({static_cast<int>(layers), "logits"});
        check(it != host.words.end() && it->second.size() == s.vocab, "the host decode has no logits");
        size_t differing = 0;
        for (uint32_t i = 0; i < s.vocab; ++i) differing += d.logits()[i] != it->second[i];
        if (differing) found = "layer " + std::to_string(layers) + " stage logits words " + std::to_string(differing) + " of " + std::to_string(s.vocab);
    }
    return found;
}

// ---- A small model for the CPU stand-in

#ifdef STBL_DECODE_FIXTURE
ModelShape fixture_shape() {
    ModelShape s;
    s.hidden = 2048, s.vocab = 128, s.experts = 32, s.top_k = 4, s.inter = 512, s.shared_inter = 512;
    s.streams = 4, s.lowrank = 32, s.key_heads = 2, s.value_heads = 4, s.linear_dim = 32;
    s.heads = 4, s.kv_heads = 2, s.head_dim = 32, s.rotary_dim = 16;
    s.index_heads = 2, s.index_dim = 32, s.index_budget = 8, s.index_ratio = 4;
    s.ple_layer = 1, s.ngram_parts = 2, s.ngram_rows = 64, s.eos = 3, s.eps = 1e-6f, s.rope_theta = 1e7f;
    s.qsa = {false, false, true, false};
    return s;
}

// The fixture as a checkpoint directory the converters take: one shard, its index and a
// config.json config_shape reads back. Seed MTP by its own names so routing
// into the main group's layer zero by mistake changes the result.
void write_fixture(const std::string &dir, bool wide) {
    ModelShape s = fixture_shape();
    if (wide) {
        s.vocab = 4096;
        s.eos = 4000;
    }
    struct Entry {
        std::string name, dtype, shape;
        uint64_t bytes;
        float scale;
    };
    std::vector<Entry> entries;
    const auto ends = [](const std::string &name, const char *tail) {
        const size_t n = strlen(tail);
        return name.size() >= n && !name.compare(name.size() - n, n, tail);
    };
    auto tensors = decode_tensors(s);
    const auto draft = mtp_tensors(s);
    tensors.insert(tensors.end(), draft.begin(), draft.end());
    for (const DecodeTensor &t : tensors) {
        Entry e;
        e.name = t.name;
        e.dtype = t.kind == WeightKind::kHash ? "I64" : "BF16";
        e.bytes = t.kind == WeightKind::kHash ? 8 : 2;
        for (size_t i = 0; i < t.shape.size(); ++i) {
            e.shape += (i ? "," : "") + std::to_string(t.shape[i]);
            e.bytes *= t.shape[i];
        }
        // Projections keep the output of a unit input near one whatever their width.
        e.scale = 0.08f * std::sqrt(256.0f / static_cast<float>(std::max<uint32_t>(t.shape.back(), 256)));
        if (ends(t.name, "norm.weight") || ends(t.name, "norm_key.weight") || ends(t.name, "norm_query.weight") ||
            ends(t.name, "norm_conv.weight") || ends(t.name, "layernorm.weight")) {
            e.scale = 0.25f;
        } else if (ends(t.name, "conv1d.weight") || ends(t.name, "A_log")) {
            e.scale = 0.5f;
        } else if (ends(t.name, "dt_bias") || t.kind == WeightKind::kEmbedding || t.kind == WeightKind::kNgram) {
            e.scale = 1.0f;
        }
        entries.push_back(e);
    }
    std::ostringstream header, index;
    header << "{";
    index << "{\"weight_map\": {";
    uint64_t at = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const Entry &e = entries[i];
        header << (i ? "," : "") << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[" << e.shape << "],\"data_offsets\":["
               << at << "," << at + e.bytes << "]}";
        index << (i ? "," : "") << "\"" << e.name << "\": \"model.safetensors\"";
        at += e.bytes;
    }
    header << "}";
    index << "}}";
    std::string h = header.str();
    while ((8 + h.size()) % 8 != 0) h += ' ';
    const uint64_t hlen = h.size();
    std::ofstream shard(dir + "/model.safetensors", std::ios::binary);
    shard.write(reinterpret_cast<const char *>(&hlen), 8);
    shard << h;
    const int64_t mult[3] = {0x5851f42d4c957f2dLL, -0x14057b7ef767814fLL, 0x2545f4914f6cdd1dLL};
    for (const Entry &e : entries) {
        if (e.dtype == "I64") {
            std::vector<int64_t> v;
            for (int i = 0; i < 16; ++i) v.push_back(ends(e.name, "ngram_heads_offsets") ? i * 8 : 7);
            if (ends(e.name, "layer_multipliers")) v.assign(mult, mult + 3);
            shard.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(e.bytes));
            continue;
        }
        Words words = make_dense_bf16_vec(e.bytes / 2, std::hash<std::string>{}(e.name), e.scale);
        if (!wide && e.name == "lm_head.weight") {
            // Every odd row repeats the row before it: the largest logit is always tied, and the
            // prediction has to be the first of the two.
            for (uint32_t row = 1; row < s.vocab; row += 2) {
                std::copy_n(words.begin() + size_t{row - 1} * s.hidden, s.hidden, words.begin() + size_t{row} * s.hidden);
            }
        }
        shard.write(reinterpret_cast<const char *>(words.data()), static_cast<std::streamsize>(e.bytes));
    }
    check(shard.good(), "cannot write " + dir + "/model.safetensors");
    std::ofstream(dir + "/model.safetensors.index.json") << index.str();
    std::ostringstream config;
    config << "{\"model_type\": \"qwen4_moe\", \"architectures\": [\"Qwen4MoeForConditionalGeneration\"], \"text_config\": {"
           << "\"hidden_size\": " << s.hidden << ", \"vocab_size\": " << s.vocab << ", \"num_hidden_layers\": " << s.qsa.size()
           << ", \"mtp_num_hidden_layers\": 1, \"num_experts\": " << s.experts << ", \"num_experts_per_tok\": " << s.top_k
           << ", \"moe_intermediate_size\": " << s.inter << ", \"shared_expert_intermediate_size\": " << s.shared_inter
           << ", \"hc_count\": 4, \"hc_lowrank\": " << s.lowrank << ", \"linear_num_key_heads\": " << s.key_heads
           << ", \"linear_num_value_heads\": " << s.value_heads << ", \"linear_key_head_dim\": " << s.linear_dim
           << ", \"linear_value_head_dim\": " << s.linear_dim << ", \"linear_conv_kernel_dim\": 4, \"num_attention_heads\": " << s.heads
           << ", \"num_key_value_heads\": " << s.kv_heads << ", \"head_dim\": " << s.head_dim << ", \"indexer_n_heads\": " << s.index_heads
           << ", \"indexer_head_dim\": " << s.index_dim << ", \"indexer_budget\": " << s.index_budget
           << ", \"indexer_compress_ratio\": 4, \"indexer_kv_heads\": 1, \"output_gate_type\": \"sigmoid\", \"ple_conv_kernel_size\": 4"
           << ", \"ple_embed_dim\": " << s.hidden << ", \"ngram_size\": 3, \"heads_per_ngram\": 8, \"split_ngram_parts\": " << s.ngram_parts
           << ", \"eos_token_id\": " << s.eos << ", \"rms_norm_eps\": 0.000001, \"ple_layer_ids\": [" << s.ple_layer + 1
           << "], \"layer_types\": [";
    for (size_t i = 0; i < s.qsa.size(); ++i) config << (i ? ", " : "") << (s.qsa[i] ? "\"full_attention\"" : "\"linear_attention\"");
    config << "], \"rope_parameters\": {\"partial_rotary_factor\": " << double(s.rotary_dim) / s.head_dim << ", \"rope_theta\": 10000000}}}";
    std::ofstream(dir + "/config.json") << config.str();
    // Tokens that repeat, hold the segment token and run past the indexer's budget.
    std::ofstream ids(dir + "/ids.txt");
    for (uint32_t i = 0; i < 40; ++i) ids << (i % 9 == 4 ? s.eos : (i * 37 + (i / 7) * 11) % s.vocab) << "\n";
    std::cout << "wrote " << entries.size() << " tensors, " << at << " bytes\n";
}
#endif

// ---- The run

uint64_t fnv1a(const void *data, size_t bytes, uint64_t h = 0xcbf29ce484222325ull) {
    for (size_t i = 0; i < bytes; ++i) h = (h ^ static_cast<const uint8_t *>(data)[i]) * 0x100000001b3ull;
    return h;
}

struct Series {
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    double at(double q) const {
        if (v.empty()) return 0.0;
        std::vector<double> s = v;
        std::sort(s.begin(), s.end());
        return s[std::min(s.size() - 1, static_cast<size_t>(q * static_cast<double>(s.size())))];
    }
    double mean() const {
        double sum = 0.0;
        for (double x : v) sum += x;
        return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
    }
};

// What one position of the first pass cost, and the cache's counters after it.
struct PositionCost {
    double wall_us, gpu_us, read_wait_us;
    uint32_t hits, prefetch_hits, misses, late_hits, stalled_layers;
    stbl::metal::cache::CacheStats cache;
};

// One line for the positions of a window. `before` holds the cache's counters at the run's start.
void print_window(const Window &w, size_t to, const std::vector<PositionCost> &costs, const stbl::metal::cache::CacheStats &before) {
    Series wall, gpu, wait;
    uint64_t hits = 0, prefetch_hits = 0, misses = 0, late = 0, stalled = 0;
    for (size_t pos = w.from; pos < to; ++pos) {
        const PositionCost &c = costs[pos];
        wall.add(c.wall_us), gpu.add(c.gpu_us), wait.add(c.read_wait_us);
        hits += c.hits, prefetch_hits += c.prefetch_hits, misses += c.misses, late += c.late_hits, stalled += c.stalled_layers;
    }
    const stbl::metal::cache::CacheStats &a = w.from ? costs[w.from - 1].cache : before, &b = costs[to - 1].cache;
    std::cout << "decode window " << w.name << " positions " << w.from << " " << to << " wall us median " << wall.at(0.5) << " mean "
              << wall.mean() << " p95 " << wall.at(0.95) << " p99 " << wall.at(0.99) << " gpu us median " << gpu.at(0.5) << " mean "
              << gpu.mean() << " read_wait us median " << wait.at(0.5) << " mean " << wait.mean() << " p95 " << wait.at(0.95) << " p99 "
              << wait.at(0.99) << " lookups " << hits + prefetch_hits + misses << " hits " << hits << " prefetch_hits " << prefetch_hits
              << " misses " << misses << " late_hits " << late << " stalled_layers " << stalled << " read_bytes "
              << b.read_bytes - a.read_bytes << " prefetch_reads " << b.prefetch_reads - a.prefetch_reads << " wasted_prefetches "
              << b.wasted_prefetches - a.wasted_prefetches << " cancelled_reads " << b.cancelled_reads - a.cancelled_reads << "\n";
}

// One submission of the run.
struct Batch {
    uint32_t layer;
    uint8_t part;
    float gpu_us, encode_us;
    double done_ms;  // since the run's first token
};

// The submissions that took much longer than their layer's usually do, in GPU time ("gpu") or in
// host encoding ("encode"): how many, what they cost beyond the median, and how far apart they
// are in submissions and in time. A cause on a clock shows as an even gap in milliseconds, one
// tied to the work as an even gap in submissions.
void long_batches(const std::vector<Batch> &batches, size_t layers, const std::string &what) {
    const bool gpu = what == "gpu";
    const auto value = [&](const Batch &b) { return gpu ? b.gpu_us : b.encode_us; };
    // Split QSA front/back batches have very different costs, so bucket by (layer, part).
    std::vector<Series> by_layer((layers + 1) * 3);
    for (const Batch &b : batches) by_layer[size_t{b.layer} * 3 + b.part].add(value(b));
    std::vector<double> median((layers + 1) * 3);
    for (size_t i = 0; i < by_layer.size(); ++i) median[i] = by_layer[i].at(0.5);
    const double least_excess_us = gpu ? 500.0 : 200.0;
    size_t count = 0, last = SIZE_MAX;
    double extra_us = 0.0, total_us = 0.0;
    Series gap_batches, gap_ms;
    for (size_t i = 0; i < batches.size(); ++i) {
        const double v = value(batches[i]), usual = median[size_t{batches[i].layer} * 3 + batches[i].part];
        total_us += v;
        if (v <= 2.0 * usual || v - usual <= least_excess_us) continue;
        ++count, extra_us += v - usual;
        if (last != SIZE_MAX) gap_batches.add(static_cast<double>(i - last)), gap_ms.add(batches[i].done_ms - batches[last].done_ms);
        last = i;
    }
    std::cout << "decode long " << what << " batches " << count << " of " << batches.size() << " extra_ms " << extra_us / 1e3 << " share "
              << (total_us > 0.0 ? extra_us / total_us : 0.0) << " gap_submissions median " << gap_batches.at(0.5) << " min " << gap_batches.at(0.0)
              << " max " << gap_batches.at(1.0) << " gap_ms median " << gap_ms.at(0.5) << " min " << gap_ms.at(0.0) << " max " << gap_ms.at(1.0)
              << "\n";
}

struct ForwardBlock {
    size_t pos;
    uint32_t count, keep;
};

std::vector<ForwardBlock> forward_blocks(size_t tokens, uint32_t width, bool rollback) {
    std::mt19937 rng(1234);
    std::vector<ForwardBlock> blocks;
    for (size_t pos = 0; pos < tokens;) {
        const auto count = static_cast<uint32_t>(std::min<size_t>(width, tokens - pos));
        uint32_t keep = count;
        // Cover a full rejection and a partial one even with just one block
        // of IDs. Every attempt after the first must advance the sequence.
        if (rollback) {
            const uint32_t limit = pos == 0 && count > 1 ? count - 1 : count;
            keep = blocks.empty() ? 0 : 1 + rng() % limit;
        }
        blocks.push_back({pos, count, keep});
        pos += keep;
    }
    return blocks;
}

// Count from the ranked rows independently of the grouping used to acquire the lease.
size_t route_count(const Qwen4Decoder &d, uint32_t layer, uint32_t count) {
    std::set<uint32_t> ids;
    for (uint32_t j = 0; j < count; ++j) {
        const auto &row = d.routes(layer, j);
        check(row.top_k == d.shape().top_k, "wrong number of routes in a forward column");
        ids.insert(row.expert_ids, row.expert_ids + row.top_k);
    }
    return ids.size();
}

void check_forward_report(const Qwen4Decoder &d, const ForwardBlock &b, const DecodeTokenReport &report) {
    const auto &s = d.shape();
    size_t lookups = 0, submissions = 0;
    const std::string where = " at position " + std::to_string(b.pos);
    const auto submitted = [&](uint32_t layer, uint8_t part) {
        check(submissions < report.batch_times.size() && report.batch_times[submissions].layer == layer &&
              report.batch_times[submissions].part == part, "forward submission order differs" + where);
        ++submissions;
    };
    for (uint32_t i = 0; i < s.qsa.size(); ++i) {
        lookups += route_count(d, i, b.count);
        if (s.qsa[i]) for (uint32_t j = 0; j < b.count; ++j) {
            const auto entries = d.qsa_entries(i, j);
            check(entries && entries <= (b.pos + j) / kQsaKeyBlock + 1, "invalid QSA column entries" + where);
        }
        const bool split = s.qsa[i] && qsa_selects(s, b.pos + b.count - 1) && !d.parallel_qsa(i, b.pos, b.count);
        submitted(i, split ? 1 : 0);
        if (split) submitted(i, 2);
    }
    submitted(static_cast<uint32_t>(s.qsa.size()), 0);  // the head reads the last layer's lease
    check(report.position == b.pos && d.position() == b.pos + b.count, "forward position differs" + where);
    check(report.batches == submissions && report.batch_times.size() == submissions, "forward submission count differs" + where);
    check(report.hits + report.prefetch_hits + report.demand_misses == lookups, "forward route union differs" + where);
}

// Reuse one decoder for both passes. Keep full BF16 logits and hash the
// layer vectors and live state. Replayed columns get checked on every visit.
struct ForwardChecks {
    struct Layer {
        uint64_t ple, attention, residual, routes, moe, output;
    };
    struct Row {
        int32_t prediction = -1;
        Words logits;
        std::vector<Layer> layers;
    };
    struct State {
        std::vector<uint64_t> layers;
        uint64_t ple = 0;
    };
    std::vector<Row> rows;
    std::map<size_t, State> states;

    explicit ForwardChecks(size_t tokens) : rows(tokens) {}

    void column(const Qwen4Decoder &d, size_t pos, uint32_t col, int32_t next) {
        Row &row = rows[pos];
        const auto &s = d.shape();
        const auto &lay = d.layout();
        const auto *work = static_cast<const uint8_t *>(d.work().contents());
        const size_t streams = size_t{s.streams} * s.hidden;
        const auto hash = [&](uint64_t offset, size_t words) {
            return fnv1a(work + offset + col * words * 2, words * 2);
        };
        const bool first = row.layers.empty();
        const std::string where = " differs at position " + std::to_string(pos);
        if (first) row.layers.resize(lay.layers.size());
        for (uint32_t i = 0; i < lay.layers.size(); ++i) {
            const LayerArea &a = lay.layers[i];
            const uint64_t out = i + 1 == lay.layers.size() ? lay.final_h : lay.layers[i + 1].h;
            const Layer got{i == s.ple_layer ? hash(a.ple_out, streams) : 0, hash(a.att, s.hidden), hash(a.res, streams),
                            fnv1a(d.routes(i, col).expert_ids, s.top_k * sizeof(uint32_t)), hash(a.moe_out, s.hidden), hash(out, streams)};
            if (first) {
                row.layers[i] = got;
                continue;
            }
            const Layer &want = row.layers[i];
            const std::string at = where + " layer " + std::to_string(i);
            check(got.ple == want.ple, "forward PLE output" + at);
            check(got.attention == want.attention, "forward attention output" + at);
            check(got.residual == want.residual, "forward attention streams" + at);
            check(got.routes == want.routes, "forward routes" + at);
            check(got.moe == want.moe, "forward MoE output" + at);
            check(got.output == want.output, "forward layer output" + at);
        }
        const auto *logits = d.logits() + size_t{col} * s.vocab;
        if (first) {
            row.prediction = next;
            row.logits.assign(logits, logits + s.vocab);
        } else {
            check(next == row.prediction, "forward prediction" + where);
            check(std::equal(row.logits.begin(), row.logits.end(), logits), "forward BF16 logits" + where);
        }
    }

    void folded(const Qwen4Decoder &d, size_t pos, size_t pending = 0) {
        check(d.position() == pos + pending, "forward folded position differs at position " + std::to_string(pos));
        const auto &s = d.shape();
        const auto &lay = d.layout();
        const auto *state = static_cast<const uint8_t *>(d.state().contents());
        const QsaSizes n(s);
        const auto &q = lay.qsa_state;
        State &saved = states[pos];
        const bool first = saved.layers.empty();
        const std::string where = " state differs at position " + std::to_string(pos) + " layer ";
        for (uint32_t i = 0; i < lay.layers.size(); ++i) {
            const auto *base = state + lay.state[i];
            uint64_t h;
            if (s.qsa[i]) {
                // Dropped K/V and pooled rows remain allocated. Only the current
                // incomplete group's index projections survive in a session.
                const size_t kv = pos * n.kvrow * 2;
                h = fnv1a(base + q.keys, kv);
                h = fnv1a(base + q.values, kv, h);
                h = fnv1a(base + q.ring, (pos % s.index_ratio) * n.slot * 2, h);
                h = fnv1a(base + q.pooled, (pos / s.index_ratio) * s.index_dim * 2, h);
            } else {
                h = fnv1a(base, lay.gdn_state.total_bytes);
            }
            if (first) saved.layers.push_back(h);
            else check(h == saved.layers[i], (s.qsa[i] ? "forward QSA" : "forward GDN") + where + std::to_string(i));
        }
        const auto ple = fnv1a(state + lay.ple_ring, ple_ring_bytes(s));
        if (first) saved.ple = ple;
        else check(ple == saved.ple, "forward PLE" + where + std::to_string(s.ple_layer));
    }
};

// Generate the continuation with the qualified step kernels.
// Advance only by the retained prefix so each boundary has a serial state.
void serial_steps(Qwen4Decoder &d, const std::vector<ForwardBlock> &blocks, std::vector<int64_t> &input, size_t forced,
                  ForwardChecks &checks, const Args &args, const HostModel &model) {
    const bool correct = args.mode == "correct";
    int32_t next = -1;
    std::string why;
    MoeStats moe;
    for (const auto &b : blocks) {
        for (size_t pos = b.pos; pos < b.pos + b.keep; ++pos) {
            if (pos >= forced) input[pos] = next;
            const bool host = correct && args.host && pos >= args.check_from && (pos - args.check_from) % args.check_every == 0;
            Snapshot before;
            if (host) {
                before = snapshot(d);
                auto *work = static_cast<uint8_t *>(d.work().contents());
                for (const auto &a : d.layout().layers) memset(work + a.moe, fx::kRunScratchCanary, d.layout().moe.total_bytes);
            }
            DecodeTokenReport report;
            if (!d.step(input[pos], next, report, why)) throw std::runtime_error("serial step: " + why);
            if (correct) checks.column(d, pos, 0, next);
            if (host) {
                const Tally t = check_token(d, model, before, d.history(), next, moe);
                if (t.unexplained) {
                    t.print("serial step");
                    throw std::runtime_error("unexplained difference at position " + std::to_string(pos));
                }
            }
        }
        if (correct) checks.folded(d, b.pos + b.keep);
    }
}

int draft_rounds(Qwen4Decoder &d, const weights::WeightStore &store, std::vector<int64_t> input,
                 size_t forced, size_t tokens) {
    check(tokens > forced, "--draft needs --tokens greater than the prompt length");
    std::string why;
    input.resize(tokens);
    ForwardChecks checks(tokens);
    int32_t next = -1;
    DecodeTokenReport report;
    for (size_t pos = 0; pos < tokens; ++pos) {
        if (pos >= forced) input[pos] = next;
        if (!d.step(input[pos], next, report, why)) throw std::runtime_error(why);
        checks.column(d, pos, 0, next);
    }
    checks.folded(d, tokens);
    d.restart();
    const auto cfg = draft_config(0);
    auto mtp = std::make_unique<MtpDecoder>(d, store, cfg);
    auto *head = mtp.get();
    d.attach_mtp(std::move(mtp), cfg.norm_per_stream);
    int32_t choices[kForwardWidth];
    for (size_t pos = 0; pos < forced; pos += kForwardWidth) {
        const size_t n = std::min<size_t>(kForwardWidth, forced - pos);
        DecoderFaultTest::poison_future(d, n);
        if (!d.forward(input.data() + pos, n, choices, report, why)) throw std::runtime_error(why);
        for (size_t i = 0; i < n; ++i) checks.column(d, pos + i, i, choices[i]);
        next = choices[n - 1];
    }
    size_t rounds = 0;
    while (d.position() < tokens) {
        if (!d.commit(why)) throw std::runtime_error(why);
        const auto pos = d.position();
        const auto block = head->draft(d.history(), next, nullptr);
        std::vector<int64_t> verify{next};
        for (auto p : block) if (pos + verify.size() < tokens) verify.push_back(p.token);
        DecoderFaultTest::poison_future(d, verify.size());
        if (!d.forward(verify.data(), verify.size(), choices, report, why)) throw std::runtime_error(why);
        uint32_t keep = 1;
        while (keep < verify.size() && choices[keep - 1] == verify[keep]) ++keep;
        for (uint32_t j = 0; j < keep; ++j) checks.column(d, pos + j, j, choices[j]);
        next = choices[keep - 1];
        if (!d.rollback(keep, why)) throw std::runtime_error(why);
        std::cout << "draft position " << pos << " tokens";
        for (auto p : block) std::cout << " " << p.token;
        std::cout << " margins";
        for (auto p : block) std::cout << " " << p.margin;
        std::cout << " verified " << verify.size() - 1 << " accepted " << keep - 1 << " next " << next << "\n";
        ++rounds;
    }
    if (!d.commit(why)) throw std::runtime_error(why);
    checks.folded(d, tokens);
    check(d.history() == input, "fixed drafts changed the token history");
    std::cout << "PASS decode draft " << rounds << " rounds, " << tokens << " positions, hits " << head->hits()
              << " misses " << head->misses() << "\n";
    return 0;
}

int run(const Args &args) {
    ComputeError err;
    std::string why;
    const bool correct = args.mode == "correct";
    check(correct || args.mode == "time", "--mode takes correct or time");

    std::unique_ptr<Dispatcher> disp;
    REQUIRE(Dispatcher::create(args.kernels, "", disp, err));
    REQUIRE(load_decode_libraries(*disp, args.dense, args.qwen4, err));
    if (args.forward || args.draft) {
        // Loading the grouped kernels is what turns them on, so an explicit scalar control has to
        // exclude them here, before the store gives the shape that the pair is bound for.
        const auto grouping = args.pair == "scalar" ? F11Grouping::kNever : F11Grouping::kAuto;
        REQUIRE(load_forward_libraries(*disp, args.dense, args.qwen4, args.draft, err, grouping));
    }

    weights::Error werr;
    std::unique_ptr<weights::WeightStore> store;
    const weights::ExpectedSpec spec = args.any_shape ? weights::qwen4_moe_registry_spec() : weights::qwen4_moe_production_spec();
    weights::CheckpointRevision checkpoint;
    if (!weights::WeightStore::open(args.ckpt, weights::StorePaths{args.ckpt + ".f11", args.ckpt + ".f11res"}, spec, store, werr, &checkpoint)) {
        throw std::runtime_error("the store: " + werr.format());
    }
    const auto opened = std::chrono::steady_clock::now();
    DecodeWeights staged;
    if (args.any_shape) {
#ifdef STBL_DECODE_FIXTURE
        CkptMeta meta;
        check(meta.open(args.ckpt, why), "config: " + why);
        ModelShape shape;
        REQUIRE(config_shape(meta, shape, err));
        StDir files;
        check(files.open(args.ckpt, why), why);
        const StTensor *shard = files.tensor(layer_name(shape.ple_layer) + "ple.ple_embedding.ngram_embedding.shard_0.weight");
        check(shard && shard->dims.size() == 2, "unexpected n-gram shard");
        shape.ngram_rows = static_cast<uint32_t>(shard->dims[1]);
        REQUIRE(stage_decode_fixture(*disp, *store, shape, staged, err));
#else
        throw std::runtime_error("--any-shape needs a build with STBL_DECODE_FIXTURE");
#endif
    } else {
        REQUIRE(stage_decode_weights(*disp, *store, staged, err));
    }
    const ModelShape s = staged.shape;

    // The pair in effect, as the policy binds it for this device and shape.
    MoeSublayerRequest probe;
    probe.shape.routed.hidden = static_cast<int32_t>(s.hidden), probe.shape.routed.inter = static_cast<int32_t>(s.inter);
    probe.shape.routed.num_experts = s.experts, probe.shape.routed.top_k = s.top_k;
    probe.shape.shared_inter = static_cast<int32_t>(s.shared_inter);
    const RoutedShape routed = probe.shape.routed;
    F11Policy::selected(*disp).bind(probe);
    const bool qualified = probe.gate_up_variant.decode != kF11ControlVariant.decode || probe.down_variant.decode != kF11ControlVariant.decode;
    check(args.pair.empty() || args.pair == "gd" || args.pair == "scalar", "--pair takes gd or scalar");
    if (args.pair == "gd" && !qualified) throw std::runtime_error("the pair gd is not qualified for this device and shape");
    if (args.pair == "scalar") F11Policy::scalar().bind(probe);
    const std::string pair = args.pair == "scalar" || !qualified ? "scalar" : "gd";

    ExpertStreamConfig stream_config;
    stream_config.shape = routed;
    stream_config.capacity = args.capacity;
    stream_config.readers = args.readers;
    stream_config.slot_crc = args.slot_crc;
    if (args.forward) stream_config.forward_width = args.forward;
    if (args.draft) {
        stream_config.forward_width = kForwardWidth;
        stream_config.include_mtp = true;
    }
    stream_config.prefetch_round = args.prefetch_fill || !args.oracle.empty() ? s.top_k : 0;
    stream_config.sample_store = false;  // the staging above has just verified the sample
    stbl::metal::cache::FaultSource slot_faults, row_faults;
    if (args.slot_fault()) stream_config.fault_source = &slot_faults;
    std::unique_ptr<ExpertStream> stream;
    if (!ExpertStream::open(*disp, *store, stream_config, stream, why)) throw std::runtime_error("the expert stream: " + why);

    Qwen4DecoderConfig config;
    config.context = args.context;
    config.gate_up_variant = probe.gate_up_variant;
    config.down_variant = probe.down_variant;
    config.slot_wait_ms = args.slot_wait, config.row_wait_ms = args.row_wait;
    config.lookahead = !args.trace.empty();
    config.prefetch_on_fill = args.prefetch_fill;
    if (args.row_fault()) config.row_fault_source = &row_faults;
    if (correct) config.moe_trace = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;
    std::unique_ptr<Qwen4Decoder> decoder;
    if (!Qwen4Decoder::open(*disp, *store, *stream, std::move(staged), config, decoder, why)) throw std::runtime_error("the decoder: " + why);
    const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - opened).count();
    std::cout << "decode open pair " << pair << " layers " << s.qsa.size() << " capacity " << args.capacity << " readers " << args.readers
              << " context " << args.context << " weights_bytes " << decoder->weight_bytes() << " work_bytes "
              << decoder->layout().work_bytes << " state_bytes " << decoder->layout().state_bytes << " open_s " << open_s << " slot_crc "
              << (stream->parallel_crc() ? "parallel" : "serial") << (args.mock ? " mock" : "") << "\n";

    std::vector<int64_t> ids;
    {
        std::ifstream in(args.ids);
        for (int64_t id; in >> id;) ids.push_back(id);
        if (!args.forward_profile.empty()) check(in.eof(), "invalid profile token IDs");
    }
    check(!ids.empty(), "no token IDs in " + args.ids);
    const size_t forced = std::min(args.forced, ids.size());
    const size_t tokens = args.tokens ? args.tokens : args.draft ? forced + 32 : ids.size();
    check(forced > 0, "--forced 0 leaves nothing to start from");
    const size_t prompt = std::min(args.prompt, forced);
    check(tokens <= args.context, "--tokens exceeds --context");
    check(!args.forward || correct || tokens <= forced, "timed forwards require all input IDs up front");
    check(args.forward_profile.empty() || tokens <= forced, "forward profiling requires all input IDs up front");
    if (args.draft) return draft_rounds(*decoder, *store, ids, forced, tokens);
    if (args.forward && (!args.fault.empty() || args.stale_count)) {
        check(tokens <= forced && args.rollback != "random", "forward faults require prompt IDs and --rollback none");
        check((args.stale_count ? args.stale_pos : args.fault_pos) % args.forward == 0,
              "forward faults must name the start of a block");
    }
    for (const Window &w : args.windows) {
        check(w.from < (w.to ? w.to : tokens) && w.to <= tokens, "--window " + w.name + " names positions the run does not have");
    }

    // An earlier run's routes, hinted a layer ahead.
    std::vector<uint32_t> oracle;
    const size_t layers = s.qsa.size();
    if (!args.oracle.empty()) {
        std::ifstream in(args.oracle);
        for (uint32_t v; in >> v;) oracle.push_back(v);
        check(oracle.size() >= tokens * layers * s.top_k, "the oracle holds fewer routes than the run takes");
        decoder->set_route_guess([&](uint64_t position, uint32_t layer, uint32_t *experts, uint32_t max) {
            const uint32_t count = std::min(max, s.top_k);
            for (uint32_t i = 0; i < count; ++i) experts[i] = oracle[(position * layers + layer) * s.top_k + i];
            return count;
        });
    }

    // The same bytes bound again: the binding is replaced by an equal one, which is enough to
    // invalidate the batch encoded against the old one.
    uint32_t injections = 0;
    if (args.stale_count) {
        check(args.stale_pos < tokens && args.stale_layer < layers, "--stale-binding names a position or a layer the run does not have");
        decoder->set_commit_hook([&](uint64_t position, uint32_t layer, uint32_t attempt, const std::vector<ReadyExpertSlot> &slots) {
            if (position != args.stale_pos || layer != args.stale_layer || attempt >= args.stale_count || slots.empty()) return;
            const StoreSlotCatalog::Entry *e = stream->catalog().entry(stbl::metal::cache::ExpertKey{0, layer, slots[0].expert_id});
            ComputeError cerr;
            const bool bound = e && disp->bind_f11_k_block(const_cast<DeviceBuffer &>(stream->slots()),
                                                           F11KBinding{slots[0].gate_up.weights_slice.offset_bytes, e->blocks[0].rows,
                                                                       e->blocks[0].k, e->blocks[0].exception_base,
                                                                       e->blocks[0].exception_length},
                                                           stream->config().block_check, cerr);
            check(bound, "stale binding injection: " + cerr.format());
            ++injections;
        });
    }

    // The fault of this run. A slot fault takes its target from an earlier run's routes.
    std::vector<uint32_t> fault_routes;
    stbl::metal::cache::ExpertKey fault_key{0, 0, 0};
    uint64_t fault_row_offset = 0;  // where a faulted slot load is reported
    uint64_t fault_block = 0, fault_span = 0;  // the blocks a row fault covers
    std::string fault_file;
    uint32_t early_refusals = 0;
    uint32_t fault_count = 1;
    size_t active_pos = 0;
    double fault_wait_ms = 0.0;
    std::ofstream digest, routes_out;
    if (!args.fault.empty()) {
        check(args.fault_pos < tokens && args.fault_layer <= layers && !args.stale_count, "--fault names a position or a layer the run does not have");
        if (args.forward) fault_count = static_cast<uint32_t>(std::min<size_t>(args.forward, tokens - args.fault_pos));
        // At layer zero a demand read can fail with next-layer hints still held.
        // Later reads might have finished speculatively before demand joined.
        check(!args.slot_fault() || (args.oracle.empty() && !args.prefetch_fill) || args.fault_layer == 0,
              "with prefetch inject a demand fault at layer zero");
    }
    if (args.slot_fault()) {
        check(args.fault_layer < layers, "--fault names a layer the run does not have");
        std::ifstream in(args.fault_routes);
        for (uint32_t v; in >> v;) fault_routes.push_back(v);
        check(fault_routes.size() >= (args.fault_pos + fault_count) * layers * s.top_k,
              "--fault-routes holds fewer routes than the fault's block needs");
    }
    if (args.fault == "early_release") {
        DecoderFaultTest::refuse_wrong_lease(*decoder, 0);
        decoder->set_commit_hook([&](uint64_t position, uint32_t layer, uint32_t attempt, const std::vector<ReadyExpertSlot> &) {
            if (position != args.fault_pos || layer != args.fault_layer || attempt != 0) return;
            if (layers > 1) DecoderFaultTest::refuse_wrong_lease(*decoder, (layer + 1) % layers);
            DecoderFaultTest::refuse_old_position(*decoder, layer);
            std::string refusal;
            early_refusals += !decoder->release_routes(refusal) && refusal.find("has not completed") != std::string::npos;
        });
    }
    if (args.fault == "wait") {
        decoder->set_wait_fault([&](uint64_t position, uint32_t layer) {
            // A standalone fold at the preceding block's end also submits layer zero.
            return (args.forward && active_pos != position) || position != args.fault_pos || layer != args.fault_layer;
        });
    }
    if (args.fault == "nonfinite") {
        check(args.fault_layer == 0, "nonfinite takes layer 0 for the output head");
        decoder->set_wait_fault([&](uint64_t position, uint32_t layer) {
            if (position == args.fault_pos && layer == layers) DecoderFaultTest::corrupt_head(*decoder, fault_count);
            return true;
        });
    }
    if (args.fault == "score_nan") {
        check(args.forward && args.fault_layer < layers && s.qsa[args.fault_layer] &&
              qsa_selects(s, args.fault_pos + fault_count - 1) &&
              !decoder->parallel_qsa(args.fault_layer, args.fault_pos, fault_count), "score_nan needs a split QSA forward");
        decoder->set_wait_fault([&](uint64_t position, uint32_t layer) {
            if (position == args.fault_pos && layer == args.fault_layer)
                DecoderFaultTest::corrupt_score(*decoder, layer, fault_count);
            return true;
        });
    }
    // Arm at the block start. A row fault targets its first column.
    const auto arm_fault = [&](const std::vector<int64_t> &history, int64_t token) {
        stbl::metal::cache::ReadFault f;
        if (args.slot_fault()) {
            const stbl::metal::cache::ExpertCache &c = stream->cache();
            const StoreSlotCatalog::Entry *target = nullptr;
            for (uint32_t j = 0; j < fault_count && !target; ++j) {
                const size_t offset = ((args.fault_pos + j) * layers + args.fault_layer) * s.top_k;
                for (uint32_t rank = 0; rank < s.top_k && !target; ++rank) {
                    fault_key = {0, args.fault_layer, fault_routes[offset + rank]};
                    if (c.find(fault_key) == stbl::metal::cache::kNoSlot) target = stream->catalog().entry(fault_key);
                }
            }
            check(target != nullptr, "every routed expert of the fault's layer is cached: the fault has no target");
            const uint64_t slot_bytes = stream->catalog().slot_bytes();
            f.file = target->source.file, f.offset = target->source.offset, f.bytes = slot_bytes;
            // The cache names a file as its byte source does: without the directory.
            fault_file = stream->catalog().file_paths()[f.file];
            fault_file = fault_file.substr(fault_file.find_last_of('/') + 1);
            fault_row_offset = f.offset;
            if (args.fault == "read_error") {
                f.kind = stbl::metal::cache::ReadFaultKind::kError;
            } else if (args.fault == "short_read") {
                f.kind = stbl::metal::cache::ReadFaultKind::kShort, f.arg = args.fault_has_arg ? args.fault_arg : slot_bytes / 2;
            } else if (args.fault == "flip") {
                f.kind = stbl::metal::cache::ReadFaultKind::kFlip;
                f.arg = target->source.blocks[0].offset + target->source.blocks[0].bytes / 2;
            } else {
                f.kind = stbl::metal::cache::ReadFaultKind::kStall, f.arg = args.fault_arg;
            }
            // The cache reports where a short read stopped.
            if (args.fault == "short_read") fault_row_offset = f.offset + f.arg;
            slot_faults.arm(f);
            return;
        }
        // The reads the decoder will plan for this token, into buffers of our own.
        std::vector<int64_t> with = history;
        with.push_back(token);
        Words embedding(s.hidden), ngram(s.hidden);
        stbl::metal::engine::RowRead reads[kTokenRows];
        int64_t rows[kNgramRows];
        check(plan_token_rows(s, decoder->row_sources(), with.data(), static_cast<int64_t>(args.fault_pos), embedding.data(), ngram.data(),
                              reads, rows, why), why);
        const stbl::metal::engine::RowRead &row = reads[args.fault_layer ? 1 : 0];
        const uint64_t block = stbl::metal::engine::RowReader::kBlock, first = row.offset & ~(block - 1);
        f.file = row.file, f.offset = first, f.bytes = (row.offset + row.bytes - first + block - 1) & ~(block - 1);
        fault_block = f.offset, fault_span = f.bytes;
        if (args.fault == "row_error") {
            f.kind = stbl::metal::cache::ReadFaultKind::kError;
        } else if (args.fault == "row_short") {
            f.kind = stbl::metal::cache::ReadFaultKind::kShort, f.arg = row.offset - first + row.bytes / 2;
            // Several columns can read the same block concurrently. End it
            // before the first byte so any of those readers gets a short row.
            if (args.forward) f.arg = 0;
        } else {
            f.kind = stbl::metal::cache::ReadFaultKind::kStall, f.arg = args.fault_arg;
        }
        row_faults.arm(f);
        fault_file = row_faults.name(row.file);
    };
    // The failed token ended the sequence, not the decoder. From position 0 it gives the bits of a
    // run without the fault, which --digest records in place of the positions before the fault.
    const auto start_over = [&] {
        slot_faults.disarm(), row_faults.disarm();
        decoder->set_commit_hook({}), decoder->set_wait_fault({});
        // A stalled row still writes into the decoder's buffers when it ends.
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(args.fault_arg + 5000);
        for (uint32_t refused = 0;; ++refused) {
            try {
                decoder->restart();
                check(refused || args.fault != "row_stall" || static_cast<int64_t>(args.fault_arg) < 10 * args.row_wait,
                      "the decoder started over while a row was still being read");
                break;
            } catch (const std::runtime_error &e) {
                check(args.fault == "row_stall" && std::string(e.what()).find("still runs") != std::string::npos &&
                          std::chrono::steady_clock::now() < limit, std::string("the decoder did not start over: ") + e.what());
            }
        }
        if (!args.digest.empty()) digest.close(), digest.open(args.digest, std::ios::trunc);
        const size_t width = args.forward ? args.forward : 1;
        uint32_t late = 0;
        int32_t next[kForwardWidth] = {};
        for (size_t pos = 0; pos < tokens; pos += width) {
            const uint32_t count = static_cast<uint32_t>(std::min(width, tokens - pos));
            int64_t fed[kForwardWidth];
            for (uint32_t j = 0; j < count; ++j) fed[j] = pos + j < forced ? ids[pos + j] : next[0];
            DecodeTokenReport report;
            const bool ok = args.forward ? decoder->forward(fed, count, next, report, why) : decoder->step(fed[0], next[0], report, why);
            // A stall run's deadline is so short that a busy machine's ordinary reads can miss it. Each
            // attempt leaves more of them cached.
            if (!ok && args.fault == "stall" && why.find("stage load: timed out") != std::string::npos && ++late < 20) {
                stream->cache().drain();
                decoder->restart();
                if (digest.is_open()) digest.close(), digest.open(args.digest, std::ios::trunc);
                pos = 0 - width;
                continue;
            }
            check(ok, "a new sequence after the fault: " + why);
            for (uint32_t j = 0; j < count && digest.is_open(); ++j) {
                digest << pos + j << " " << fed[j] << " " << next[j] << " " << std::hex
                       << fnv1a(decoder->logits() + size_t{j} * s.vocab, size_t{s.vocab} * 2) << std::dec << "\n";
            }
        }
        if (digest.is_open()) check(bool(digest.flush()), "cannot write digest " + args.digest);
    };
    // After the token failed under the fault: the error names what failed, the sequence has
    // ended, and the cache holds nothing for it.
    const auto fault_outcome = [&](size_t pos, const std::string &failure, int64_t token) {
        if (pos != (args.stale_count ? args.stale_pos : args.fault_pos)) throw std::runtime_error(failure);
        const auto check_ended = [&] {
            DecodeTokenReport report;
            int32_t none = -1;
            std::string refusal;
            check(!decoder->step(token, none, report, refusal) && refusal.find("takes no more") != std::string::npos, "a failed decoder took a token");
            if (args.forward) {
                refusal.clear();
                check(!decoder->forward(&token, 1, &none, report, refusal) && refusal.find("takes no more") != std::string::npos,
                      "a failed decoder took another forward");
            }
        };
        if (args.fault.empty()) {
            if (args.stale_count < 2) throw std::runtime_error(failure);
            // A second refusal must fail the commit without another rebuild.
            check(failure.find("stage commit") != std::string::npos && failure.find("f11_binding") != std::string::npos && injections == 2,
                  "the stale binding failed another way: " + failure);
            check_ended();
            check(stream->cache().stats().quarantined_slots == 0, "a refused commit quarantined slots");
            start_over();
            std::cout << "PASS decode: a binding replaced twice failed the token at its commit\n";
            return 0;
        }
        check(!args.fault_survives(), "the token failed under a fault the run should survive: " + failure);
        const char *stage = args.slot_fault() ? "stage load" : args.row_fault() ? "stage rows" :
                            args.fault == "nonfinite" ? "stage head" : args.fault == "score_nan" ? "stage select" : "stage wait";
        if (args.fault == "score_nan")
            check(failure.find("indexer score 0 is not finite") != std::string::npos, "wrong indexer fault: " + failure);
        check(failure.find(stage) != std::string::npos, "the fault failed another way: " + failure);
        if (args.fault == "nonfinite") {
            const std::string logit = "logit " + std::to_string(s.vocab - 1) + " is not finite in column " + std::to_string(fault_count - 1);
            check(failure.find(logit) != std::string::npos, "wrong head fault: " + failure);
        }
        if (args.fault == "wait") {
            const std::string target = "position " + std::to_string(pos) + ", layer " + std::to_string(args.fault_layer) + ", stage wait";
            check(failure.find(target) != std::string::npos && failure.find("completion was not reported") != std::string::npos,
                  "wrong wait fault: " + failure);
        }
        if (args.slot_fault()) check(slot_faults.fired() == 1, "the slot fault acted on " + std::to_string(slot_faults.fired()) + " loads");
        if (args.row_fault()) check(row_faults.fired() == 1, "the row fault acted on " + std::to_string(row_faults.fired()) + " reads");
        const bool timed_out = args.fault == "stall" || args.fault == "row_stall";
        if (timed_out) check(failure.find("timed out") != std::string::npos, "the stall did not end in a timeout: " + failure);
        if (args.fault == "flip") {
            check(failure.find("CRC32C") != std::string::npos, "the flipped load did not report a CRC32C failure: " + failure);
        }
        if (args.fault == "read_error" || args.fault == "short_read" || args.fault == "row_error" || args.fault == "row_short") {
            check(failure.find(fault_file) != std::string::npos, "the error does not name the file " + fault_file + ": " + failure);
        }
        if (args.fault == "read_error" || args.fault == "short_read") {
            check(failure.find("offset " + std::to_string(fault_row_offset)) != std::string::npos,
                  "the error does not name the offset " + std::to_string(fault_row_offset) + ": " + failure);
        }
        if (args.fault == "row_error" || args.fault == "row_short") {
            // In a small table another row or column can reach the same blocks first.
            const size_t at = failure.find("row at offset ");
            const uint64_t named = at == std::string::npos ? UINT64_MAX : std::stoull(failure.substr(at + 14));
            check(named >= fault_block && named < fault_block + fault_span, "the error does not name a row of the faulted blocks: " + failure);
        }
        check_ended();
        // A read that outlived its deadline lands now.
        stbl::metal::cache::ExpertCache &c = stream->cache();
        c.drain();
        if ((!args.oracle.empty() || args.prefetch_fill) && args.slot_fault())
            check(c.stats().prefetch_reads > 0, "no outstanding hints exercised");
        uint32_t busy = 0;
        for (uint32_t slot = 0; slot < args.capacity; ++slot) {
            const stbl::metal::cache::SlotInfo info = c.slot(slot);
            busy += info.pins != 0 || info.waiters != 0 || info.holds != 0;
        }
        check(busy == 0, std::to_string(busy) + " slots stayed pinned, awaited or held");
        const size_t quarantined = args.fault == "wait" && args.fault_layer > 0
                                     ? route_count(*decoder, args.fault_layer - 1, fault_count) : 0;
        check(c.stats().quarantined_slots == quarantined, std::to_string(c.stats().quarantined_slots) + " slots are quarantined, expected " +
                                                              std::to_string(quarantined));
        if (args.fault == "stall") {
            const uint32_t held = c.find(fault_key);
            check(held != stbl::metal::cache::kNoSlot && c.slot(held).state == stbl::metal::cache::SlotState::kReady, "the stalled slot did not land");
        }
        if (args.fault == "wait") {
            std::string refusal;
            try {
                decoder->restart();
            } catch (const std::runtime_error &e) {
                refusal = e.what();
            }
            check(refusal.find("not reported") != std::string::npos, "the decoder started over under a batch that may still run");
            check_ended();
        } else {
            start_over();
        }
        std::cout << "PASS decode fault " << args.fault << ": " << failure << "\n";
        return 0;
    };

    const auto check_survived = [&](uint64_t rebuilt, uint64_t prefetch_hits, uint64_t misses) {
        check(args.stale_count != 1 || (injections == 1 && rebuilt == 1), "the stale binding did not end in one rebuilt batch");
        check(args.stale_count < 2, "the stale binding did not fail its token");
        check(args.stale_count || rebuilt == 0, "a batch was rebuilt without an injection");
        check(args.oracle.empty() || prefetch_hits > 0, "no guess of the oracle was routed");
        check(!args.preload || misses == 0, "with every expert loaded the run read " + std::to_string(misses) + " on demand");
        if (args.fault.empty()) return;
        check(args.fault_survives(), "the run went on past its " + args.fault + " fault");
        if (args.fault == "early_release") check(early_refusals == 1, "the early release was not refused once");
        if (args.fault == "stall") check(slot_faults.fired() == 1, "the stall acted on " + std::to_string(slot_faults.fired()) + " loads");
        if (args.fault == "row_stall") check(row_faults.fired() == 1, "the stall acted on " + std::to_string(row_faults.fired()) + " reads");
        if (args.fault != "early_release") {
            check(fault_wait_ms >= 0.9 * static_cast<double>(args.fault_arg), "the token waited " + std::to_string(fault_wait_ms) +
                                                                                 " ms for its reads, the stall was " + std::to_string(args.fault_arg));
        }
        std::cout << "decode fault " << args.fault << " survived, waited_ms " << fault_wait_ms << "\n";
    };

    if (args.preload) {
        // With a read fault given, the load of the fault's expert fails the preload, which must say
        // where, leave nothing pinned, and load everything once the fault is gone.
        const bool faulted = args.fault == "read_error" || args.fault == "short_read" || args.fault == "flip";
        check(args.fault.empty() || faulted, "--preload takes a read_error, short_read or flip fault only");
        if (faulted) arm_fault({}, 0);
        LoadAllReport loaded;
        const bool all = stream->load_all(args.slot_wait, loaded, why);
        if (faulted) {
            check(!all && slot_faults.fired() == 1, "the preload went on past its " + args.fault + " fault");
            check(args.fault == "flip" ? why.find("CRC32C") != std::string::npos
                                       : (why.find(fault_file) != std::string::npos &&
                                          why.find("offset " + std::to_string(fault_row_offset)) != std::string::npos),
                  "the error does not describe the fault (" + args.fault + "): " + why);
            const std::string failure = why;
            stbl::metal::cache::ExpertCache &c = stream->cache();
            c.drain();
            uint32_t busy = 0;
            for (uint32_t slot = 0; slot < args.capacity; ++slot) {
                const stbl::metal::cache::SlotInfo info = c.slot(slot);
                busy += info.pins != 0 || info.waiters != 0 || info.holds != 0;
            }
            check(busy == 0, std::to_string(busy) + " slots stayed pinned, awaited or held after the failed preload");
            slot_faults.disarm();
            check(stream->load_all(args.slot_wait, loaded, why), "the preload after its fault: " + why);
            std::cout << "PASS decode preload fault " << args.fault << ": " << failure << "\n";
            return 0;
        }
        if (!all) throw std::runtime_error("loading every expert: " + why);
        std::cout << "decode preload slots " << loaded.slots << " read_bytes " << loaded.read_bytes << " seconds " << loaded.seconds << "\n";
    }

    if (!args.forward_profile.empty()) {
        ForwardProfile profile;
        forward_profile::Capture capture(args.forward_profile);
        const auto model_id = DecoderFaultTest::profile(*decoder, &profile);
        // The grouped F11 kernels load by default on the qualified device or by option, but
        // never with --pair scalar.
        // Record what this process holds, empty for none. The runner checks it against its plan.
        capture.run(args, *decoder, *stream, profile, ids, tokens, pair, disp->device_caps().name, model_id,
                    disp->library_sha256("f11_columns"),
                    [](const void *p, size_t n) { return fnv1a(p, n); }, route_count);
        DecoderFaultTest::profile(*decoder, nullptr);
        std::cout << "PASS decode forward profile " << args.forward << " passes " << args.passes << "\n";
        return 0;
    }

    std::unique_ptr<ref::WeightSource> source;
    HostModel model;
    if (correct && (!args.forward || args.host)) {
        source = ref::open_checkpoint(args.ckpt, why);
        check(source != nullptr, why);
        model.s = s, model.source = source.get();
    }
    if (!args.digest.empty()) digest.open(args.digest);
    if (!args.routes.empty()) routes_out.open(args.routes);

    if (args.forward) {
        check(args.digest.empty() || digest.is_open(), "cannot open digest " + args.digest);
        check(args.routes.empty() || routes_out.is_open(), "cannot open routes " + args.routes);
        const bool random = args.rollback == "random";
        const auto blocks = forward_blocks(tokens, args.forward, random);
        ForwardChecks checks(correct ? tokens : 0);
        std::vector<int64_t> input(ids.begin(), ids.begin() + std::min(tokens, forced));
        input.resize(tokens);
        // Prompt-only runs go first so a serial reference cannot bring the
        // expert targeted by a load fault into the cache before injection.
        if (tokens > forced) {
            serial_steps(*decoder, blocks, input, forced, checks, args, model);
            decoder->restart();
        }
        uint64_t dropped = 0, rebuilt = 0, prefetch_hits = 0, misses = 0, batches = 0;
        size_t compared = 0, agreed = 0;
        int64_t first_difference = -1, first_eos = -1;
        int32_t last = -1;
        Series wall, gpu, read_wait;
        for (const auto &b : blocks) {
            active_pos = b.pos;
            if ((args.slot_fault() || args.row_fault()) && b.pos == args.fault_pos) arm_fault(decoder->history(), input[b.pos]);
            DecodeTokenReport report;
            int32_t next[kForwardWidth];
            if (correct) DecoderFaultTest::poison_future(*decoder, b.count);
            int64_t block[kForwardWidth];
            std::copy_n(input.data() + b.pos, b.count, block);
            // A rejected suffix must differ from the tokens used on replay.
            for (uint32_t j = b.keep; j < b.count; ++j) block[j] = (block[j] + 1) % s.vocab;
            if (!decoder->forward(block, b.count, next, report, why)) return fault_outcome(b.pos, why, input[b.pos]);
            if (b.pos == args.fault_pos) fault_wait_ms = (args.row_fault() ? report.row_wait_us : report.read_wait_us) / 1e3;
            rebuilt += report.rebuilt_batches;
            prefetch_hits += report.prefetch_hits;
            misses += report.demand_misses;
            batches += report.batches;
            wall.add(report.wall_us), gpu.add(report.gpu_us), read_wait.add(report.read_wait_us);
            if (correct) check_forward_report(*decoder, b, report);
            // This forward folded the previous prefix in its first submission.
            // Its own ring rows and recurrence remain in scratch until the next one.
            if (correct && &b != &blocks.front()) checks.folded(*decoder, b.pos, b.count);
            for (uint32_t j = 0; j < b.keep; ++j) {
                const size_t pos = b.pos + j;
                if (correct) checks.column(*decoder, pos, j, next[j]);
                last = next[j];
                if (first_eos < 0 && pos + 1 >= forced && std::find(args.eos.begin(), args.eos.end(), last) != args.eos.end())
                    first_eos = static_cast<int64_t>(pos);
                if (pos + 1 < ids.size() && pos + 1 >= prompt) {
                    ++compared;
                    if (last == ids[pos + 1]) ++agreed;
                    else if (first_difference < 0) first_difference = static_cast<int64_t>(pos);
                }
                if (digest.is_open()) {
                    const uint64_t hash = fnv1a(decoder->logits() + size_t{j} * s.vocab, size_t{s.vocab} * 2);
                    digest << pos << " " << input[pos] << " " << next[j] << " " << std::hex << hash << std::dec << "\n";
                }
                if (routes_out.is_open()) {
                    for (uint32_t layer = 0; layer < layers; ++layer) {
                        const auto &row = decoder->routes(layer, j);
                        for (uint32_t r = 0; r < s.top_k; ++r) routes_out << row.expert_ids[r] << (r + 1 == s.top_k ? "\n" : " ");
                    }
                }
            }
            if (random && !decoder->rollback(b.keep, why)) throw std::runtime_error(why);
            dropped += b.count - b.keep;
            const size_t end = b.pos + b.keep;
            check(decoder->position() == end, "forward rollback position differs at position " + std::to_string(end));
            const auto &history = decoder->history();
            check(history.size() == end && std::equal(history.begin() + b.pos, history.end(), input.begin() + b.pos),
                  "forward history differs at position " + std::to_string(end));
            if (end == tokens) {
                if (!decoder->commit(why)) throw std::runtime_error(why);
                if (correct) checks.folded(*decoder, end);
            }
        }
        check(decoder->history() == input, "forward final history differs");
        if (digest.is_open()) check(bool(digest.flush()), "cannot write digest " + args.digest);
        if (routes_out.is_open()) check(bool(routes_out.flush()), "cannot write routes " + args.routes);
        check_survived(rebuilt, prefetch_hits, misses);
        if (correct && tokens <= forced) {
            decoder->set_commit_hook({});
            decoder->set_wait_fault({});
            decoder->restart();
            serial_steps(*decoder, blocks, input, forced, checks, args, model);
        }
        if (correct) {
            // On the profile the pair was qualified on, a prompt prefix has to drop its vocabulary projection.
            decoder->restart();
            Qwen4Decoder::PromptPrefix prefix(*decoder);
            DecodeTokenReport report;
            if (!prefix.forward(input.data(), static_cast<uint32_t>(std::min<size_t>(args.forward, tokens)), report, why)) throw std::runtime_error(why);
            check(report.head_skipped || !qualified, "a prompt prefix ran its vocabulary projection");
        }
        std::cout << "decode tokens " << tokens << " forced " << forced << " prompt " << prompt << " compared " << compared << " agreed " << agreed
                  << " first_difference " << first_difference << " last_prediction " << last << "\n";
        if (!args.eos.empty()) std::cout << "decode eos first_position " << first_eos << "\n";
        std::cout << "decode forward width " << args.forward << " blocks " << blocks.size() << " dropped " << dropped
                  << " batches " << batches << " misses " << misses << " prefetch_hits " << prefetch_hits
                  << " mean_wall_us " << wall.mean() << " mean_gpu_us " << gpu.mean() << " mean_read_wait_us " << read_wait.mean() << "\n";
        std::cout << "PASS decode forward " << args.forward << ": " << tokens
                  << (correct ? " positions matched serial predictions, BF16 logits, layer outputs and folded state\n" : " positions timed\n");
        return 0;
    }

    ref::HostDecoder host;
    const bool with_host = correct && args.host;
    if (with_host) check(host.open(s, *source, 0, why), why);
    uint64_t host_logits = 0, host_tokens = 0;
    int64_t host_first = -1, divergence_pos = -1;
    float host_distance = 0.0f;
    std::string divergence;
    Tally divergence_tally;

    // A token outside the vocabulary is refused before anything is touched: the sequence goes on.
    {
        DecodeTokenReport report;
        int32_t none = -1;
        check(!decoder->step(s.vocab, none, report, why) && why.find("vocabulary") != std::string::npos && decoder->position() == 0,
              "a token outside the vocabulary was not refused");
    }

    // The capture, filled position by position.
    stbl::metal::cache::RouteTrace trace;
    if (!args.trace.empty()) {
        stbl::metal::cache::RouteTraceHeader &h = trace.header;
        h.flags = stbl::metal::cache::kTraceLookahead1;
        h.layers = static_cast<uint32_t>(layers), h.experts = s.experts, h.top_k = s.top_k;
        h.model_revision = checkpoint.expected;
        h.workload = args.workload, h.sample = args.sample, h.engine_revision = args.revision;
        h.source = "tests/metal/decode/decode.cpp, IDs " + args.ids.substr(args.ids.find_last_of('/') + 1);
        h.engine_switches = "pair=" + pair + " capacity=" + std::to_string(args.capacity) + " readers=" + std::to_string(args.readers) +
                            " context=" + std::to_string(args.context) + " prefetch=" +
                            (args.prefetch_fill ? "fill" : args.oracle.empty() ? "none" : "oracle");
        h.bias.assign(layers * s.experts, 0.0f);
        trace.prefill_records = std::min(forced, tokens), trace.decode_records = tokens - trace.prefill_records;
    }
    std::vector<Batch> all_batches;
    std::vector<PositionCost> costs;
    const auto run_start = std::chrono::steady_clock::now();

    Tally total;
    MoeStats moe;
    Series wall, gpu, batch, read_wait, row_wait, select, lookup, encode, head;
    uint64_t checked = 0, compared = 0, agreed = 0, hits = 0, misses = 0, prefetch_hits = 0, stalled = 0, dispatches = 0, batches = 0;
    uint64_t rebuilt = 0;
    std::vector<uint64_t> hashes;
    int64_t first_difference = -1, first_eos = -1;
    std::vector<int64_t> history;
    int32_t next = -1;
    const stbl::metal::cache::CacheStats cache_before = stream->cache().stats();
    for (size_t pos = 0; pos < tokens; ++pos) {
        const int64_t token = pos < forced ? ids[pos] : next;
        // Until the device and the host decode differ, both hold the same state: every position is
        // checked, so the first vector that differs gets its operations' verdict.
        const bool tracking = with_host && divergence_pos < 0;
        const bool checking = correct && (tracking || (pos >= args.check_from && (pos - args.check_from) % args.check_every == 0));
        Snapshot before;
        if (checking) {
            before = snapshot(*decoder);
            // What a traced sublayer leaves between its values is compared with the reference's fill.
            uint8_t *work = static_cast<uint8_t *>(decoder->work().contents());
            for (const LayerArea &a : decoder->layout().layers) memset(work + a.moe, fx::kRunScratchCanary, decoder->layout().moe.total_bytes);
        }
        if ((args.slot_fault() || args.row_fault()) && pos == args.fault_pos) arm_fault(history, token);
        const double token_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - run_start).count();
        DecodeTokenReport report;
        if (!decoder->step(token, next, report, why)) return fault_outcome(pos, why, token);
        history.push_back(token);
        if (first_eos < 0 && pos + 1 >= forced && std::find(args.eos.begin(), args.eos.end(), next) != args.eos.end()) first_eos = static_cast<int64_t>(pos);
        for (const DecodeBatchTime &b : report.batch_times) all_batches.push_back({b.layer, b.part, b.gpu_us, b.encode_us, token_ms + b.done_us / 1e3});
        if (!args.trace.empty()) {
            trace.token_fed.push_back(static_cast<int32_t>(token)), trace.token_chosen.push_back(next);
            for (uint32_t layer = 0; layer < layers; ++layer) {
                for (uint32_t rank = 0; rank < s.top_k; ++rank) trace.ids.push_back(static_cast<uint16_t>(decoder->routes(layer).expert_ids[rank]));
                const uint16_t *ahead = decoder->lookahead(layer);
                for (uint32_t e = 0; e < s.experts; ++e) trace.lookahead1.push_back(ahead ? bf16_to_f32(ahead[e]) : 0.0f);
            }
        }
        if (pos == args.fault_pos) fault_wait_ms = (args.row_fault() ? report.row_wait_us : report.read_wait_us) / 1e3;
        rebuilt += report.rebuilt_batches;
        hashes.push_back(fnv1a(decoder->logits(), size_t{s.vocab} * 2));
        if (with_host) {
            ref::StepResult want;
            HostStages stages;
            check(host.step(token, want, tracking ? &stages : nullptr, why), why);
            if (tracking) {
                divergence = first_divergence(*decoder, stages);
                if (!divergence.empty()) divergence_pos = static_cast<int64_t>(pos);
            }
            const uint16_t *got = decoder->logits();
            bool same = true;
            for (uint32_t i = 0; i < s.vocab; ++i) {
                if (got[i] == want.logits[i]) continue;
                same = false;
                host_distance = std::max(host_distance, std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(want.logits[i])));
            }
            host_logits += same, host_tokens += want.next == next;
            if (want.next != next && host_first < 0) host_first = static_cast<int64_t>(pos);
        }
        wall.add(report.wall_us), gpu.add(report.gpu_us), batch.add(report.batch_us), read_wait.add(report.read_wait_us);
        row_wait.add(report.row_wait_us), select.add(report.select_us), lookup.add(report.lookup_us), encode.add(report.encode_us);
        head.add(report.head_us);
        hits += report.hits, misses += report.demand_misses, prefetch_hits += report.prefetch_hits, stalled += report.stalled_layers;
        dispatches += report.dispatches, batches += report.batches;
        if (!args.windows.empty()) {
            costs.push_back({report.wall_us, report.gpu_us, report.read_wait_us, report.hits, report.prefetch_hits, report.demand_misses,
                             report.late_hits, report.stalled_layers, stream->cache().stats()});
        }
        if (checking) {
            const Tally t = check_token(*decoder, model, before, history, next, moe);
            total.add(t);
            ++checked;
            if (divergence_pos == static_cast<int64_t>(pos)) divergence_tally = t;
            if (t.unexplained) {
                total.print("decode");
                throw std::runtime_error("unexplained difference at position " + std::to_string(pos));
            }
        }
        if (pos + 1 < ids.size() && pos + 1 >= prompt) {
            ++compared;
            if (next == ids[pos + 1]) ++agreed;
            else if (first_difference < 0) first_difference = static_cast<int64_t>(pos);
        }
        if (digest.is_open()) {
            digest << pos << " " << token << " " << next << " " << std::hex << hashes.back() << std::dec << "\n";
        }
        if (routes_out.is_open()) {
            for (uint32_t layer = 0; layer < layers; ++layer) {
                for (uint32_t rank = 0; rank < s.top_k; ++rank) routes_out << decoder->routes(layer).expert_ids[rank] << (rank + 1 == s.top_k ? "\n" : " ");
            }
        }
        if (!correct && pos < 4) {
            std::cout << "decode token " << pos << " wall_us " << report.wall_us << " gpu_us " << report.gpu_us << " read_wait_us "
                      << report.read_wait_us << " misses " << report.demand_misses << "\n";
        }
    }
    check_survived(rebuilt, prefetch_hits, misses);
    const stbl::metal::cache::CacheStats cache_after = stream->cache().stats();

    // The position after the last one the caches were laid out for is refused, and the decoder goes on.
    if (tokens == args.context) {
        DecodeTokenReport report;
        int32_t none = -1;
        check(!decoder->step(history.back(), none, report, why) && why.find("past the context") != std::string::npos,
              "a position past the context was not refused");
    }

    // A new sequence gives the first one's bits: nothing of the states and rings is left over.
    // With --passes the whole sequence is fed again from the cache the pass before left, and
    // each pass is timed on its own.
    struct Pass {
        Series wall, gpu, read_wait;
        uint64_t hits = 0, misses = 0;
    };
    std::vector<Pass> later(args.passes - 1);
    for (size_t pass = 1; pass < std::max<size_t>(args.passes, 2); ++pass) {
        decoder->restart();
        for (size_t pos = 0; pos < (args.passes > 1 ? tokens : std::min<size_t>(tokens, 3)); ++pos) {
            DecodeTokenReport report;
            int32_t again = -1;
            if (!decoder->step(history[pos], again, report, why)) throw std::runtime_error(why);
            check(fnv1a(decoder->logits(), size_t{s.vocab} * 2) == hashes[pos], "position " + std::to_string(pos) + " differs after a restart");
            if (args.passes == 1) continue;
            Pass &p = later[pass - 1];
            p.wall.add(report.wall_us), p.gpu.add(report.gpu_us), p.read_wait.add(report.read_wait_us);
            p.hits += report.hits + report.prefetch_hits, p.misses += report.demand_misses;
        }
    }
    const stbl::metal::engine::RowStats rows = decoder->row_stats();
    const uint64_t lookups = hits + misses + prefetch_hits;

    std::cout << "decode tokens " << tokens << " forced " << forced << " prompt " << prompt << " compared " << compared << " agreed " << agreed
              << " first_difference " << first_difference << " last_prediction " << next << "\n";
    std::cout << "decode cache lookups " << lookups << " hits " << hits << " prefetch_hits " << prefetch_hits << " misses " << misses
              << " stalled_layers " << stalled << " read_bytes " << cache_after.read_bytes - cache_before.read_bytes << " evictions "
              << cache_after.evictions - cache_before.evictions << " peak_pinned " << cache_after.peak_pinned_slots << " quarantined "
              << cache_after.quarantined_slots << " loads " << cache_after.loads - cache_before.loads << " load_read_us "
              << (cache_after.read_ns - cache_before.read_ns) / 1000 << " load_crc_us " << (cache_after.crc_ns - cache_before.crc_ns) / 1000
              << "\n";
    if (args.prefetch_fill) {
        std::cout << "decode fill issued " << cache_after.prefetch_reads - cache_before.prefetch_reads
                  << " late " << cache_after.late_prefetch_hits - cache_before.late_prefetch_hits
                  << " wasted " << cache_after.wasted_prefetches - cache_before.wasted_prefetches << "\n";
    }
    std::cout << "decode rows " << rows.rows << " failed " << rows.failed << " read_bytes " << rows.read_bytes << "\n";
    std::cout << "decode batches_per_token " << static_cast<double>(batches) / static_cast<double>(tokens) << " dispatches_per_token "
              << static_cast<double>(dispatches) / static_cast<double>(tokens) << " rebuilt " << rebuilt << "\n";
    const auto line = [&](const char *name, const Series &x) {
        std::cout << "decode time " << name << " us median " << x.at(0.5) << " mean " << x.mean() << " p95 " << x.at(0.95) << " p99 "
                  << x.at(0.99) << " max " << x.at(1.0) << "\n";
    };
    long_batches(all_batches, layers, "gpu");
    long_batches(all_batches, layers, "encode");
    if (!args.eos.empty()) std::cout << "decode eos first_position " << first_eos << "\n";
    if (!args.trace.empty()) {
        if (first_eos >= 0) trace.header.source += "; the reply ended at position " + std::to_string(first_eos) + " and the run went on";
        if (!stbl::metal::cache::write_route_trace(args.trace, trace, why)) throw std::runtime_error("the trace: " + why);
        std::cout << "decode trace " << args.trace << " records " << trace.records() << " prefill " << trace.prefill_records << " workload "
                  << args.workload << " sample " << args.sample << "\n";
    }
    line("wall", wall), line("gpu", gpu), line("batch", batch), line("read_wait", read_wait), line("row_wait", row_wait);
    line("select", select), line("lookup", lookup), line("encode", encode), line("head", head);
    for (const Window &w : args.windows) print_window(w, w.to ? w.to : tokens, costs, cache_before);
    for (size_t pass = 0; pass < later.size(); ++pass) {
        const Pass &p = later[pass];
        std::cout << "decode pass " << pass + 2 << " hits " << p.hits << " misses " << p.misses << " wall us median " << p.wall.at(0.5) << " mean "
                  << p.wall.mean() << " p95 " << p.wall.at(0.95) << " p99 " << p.wall.at(0.99) << " max " << p.wall.at(1.0) << " gpu median "
                  << p.gpu.at(0.5) << " mean " << p.gpu.mean() << " read_wait median " << p.read_wait.at(0.5) << " mean " << p.read_wait.mean()
                  << "\n";
    }
    if (correct) {
        total.print("decode");
        std::cout << "decode checked " << checked << " moe silu_ulp " << moe.silu_ulp << " sigmoid_ulp " << moe.sig_ulp << " sigmoid_rounds_apart "
                  << moe.sig_rounds_apart << " flushed_elements " << moe.flushed_elements << "\n";
        check(checked > 0 && total.unexplained == 0, "unexplained differences");
        if (with_host) {
            std::cout << "decode host positions " << tokens << " same_logits " << host_logits << " same_prediction " << host_tokens
                      << " first_other_prediction " << host_first << " largest_logit_distance " << host_distance << "\n";
            if (divergence_pos < 0) {
                std::cout << "decode host first_difference none\n";
            } else {
                std::cout << "decode host first_difference position " << divergence_pos << " " << divergence << "\n";
                divergence_tally.print("decode position " + std::to_string(divergence_pos));
            }
        }
        std::cout << "PASS decode: " << checked << " of " << tokens << " positions checked operation by operation\n";
    } else {
        std::cout << "PASS decode: " << tokens << " positions timed\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char **argv) try {
    check(argc >= 4, "expected kernels.metal, kernels_dense.metal and kernels_qwen4.metal");
    Args args;
    args.kernels = argv[1], args.dense = argv[2], args.qwen4 = argv[3];
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            check(i + 1 < argc, arg + " needs a value");
            return std::string(argv[++i]);
        };
        if (arg == "--mock") args.mock = true;
        else if (arg == "--any-shape") args.any_shape = true;
        else if (arg == "--write-fixture") args.write_fixture = true;
        else if (arg == "--write-mtp-fixture") args.write_fixture = args.wide_fixture = true;
        else if (arg == "--no-host") args.host = false;
        else if (arg == "--preload") args.preload = true;
        else if (arg == "--ckpt") args.ckpt = value();
        else if (arg == "--ids") args.ids = value();
        else if (arg == "--mode") args.mode = value();
        else if (arg == "--forward-profile") {
            args.forward_profile = value();
            check(!args.forward_profile.empty(), "--forward-profile needs a file");
        }
        else if (arg == "--draft") args.draft = true;
        else if (arg == "--forward") {
            const std::string n = value();
            check(n.size() == 1 && n[0] >= '1' && n[0] <= '0' + static_cast<int>(kForwardWidth), "--forward takes 1..8");
            args.forward = n[0] - '0';
        }
        else if (arg == "--rollback") {
            args.rollback = value();
            check(args.rollback == "none" || args.rollback == "random", "--rollback takes none or random");
        }
        else if (arg == "--pair") args.pair = value();
        else if (arg == "--digest") args.digest = value();
        else if (arg == "--routes") args.routes = value();
        else if (arg == "--oracle") args.oracle = value();
        else if (arg == "--prefetch-fill") args.prefetch_fill = true;
        else if (arg == "--trace") args.trace = value();
        else if (arg == "--workload") args.workload = value();
        else if (arg == "--sample") args.sample = value();
        else if (arg == "--revision") args.revision = value();
        else if (arg == "--eos") {
            std::stringstream list(value());
            for (std::string id; std::getline(list, id, ',');) args.eos.push_back(std::stoll(id));
        }
        else if (arg == "--tokens") args.tokens = std::stoul(value());
        else if (arg == "--forced") args.forced = std::stoul(value());
        else if (arg == "--prompt") args.prompt = std::stoul(value());
        else if (arg == "--check-every") args.check_every = std::stoul(value());
        else if (arg == "--check-from") args.check_from = std::stoul(value());
        else if (arg == "--passes") args.passes = std::stoul(value());
        else if (arg == "--fault-routes") args.fault_routes = value();
        else if (arg == "--slot-wait") args.slot_wait = std::stoll(value());
        else if (arg == "--row-wait") args.row_wait = std::stoll(value());
        else if (arg == "--fault") {
            const std::string v = value();
            const size_t colon = v.find(':');
            check(colon != std::string::npos, "--fault takes KIND:POS:LAYER[:ARG]");
            args.fault = v.substr(0, colon);
            unsigned long long pos = 0, fault_arg = 0;
            unsigned layer = 0;
            const int fields = sscanf(v.c_str() + colon + 1, "%llu:%u:%llu", &pos, &layer, &fault_arg);
            check(fields >= 2, "--fault takes KIND:POS:LAYER[:ARG]");
            args.fault_pos = pos, args.fault_layer = layer, args.fault_arg = fault_arg, args.fault_has_arg = fields == 3;
            check(args.slot_fault() || args.row_fault() || args.fault == "early_release" || args.fault == "wait" ||
                  args.fault == "nonfinite" || args.fault == "score_nan", "unknown fault " + args.fault);
        } else if (arg == "--stale-binding") {
            const std::string v = value();
            unsigned long long pos = 0;
            unsigned layer = 0, count = 0;
            check(sscanf(v.c_str(), "%llu:%u:%u", &pos, &layer, &count) == 3 && count > 0, "--stale-binding takes POS:LAYER:COUNT");
            args.stale_pos = pos, args.stale_layer = layer, args.stale_count = count;
        }
        else if (arg == "--window") {
            const std::string v = value();
            const size_t colon = v.find(':');
            unsigned long long from = 0, to = 0;
            int consumed = 0;
            check(colon != std::string::npos && colon > 0 && v.find(' ') == std::string::npos &&
                      sscanf(v.c_str() + colon + 1, "%llu:%llu%n", &from, &to, &consumed) == 2 &&
                      consumed == static_cast<int>(v.size() - colon - 1),
                  "--window takes NAME:FROM:TO");
            const std::string name = v.substr(0, colon);
            for (const Window &existing : args.windows) check(existing.name != name, "duplicate --window name " + name);
            args.windows.push_back({name, static_cast<size_t>(from), static_cast<size_t>(to)});
        }
        else if (arg == "--capacity") args.capacity = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--readers") args.readers = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--slot-crc") {
            const std::string v = value();
            check(v == "measured" || v == "serial" || v == "parallel", "--slot-crc takes measured, serial or parallel");
            args.slot_crc = v == "serial" ? SlotCrc::kSerial : v == "parallel" ? SlotCrc::kParallel : SlotCrc::kMeasured;
        }
        else if (arg == "--context") args.context = std::stoull(value());
        else throw std::runtime_error("unknown argument " + arg);
    }
    check(!args.ckpt.empty(), "--ckpt is required");
    check(!args.prefetch_fill || args.oracle.empty(), "--prefetch-fill and --oracle cannot be combined");
    check(args.check_every > 0, "--check-every takes a positive count");
    check(args.forward || args.rollback.empty(), "--rollback needs --forward");
    check(!args.draft || (!args.forward && args.mode == "correct" && args.passes == 1 && !args.preload &&
                           args.fault.empty() && !args.stale_count && args.trace.empty() && args.windows.empty() &&
                           args.oracle.empty() && args.digest.empty() && args.routes.empty()),
          "--draft runs its own correctness comparison and verification blocks");
    check(args.forward_profile.empty() || (args.mode == "time" && !args.draft && !args.write_fixture &&
          args.fault.empty() && !args.stale_count && args.rollback != "random" && args.trace.empty() &&
          args.windows.empty() && args.oracle.empty() && !args.prefetch_fill && args.routes.empty() &&
          args.digest.empty() && args.eos.empty()), "--forward-profile needs plain fixed-input --mode time");
    check(args.forward_profile.empty() || args.passes <= INT32_MAX, "profile pass count out of range");
    check(!args.forward || (args.trace.empty() && args.windows.empty() && (args.passes == 1 || !args.forward_profile.empty())),
          "--trace, --window and extra passes require single steps");
    check(args.passes >= 1 && (args.passes == 1 || (args.fault.empty() && !args.stale_count)), "--passes takes a count, and one pass with a fault");
    if (args.write_fixture) {
#ifdef STBL_DECODE_FIXTURE
        write_fixture(args.ckpt, args.wide_fixture);
        return 0;
#else
        throw std::runtime_error("--write-fixture needs a build with STBL_DECODE_FIXTURE");
#endif
    }
    check(!args.ids.empty(), "--ids is required");
    // Timed decodes and the other measurements refuse to overlap. A check waits for either.
    using Lock = stbl::metal::BenchmarkLock;
    Lock benchmark_lock;
    if (!benchmark_lock.acquire(args.mode == "time" ? Lock::Use::Measurement : Lock::Use::Checkpoint)) return 75;
    return run(args);
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
