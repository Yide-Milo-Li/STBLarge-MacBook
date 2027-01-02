#include "models/qwen4_moe/metal/decoder.h"
#include "models/qwen4_moe/metal/forward_profile.h"
#include "models/qwen4_moe/metal/prefill_trace.h"

#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <utility>

#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/draft_weights.h"
#include "models/qwen4_moe/metal/f11_policy.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/gated_residual_columns.h"
#include "models/qwen4_moe/metal/gdn_columns.h"
#include "models/qwen4_moe/metal/ple_columns.h"
#include "models/qwen4_moe/metal/qsa_columns.h"
#include "models/qwen4_moe/metal/qsa_compact.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/packed_head.h"

namespace stbl::models::qwen4_moe::metal {

namespace {

using namespace stbl::metal::compute;
namespace cache = stbl::metal::cache;
namespace engine = stbl::metal::engine;
using Clock = std::chrono::steady_clock;

double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

uint64_t align16(uint64_t n) {
    return (n + 15ull) & ~15ull;
}

constexpr uint8_t kEarlyPart = 3;  // of submit()

bool refuse(std::string &error, const std::string &why) {
    error = why;
    return false;
}

// One dispatch for all positions that route to the same F11 expert. It uses the four-value
// decoder, so it is on where F11Policy qualifies that decoder. STBL_METAL_F11_COLUMNS=1 turns
// it on elsewhere and any other value turns it off.
bool choose_f11_columns(const Dispatcher &d, F11Grouping grouping, bool &grouped, ComputeError &err) {
    const char *option = std::getenv("STBL_METAL_F11_COLUMNS");
    const bool requested = option && !strcmp(option, "1");
    if (grouping == F11Grouping::kNever) {
        grouped = false;
        if (!requested) return true;
        err = {"f11_columns", "STBL_METAL_F11_COLUMNS=1 conflicts with the scalar pair, which runs without grouped F11 columns"};
        return false;
    }
    grouped = option && *option ? requested : F11Policy::selected(d).qualified();
    return true;
}

// The shared kernels for the large BF16 projections of several positions. They are on where they
// were measured. STBL_METAL_BF16_TILES=1 turns them on elsewhere and any other value turns them off.
bool choose_bf16_tiles(const Dispatcher &d) {
    const char *option = std::getenv("STBL_METAL_BF16_TILES");
    return option && *option ? !strcmp(option, "1") : measured_dense(d);
}

}  // namespace

bool load_forward_libraries(Dispatcher &d, const std::string &dense_path, const std::string &qwen_path,
                            bool mtp, ComputeError &err, F11Grouping grouping) {
    bool grouped = false;
    if (!choose_f11_columns(d, grouping, grouped, err)) return false;
    const auto dir = [](const std::string &path) { return path.substr(0, path.find_last_of("/\\") + 1); };
    const auto model = dir(qwen_path);
    if (grouped &&
        !d.load_library(Dispatcher::kF11ColumnsLibrary, dir(dense_path) + "kernels_f11_columns.metal", err)) return false;
    if (choose_bf16_tiles(d) &&
        !d.load_library(kBf16TilesLibrary, dir(dense_path) + "kernels_bf16_tiles.metal", err)) return false;
    return load_column_libraries(d, dir(dense_path) + "kernels_columns.metal", model + "kernels_qwen4_columns.metal", err) &&
           d.load_library(kQwen4GdnColumnsLibrary, model + "kernels_qwen4_gdn_columns.metal", err) &&
           (!mtp || d.load_library("qwen4_mtp", model + "kernels_qwen4_mtp.metal", err));
}

Qwen4Decoder::Qwen4Decoder(const Dispatcher &dispatcher, ExpertStream &stream) : disp_(dispatcher), stream_(stream) {}
Qwen4Decoder::~Qwen4Decoder() {
    const char *stats = std::getenv("STBL_METAL_WAIT_STATS");
    const EarlyExperts &e = early_total_;
    if (!stats || strcmp(stats, "1")) return;
    const char *group = weights_.shape.ple_layer < layers_ ? "main" : "mtp";
    if (counted_lookups_)
        fprintf(stderr, "[metal-fade] %s lookups %llu cpu_us_each %.2f\n", group, static_cast<unsigned long long>(counted_lookups_),
                count_us_ / double(counted_lookups_));
    if (!e.batches) return;
    fprintf(stderr, "[metal-early] %s batches %llu experts %llu jobs %llu gpu_ms %.1f overtaken %llu idle_ms %.1f\n",
            group, static_cast<unsigned long long>(e.batches),
            static_cast<unsigned long long>(e.experts), static_cast<unsigned long long>(e.jobs), e.gpu_us * 1e-3,
            static_cast<unsigned long long>(e.overtaken), e.idle_us * 1e-3);
}

static MoeSublayerShape decoder_moe_shape(const ModelShape &s) {
    MoeSublayerShape shape;
    shape.routed.hidden = static_cast<int32_t>(s.hidden);
    shape.routed.inter = static_cast<int32_t>(s.inter);
    shape.routed.num_experts = s.experts;
    shape.routed.top_k = s.top_k;
    shape.shared_inter = static_cast<int32_t>(s.shared_inter);
    return shape;
}

const DeviceBuffer *Qwen4Decoder::tensor(const std::string &name) const {
    const auto it = weights_.resident.find(name);
    return it == weights_.resident.end() ? nullptr : &it->second;
}

MoeSublayerShape Qwen4Decoder::moe_shape() const {
    return decoder_moe_shape(weights_.shape);
}

bool Qwen4Decoder::open(const Dispatcher &dispatcher,
                        const stbl::metal::weights::WeightStore &store,
                        ExpertStream &stream,
                        DecodeWeights &&weights,
                        const Qwen4DecoderConfig &config,
                        std::unique_ptr<Qwen4Decoder> &out,
                        std::string &error) {
    out.reset();
    error.clear();
    std::unique_ptr<Qwen4Decoder> r(new Qwen4Decoder(dispatcher, stream));
    r->config_ = config;
    r->weights_ = std::move(weights);
    const ModelShape &s = r->weights_.shape;
    r->f11_columns_ = s.hidden == kQwen4RoutedShape.hidden && s.inter == kQwen4RoutedShape.inter &&
                      !dispatcher.library_sha256(Dispatcher::kF11ColumnsLibrary).empty();
    r->layers_ = static_cast<uint32_t>(s.qsa.size());
    const RoutedShape &have = stream.config().shape;
    const MoeSublayerShape moe = r->moe_shape();
    if (moe.routed.hidden != have.hidden || moe.routed.inter != have.inter || moe.routed.num_experts != have.num_experts ||
        moe.routed.top_k != have.top_k) {
        return refuse(error, "the decoder's routed shape is not the stream's");
    }
    if (r->layers_ == 0 || r->layers_ != stream.catalog().layers()) {
        return refuse(error, "the model has " + std::to_string(r->layers_) + " layers, the expert store " +
                                 std::to_string(stream.catalog().layers()));
    }
    if (s.ple_layer >= r->layers_) return refuse(error, "the n-gram layer is not a layer of the model");
    if (config.prefetch_on_fill && (!stream.config().prefetch_round || stream.config().prefetch_round > s.top_k)) {
        return refuse(error, "cache fill requires a prefetch round between one and top_k");
    }
    if (config.decode_guesses) {
        if (config.prefetch_on_fill || config.lookahead)
            return refuse(error, "decode guesses exclude a cache fill and a route capture");
        if (config.decode_guesses > stream.config().prefetch_round)
            return refuse(error, "the prefetch round is below the guesses for a layer");
        r->likely_ = std::make_unique<ExpertGuess>(
            ExpertGuess::Config{r->layers_, s.experts, s.top_k, config.decode_guesses, config.guess_least,
                                stream.config().guess_readers != 0});
        r->spans_.assign(size_t{kForwardWidth + 1} * r->layers_, 0.0f);
    }
    if (config.context == 0) return refuse(error, "a context of no positions");
    if (config.row_threads == 0) return refuse(error, "the row reader needs a thread");
    if (config.kv.hot) {
        // The window is first used at an eviction, perhaps thousands of tokens into a sequence.
        if (config.kv.hot % 4) return refuse(error, "the tiered KV window must be a multiple of four positions");
        if (config.kv.directory.empty()) return refuse(error, "the tiered KV window needs a scratch directory");
        if (dispatcher.library_sha256(kTieredLibrary).empty())
            return refuse(error, std::string("the tiered KV window needs the kernel library ") + kTieredLibrary);
    }

    ComputeError cerr;
    LayerResidentOffsets resident;
    if (!moe_sublayer_layout(moe, config.moe_trace, r->layout_.moe, cerr) || !layer_resident_offsets(moe, resident, cerr)) {
        return refuse(error, cerr.format());
    }
    const uint64_t resident_stride = align16(resident.total_bytes);
    if (!dispatcher.alloc_shared(r->layers_ * resident_stride, r->residents_, cerr)) {
        return refuse(error, "the MoE residents' buffer: " + cerr.format());
    }
    r->routers_.resize(r->layers_);
    r->shareds_.resize(r->layers_);
    uint8_t *staged = static_cast<uint8_t *>(r->residents_.contents());
    for (uint32_t layer = 0; layer < r->layers_; ++layer) {
        LayerResidents residents;
        const uint64_t offset = layer * resident_stride;
        const std::string mlp = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
        if (!take_layer_residents(r->weights_, mlp, layer, moe, residents, cerr) ||
            !copy_layer_residents(residents, moe, staged + offset, resident_stride, cerr) ||
            !describe_layer_residents(r->residents_, offset, moe, r->routers_[layer], r->shareds_[layer], cerr)) {
            return refuse(error, "the residents of layer " + std::to_string(layer) + ": " + cerr.format());
        }
    }
    if (!r->bind_weights(error) || !r->lay_out(error)) return false;
    r->weight_bytes_ = r->residents_.bytes();
    for (const auto &entry : r->weights_.resident) r->weight_bytes_ += entry.second.bytes();
    if (r->weights_.head) r->weight_bytes_ += r->weights_.head->bytes();

    if (!dispatcher.alloc_shared(r->layout_.work_bytes, r->work_, cerr)) {
        // The extra storage is optional and lies at the end of the buffer.
        if (!r->layout_.qsa_workspace) return refuse(error, "the decoder's buffers: " + cerr.format());
        r->layout_.work_bytes = r->layout_.qsa_workspace;
        r->layout_.qsa_workspace = 0;
        r->layout_.qsa_compact = false;
        if (!dispatcher.alloc_shared(r->layout_.work_bytes, r->work_, cerr))
            return refuse(error, "the decoder's buffers: " + cerr.format());
    }
    if (!dispatcher.alloc_shared(r->layout_.state_bytes, r->state_, cerr) ||
        !dispatcher.alloc_shared(align16(uint64_t{s.vocab} * 2 * stream.config().forward_width), r->logits_, cerr)) {
        return refuse(error, "the decoder's buffers: " + cerr.format());
    }

    // The row reads name files by their index in the reader's byte source.
    std::vector<std::string> paths;
    std::vector<stbl::metal::weights::FileId> ids;
    const auto file_of = [&](const stbl::metal::weights::ByteRange &range) {
        stbl::metal::weights::ByteRange mapped = range;
        const auto it = std::find(ids.begin(), ids.end(), range.file_id);
        mapped.file_id = static_cast<uint32_t>(it - ids.begin());
        if (it == ids.end()) {
            ids.push_back(range.file_id);
            paths.push_back(store.file_path(range.file_id));
        }
        return mapped;
    };
    r->sources_.embedding = file_of(r->weights_.embedding);
    for (const auto &range : r->weights_.ngrams) r->sources_.ngrams.push_back(file_of(range));
    r->sources_.hash = r->weights_.hash();
    std::string why;
    if (!r->row_files_.open(paths, config.uncached_rows, why)) return refuse(error, "the row files: " + why);
    cache::ByteSource *row_source = &r->row_files_;
    if (config.row_fault_source) {
        config.row_fault_source->attach(r->row_files_);
        row_source = config.row_fault_source;
    }
    r->rows_ = std::make_unique<engine::RowReader>(*row_source, config.row_threads);

    r->routes_.resize(r->layers_ * stream.config().forward_width);
    r->qsa_entries_.resize(r->layers_);
    r->bind_kv();
    if (r->kv_attention_ && !r->kv_attention_->prepare(dispatcher, s, config.max_cold_groups(), cerr, config.lazy_staging))
        return refuse(error, "the tiered KV workspace: " + cerr.format());
    if (config.kv_trace) {
        config.kv_trace->event("shape", 4ull * s.kv_heads * s.head_dim, s.index_budget / 4);
        config.kv_trace->event("layers", std::count(s.qsa.begin(), s.qsa.end(), true),
                               stream.config().include_mtp || config.draft_q4);
    }
    // Include the store's content checks as well as its source identity. Paths
    // and context length may differ when the same checkpoint is reopened.
    const auto &catalog = store.catalog();
    uint32_t crc = catalog.config_crc32c;
    const auto mix = [&](const std::string &v) { crc = stblcrc::crc32c(crc, v.c_str(), v.size() + 1); };
    mix(catalog.model_type);
    mix(catalog.revision.expected);
    for (const auto &shard : catalog.source_shards) {
        mix(shard.name);
        mix(shard.current_sha256);
        crc = stblcrc::crc32c(crc, &shard.header_crc32c, sizeof shard.header_crc32c);
    }
    r->model_id_ = uint64_t{crc} << 32;
    for (const auto &entry : catalog.resident_store.entries)
        crc = stblcrc::crc32c(crc, &entry.crc_block, sizeof entry.crc_block);
    for (const auto &entry : catalog.expert_store.index_entries)
        crc = stblcrc::crc32c(crc, &entry.crc_orig, sizeof entry.crc_orig);
    r->model_id_ |= crc;
    r->restart();
    out = std::move(r);
    return true;
}

bool Qwen4Decoder::bind_weights(std::string &error, bool mtp) {
    const ModelShape &s = weights_.shape;
    const uint64_t d = s.hidden, all = uint64_t{s.streams} * d, hd = s.head_dim, id = s.index_dim;
    const uint64_t channels = (2ull * s.key_heads + s.value_heads) * s.linear_dim, v = uint64_t{s.value_heads} * s.linear_dim;
    bool ok = true;
    const auto get = [&](const std::string &name, uint64_t words) {
        DeviceSpan span;
        if (!ok) return span;
        const auto it = weights_.resident.find(name);
        if (it == weights_.resident.end() || it->second.bytes() != words * 2) {
            ok = false;
            error = (it == weights_.resident.end() ? "missing tensor " : "wrong size for ") + name;
            return span;
        }
        span.buffer = &it->second;
        return span;
    };
    const auto site = [&](const std::string &prefix, bool inject) {
        SiteWeights w;
        w.norm = get(prefix + "hc_norm.weight", all);
        w.mix.down = get(prefix + "input_mix_weight_down.weight", s.lowrank * all);
        w.mix.up = get(prefix + "input_mix_weight_up.weight", all * s.lowrank);
        if (inject) w.mix.inject = get(prefix + "block_inject_weight.weight", s.streams * all);
        return w;
    };
    const std::string root = mtp ? "mtp." : "model.language_model.";
    if (!mtp && !weights_.head) head_ = get("lm_head.weight", uint64_t{s.vocab} * d);
    mixer_ = site(root + "hyper_connection_mixer.", false);
    layer_weights_.resize(layers_);
    for (uint32_t i = 0; i < layers_ && ok; ++i) {
        LayerWeights &w = layer_weights_[i];
        const std::string base = root + "layers." + std::to_string(i) + ".";
        w.attn = site(base + "attn_hyper_connection.", true);
        w.mlp = site(base + "mlp_hyper_connection.", true);
        if (s.qsa[i]) {
            const std::string a = base + "self_attn.";
            w.qsa.q = get(a + "q_proj.weight", 2 * s.heads * hd * d);
            w.qsa.k = get(a + "k_proj.weight", s.kv_heads * hd * d);
            w.qsa.v = get(a + "v_proj.weight", s.kv_heads * hd * d);
            w.qsa.o = get(a + "o_proj.weight", d * s.heads * hd);
            w.qsa.index_qk = get(a + "indexer.index_qk_proj.weight", (s.index_heads + 1) * id * d);
            w.qsa.q_norm = get(a + "q_norm.weight", hd);
            w.qsa.k_norm = get(a + "k_norm.weight", hd);
            w.qsa.index_q_norm = get(a + "indexer.q_layernorm.weight", id);
            w.qsa.index_k_norm = get(a + "indexer.k_layernorm.weight", id);
        } else {
            const std::string a = base + "linear_attn.";
            w.gdn.qkv = get(a + "in_proj_qkv.weight", channels * d);
            w.gdn.z = get(a + "in_proj_z.weight", v * d);
            w.gdn.a = get(a + "in_proj_a.weight", s.value_heads * d);
            w.gdn.b = get(a + "in_proj_b.weight", s.value_heads * d);
            w.gdn.out = get(a + "out_proj.weight", d * v);
            w.gdn.conv = get(a + "conv1d.weight", channels * 4);
            w.gdn.a_log = get(a + "A_log", s.value_heads);
            w.gdn.dt_bias = get(a + "dt_bias", s.value_heads);
            w.gdn.norm = get(a + "norm.weight", s.linear_dim);
        }
        if (i == s.ple_layer) {
            const std::string p = base + "ple.";
            ple_.key = get(p + "key_proj.weight", all * d);
            ple_.value = get(p + "value_proj.weight", d * d);
            ple_.norm_key = get(p + "norm_key.weight", all);
            ple_.norm_query = get(p + "norm_query.weight", all);
            ple_.norm_conv = get(p + "norm_conv.weight", all);
            ple_.conv = get(p + "conv1d.weight", all * 4);
        }
    }
    return ok;
}

static bool decoder_layout(const Dispatcher &dispatcher, const ModelShape &s, const Qwen4DecoderConfig &config,
                           uint32_t width, bool mtp, DecodeLayout &layout, std::string &error) {
    const auto layers = s.qsa.size();
    ComputeError cerr;
    const bool any_qsa = std::find(s.qsa.begin(), s.qsa.end(), true) != s.qsa.end();
    const bool any_gdn = std::find(s.qsa.begin(), s.qsa.end(), false) != s.qsa.end();
    const bool tiered = config.tiered_kv();
    if (!hc_mix_layout(s, layout.mix, cerr) || !ple_layout(s, layout.ple, cerr) ||
        (any_gdn && (!gdn_layout(s, layout.gdn, cerr) || !gdn_state_layout(s, layout.gdn_state, cerr))) ||
        (any_qsa && (!qsa_layout(s, config.context, layout.qsa, cerr, tiered) ||
                     !qsa_state_layout(s, config.context, layout.qsa_state, cerr,
                                       tiered ? KvCache::rows(config.kv.hot) : 0)))) {
        return refuse(error, cerr.format());
    }
    PleLayout ple;
    GdnLayout gdn;
    QsaLayout qsa;
    if (!ple_columns_layout(s, ple, cerr) ||
        (any_gdn && !gdn_columns_layout(s, gdn, cerr)) ||
        (any_qsa && !qsa_columns_layout(s, config.context, qsa, cerr, tiered))) return refuse(error, cerr.format());
    uint64_t next = 0;
    bool overflow = false;
    const auto take = [&](uint64_t bytes) {
        const uint64_t offset = next;
        if (bytes > UINT64_MAX - 15 || !checked_add_u64(next, align16(bytes), next)) overflow = true;
        return offset;
    };
    const uint64_t vec = uint64_t{s.hidden} * 2 * width, streams = vec * s.streams;
    const auto site = [&](bool inject) {
        SiteArea a;
        a.n = take(streams);
        a.trace = take(kHcTraceBytes * width);
        a.mix = take(layout.mix.total_bytes * width);
        a.x = take(vec);
        if (inject) a.inj = take(uint64_t{s.streams} * 2 * width);
        return a;
    };
    layout.layers.resize(layers);
    for (size_t i = 0; i < layers; ++i) {
        LayerArea &a = layout.layers[i];
        a.h = take(streams);
        if (i == s.ple_layer) {
            a.rows = take(vec);
            a.ple = take(ple.total_bytes);
            a.ple_out = take(streams);
        }
        a.attn = site(true);
        a.body = take(s.qsa[i] ? qsa.total_bytes : gdn.total_bytes);
        a.att = take(vec);
        a.res = take(streams);
        a.mlp = site(true);
        a.moe = take(layout.moe.total_bytes * width);
        a.shared = take(layout.moe.routed * width);
        a.moe_out = take(vec);
        if ((config.lookahead || config.prefetch_on_fill || config.decode_guesses) && i + 1 < layers) a.ahead = take(uint64_t{s.experts} * 2 * width);
    }
    layout.final_h = take(streams);
    layout.final_site = site(false);
    if (!mtp && config.decode_guesses) layout.guess_site = site(false);
    if (any_qsa && supports_compact_qsa(dispatcher, s)) {
        // A ring with evicted rows still attends by block, through KvAttention.
        const bool blocks = tiered && config.context > kFirstParallelQsaPosition && supports_parallel_qsa(dispatcher, s);
        layout.qsa_compact = true;
        layout.qsa_workspace = take(std::max(compact_qsa_layout(s, mtp ? 1 : width).total_bytes,
                                             blocks ? kv_parallel_bytes(s, layout.qsa.max_entries) : 0));
    } else if (!mtp && any_qsa && config.context > kFirstParallelQsaPosition && supports_parallel_qsa(dispatcher, s)) {
        // Without the kernels above the draft layer selects its blocks on the host at every position.
        // A step uses only the start of the first position's part.
        layout.qsa_workspace = take(width * parallel_qsa_column_bytes(s, layout.qsa.max_entries));
    }
    layout.work_bytes = next;

    next = 0;
    layout.state.resize(layers);
    for (size_t i = 0; i < layers; ++i) {
        layout.state[i] = take(s.qsa[i] ? layout.qsa_state.total_bytes : layout.gdn_state.total_bytes);
    }
    layout.ple_ring = take(ple_ring_bytes(s));
    layout.state_bytes = next;
    return !overflow || refuse(error, "decoder layout size overflow");
}

bool Qwen4Decoder::lay_out(std::string &error, bool mtp) {
    return decoder_layout(disp_, weights_.shape, config_, stream_.config().forward_width, mtp, layout_, error);
}

bool decoder_budget_bytes(const Dispatcher &dispatcher, const ModelShape &shape, const Qwen4DecoderConfig &config,
                          uint32_t width, uint32_t drafts, uint64_t &bytes, std::string &error) {
    bytes = 0;
    if (!width || width > kForwardWidth || drafts >= kForwardWidth || shape.qsa.empty() || !config.context ||
        config.context > (uint64_t{1} << 30))
        return refuse(error, "invalid decoder budget dimensions");
    DecodeLayout layout;
    ComputeError err;
    if (!moe_sublayer_layout(decoder_moe_shape(shape), config.moe_trace, layout.moe, err)) return refuse(error, err.format());

    uint64_t total = 0;
    const auto add = [&](uint64_t n) {
        return checked_add_u64(total, n, total) || refuse(error, "decoder budget overflow");
    };
    // Repacking the five MoE tensors replaces their staged copies. Only the extra
    // rows of the padded shared gate increase the resident bytes.
    const uint64_t padding = uint64_t{shape.hidden} * 2 * (kSharedGateRows - 1);
    const auto count = [&](const ModelShape &s, const Qwen4DecoderConfig &cfg, bool mtp) {
        if (!decoder_layout(dispatcher, s, cfg, width, mtp, layout, error)) return false;
        const uint64_t logits = uint64_t{s.vocab} * 2;
        uint64_t extra;
        if (!checked_mul_u64(s.qsa.size(), padding, extra)) return refuse(error, "decoder padding overflow");
        return add(layout.work_bytes) && add(layout.state_bytes) && add(mtp ? logits : align16(logits * width)) && add(extra);
    };
    if (!count(shape, config, false)) return false;
    // All QSA layers, including the draft layer, reuse the main decoder's gather buffers.
    KvStagingLayout staging;
    if (!kv_staging_layout(shape, config.max_cold_groups(), staging, err)) return refuse(error, err.format());
    if (!add(staging.device_bytes) || !add(staging.host_bytes)) return false;
    if (drafts) {
        ModelShape layer;
        auto cfg = config;
        configure_mtp_layer(shape, drafts, layer, cfg);
        if (!count(layer, cfg, true) || !add(uint64_t{shape.hidden} * shape.streams * 2) ||
            (config.draft_q4 && !add(DraftWeights::bytes(shape)))) return false;

        // The MTP inventory omits the shared embedding and head. Experts use the same slot pool.
        for (const auto &t : mtp_tensors(layer)) {
            if (t.kind == WeightKind::kExpert) continue;
            uint64_t size = 2;
            for (uint32_t dim : t.shape)
                if (!checked_mul_u64(size, dim, size)) return refuse(error, "MTP weight size overflow");
            if (!add(size)) return false;
        }
    }
    bytes = total;
    return true;
}

void Qwen4Decoder::bind_kv(std::shared_ptr<KvAttention> workspace) {
    if (!config_.tiered_kv()) return;
    const auto &s = shape();
    const auto &q = layout_.qsa_state;
    kv_attention_ = workspace ? std::move(workspace) : std::make_shared<KvAttention>();
    kv_.resize(layers_);
    for (uint32_t i = 0; i < layers_; ++i) {
        if (!s.qsa[i]) continue;
        auto *base = static_cast<uint8_t *>(state_.contents()) + layout_.state[i];
        kv_[i] = std::make_unique<KvCache>(config_.kv, config_.context, size_t{s.kv_heads} * s.head_dim * 2,
                                           base + q.keys, base + q.values, config_.kv_trace != nullptr);
    }
}

bool Qwen4Decoder::prepare_kv_staging(std::string &error) {
    if (!kv_attention_) return true;
    ComputeError err;
    return kv_attention_->ensure(disp_, err) || refuse(error, "the tiered KV workspace: " + err.format());
}

std::array<uint64_t, 8> Qwen4Decoder::kv_stats() const {
    std::array<uint64_t, 8> out{config_.kv.hot};
    const auto add = [&](const Qwen4Decoder &d) {
        const auto &s = d.shape();
        const auto rows = d.kv_.empty() ? d.config_.context : KvCache::rows(d.config_.kv.hot);
        out[4] += rows * s.kv_heads * s.head_dim * 4 * std::count(s.qsa.begin(), s.qsa.end(), true);
        if (d.kv_attention_) out[5] = d.kv_attention_->bytes();
        for (const auto &kv : d.kv_) {
            if (!kv) continue;
            out[1] += kv->cold();
            out[2] += kv->reads();
            out[3] += kv->writes();
            out[6] += kv->read_ns();
            out[7] += kv->write_ns();
        }
    };
    add(*this);
    if (mtp_) add(mtp_->layer_);
    return out;
}

void Qwen4Decoder::reset_kv() {
    for (const auto &kv : kv_) if (kv) kv->reset();
}

void Qwen4Decoder::commit_kv(uint32_t layer, uint64_t first, uint32_t keep) {
    if (!kv_.empty() && kv_[layer]) kv_[layer]->commit(first, keep);
}

void Qwen4Decoder::abandon_rows(uint64_t ticket) {
    if (rows_->cancel(ticket, 0) == engine::RowWait::kTimedOut) late_rows_.push_back(ticket);
}

bool Qwen4Decoder::recover(std::string &error) {
    if (!failed_) return true;
    if (uncertain_) return refuse(error, "the completion of a submission was not reported, so the device may still use the buffers; open the model again");
    while (!late_rows_.empty()) {
        if (rows_->cancel(late_rows_.back(), config_.row_wait_ms) == engine::RowWait::kTimedOut)
            return refuse(error, "a row read of the failed token still runs after " + std::to_string(config_.row_wait_ms) + " ms");
        late_rows_.pop_back();
    }
    failed_ = false;
    return true;
}

void Qwen4Decoder::restart() {
    std::string why;
    try {
        if (mtp_) mtp_->restart();
        if (!recover(why)) throw std::runtime_error("cannot start over: " + why);
    } catch (...) {
        failed_ = true;  // neither sequence may go on with half of the pair restarted
        throw;
    }
    const ModelShape &s = weights_.shape;
    uint8_t *state = static_cast<uint8_t *>(state_.contents());
    reset_kv();
    // The QSA caches are written before they are read. The recurrent states, the convolution
    // histories and the n-gram ring are read from the first position on.
    for (uint32_t i = 0; i < layers_; ++i) {
        if (!s.qsa[i]) memset(state + layout_.state[i], 0, static_cast<size_t>(layout_.gdn_state.total_bytes));
    }
    memset(state + layout_.ple_ring, 0, static_cast<size_t>(ple_ring_bytes(s)));
    position_ = 0;
    history_.clear();
    columns_ = pending_ = 0;
    reversible_ = false;
    trace_new_sequence("reset");
}

void Qwen4Decoder::attach_mtp(std::unique_ptr<MtpDecoder> mtp, bool norm_per_stream) {
    mtp_ = std::move(mtp);
    session_layout_ = norm_per_stream ? 3 : 2;
}

void Qwen4Decoder::session_kv(engine::SessionState &file, uint32_t layer, size_t positions) const {
    const auto &s = shape();
    const auto &q = layout_.qsa_state;
    auto *base = static_cast<uint8_t *>(state_.contents()) + layout_.state[layer];
    if (!kv_.empty()) kv_[layer]->session(file, positions);
    else {
        const auto bytes = positions * s.kv_heads * s.head_dim * 2;
        file.add(base + q.keys, bytes);
        file.add(base + q.values, bytes);
    }
    // Only the partial group's projections survive. Older rows are pooled.
    file.add(base + q.ring, (positions % s.index_ratio) * (s.index_heads + 1) * s.index_dim * 2);
    file.add(base + q.pooled, (positions / s.index_ratio) * s.index_dim * 2);
}

engine::SessionState Qwen4Decoder::session(size_t positions) const {
    if (failed_ || !lease_.empty()) throw std::runtime_error("decoder is not idle or failed during a step");
    const auto &s = shape();
    auto *base = static_cast<uint8_t *>(state_.contents());
    engine::SessionState file(session_layout_, model_id_);
    for (uint32_t i = 0; i < layers_; ++i) {
        auto *layer = base + layout_.state[i];
        if (!s.qsa[i]) {
            file.add(layer, layout_.gdn_state.total_bytes);
            continue;
        }
        session_kv(file, i, positions);
    }
    file.add(base + layout_.ple_ring, ple_ring_bytes(s));
    if (mtp_) mtp_->session(file, positions);
    return file;
}

size_t Qwen4Decoder::state_size() const { return session(position_).bytes(position_); }

size_t Qwen4Decoder::save_state(void *dst, size_t capacity) {
    if (!dst || capacity < state_size()) throw std::runtime_error("state buffer too small");
    std::string why;
    if (!commit(why)) throw std::runtime_error(why);
    // The image has no flush time. Continuing here must draft as a reload would.
    if (mtp_) mtp_->discard_flush_time();
    return session(position_).save(history_, dst, capacity);
}

void Qwen4Decoder::load_state(const void *src, size_t length) {
    const size_t pos = engine::SessionState(session_layout_, model_id_).position(src, length, config_.context);
    if (mtp_) mtp_->validate_session(src, length);
    if (failed_ || (mtp_ && mtp_->failed())) restart();
    session(pos).load(src, length, pos, shape().vocab, history_);
    if (mtp_) mtp_->loaded(pos);
    columns_ = pending_ = 0;
    reversible_ = false;
    position_ = pos;
    trace_new_sequence("load");
}

bool Qwen4Decoder::encode_routed(uint32_t layer, CommandBatch &batch, ComputeError &err, bool early) {
    STBL_PREFILL_OBSERVE(trace->mark(batch, "routed"));
    ForwardProfile::Scope timer(batch, forward_profile_ ? &forward_profile_->layers[layer].routed : nullptr);
    const LayerArea &a = layout_.layers[layer];
    const uint64_t vec = uint64_t{weights_.shape.hidden} * 2;
    // Every encode is against slots the lease pins now: ready, holding the routed keys, of the
    // leased generation. A slot the cache gave to another key since would hold other weights.
    std::string why;
    if (lease_.empty() || lease_layer_ != layer || lease_position_ != position_ ||
        !stream_.ready_slots(lease_, slots_, why, early)) {
        err.field = "lease";
        err.message = why.empty() ? "no lease of layer " + std::to_string(layer) + "'s routes for this forward" : why;
        return false;
    }
    if (columns_) return encode_union(layer, batch, err, early);
    MoeSublayerRequest req;
    req.shape = moe_shape();
    req.parts = early ? kMoePartRouted : kMoePartRouted | kMoePartCombine;
    if (!set_routes(req, routes_[layer], err)) return false;
    req.slots = slots_.data();
    req.slot_count = slots_.size();
    req.ranks = early ? early_ranks_[0] : ~early_ranks_[0];
    req.sum = !early;
    req.gate_up_variant = config_.gate_up_variant;
    req.down_variant = config_.down_variant;
    req.shared = &shareds_[layer];
    req.router = &routers_[layer];
    req.input = &work_;
    req.input_slice = work_.slice(a.mlp.x, vec);
    req.scratch = &work_;
    req.scratch_slice = work_.slice(a.moe, layout_.moe.total_bytes);
    req.output = &work_;
    req.output_slice = work_.slice(a.moe_out, vec);
    req.trace_flags = config_.moe_trace;
    MoeSublayerPlan plan;
    return encode_moe_sublayer(disp_, batch, req, plan, err);
}

bool Qwen4Decoder::encode_entry(uint32_t layer, CommandBatch &batch, ComputeError &err) const {
    STBL_PREFILL_OBSERVE(trace->mark(batch, "entry"));
    ForwardProfile::Scope timer(batch, forward_profile_ ? &forward_profile_->layers[layer].entry : nullptr);
    const ModelShape &s = weights_.shape;
    const LayerArea &a = layout_.layers[layer];
    const LayerWeights &w = layer_weights_[layer];
    const bool ple = layer == s.ple_layer;
    if (layer > 0) {
        // The write-back of the layer before. Its norm belongs to this layer's first site, which
        // the n-gram layer takes after its update instead.
        const LayerArea &prev = layout_.layers[layer - 1];
        HcCombineNormView v;
        v.combine.x = at(prev.res), v.combine.o = at(prev.moe_out), v.combine.inj = at(prev.mlp.inj), v.combine.out = at(a.h);
        if (tile_) v.combine.x = tile_->res, v.combine.o = tile_->out, v.combine.inj = tile_->inj;
        v.weight = w.attn.norm, v.n = at(a.attn.n), v.trace = at(a.attn.trace);
        if (columns_) {
            if (ple ? !encode_hc_combine_columns(disp_, batch, s, v.combine, columns_, err)
                    : !encode_hc_combine_norm_columns(disp_, batch, s, v, columns_, err)) return false;
        } else if (ple ? !encode_hc_combine(disp_, batch, s, v.combine, err) : !encode_hc_combine_norm(disp_, batch, s, v, err)) return false;
    }
    if (ple) {
        ForwardProfile::Scope update(batch, forward_profile_ ? &forward_profile_->layers[layer].ple : nullptr);
        STBL_PREFILL_OBSERVE(trace->mark(batch, "ple"));
        PleView p;
        p.weights = ple_;
        p.x = at(a.h), p.rows = at(a.rows), p.ring = {&state_, layout_.ple_ring}, p.scratch = at(a.ple), p.out = at(a.ple_out);
        p.position = position_;
        if (tile_) p.history = tile_->ple_history;
        if (columns_ ? !encode_ple_columns(disp_, batch, s, p, columns_, err) : !encode_ple(disp_, batch, s, p, err)) return false;
        STBL_PREFILL_OBSERVE(trace->mark(batch, "entry"));
    }
    if (layer == 0 || ple) {
        HcNormView n;
        n.order = HcSumOrder::kColumns;
        n.x = at(ple ? a.ple_out : a.h), n.weight = w.attn.norm, n.n = at(a.attn.n), n.trace = at(a.attn.trace);
        if (columns_ ? !encode_hc_norm_columns(disp_, batch, s, n, columns_, err) : !encode_hc_norm(disp_, batch, s, n, err)) return false;
    }
    HcMixView m;
    m.weights = w.attn.mix;
    m.n = at(a.attn.n), m.scratch = at(a.attn.mix), m.x = at(a.attn.x), m.inj = at(a.attn.inj);
    return columns_ ? encode_hc_mix_columns(disp_, batch, s, m, columns_, err) : encode_hc_mix(disp_, batch, s, m, err);
}

QsaView Qwen4Decoder::qsa_view(uint32_t layer, uint64_t position) const {
    const LayerArea &a = layout_.layers[layer];
    QsaView v;
    v.weights = layer_weights_[layer].qsa;
    v.x = at(a.attn.x), v.state = {&state_, layout_.state[layer]}, v.scratch = at(a.body), v.out = at(a.att);
    v.position = position, v.context = config_.context;
    v.wide = columns_ > kForwardWidth;
    if (!kv_.empty()) {
        v.kv_rows = KvCache::rows(config_.kv.hot);
        v.kv_position = kv_[layer]->offset(position);
    }
    return v;
}

void Qwen4Decoder::trace_selection(const char *phase, uint32_t layer) const {
    const auto *scratch = static_cast<const uint8_t *>(work_.contents()) + layout_.layers[layer].body;
    const auto width = columns_ ? columns_ : 1;
    for (uint32_t i = 0; i < width; ++i) {
        const auto at = qsa_blocks_offset(layout_.qsa, columns_ != 0, i, columns_ > kForwardWidth);
        config_.kv_trace->selection(phase, layer, position_ + i, i, width,
                                    reinterpret_cast<const uint32_t *>(scratch + at), qsa_entries_[layer][i]);
    }
}

void Qwen4Decoder::trace_new_sequence(const char *event) {
    if (!config_.kv_trace) return;
    try {
        config_.kv_trace->event(event, position_, 0);
    } catch (const std::exception &e) {
        fprintf(stderr, "stbl: the KV trace is incomplete and stops here: %s\n", e.what());
        config_.kv_trace.reset();
        if (mtp_) mtp_->layer_.config_.kv_trace.reset();
    }
}

bool Qwen4Decoder::encode_selected(uint32_t layer, const QsaView &v, CommandBatch &batch, ComputeError &err,
                                  bool next_prefill_tile) {
    const auto *counts = qsa_entries_[layer].data();
    if (gather_kv(layer)) {
        // The GPU selector is limited by absolute position. Once the host
        // selects, only the number of selected blocks limits the partials.
        DeviceSpan parallel;
        if (layout_.qsa_workspace && v.position >= kFirstParallelQsaPosition &&
            kv_parallel_bytes(shape(), layout_.qsa.max_entries) <= layout_.work_bytes - layout_.qsa_workspace &&
            supports_parallel_qsa(disp_, shape()))
            parallel = at(layout_.qsa_workspace);
        return kv_attention_->encode(disp_, batch, shape(), v, *kv_[layer], columns_, counts, err, parallel, next_prefill_tile);
    }
    if (layout_.qsa_compact)
        return encode_compact_qsa(disp_, batch, shape(), v, columns_, counts, at(layout_.qsa_workspace), err);
    if (layout_.qsa_workspace) {
        const auto needed = resident_qsa_bytes(shape(), v, columns_, counts);
        if (needed && needed <= layout_.work_bytes - layout_.qsa_workspace)
            return encode_resident_qsa(disp_, batch, shape(), v, columns_, counts, at(layout_.qsa_workspace), err);
    }
    if (columns_) return encode_qsa_attention_columns(disp_, batch, shape(), v, columns_, counts, err);
    return encode_qsa_attention(disp_, batch, shape(), v, counts[0], err);
}

bool Qwen4Decoder::read_parallel_blocks(uint32_t layer, uint32_t count, std::string &why) {
    const ModelShape &s = weights_.shape;
    if (layout_.qsa_compact) {
        ComputeError err;
        if (read_compact_blocks(s, qsa_view(layer), columns_, at(layout_.qsa_workspace), qsa_entries_[layer].data(), err)) return true;
        why = err.message;
        return false;
    }
    const auto *parts = static_cast<const uint8_t *>(work_.contents()) + layout_.qsa_workspace;
    const uint64_t stride = parallel_qsa_column_bytes(s, layout_.qsa.max_entries);
    for (uint32_t j = 0; j < count; ++j) {
        uint32_t &entries = qsa_entries_[layer][j];
        memcpy(&entries, parts + j * stride, sizeof entries);
        if (entries && entries <= (position_ + j) / kQsaKeyBlock + 1) continue;
        why = !entries && qsa_selects(s, position_ + j) ? "indexer score is not finite" : "invalid device block count";
        return false;
    }
    return true;
}

bool Qwen4Decoder::encode_attention(uint32_t layer, bool front, bool back, CommandBatch &batch, ComputeError &err,
                                   bool parallel, bool next_prefill_tile) {
    STBL_PREFILL_OBSERVE(trace->mark(batch, weights_.shape.qsa[layer] ? "qsa" : "gdn"));
    ForwardProfile::Scope timer(batch, forward_profile_ ? &forward_profile_->layers[layer].attention : nullptr);
    const ModelShape &s = weights_.shape;
    const LayerArea &a = layout_.layers[layer];
    if (!s.qsa[layer]) {
        GdnView v;
        v.weights = layer_weights_[layer].gdn;
        v.x = at(a.attn.x), v.state = {&state_, layout_.state[layer]}, v.scratch = at(a.body), v.out = at(a.att);
        v.position = position_;
        v.wide = columns_ > kForwardWidth;
        return columns_ ? encode_gdn_columns(disp_, batch, s, v, columns_, err) : encode_gdn(disp_, batch, s, v, err);
    }
    const QsaView v = qsa_view(layer);
    if (columns_) {
        if (front && !encode_qsa_front_columns(disp_, batch, s, v, columns_, err)) return false;
        if (!back) return true;
        if (parallel && layout_.qsa_compact)
            return encode_compact_qsa(disp_, batch, s, v, columns_, nullptr, at(layout_.qsa_workspace), err);
        if (parallel) return encode_parallel_qsa_columns(disp_, batch, s, v, columns_, at(layout_.qsa_workspace), err);
        return encode_selected(layer, v, batch, err, next_prefill_tile);
    }
    if (front && !encode_qsa_front(disp_, batch, s, v, err)) return false;
    if (!back) return true;
    if (parallel && layout_.qsa_compact)
        return encode_compact_qsa(disp_, batch, s, v, columns_, nullptr, at(layout_.qsa_workspace), err);
    if (parallel) return encode_parallel_qsa(disp_, batch, s, v, at(layout_.qsa_workspace), err);
    // A split submission already has the list written by the host.
    if (front && !qsa_write_blocks(s, v, qsa_entries_[layer][0], err)) return false;
    return encode_selected(layer, v, batch, err);
}

bool Qwen4Decoder::encode_exit(uint32_t layer, bool project_next, CommandBatch &batch, ComputeError &err) const {
    STBL_PREFILL_OBSERVE(trace->mark(batch, "exit"));
    ForwardProfile::Scope timer(batch, forward_profile_ ? &forward_profile_->layers[layer].exit : nullptr);
    const ModelShape &s = weights_.shape;
    const LayerArea &a = layout_.layers[layer];
    const LayerWeights &w = layer_weights_[layer];
    const uint64_t vec = uint64_t{s.hidden} * 2;
    HcCombineNormView v;
    v.combine.x = at(layer == s.ple_layer ? a.ple_out : a.h), v.combine.o = at(a.att), v.combine.inj = at(a.attn.inj);
    v.combine.out = tile_ ? tile_->res : at(a.res);
    v.weight = w.mlp.norm, v.n = at(a.mlp.n), v.trace = at(a.mlp.trace);
    if (columns_ ? !encode_hc_combine_norm_columns(disp_, batch, s, v, columns_, err)
                 : !encode_hc_combine_norm(disp_, batch, s, v, err)) return false;
    HcMixView m;
    m.weights = w.mlp.mix;
    m.n = at(a.mlp.n), m.scratch = at(a.mlp.mix), m.x = at(a.mlp.x), m.inj = at(a.mlp.inj);
    if (tile_) m.x = tile_->x, m.inj = tile_->inj;
    if (columns_ ? !encode_hc_mix_columns(disp_, batch, s, m, columns_, err) : !encode_hc_mix(disp_, batch, s, m, err)) return false;
    ForwardProfile::Scope projections(batch, forward_profile_ ? &forward_profile_->layers[layer].router_shared : nullptr);
    STBL_PREFILL_OBSERVE(trace->mark(batch, "router_shared"));
    const bool guess = project_next && layout_.guess_site.n;
    if (columns_) return encode_shared_columns(layer, project_next && !guess, batch, err) && (!guess || encode_ahead(layer, batch, err));

    RouterRequest router;
    router.shape = moe_shape();
    router.router = &routers_[layer];
    router.input = &work_;
    router.input_slice = work_.slice(a.mlp.x, vec);
    router.scratch = &work_;
    router.scratch_slice = work_.slice(a.moe, layout_.moe.total_bytes);
    router.trace_flags = config_.moe_trace;
    RouterPlan router_plan;
    if (!encode_router(disp_, batch, router, router_plan, err)) return false;

    MoeSublayerRequest req;
    req.shape = router.shape;
    req.parts = kMoePartShared;
    req.shared = &shareds_[layer];
    req.router = &routers_[layer];
    req.input = router.input;
    req.input_slice = router.input_slice;
    req.scratch = router.scratch;
    req.scratch_slice = router.scratch_slice;
    req.trace_flags = config_.moe_trace;
    MoeSublayerPlan plan;
    if (!encode_moe_sublayer(disp_, batch, req, plan, err)) return false;
    if (!project_next) return true;
    if (guess) return encode_ahead(layer, batch, err);
    const ReadyProjection &ahead = routers_[layer + 1].weights;
    return encode_projection(disp_, batch, s.experts, s.hidden, {ahead.weights, ahead.weights_slice.offset_bytes}, at(a.mlp.x), at(a.ahead), err);
}

bool Qwen4Decoder::encode_ahead(uint32_t layer, CommandBatch &batch, ComputeError &err) const {
    const ModelShape &s = weights_.shape;
    const LayerArea &a = layout_.layers[layer];
    const SiteArea &g = layout_.guess_site;
    const LayerWeights &w = layer_weights_[layer + 1];
    HcNormView n;
    n.order = HcSumOrder::kPacks;
    n.x = at(a.res), n.weight = w.mlp.norm, n.n = at(g.n), n.trace = at(g.trace);
    HcMixView m;
    m.weights = w.mlp.mix, m.weights.inject = {};  // the router needs only the mixed vector
    m.n = at(g.n), m.scratch = at(g.mix), m.x = at(g.x);
    const ReadyProjection &r = routers_[layer + 1].weights;
    const DeviceSpan weights{r.weights, r.weights_slice.offset_bytes};
    if (columns_)
        return encode_hc_norm_columns(disp_, batch, s, n, columns_, err) && encode_hc_mix_columns(disp_, batch, s, m, columns_, err) &&
               encode_projection_columns(disp_, batch, {s.experts, s.hidden, weights, at(g.x), at(a.ahead), {}}, columns_, err);
    return encode_hc_norm(disp_, batch, s, n, err) && encode_hc_mix(disp_, batch, s, m, err) &&
           encode_projection(disp_, batch, s.experts, s.hidden, weights, at(g.x), at(a.ahead), err);
}

const uint16_t *Qwen4Decoder::lookahead(uint32_t layer) const {
    if (!config_.lookahead || layer + 1 >= layers_) return nullptr;
    return reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(work_.contents()) + layout_.layers[layer].ahead);
}

bool Qwen4Decoder::encode_head(CommandBatch &batch, ComputeError &err, bool project) const {
    STBL_PREFILL_OBSERVE(trace->mark(batch, "head"));
    ForwardProfile::Scope timer(batch, forward_profile_ ? &forward_profile_->head : nullptr);
    const ModelShape &s = weights_.shape;
    const LayerArea &last = layout_.layers[layers_ - 1];
    const SiteArea &f = layout_.final_site;
    HcCombineNormView v;
    v.combine.x = at(last.res), v.combine.o = at(last.moe_out), v.combine.inj = at(last.mlp.inj), v.combine.out = at(layout_.final_h);
    v.weight = mixer_.norm, v.n = at(f.n), v.trace = at(f.trace);
    if (columns_ ? !encode_hc_combine_norm_columns(disp_, batch, s, v, columns_, err)
                 : !encode_hc_combine_norm(disp_, batch, s, v, err)) return false;
    HcMixView m;
    m.weights = mixer_.mix;
    m.n = at(f.n), m.scratch = at(f.mix), m.x = at(f.x);
    if (columns_ ? !encode_hc_mix_columns(disp_, batch, s, m, columns_, err)
                 : !encode_hc_mix(disp_, batch, s, m, err)) return false;
    return !project || project_head(batch, err);
}

bool Qwen4Decoder::project_head(CommandBatch &batch, ComputeError &err) const {
    STBL_PREFILL_OBSERVE(trace->mark(batch, "vocabulary"));
    const auto &s = shape();
    const auto x = at(layout_.final_site.x);
    if (weights_.head) return weights_.head->encode(disp_, batch, s.vocab, std::max(columns_, 1u), x, {&logits_, 0}, err);
    if (columns_) return encode_projection_columns(disp_, batch, {s.vocab, s.hidden, head_, x, {&logits_, 0}, {}}, columns_, err);
    return encode_projection(disp_, batch, s.vocab, s.hidden, head_, x, {&logits_, 0}, err);
}

bool Qwen4Decoder::drain_early() {
    if (!early_.in_flight()) return true;
    GemvTiming timing;
    ComputeError ignored;
    disp_.wait(early_, timing, ignored);
    return !early_.in_flight();
}

void Qwen4Decoder::end_sequence(bool uncertain) {
    failed_ = true;
    // The early batch reads slots that are given up below and writes buffers that a restart uses.
    uncertain |= !drain_early();
    uncertain_ |= uncertain;
    // A failed step has no next acquire to retire its speculative holds.
    if (guess_ || likely_ || config_.prefetch_on_fill) stream_.cache().drop_prefetch();
    if (likely_) stream_.cache().expect_lookup(Clock::time_point::max());
    if (!lease_.empty()) {
        // Only a batch that did not report its completion may still read the slots.
        if (uncertain) stream_.cache().quarantine(lease_);
        else stream_.cache().release(lease_);
    }
}

bool Qwen4Decoder::fail(uint32_t layer, const char *stage, const std::string &why, std::string &error, bool uncertain) {
    end_sequence(uncertain);
    error = "token at position " + std::to_string(position_) + ", layer " + std::to_string(layer) + ", stage " + stage + ": " + why;
    return false;
}

bool Qwen4Decoder::prefetch_likely(uint32_t layer, uint32_t columns, DecodeTokenReport &report, std::string &why) {
    cache::ExpertCache &slots = stream_.cache();
    slots.missing(0, layer, missing_);
    const auto *ahead = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(work_.contents()) + layout_.layers[layer - 1].ahead);
    const auto &experts = likely_->pick(layer, ahead, columns, missing_);
    if (experts.empty()) return true;
    std::vector<cache::ExpertKey> keys;
    for (uint32_t e : experts) keys.push_back({0, layer, e});
    report.guesses += static_cast<uint32_t>(keys.size());
    return slots.prefetch(keys.data(), static_cast<uint32_t>(keys.size()), why, cache::ExpertCache::Admission::kAllowEviction,
                          likely_->chances().data());
}

std::chrono::microseconds Qwen4Decoder::usual_span(uint32_t columns, uint32_t layer) const {
    const float own = spans_[size_t{columns} * layers_ + layer];
    return std::chrono::microseconds(static_cast<int64_t>(own > 0.0f ? own : spans_[layer]));
}

void Qwen4Decoder::note_span(uint32_t columns, uint32_t layer, Clock::duration span) {
    const float us = std::chrono::duration<float, std::micro>(span).count();
    float &own = spans_[size_t{columns} * layers_ + layer];
    own += own > 0.0f ? (us - own) / 4 : us;
    spans_[layer] = us;
}

void Qwen4Decoder::learn_later() noexcept {
    if (later_.layer == UINT32_MAX) return;
    likely_->learn_offset(later_.layer, later_.logits, later_.columns);
    later_ = {};
}

void Qwen4Decoder::count_uses(const uint16_t *logits, uint32_t columns) {
    cache::ExpertCache &slots = stream_.cache();
    const std::vector<cache::LeasedSlot> &leased = lease_.slots();
    if (leased.empty() || !slots.learns()) return;
    const auto start = Clock::now();
    float weights[kMaxRouterExperts] = {};
    if (logits) near_routes(logits, columns, shape().experts, shape().top_k, weights);
    uint32_t missed = 0;
    for (const cache::LeasedSlot &s : leased) {
        weights[s.key.expert] = 1.0f;
        missed += !s.cached || s.prefetched;
    }
    slots.learn(leased[0].key.group, leased[0].key.layer, weights, static_cast<uint32_t>(leased.size()), missed);
    ++counted_lookups_;
    count_us_ += us_since(start);
}

bool Qwen4Decoder::release_routes(std::string &error) {
    if (lease_.empty()) return true;
    if (!lease_read_) {
        error = "the batch that reads the routed slots of layer " + std::to_string(lease_layer_) + " has not completed";
        return false;
    }
    stream_.cache().release(lease_);
    return true;
}

bool Qwen4Decoder::submit_early(uint32_t layer, DecodeTokenReport &report, std::string &error) {
    early_ranks_ = {};
    if (!config_.early_jobs) return true;
    const std::vector<cache::LeasedSlot> &slots = lease_.slots();
    std::array<uint32_t, kForwardWidth> ranks = {};
    uint32_t experts = 0, jobs = 0;
    for (uint32_t i = 0; i < slots.size(); ++i) {  // in the order of union_, or of the ranks of a single position
        if (!slots[i].ready) continue;
        ++experts;
        if (!columns_) ranks[0] |= 1u << i, ++jobs;
        else for (const auto &pair : union_[i].pairs) ranks[pair.column] |= 1u << pair.rank, ++jobs;
    }
    if (experts == slots.size() || jobs < config_.early_jobs) return true;
    early_ranks_ = ranks;
    const Encode encode = [&](CommandBatch &batch, ComputeError &err) { return encode_routed(layer, batch, err, true); };
    if (!submit(layer + 1, kEarlyPart, true, encode, report, error)) return false;
    for (EarlyExperts *e : {&report.early, &early_total_}) ++e->batches, e->experts += experts, e->jobs += jobs;
    return true;
}

bool Qwen4Decoder::complete(CommandBatch &batch, uint32_t layer, GemvTiming &timing, std::string &error) {
    ComputeError cerr;
    bool completed = disp_.wait(batch, timing, cerr);
    if (completed && device_fault_ && device_fault_(position_, layer)) {
        completed = false;
        cerr = {"command_batch", "injected: the GPU reported an error"};
    }
    if (!completed) {
        // wait() reports a GPU error after the batch has ended: nothing uses the buffers any more,
        // so the sequence can start over.
        submitted_ = batch.in_flight();
        return fail(layer, "wait", cerr.format(), error, submitted_);
    }
    if (wait_fault_ && !wait_fault_(position_, layer)) return fail(layer, "wait", "injected: the completion was not reported", error, true);
    return true;
}

bool Qwen4Decoder::submit(uint32_t layer, uint8_t part, bool reads_slots, const Encode &encode, DecodeTokenReport &report, std::string &error) try {
    const bool early = part == kEarlyPart;
    CommandBatch own;
    CommandBatch &batch = early ? early_ : own;
    ComputeError cerr;
    double encode_us = 0.0;
    Clock::time_point commit_start;
    for (uint32_t attempt = 0;; ++attempt) {
        const auto start = Clock::now();
        if (!disp_.begin_batch(batch, cerr)) return fail(layer, "encode", cerr.format(), error);
        STBL_PREFILL_OBSERVE(trace->begin());
        if (!encode(batch, cerr)) return fail(layer, "encode", cerr.format(), error);
        STBL_PREFILL_OBSERVE(trace->mark(batch, "end"));
        encode_us += us_since(start);
        if (reads_slots && hook_) hook_(position_, layer - 1, attempt, slots_);
        if (forward_profile_) commit_start = Clock::now();
        STBL_PREFILL_OBSERVE(trace->commit_start = Clock::now());
        if (early ? disp_.commit_early(batch, cerr) : early_.in_flight() ? disp_.commit_after(batch, early_, cerr)
                                                                         : disp_.commit(batch, cerr)) break;
        if (cerr.field != "f11_binding" || attempt != 0 || !reads_slots) return fail(layer, "commit", cerr.format(), error);
        ++report.rebuilt_batches;
    }
    if (early) {
        early_start_ = Clock::now();
        report.encode_us += encode_us;
        // Its GPU time is not known yet and goes to the report only.
        STBL_PREFILL_OBSERVE(trace->committed(batch, encode_us));
        return true;
    }
    submitted_ = true;
    STBL_PREFILL_OBSERVE(trace->committed(batch, encode_us));
    GemvTiming timing;
    const auto wait_start = forward_profile_ ? Clock::now() : Clock::time_point{};
    STBL_PREFILL_OBSERVE(trace->wait_start = Clock::now());
    learn_later();
    if (!complete(batch, layer, timing, error)) return false;
    STBL_PREFILL_OBSERVE(trace->completed(batch, timing.dispatches, timing.gpu_seconds * 1e6, timing.end_seconds * 1e6));
    if (forward_profile_) {
        const double commit_us = std::chrono::duration<double, std::micro>(wait_start - commit_start).count();
        forward_profile_->submits.push_back({timing.dispatches, commit_us, us_since(wait_start)});
    }
    if (early_.in_flight()) {
        // The device ran it first, so this does not block. Its error would make the batch above meaningless.
        GemvTiming before;
        if (!complete(early_, layer, before, error)) return false;
        STBL_PREFILL_OBSERVE(trace->completed(early_, before.dispatches, before.gpu_seconds * 1e6, before.end_seconds * 1e6));
        const double idle_us = std::chrono::duration<double, std::micro>(loaded_at_ - early_start_).count() - before.end_seconds * 1e6;
        report.dispatches += before.dispatches;
        report.gpu_us += before.gpu_seconds * 1e6;
        for (EarlyExperts *e : {&report.early, &early_total_}) {
            e->gpu_us += before.gpu_seconds * 1e6;
            e->overtaken += idle_us < 0.0;
            e->idle_us += std::max(idle_us, 0.0);
        }
    }
    submitted_ = false;
    if (reads_slots) lease_read_ = true;
    ++report.batches;
    report.dispatches += timing.dispatches;
    report.gpu_us += timing.gpu_seconds * 1e6;
    report.batch_us += timing.wall_seconds * 1e6;
    report.encode_us += encode_us;
    report.batch_times.push_back({layer, part, static_cast<float>(timing.gpu_seconds * 1e6), static_cast<float>(timing.wall_seconds * 1e6),
                                  static_cast<float>(encode_us), static_cast<float>(us_since(token_start_))});
    return true;
} catch (...) {
    // Only here is it known whether the batch may still run. Settle the lease before a caller
    // unwinds: steps, layer prefill, commit() and the draft head would release it as idle.
    end_sequence(submitted_);
    throw;
}

bool Qwen4Decoder::step(int64_t token, int32_t &next, DecodeTokenReport &report, std::string &error) {
    return run(&token, 1, &next, report, error, false, nullptr);
}

bool Qwen4Decoder::forward(const int64_t *tokens, uint32_t count, int32_t *next, DecodeTokenReport &report, std::string &error) {
    return run(tokens, count, next, report, error, true, nullptr);
}

bool Qwen4Decoder::PromptPrefix::forward(const int64_t *tokens, uint32_t count, DecodeTokenReport &report, std::string &error) {
    int32_t unused[kForwardWidth];
    return decoder_.run(tokens, count, unused, report, error, true, this);
}

// A conservative bound for the original 2048-term dot product. Both
// operands below 2^32 imply a sum of magnitudes below 2^75. Even allowing
// a factor of two for all FP32 rounding leaves ample BF16 exponent range.
// An outlier, infinity or NaN must take the usual projection and logit scan.
constexpr uint16_t kBoundedWord = 0x4f80;  // 2^32
static bool bounded_bf16(const DeviceSpan &span, size_t words) {
    auto *p = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(span.buffer->contents()) + span.offset_bytes);
    uint16_t maximum = 0;
    for (size_t i = 0; i < words; ++i) maximum = std::max(maximum, static_cast<uint16_t>(p[i] & 0x7fffu));
    return maximum < kBoundedWord;
}

bool Qwen4Decoder::bounded_head() const {
    constexpr char measured[] = "a39085a683af6e32cfcad92c3a97440f532baba84a9a34a97eab7a11ea3cc282";
    const auto &caps = disp_.device_caps();
    const auto &settings = disp_.compiler_settings();
    const auto &s = shape();
    bool supported = s.vocab == 248320;
#ifdef STBL_DECODE_FIXTURE
    supported |= s.vocab == 128;  // Same dot-product length in the four-layer fixture.
#endif
    return s.hidden == 2048 && supported && caps.name == "Apple M5 Pro" &&
           caps.has_unified_memory && caps.thread_execution_width == 32 &&
           settings.language_version == "MTLLanguageVersion3_2" && settings.math_mode == "MTLMathModeSafe" &&
           settings.math_floating_point_functions == "MTLMathFloatingPointFunctionsPrecise" &&
           !settings.fast_math_enabled && settings.kernel_sha256 == measured &&
           (weights_.head ? weights_.head->maximum() < kBoundedWord : bounded_bf16(head_, size_t{s.hidden} * s.vocab));
}

bool Qwen4Decoder::bounded_head_input(uint32_t count) const {
    return bounded_bf16(at(layout_.final_site.x), size_t{count} * shape().hidden);
}

bool Qwen4Decoder::run(const int64_t *tokens, uint32_t count, int32_t *next, DecodeTokenReport &report,
                        std::string &error, bool columns, PromptPrefix *prefix) try {
    report = DecodeTokenReport{};
    report.position = position_;
    if (!tokens || !next || !count || count > stream_.config().forward_width) return refuse(error, "bad forward width");
    std::fill_n(next, count, -1);
    if (failed_) return refuse(error, "the decoder failed on an earlier token and takes no more");
    const ModelShape &s = weights_.shape;
    if (count > config_.context - position_) {
        return refuse(error, "position " + std::to_string(position_) + " is past the context of " + std::to_string(config_.context));
    }
    for (uint32_t j = 0; j < count; ++j)
        if (tokens[j] < 0 || tokens[j] >= s.vocab) return refuse(error, "token outside the vocabulary");
    if (forward_profile_) forward_profile_->reset(layers_);
    const bool likely = likely_ && !prefix && !guess_;
    later_ = {};
    if (likely) likely_->begin();
    const Clock::time_point token_start = token_start_ = Clock::now();
    if (!prepare_fold(error)) return false;
    // This forward paid for the flush. Rolling all of it back leaves the next draft none of its own.
    if (mtp_) mtp_->discard_flush_time();
    const uint32_t fold = columns_ ? pending_ : 0;
    columns_ = columns ? count : 0;
    pending_ = 0;
    cache::ExpertCache &slots_cache = stream_.cache();
    const bool gated = likely && slots_cache.config().guess_readers;
    Clock::time_point since = token_start;  // where the time to the next lookup counts from
    if (gated) slots_cache.expect_lookup(since + usual_span(count, 0));
    const uint64_t read_before = config_.kv_trace ? slots_cache.stats().read_bytes : 0;
    const char *phase = trace_feed_ ? trace_feed_ : prefix ? "prefill" : columns ? "verify" : "main";
    uint8_t *work = static_cast<uint8_t *>(work_.contents());
    const uint64_t vec = uint64_t{s.hidden} * 2;

    // A step that returns early gives its rows up without waiting for a slow drive. One already
    // being read still writes into work_ when it ends, which restart() waits for.
    struct Tickets {
        Qwen4Decoder &decoder;
        uint64_t embedding = 0, ngram = 0;  // 0 before the submit and once ended
        ~Tickets() {
            for (uint64_t ticket : {embedding, ngram})
                if (ticket) decoder.abandon_rows(ticket);
        }
    } tickets{*this};

    // The rows: the embedding into the first stream of layer 0, the n-gram rows into their layer.
    // The pending fold is already given up and history_ runs ahead of position_, so a request that
    // throws has to fail the step like any other: the next one would compute from that state.
    uint8_t *embedding = work + layout_.layers[0].h;
    std::string why;
    try {
        late_rows_.reserve(2);  // ~Tickets may add both and must not throw
        history_.insert(history_.end(), tokens, tokens + count);
        engine::RowRead embeddings[kForwardWidth], ngrams[kForwardWidth * kNgramRows];
        for (uint32_t j = 0; j < count; ++j) {
            engine::RowRead reads[kTokenRows];
            if (!plan_token_rows(s, sources_, history_.data(), static_cast<int64_t>(position_ + j),
                                 reinterpret_cast<uint16_t *>(embedding + j * s.streams * vec),
                                 reinterpret_cast<uint16_t *>(work + layout_.layers[s.ple_layer].rows + j * vec),
                                 reads, ngram_rows_ + j * kNgramRows, why)) return fail(0, "rows", why, error);
            embeddings[j] = reads[0];
            std::copy_n(reads + 1, kNgramRows, ngrams + j * kNgramRows);
        }
        tickets.embedding = rows_->submit(embeddings, count);
        tickets.ngram = rows_->submit(ngrams, count * kNgramRows);
    } catch (const std::exception &e) {
        return fail(0, "rows", e.what(), error);
    }
    const auto await_rows = [&](uint64_t &ticket, uint32_t layer) {
        const auto start = Clock::now();
        const engine::RowWait waited = rows_->wait(ticket, config_.row_wait_ms, why);
        report.row_wait_us += us_since(start);
        if (waited != engine::RowWait::kTimedOut) ticket = 0;
        if (waited == engine::RowWait::kReady) return true;
        return fail(layer, "rows", waited == engine::RowWait::kTimedOut ? "timed out after " + std::to_string(config_.row_wait_ms) + " ms" : why, error);
    };
    if (!await_rows(tickets.embedding, 0)) return false;
    STBL_PREFILL_OBSERVE(++trace->tiles; trace->copies += count * (s.streams - 1) * vec);
    for (uint32_t j = 0; j < count; ++j) {
        auto *row = embedding + j * s.streams * vec;
        for (uint32_t st = 1; st < s.streams; ++st) memcpy(row + st * vec, row, static_cast<size_t>(vec));
    }

    ComputeError cerr;
    for (uint32_t layer = 0; layer < layers_; ++layer) {
        if (layer == s.ple_layer && !await_rows(tickets.ngram, layer)) return false;
        const LayerArea &a = layout_.layers[layer];
        const bool parallel = parallel_qsa(layer, position_, count);
        // Even a dense query can need cold rows with a tiny window. Keep
        // the gather out of the previous layer's retryable expert batch.
        const bool split = s.qsa[layer] && !parallel &&
                           (qsa_selects(s, position_ + count - 1) || (layer && gather_kv(layer)));
        const uint32_t round = slots_cache.config().prefetch_round;
        const bool fill = config_.prefetch_on_fill && !guess_ && layer + 1 < layers_ &&
                          slots_cache.free_slots() >= round;
        const bool project_next = fill || ((likely || config_.lookahead) && layer + 1 < layers_);
        const auto select_blocks = [&] {
            const auto start = Clock::now();
            auto &entries = qsa_entries_[layer];
            const bool ok = columns ? qsa_write_column_blocks(s, qsa_view(layer), count, entries.data(), cerr)
                                    : qsa_write_blocks(s, qsa_view(layer), entries[0], cerr);
            const double elapsed = us_since(start);
            report.select_us += elapsed;
            if (forward_profile_) forward_profile_->layers[layer].qsa_select_us = elapsed;
            STBL_PREFILL_OBSERVE(trace->qsa += elapsed);
            return ok || fail(layer, "select", cerr.format(), error);
        };
        // A dense mask needs no device scores, so it can precede the front.
        if (columns && s.qsa[layer] && !split && !parallel && !select_blocks()) return false;
        const Encode first = [&](CommandBatch &batch, ComputeError &err) {
            return (layer == 0 ? encode_fold(fold, batch, err) : encode_routed(layer - 1, batch, err)) && encode_entry(layer, batch, err) &&
                   encode_attention(layer, true, !split, batch, err, parallel) && (split || encode_exit(layer, project_next, batch, err));
        };
        if (!submit(layer, split ? 1 : 0, layer > 0, first, report, error)) return false;
        auto start = Clock::now();
        if (!release_routes(why)) return fail(layer, "release", why, error);
        report.lookup_us += us_since(start);
        // The preceding batch has completed. Save the compact counts for
        // diagnostics before the next QSA layer reuses this workspace.
        if (parallel && !read_parallel_blocks(layer, count, why)) return fail(layer, "select", why, error);
        if (split) {
            if (!select_blocks()) return false;
            const Encode second = [&](CommandBatch &batch, ComputeError &err) {
                return encode_attention(layer, false, true, batch, err) && encode_exit(layer, project_next, batch, err);
            };
            if (!submit(layer, 2, false, second, report, error)) return false;
        }
        if (config_.kv_trace && s.qsa[layer]) trace_selection(phase, layer);

        start = Clock::now();
        const uint16_t *logits = reinterpret_cast<const uint16_t *>(work + (columns ? a.shared : a.moe) + layout_.moe.logits_bf16);
        const MoeSublayerShape moe = moe_shape();
        RouteSelection selected[kForwardWidth];
        for (uint32_t j = 0; j < count; ++j) {
            if (!select_routes(logits + j * s.experts, moe.routed, selected[j], nullptr, cerr))
                return fail(layer, "select", cerr.format(), error);
            routes_[layer + j * layers_] = selected[j];
        }
        if (columns) union_ = forward_routes(selected, count);
        report.select_us += us_since(start);
        STBL_PREFILL_OBSERVE(trace->routes(layer, selected, count, s.experts));

        start = Clock::now();
        if (gated) note_span(count, layer, start - since);
        cache::ExpertKey keys[kForwardWidth * kMaxRoutedExperts];
        const uint32_t unique = columns ? static_cast<uint32_t>(union_.size()) : s.top_k;
        for (uint32_t i = 0; i < unique; ++i) keys[i] = {0, layer, columns ? union_[i].id : selected[0].expert_ids[i]};
        if (!slots_cache.acquire(keys, unique, lease_, why)) return fail(layer, "acquire", why, error);
        if (likely) {
            uint32_t routed[kForwardWidth * kMaxRoutedExperts];
            for (uint32_t i = 0; i < unique; ++i) routed[i] = keys[i].expert;
            likely_->learn(layer, routed, unique);
            later_ = {layer, count, logits};
        }
        lease_position_ = position_;
        lease_layer_ = layer, lease_read_ = false;
        bool stalled = false;
        for (const cache::LeasedSlot &slot : lease_.slots()) {
            if (!slot.cached) ++report.demand_misses;
            else if (slot.prefetched) ++report.prefetch_hits;
            else ++report.hits;
            if (slot.ready) continue;
            stalled = true;
            if (slot.cached) ++report.late_hits;
        }
        if (stalled) ++report.stalled_layers;
        report.lookup_us += us_since(start);
        // Before the guesses: their reads cannot start yet, but the device can.
        if (!submit_early(layer, report, error)) return false;
        start = Clock::now();
        count_uses(logits, count);  // before a guess looks for a victim
        const bool more = layer + 1 < layers_;
        const auto span = gated && more ? usual_span(count, layer + 1) : std::chrono::microseconds{0};
        // The guesses below start by this. After the last lookup of the forward there is time for any.
        if (gated) {
            if (!more) slots_cache.expect_lookup(Clock::time_point::max());
            else if (stalled) slots_cache.expect_lookup({}, span);
            else slots_cache.expect_lookup(start + span);
        }
        // Demand may have taken the last free slots. Never evict for a guess.
        // A prediction is only a hint. The next layer selects its own ranks.
        if (fill && slots_cache.free_slots() >= round) {
            const auto *ahead = reinterpret_cast<const uint16_t *>(work + a.ahead);
            RouteSelection predicted;
            ComputeError ignored;
            if (select_routes(ahead, moe.routed, predicted, nullptr, ignored)) {
                for (uint32_t i = 0; i < round; ++i) keys[i] = {0, layer + 1, predicted.expert_ids[i]};
                if (!slots_cache.prefetch(keys, round, why, cache::ExpertCache::Admission::kFreeOnly))
                    return fail(layer, "prefetch", why, error);
                report.guesses += round;
            }
        } else if (guess_ && round && layer + 1 < layers_) {
            std::vector<uint32_t> experts(round);
            const uint32_t count = std::min(round, guess_(position_, layer + 1, experts.data(), round));
            std::vector<cache::ExpertKey> hints;
            for (uint32_t i = 0; i < count; ++i) hints.push_back(cache::ExpertKey{0, layer + 1, experts[i]});
            if (count && !slots_cache.prefetch(hints.data(), count, why)) return fail(layer, "prefetch", why, error);
            report.guesses += count;
        }
        if (likely && layer + 1 < layers_ && !prefetch_likely(layer + 1, count, report, why)) return fail(layer, "prefetch", why, error);
        report.lookup_us += us_since(start);

        start = Clock::now();
        if (stalled) disp_.keep_warm(true);
        const cache::WaitResult waited = slots_cache.wait(lease_, config_.slot_wait_ms, why);
        loaded_at_ = since = Clock::now();
        if (stalled) disp_.keep_warm(false);
        if (gated && more) slots_cache.expect_lookup(since + span);
        report.read_wait_us += us_since(start);
        if (waited != cache::WaitResult::kReady) {
            return fail(layer, "load", waited == cache::WaitResult::kTimedOut ? "timed out: " + why : why, error);
        }
        start = Clock::now();
        if (!stream_.ready_slots(lease_, slots_, why)) return fail(layer, "slots", why, error);
        const double ready_us = us_since(start);
        report.encode_us += ready_us;
        if (forward_profile_) {
            forward_profile_->layers[layer].ready_us = ready_us;
            forward_profile_->finish_layer(layer, report);
        }
    }

    if (config_.kv_trace) {
        const auto event = std::string(phase) + "_experts";
        config_.kv_trace->experts(event.c_str(), position_, read_before, slots_cache.stats().read_bytes);
    }
    if (prefix && !prefix->checked_) {
        const auto start = Clock::now();
        prefix->bounded_ = bounded_head();
        prefix->checked_ = true;
        report.head_us = us_since(start);
    }
    const bool defer = prefix && prefix->bounded_;
    const Encode head = [&](CommandBatch &batch, ComputeError &err) {
        return encode_routed(layers_ - 1, batch, err) && encode_head(batch, err, !defer);
    };
    if (!submit(layers_, 0, true, head, report, error)) return false;
    auto start = Clock::now();
    if (!release_routes(why)) return fail(layers_, "release", why, error);
    report.lookup_us += us_since(start);

    if (defer) {
        start = Clock::now();
        const bool safe = bounded_head_input(count);
        report.head_us += us_since(start);
        if (safe) {
            position_ += count;
            pending_ = count;
            report.head_skipped = true;
            report.wall_us = us_since(token_start);
            return true;
        }
        const Encode projection = [&](CommandBatch &batch, ComputeError &err) { return project_head(batch, err); };
        if (!submit(layers_, 0, false, projection, report, error)) return false;
    }

    // The first largest logit, as the engine's greedy step takes it.
    start = Clock::now();
    for (uint32_t j = 0; j < count; ++j) {
        const uint16_t *out = logits() + size_t{j} * s.vocab;
        float best = 0.0f;
        for (uint32_t i = 0; i < s.vocab; ++i) {
            const uint16_t word = out[i];
            if ((word & 0x7f80u) == 0x7f80u) return fail(layers_, "head", "logit " + std::to_string(i) +
                                                         " is not finite in column " + std::to_string(j), error);
            const uint32_t bits = static_cast<uint32_t>(word) << 16;
            float value;
            memcpy(&value, &bits, sizeof value);
            if (next[j] < 0 || value > best) {
                next[j] = static_cast<int32_t>(i);
                best = value;
            }
        }
    }
    report.head_us += us_since(start);
    position_ += count;
    pending_ = count;
    reversible_ = columns && !prefix;
    report.wall_us = us_since(token_start);
    return true;
} catch (...) {
    // An exception from between the batches, or one submit() has settled already. history_ and the
    // pending fold may no longer match position_, and the lease may still pin a layer's experts.
    end_sequence(false);
    throw;
}

}  // namespace stbl::models::qwen4_moe::metal
