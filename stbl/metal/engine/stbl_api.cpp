// The C entry points of the engine library on Apple Silicon: the symbols stbl/run.py binds from
// libstbl-metal-qwen4.dylib, over the Metal decoder of Qwen4 (models/qwen4_moe/metal/decoder.h). The signatures
// match the CUDA engine (core/engine_api.cu). The budgeted open is optional.
//
//   stbl_open, stbl_close         the store, the staged weights, the expert cache and the decoder
//   stbl_step, stbl_step_n, stbl_prefill   single steps and chunks of up to eight positions
//   stbl_vocab, stbl_error, stbl_stats, stbl_timing, stbl_prefetch, stbl_lookahead
//   stbl_reset, stbl_pos, stbl_state_*, stbl_cache_*, stbl_head_screen_mode
//   stbl_rollback, stbl_rollback_path      keep a prefix of the last verification block; a block of
//                                 one position runs as stbl_step does and cannot be dropped. The
//                                 second also tells the draft rule how many drafts were right
//   stbl_draft*                   an optional Qwen4 MTP layer sharing the cache
//
// stbl_open's expert_slots is the capacity of the expert cache (0: device and context default). At or above
// the model's expert count every expert is loaded before stbl_open returns, and no step reads
// one from the store afterwards; one line on stderr says how long that took.
// stbl_metal_open_with_limits applies the STBL_CACHE_* limits to automatic sizing only.
//
// The checkpoint's stores are read from DIR.f11 and DIR.f11res beside the checkpoint directory.
// The kernel sources are read at open from the directory this library is in (stbl/), or from
// STBL_METAL_ROOT. STBL_METAL_PREFETCH_FILL=1 allows the next layer's
// predicted experts to occupy free cache slots. It can increase I/O.
// STBL_METAL_PREFETCH_DECODE=1 reads the likely experts of the next layer after the prompt, also in
// place of cached ones, and 0 does not. Unset, the device and the slots decide.
// STBL_METAL_DRAFT_Q4=1 computes drafts with 4-bit copies of weights, and 0 does not. Unset, the device
// decides, as for STBL_METAL_COMPACT_QSA and STBL_METAL_EARLY_EXPERTS. The output does not change.
//
// STBL_METAL_LAYER_PREFILL=1 takes a prompt through one layer at a time, and 0 eight positions through all
// layers. Unset, the device decides, as for STBL_METAL_PREFILL_PIPELINE and STBL_METAL_PREFILL_RETAIN.
//
// STBL_METAL_ELASTIC_SLOTS=1 lets the expert cache grow while the machine has memory to spare and give it back
// when memory gets tight, up to STBL_METAL_ELASTIC_MAX slots (5,120 by default) or STBL_CACHE_MAX_GIB and never
// below the slots it opened with. It needs automatic sizing: expert_slots above 0 stays fixed. The output does not
// change. STBL_METAL_ELASTIC_FREE_GIB is the free memory without the file cache that growth leaves (1.5).
//
// STBL_METAL_KV_POLICY=auto sizes the KV window and automatic expert cache together for contexts over 32K.
// resident ignores the window. tiered uses a 32K window unless overridden.
// STBL_METAL_KV_HOT=N keeps the attention keys and values of the last N positions in memory, a multiple
// of four, and spills older ones to private unlinked files in STBL_METAL_KV_DIR (TMPDIR or /tmp by
// default). The output does not change. 0, the default, and N at or above ctx keep them all resident.
// STBL_METAL_KV_TRACE=FILE records the selected groups for docs/metal/kv-replay.md.
//
// STBL_DUMP=FILE and STBL_DUMP_ROUTES=FILE write what the CUDA engine writes under those names for
// this model: after every layer of every position the four streams as FP32 (hc x dim), and the
// layer's routed experts as int32 in rank order.

#include <dlfcn.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/compute/dispatcher.h"
#include "metal/compute/validate.h"
#include "metal/engine/cache_limits.h"
#include "metal/engine/elastic_slots.h"
#include "metal/engine/kv_policy.h"
#include "stbl.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/decode_weights.h"
#include "models/qwen4_moe/metal/decoder.h"
#include "models/qwen4_moe/metal/f11_policy.h"
#include "models/qwen4_moe/metal/draft_config.h"
#include "models/qwen4_moe/metal/draft_weights.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/packed_head.h"
#include "models/qwen4_moe/metal/prefill_trace.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;
using stbl::metal::engine::DraftRule;
using stbl::metal::engine::KvPolicy;
using stbl::metal::engine::VerifyPrice;

// The seconds stbl_timing reports, in the order stbl/run.py names them. A command buffer holds
// a whole layer, so the GPU's work cannot be told apart by part: all of it, with the host's
// encoding, is under kCompute. The parts with no time of their own stay zero.
enum Timing { kNorm = 0, kNgram = 1, kAttention = 2, kRouter = 3, kExpertRead = 4, kCompute = 5, kShared = 6, kHead = 7, kPerPosition = 8, kTimings = 9 };

// Decode reads up to six likely experts of the next layer ahead, by default only with room for many more.
constexpr uint32_t kDecodeGuesses = 6, kGuessSlots = 1024;

// An elastic cache may grow to the slots that other Macs open with. On the 48 GiB M5 Pro 4,608 slots decoded code
// 7 to 12% faster than 3,927 and these 10 to 15%, where memory allowed it.
constexpr uint32_t kElasticMost = 5120;

// The fewest jobs (an expert for one position) worth a submission of their own during expert reads. On an
// M5 Pro a job takes about 14 us of the GPU in decode with drafts, so fewer than these save less than
// encoding and committing them is likely to cost. Other values have not been timed.
constexpr uint32_t kMinEarlyJobs = 4;

}  // namespace

struct stbl_model {
    std::string err;
    // In the order they are made; destroyed last to first.
    std::unique_ptr<Dispatcher> disp;
    std::unique_ptr<weights::WeightStore> store;
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<stbl::metal::engine::ElasticSlots> elastic;  // null: the cache keeps its slots
    std::unique_ptr<Qwen4Decoder> decoder;
    stbl::metal::cache::CacheBudget budget;
    stbl::metal::engine::KvPlan kv_plan;
    stbl::metal::engine::KvHeadroom kv_memory;
    bool fixture = false;
    uint64_t prefill_limit = UINT64_MAX;
    int ctx = 0;
    int vocab = 0;
    int last_positions = 0;
    uint64_t prefill_spans = 0, span_capacity = 0, span_bytes = 0;
    uint32_t retention_slots = 0, handoff_gaps = 0;
    bool decode_slru = false;
    uint32_t protection_limit = 0;
    bool reversible = false, lazy = false;
    DraftEnvironment environment;
    MtpDecoder *mtp = nullptr;  // owned by decoder
    std::vector<reference::DraftPrediction> predictions;
    std::vector<int> proposed;
    bool verified = false;
    bool drafting = false;
    uint64_t hits = 0, misses = 0;
    double seconds[kTimings] = {};
    FILE *dump = nullptr, *dump_routes = nullptr;

    ~stbl_model() {
        if (dump) fclose(dump);
        if (dump_routes) fclose(dump_routes);
    }
};

namespace {

// Resolve a relative dlopen path and any symlinks before the caller can change directories.
std::string library_dir() {
    Dl_info info;
    char path[PATH_MAX];
    if (!dladdr(reinterpret_cast<const void *>(&library_dir), &info) || !info.dli_fname || !realpath(info.dli_fname, path))
        return {};
    return std::string(path, strrchr(path, '/') - path);
}
const std::string installed_dir = library_dir();

// Price matrix traffic from a timed read of the staged output head. The
// first command builds the pipeline. Only the second enters the prior.
VerifyPrice measure_price(stbl_model *m) {
    const auto &s = m->decoder->shape();
    const auto *head = m->decoder->tensor("lm_head.weight");
    const auto *packed = m->decoder->packed_head();
    DeviceBuffer x, y;
    ComputeError err;
    if (!m->disp->alloc_shared(s.hidden * 2ull, x, err) || !m->disp->alloc_shared(s.vocab * 2ull, y, err))
        throw std::runtime_error(err.format());
    memset(x.contents(), 0, s.hidden * 2ull);
    GemvTiming t;
    for (int run = 0; run < 2; ++run) {
        CommandBatch b;
        if (!m->disp->begin_batch(b, err) ||
            !(packed ? packed->encode(*m->disp, b, s.vocab, 1, {&x, 0}, {&y, 0}, err)
                     : encode_projection_columns(*m->disp, b, {s.vocab, s.hidden, {head, 0}, {&x, 0}, {&y, 0}, {}}, 1, err)) ||
            !m->disp->commit(b, err) || !m->disp->wait(b, t, err)) throw std::runtime_error("MTP prior: " + err.format());
    }
    const double seconds = t.gpu_seconds > 0 ? t.gpu_seconds : t.wall_seconds;
    const auto rows = draft_option("STBL_QW_DRAFT_ROWS", 1) ? reference::draft_rows(s, {}) : s.vocab;
    const uint64_t bytes = packed ? packed->bytes() : head->bytes();
    const bool q4 = m->decoder->config().draft_q4;
    return draft_bytes(s, m->stream->catalog().slot_bytes(), rows, q4 ? DraftWeights::head_bytes(s) : bytes,
                       q4 ? DraftWeights::expert_bytes(s) : 0).price(bytes / seconds);
}

uint64_t available_memory(bool fixture) {
#ifdef __APPLE__
    (void)fixture;
    const host_t host = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool ok = host_page_size(host, &page_size) == KERN_SUCCESS &&
                    host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (!ok || count < HOST_VM_INFO64_REV1_COUNT)
        throw std::runtime_error("cannot read host VM counters for the Metal expert cache");
    return stbl::metal::engine::available_bytes(vm.free_count, vm.speculative_count, vm.external_page_count, page_size);
#else
#ifdef STBL_DECODE_FIXTURE
    if (fixture) {
        if (const char *value = getenv("STBL_METAL_TEST_AVAILABLE_BYTES")) {
            uint64_t bytes = 0;
            if (!*value) throw std::invalid_argument("empty test memory size");
            for (; *value; ++value) {
                if (*value < '0' || *value > '9' || bytes > (UINT64_MAX - (*value - '0')) / 10)
                    throw std::invalid_argument("invalid test memory size");
                bytes = bytes * 10 + (*value - '0');
            }
            return bytes;
        }
    }
#endif
    (void)fixture;
    throw std::runtime_error("Metal expert cache limits require macOS VM counters");
#endif
}

uint64_t physical_footprint() {
#ifdef __APPLE__
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &count) == KERN_SUCCESS &&
        count >= TASK_VM_INFO_REV1_COUNT)
        return vm.phys_footprint;
#endif
    return 0;
}

KvSettings kv_settings(uint32_t hot) {
    KvSettings kv;
    if (!hot) return kv;
    kv.hot = hot;
    const char *dir = getenv("STBL_METAL_KV_DIR");
    if (!dir || !*dir) dir = getenv("TMPDIR");
    // The first eviction opens it, perhaps after the caller has changed directories.
    char path[PATH_MAX];
    struct stat st;
    if (!realpath(dir && *dir ? dir : "/tmp", path) || stat(path, &st) || !S_ISDIR(st.st_mode) || access(path, W_OK | X_OK))
        throw std::runtime_error("STBL_METAL_KV_DIR must name a writable scratch directory");
    kv.directory = path;
    return kv;
}

// The most slots an elastic cache may reach, 0 if it is off.
uint32_t elastic_slots() {
    if (!draft_option("STBL_METAL_ELASTIC_SLOTS", 0)) return 0;
    const char *most = getenv("STBL_METAL_ELASTIC_MAX");
    if (!most || !*most) return kElasticMost;
    char *end = nullptr;
    const unsigned long slots = strtoul(most, &end, 10);
    if (*most < '0' || *most > '9' || *end || !slots || slots > UINT32_MAX - 1)
        throw std::runtime_error("STBL_METAL_ELASTIC_MAX must be a number of slots above 0");
    return static_cast<uint32_t>(slots);
}

void check_kv_disk(const ModelShape &s, const Qwen4DecoderConfig &config, bool drafts) {
    if (!config.tiered_kv()) return;
    const uint64_t groups = (config.context - config.kv.hot) / 4;
    const auto layers = std::count(s.qsa.begin(), s.qsa.end(), true) + drafts;
    const uint64_t bytes = groups * (16ull * s.kv_heads * s.head_dim + sizeof(uint32_t)) * layers;
    struct statvfs fs;
    if (statvfs(config.kv.directory.c_str(), &fs) || !fs.f_frsize ||
        (bytes && fs.f_bavail < (bytes - 1) / fs.f_frsize + 1))
        throw std::runtime_error("STBL_METAL_KV_DIR lacks space for the requested context");
}

#ifdef STBL_DECODE_FIXTURE
// "memory:SEED" runs the helper on made-up samples, one every 10 ms that the policy takes for a second.
// Anything else is ElasticOptions::script.
void elastic_script(const std::string &script, stbl::metal::engine::ElasticOptions &options) {
    const std::string kind = "memory:";
    if (script.compare(0, kind.size(), kind)) {
        options.script = script;
        return;
    }
    options.interval = std::chrono::milliseconds(10);
    options.time_scale = 100;
    options.limits.reserve = 0;
    options.sample = [random = std::mt19937(std::stoul(script.substr(kind.size()))), m = stbl::metal::engine::MemorySample()]
        (stbl::metal::engine::MemorySample &out) mutable {
        m.free = 64ull << 30;
        m.pressure = 1;
        if (random() % 300 == 0) m.compressions += 65 + random() % 5000;
        if (random() % 1000 == 0) ++m.swapouts;
        out = m;
        return true;
    };
}
#endif

void open_model(stbl_model *m, const char *path, int ctx, int expert_slots, bool with_limits) {
    if (!path || !path[0]) throw std::runtime_error("no checkpoint directory");
    if (ctx < 1) throw std::runtime_error("bad context");
    const char *policy = getenv("STBL_METAL_KV_POLICY"), *hot = getenv("STBL_METAL_KV_HOT");
    auto &plan = m->kv_plan;
    plan = stbl::metal::engine::kv_plan(policy ? policy : "", hot ? hot : "", ctx);
    const bool adaptive = plan.policy == KvPolicy::Auto && plan.hot;
    const bool automatic = plan.policy == KvPolicy::Auto;
    const auto explicit_kv = automatic ? KvSettings{} : kv_settings(plan.hot);
    const bool limited = expert_slots <= 0 && (with_limits || adaptive) &&
                         stbl::metal::engine::read_cache_limits(ctx, m->budget, adaptive);
    if (automatic && !limited) m->budget.host_reserve = stbl::metal::engine::session_reserve();
    const char *fill = getenv("STBL_METAL_PREFETCH_FILL");
    if (fill && *fill && strcmp(fill, "0") && strcmp(fill, "1"))
        throw std::runtime_error("STBL_METAL_PREFETCH_FILL must be 0 or 1");
    const bool prefetch_on_fill = fill && !strcmp(fill, "1");
    const bool drafts = draft_option("STBL_DSPARK", 0);
    // On by default with drafts, where the limit adapts to misses.
    m->decode_slru = draft_option("STBL_METAL_DECODE_SLRU", drafts) && !prefetch_on_fill;
    for (const char *option : {"STBL_QW_LEAF", "STBL_PF_FAST"}) {
        const char *value = getenv(option);
        if (value && *value && strcmp(value, "0")) throw std::runtime_error(std::string(option) + " is unavailable on Metal");
    }
    // Its value names a file, so "0" asks for a dump as well.
    if (const char *file = getenv("STBL_DRAFT_TOPK"); file && *file)
        throw std::runtime_error("STBL_DRAFT_TOPK is unavailable on Metal: nothing writes the draft candidates to its file");
    check_layer_prefill_switches();
    const char *root_env = getenv("STBL_METAL_ROOT");
    const std::string root = root_env && root_env[0] ? root_env : installed_dir;
    if (root.empty()) throw std::runtime_error("cannot locate the Metal library; set STBL_METAL_ROOT to its shader directory");
    const std::string ckpt = path;
    // convert.py keeps this file in a store until it has verified it. A store whose verification failed is whole and
    // would open, and only the stblarge commands look for the file themselves.
    constexpr char kPending[] = "/.stbl_run_meta.json";
    for (const char *suffix : {".f11", ".f11res"}) {
        const std::string store = ckpt + suffix;
        struct stat st;
        if (lstat((store + kPending).c_str(), &st) == 0)
            throw std::runtime_error("the weight store " + store + " is not verified (it holds " + (kPending + 1) +
                                     "): run stblarge convert on the checkpoint. If that fails, move the store away and repeat it");
    }
    ComputeError err;
    if (!Dispatcher::create(root + "/metal/compute/kernels.metal", "", m->disp, err) ||
        !load_decode_libraries(*m->disp, root + "/metal/compute/kernels_dense.metal", root + "/models/qwen4_moe/metal/kernels_qwen4.metal", err) ||
        !load_forward_libraries(*m->disp, root + "/metal/compute/kernels_dense.metal",
                                root + "/models/qwen4_moe/metal/kernels_qwen4.metal", drafts, err)) {
        throw std::runtime_error("the Metal kernels under " + root + ": " + err.format());
    }
    // Every default that was only measured on this device depends on it.
    const bool stream_weights = m5_pro_48g(m->disp->device_caps());
    const bool draft_q4 = draft_option("STBL_METAL_DRAFT_Q4", stream_weights) && drafts;
    if (draft_option("STBL_METAL_COMPACT_QSA", stream_weights) &&
        !m->disp->load_library(kCompactLibrary, root + "/models/qwen4_moe/metal/kernels_qwen4_compact.metal", err))
        throw std::runtime_error("the compact QSA kernels: " + err.format());
    if (draft_q4 && !m->disp->load_library(kDraftLibrary, root + "/models/qwen4_moe/metal/kernels_qwen4_draft.metal", err))
        throw std::runtime_error("the 4-bit draft kernels: " + err.format());
    weights::Error werr;
    DecodeWeights staged;
#ifdef STBL_DECODE_FIXTURE
    // A host test's small model: the shape of its config.json instead of the pinned one.
    const char *any = getenv("STBL_METAL_ANY_SHAPE");
    m->fixture = any && any[0] && any[0] != '0';
#endif
    const bool fixture = m->fixture;
    const weights::ExpectedSpec spec = fixture ? weights::qwen4_moe_registry_spec() : weights::qwen4_moe_production_spec();
    if (!weights::WeightStore::open(ckpt, weights::StorePaths{ckpt + ".f11", ckpt + ".f11res"}, spec, m->store, werr)) {
        throw std::runtime_error("the weight store of " + ckpt + ": " + werr.format());
    }
    if (stream_weights && !m->store->use_uncached_reads(werr))
        throw std::runtime_error("the weight store: " + werr.format());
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
    // Pack before the memory for the expert cache is counted, so that it gets what this frees.
    const bool grouped = !m->disp->library_sha256(Dispatcher::kF11ColumnsLibrary).empty();
    if (draft_option("STBL_METAL_F11_HEAD", grouped) && !pack_head(*m->disp, staged, err))
        throw std::runtime_error("packing lm_head: " + err.format());
    const ModelShape &s = staged.shape;
    m->ctx = ctx;
    m->vocab = static_cast<int>(s.vocab);

    MoeSublayerRequest probe;
    probe.shape.routed.hidden = static_cast<int32_t>(s.hidden), probe.shape.routed.inter = static_cast<int32_t>(s.inter);
    probe.shape.routed.num_experts = s.experts, probe.shape.routed.top_k = s.top_k;
    probe.shape.shared_inter = static_cast<int32_t>(s.shared_inter);
    F11Policy::selected(*m->disp).bind(probe);
    if (!fixture && probe.gate_up_variant.decode == kF11ControlVariant.decode)
        fprintf(stderr, "stbl: %s with these Metal settings is not the profile the faster F11 kernels were qualified on: "
                        "experts run the scalar kernels, with the same results\n", m->disp->device_caps().name.c_str());

    Qwen4DecoderConfig config;
    config.context = static_cast<uint64_t>(ctx);
    config.kv.hot = plan.hot;
    config.prefetch_on_fill = prefetch_on_fill;
    config.draft_q4 = draft_q4;
    config.layer_prefill = stream_weights;
    config.gate_up_variant = probe.gate_up_variant;
    config.down_variant = probe.down_variant;
    ExpertStreamConfig stream_config;
    stream_config.shape = probe.shape.routed;
    stream_config.forward_width = kForwardWidth;
    stream_config.include_mtp = drafts && !draft_q4;
    const uint64_t all = uint64_t{s.experts} * (s.qsa.size() + stream_config.include_mtp);
    const uint64_t draft_memory = draft_q4 ? DraftWeights::bytes(s) : 0;
    const auto draft_slots = static_cast<uint32_t>((draft_memory + kQwen4SlotBytes - 1) / kQwen4SlotBytes);
    stream_config.capacity = expert_capacity(m->disp->device_caps(), ctx, expert_slots, all, draft_slots);
    // The guesses need a drive that reads several slots during one layer, and a cache they do not crowd.
    // A script stands in for the memory of a Mac, with a fixed number of slots as well.
    const char *script = nullptr;
#ifdef STBL_DECODE_FIXTURE
    if (fixture) script = getenv("STBL_METAL_TEST_ELASTIC");
#endif
    stbl::metal::cache::CacheBudget elastic_limits;
    if (const uint32_t most = elastic_slots(); most && (expert_slots <= 0 || script)) {
        // These limits count here even if they do not size the cache at open.
        stbl::metal::engine::read_cache_limits(ctx, elastic_limits, true);
        stream_config.most = most;
        stream_config.most_bytes = elastic_limits.cache_max;
        if (fixture) stream_config.segment = 8;
    }
    const bool guess = draft_option("STBL_METAL_PREFETCH_DECODE", stream_weights && stream_config.capacity >= kGuessSlots) &&
                       !prefetch_on_fill && stream_config.capacity < all;
    config.decode_guesses = guess ? kDecodeGuesses : 0;
    // The small model routes only four experts a position, so there the smallest batch will do.
    config.early_jobs = draft_option("STBL_METAL_EARLY_EXPERTS", stream_weights) ? (fixture ? 1 : kMinEarlyJobs) : 0;
    stream_config.prefetch_round = prefetch_on_fill ? s.top_k : config.decode_guesses;
    stream_config.prefetch_after_prompt = guess;
    const bool warm = draft_option("STBL_METAL_KEEP_WARM", stream_weights);
    stream_config.sample_store = false;  // the staging has just verified the sample
    if (const char *place = getenv("STBL_METAL_SLOT_EXCEPTIONS"); place && *place)
        stream_config.exceptions = draft_option("STBL_METAL_SLOT_EXCEPTIONS", 1) ? ExceptionPlace::kSlots : ExceptionPlace::kList;
    std::string why;
    uint64_t resident = 0, selected = 0;
    const uint32_t depth = (limited || automatic || stream_config.most) && drafts ? draft_option("STBL_MTP_DRAFTS", 7, 1, 7) : 0;
    const auto estimate = [&](uint32_t window) {
        auto candidate = config;
        candidate.kv.hot = window;
        uint64_t bytes;
        if (!decoder_budget_bytes(*m->disp, s, candidate, stream_config.forward_width, depth, bytes, why))
            throw std::runtime_error("the decoder memory budget: " + why);
        return bytes;
    };
    if (limited || automatic) {
        resident = estimate(0);
        selected = config.tiered_kv() ? estimate(plan.hot) : resident;
        // The budgeted path must still try 16K if neither resident nor 32K can keep the minimum pool.
        if (!limited) plan.prefer_resident_if_cheaper(resident, selected);
        if (!plan.hot) selected = resident;
    }
    if (!automatic) {
        config.kv = explicit_kv;
        check_kv_disk(s, config, drafts);
    }
    const uint64_t footprint = physical_footprint();
    if (automatic) m->kv_memory.footprint_at_open = footprint;
    if (limited) {
        const char *dump = getenv("STBL_DUMP"), *routes = getenv("STBL_DUMP_ROUTES");
        m->prefill_limit = (dump && *dump) || (routes && *routes) ? 0 :
                           layer_prefill_max_bytes(s, stream_config.shape, ctx, adaptive, config.layer_prefill);
        m->budget.pending = m->prefill_limit;
        m->budget.available = available_memory(fixture);
    }
    const auto plan_buffers = [&](const stbl::metal::cache::CacheConfig &cc, uint64_t exceptions) {
        auto &b = m->budget;
        const uint64_t buffer_limit = m->disp->device_caps().max_buffer_length_bytes;
        const auto pending = [&](uint64_t bytes) {
            if (!checked_add_u64(bytes, b.pending, bytes) || !checked_add_u64(bytes, exceptions, bytes))
                throw std::runtime_error("the decoder memory budget overflows uint64");
            return bytes;
        };
        if (limited) {
            stbl::metal::engine::choose_kv_window(plan, ctx, cc, buffer_limit, b, pending(resident), pending(selected),
                                                 s.top_k, [&](uint32_t hot) { return pending(estimate(hot)); });
            // ExpertStream charges its exception list immediately after this callback.
            b.pending -= exceptions;
        }
        if (automatic && plan.hot) {
            try {
                config.kv = kv_settings(plan.hot);
                check_kv_disk(s, config, drafts);
            } catch (const std::runtime_error &e) {
                if (limited) {
                    if (plan.resident_slots < cc.minimum_slots()) throw;
                    plan.selected_pending = plan.resident_pending;
                    b.pending = plan.resident_pending - exceptions;
                } else {
                    // A fixed slot request cannot be shrunk to make the fallback fit.
                    stbl::metal::cache::CacheBudget room;
                    room.available = available_memory(fixture);
                    room.headroom = stbl::metal::engine::default_headroom(ctx);
                    room.host_reserve = b.host_reserve;
                    room.pending = pending(resident);
                    if (room.slots_that_fit(cc, buffer_limit) < cc.capacity) throw;
                }
                fprintf(stderr, "stbl: automatic KV, %s, using resident KV\n", e.what());
                plan.hot = 0;
            }
        }
        config.kv.hot = plan.hot;
        config.lazy_staging = automatic && plan.hot;
        config.balance_prefill = automatic && plan.hot;
        if (plan.hot && !m->disp->load_library(kTieredLibrary, root + "/models/qwen4_moe/metal/kernels_qwen4_tiered.metal", err))
            throw std::runtime_error("tiered KV shader: " + err.format());
        if (automatic) {
            auto &mem = m->kv_memory;
            mem.reserve = limited ? b.headroom : stbl::metal::engine::default_headroom(ctx);
            mem.planned = limited ? plan.selected_pending - m->prefill_limit : pending(plan.hot ? selected : resident);
            if (!checked_add_u64(mem.planned, b.host_reserve, mem.planned))
                throw std::runtime_error("the session allowance overflows uint64");
        }
    };
    if (!ExpertStream::open(*m->disp, *m->store, stream_config, m->stream, why, limited ? &m->budget : nullptr,
                            plan_buffers))
        throw std::runtime_error("the expert cache: " + why);
    const uint32_t capacity = m->stream->config().capacity;
    if (warm && capacity < all) m->disp->start_keep_warm();
    plan.selected_slots = capacity;
    if (!limited) plan.resident_slots = capacity;
    if (config.tiered_kv()) {
        KvStagingLayout layout;
        if (!kv_staging_layout(s, config.max_cold_groups(), layout, err)) throw std::runtime_error(err.format());
        plan.staging_bytes = layout.device_bytes;
        m->kv_memory.staging = layout.device_bytes + layout.host_bytes;
    }
    if (automatic) {
        const uint64_t slots = m->stream->cache().config().slot_cost() * capacity;
        if (!checked_add_u64(m->kv_memory.planned, slots, m->kv_memory.planned))
            throw std::runtime_error("the automatic KV budget overflows uint64");
    }
    if (limited) {
        auto &b = m->budget;
        // Charge optional history only after sizing the cache. At an exact
        // slot boundary it must not evict a slot or prevent the model opening.
        const auto &cc = m->stream->cache().config();
        const uint64_t extra = std::min(b.remaining(cc.slot_cost() * capacity),
                                        layer_prefill_retention_bytes(cc, s.top_k, m->prefill_limit, config.layer_prefill));
        b.pending += extra;
        m->prefill_limit += extra;
        constexpr double gib = 1ULL << 30;
        fprintf(stderr, "stbl: Metal expert cache %u slots (%.2f GiB), estimated available %.2f GiB, "
                        "pending %.2f GiB, headroom including --reserve %.3f GiB, host reserve %.3f GiB\n",
                capacity, capacity * cc.slot_cost() / gib, b.available / gib, b.pending / gib,
                b.headroom / gib, b.host_reserve / gib);
    }
    if (stream_weights)
        fprintf(stderr, "stbl: uncached weight staging, %u expert slots, ctx %d\n", capacity, ctx);
    if (m->stream->elastic()) {
        const auto &cc = m->stream->cache().config();
        stbl::metal::engine::ElasticOptions options;
        options.limits.reserve = elastic_limits.headroom + elastic_limits.host_reserve;
        if (const char *floor = getenv("STBL_METAL_ELASTIC_FREE_GIB"); floor && *floor)
            options.limits.free_floor = stbl::metal::engine::limit_bytes("STBL_METAL_ELASTIC_FREE_GIB", floor);
        // Everything that the engine allocates around now and touches later.
        if (footprint)
            options.planned = footprint + estimate(plan.hot) + cc.slot_cost() * capacity +
                              (m->stream->slot_exceptions() ? 0 : m->stream->exceptions().bytes());
        const char *stats = getenv("STBL_METAL_WAIT_STATS");
        options.print = stats && !strcmp(stats, "1");
#ifdef STBL_DECODE_FIXTURE
        if (script) elastic_script(script, options);
#endif
        m->elastic = std::make_unique<stbl::metal::engine::ElasticSlots>(*m->stream, std::move(options));
        m->stream->set_safe_point([m](std::vector<uint32_t> &dropped) { m->elastic->settle(dropped); });
        fprintf(stderr, "stbl: elastic expert cache, %u to %u slots in steps of %u\n", cc.capacity, cc.most, cc.segment);
    } else if (elastic_slots()) {
        fprintf(stderr, "stbl: STBL_METAL_ELASTIC_SLOTS has no effect, the cache keeps its %u slots (%s)\n", capacity,
                expert_slots > 0 ? "a fixed number" : "the limits or the number of experts leave no room for more");
    }
    if (capacity == all) {
        LoadAllReport loaded;
        if (!m->stream->load_all(-1, loaded, why)) throw std::runtime_error("loading every expert: " + why);
        fprintf(stderr, "stbl: every expert is resident: %llu slots, %.2f GiB read in %.2f s\n",
                static_cast<unsigned long long>(loaded.slots), static_cast<double>(loaded.read_bytes) / 1073741824.0, loaded.seconds);
    }

    if (const char *trace = getenv("STBL_METAL_KV_TRACE"); trace && *trace)
        config.kv_trace = std::make_shared<KvTrace>(trace);
    if (!Qwen4Decoder::open(*m->disp, *m->store, *m->stream, std::move(staged), config, m->decoder, why)) {
        throw std::runtime_error("the decoder: " + why);
    }
    if (drafts) {
        const auto price = measure_price(m);
        auto options = draft_config(price.draft);
        if (prefetch_on_fill && !draft_q4) {
            options.hint = [m](int64_t pos, const std::vector<uint32_t> &ids) {
                // Main and MTP share a single outstanding prefetch round.
                // Only the newest true successor predicts the next draft.
                if (!m->drafting || uint64_t(pos) + 2 != m->decoder->position()) return;
                namespace cache = stbl::metal::cache;
                auto &slots = m->stream->cache();
                if (slots.free_slots() < ids.size()) return;
                std::vector<cache::ExpertKey> keys;
                for (auto id : ids) keys.push_back({1, 0, id});
                std::string error;
                if (!slots.prefetch(keys.data(), keys.size(), error, cache::ExpertCache::Admission::kFreeOnly))
                    throw std::runtime_error("MTP hint: " + error);
            };
        }
        const auto began = std::chrono::steady_clock::now();
        auto layer = std::make_unique<MtpDecoder>(*m->decoder, *m->store, options);
        if (draft_q4)
            fprintf(stderr, "stbl: 4-bit draft weights, %llu bytes (the memory of %u expert slots), draft layer ready in %.2f s\n",
                    static_cast<unsigned long long>(draft_memory), draft_slots,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
        m->mtp = layer.get();
        m->decoder->attach_mtp(std::move(layer), options.norm_per_stream);
        m->lazy = draft_option("STBL_DRAFT_LAZY", 1) && !draft_option("STBL_DRAFT_ALT", 0);
        m->environment.publish(price);
    }
    const char *dump = getenv("STBL_DUMP");
    if (dump && dump[0] && !(m->dump = fopen(dump, "wb"))) throw std::runtime_error("cannot open STBL_DUMP");
    const char *routes = getenv("STBL_DUMP_ROUTES");
    if (routes && routes[0] && !(m->dump_routes = fopen(routes, "wb"))) throw std::runtime_error("cannot open STBL_DUMP_ROUTES");
    if (plan.hot) {
        const auto stats = m->decoder->kv_stats();
        fprintf(stderr, "stbl: KV window %u tokens, ctx %d, %.2f MiB keys and values, %.2f MiB staging, %s\n",
                plan.hot, ctx, stats[4] / 1048576.0, stats[5] / 1048576.0,
                config.tiered_kv() ? "tiered" : "fully resident");
    }
    if (automatic) {
        fprintf(stderr, "stbl: automatic KV, %s, %.2f MiB planned staging, %u expert slots "
                        "(%u with resident KV under the same limits, +%u, ceiling %u)\n",
                plan.hot ? "tiered" : "resident", plan.staging_bytes / 1048576.0, capacity, plan.resident_slots,
                plan.extra_slots(), stream_config.capacity);
    }
}

float bf16_value(uint16_t word) {
    const uint32_t bits = static_cast<uint32_t>(word) << 16;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

// The streams after every layer of the last step, and its routes.
void write_dumps(stbl_model *m, uint32_t column) {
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
            for (size_t i = 0; i < all; ++i) stream[i] = bf16_value(h[column * all + i]);
            if (fwrite(stream.data(), 4, all, m->dump) != all) throw std::runtime_error("short write to STBL_DUMP");
        }
        if (m->dump_routes) {
            int32_t ids[kMaxRoutedExperts];
            for (uint32_t rank = 0; rank < s.top_k; ++rank) ids[rank] = static_cast<int32_t>(d.routes(static_cast<uint32_t>(il), column).expert_ids[rank]);
            if (fwrite(ids, 4, s.top_k, m->dump_routes) != s.top_k) throw std::runtime_error("short write to STBL_DUMP_ROUTES");
        }
    }
}

// The output arrays cover the last `rows` positions. A prompt needs only its last prediction.
enum class Feed { Step, Verify, Prefill };

uint64_t check_headroom(stbl_model *m, uint64_t requested, uint32_t length) {
    auto &mem = m->kv_memory;
    uint64_t need = 0;
    if (requested) {
        const auto &d = *m->decoder;
        const auto cc = m->stream->cache().config_now();
        const bool by_default = d.config().layer_prefill;
        const uint64_t span = layer_prefill_max_bytes(d.shape(), m->stream->config().shape, length, d.config().balance_prefill, by_default);
        need = std::min(requested, span + layer_prefill_retention_bytes(cc, d.shape().top_k, span, by_default));
    }
    uint64_t room = 0;
    try {
        // The plan knows nothing of slots that came later.
        const uint64_t footprint = physical_footprint(), extra = m->elastic ? m->stream->segment_bytes() : 0;
        room = mem.room(available_memory(m->fixture), footprint - std::min(footprint, extra), mem.staged);
    } catch (const std::runtime_error &) {
        if (!mem.warned) fprintf(stderr, "stbl: automatic KV, VM sample unavailable, using chunked prefill\n");
        mem.warned = true;
        return 0;
    }
    const bool low = !room || room < need;
    if (low && !mem.warned) {
        fprintf(stderr, "stbl: automatic KV, limited VM headroom, %llu bytes for optional prefill scratch, "
                        "%llu requested\n", static_cast<unsigned long long>(room), static_cast<unsigned long long>(need));
    }
    mem.warned = low;
    return room < need ? room : requested;
}

// Allocate before mutating any part of the first call that can spill a complete group.
// A restored cold session can enter through draft prediction instead of a prompt.
uint64_t prepare_kv(stbl_model *m, uint32_t n, bool prefill, uint64_t limit) {
    const auto &p = m->kv_plan;
    if (p.policy != KvPolicy::Auto) return limit;
    const bool first = p.staging_bytes && !m->kv_memory.staged && m->decoder->position() + n >= p.hot + 4;
    if (prefill || first) limit = check_headroom(m, limit, n);
    if (first) {
        std::string why;
        if (!m->decoder->prepare_kv_staging(why)) throw std::runtime_error(why);
        m->kv_memory.staged = true;
    }
    return limit;
}

void forward(stbl_model *m, const int *tokens, int n, Feed feed, float *logits, int *next) {
    const int rows = feed == Feed::Prefill ? 1 : n;
    if (!m->decoder) throw std::runtime_error("the model is not open");
    if (n < 1 || n > (1 << 30)) throw std::runtime_error("bad position count");
    if (!tokens) throw std::runtime_error("no tokens");
    if (m->decoder->position() + static_cast<uint64_t>(n) > static_cast<uint64_t>(m->ctx)) throw std::runtime_error("context full");
    for (int j = 0; j < n; ++j) {
        if (tokens[j] < 0 || tokens[j] >= m->vocab) throw std::runtime_error("token out of range");
    }
    std::unique_lock<std::mutex> busy;
    std::vector<uint32_t> dropped;
    if (m->elastic) busy = m->elastic->enter(), m->stream->safe_point(dropped);
    const auto limit = feed == Feed::Prefill && n > int(kForwardWidth) && !m->dump && !m->dump_routes
                           ? std::min(m->prefill_limit, layer_prefill_budget(m->decoder->config().layer_prefill)) : 0;
    const auto budget = prepare_kv(m, n, feed == Feed::Prefill, limit);
    // With MTP, start at the first decode forward that finds the cache full.
    // This includes a loaded session, which has no prefill of its own.
    if (m->decode_slru && m->mtp && feed != Feed::Prefill && !m->protection_limit && !m->stream->cache().free_slots())
        m->protection_limit = m->stream->cache().protect_decode(true, true);
    if (m->decoder->config().kv_trace)
        m->decoder->trace_feed(feed == Feed::Prefill ? "prefill" : feed == Feed::Verify ? "verify" : "main");
    const bool verified = feed == Feed::Verify && size_t(n) == m->proposed.size() &&
                          std::equal(m->proposed.begin(), m->proposed.end(), tokens);
    m->proposed.clear();
    m->verified = false;
    m->reversible = false;
    m->last_positions = 0;
    const auto account = [&](const DecodeTokenReport &report) {
        STBL_PREFILL_OBSERVE(trace->account(report));
        m->hits += report.hits + report.prefetch_hits;
        m->misses += report.demand_misses;
        m->seconds[kNgram] += report.row_wait_us * 1e-6;
        m->seconds[kRouter] += (report.select_us + report.lookup_us) * 1e-6;
        m->seconds[kExpertRead] += report.read_wait_us * 1e-6;
        m->seconds[kCompute] += (report.batch_us + report.encode_us) * 1e-6;
        m->seconds[kHead] += report.head_us * 1e-6;
    };
    if (budget) {
        DecodeTokenReport report;
        int chosen;
        if (layer_prefill(*m->decoder, tokens, n, budget, chosen, report)) {
            account(report);
            if (next) *next = chosen;
            if (logits) std::transform(m->decoder->logits(), m->decoder->logits() + m->vocab, logits, bf16_value);
            m->prefill_spans = report.prefill_spans;
            m->span_capacity = report.span_capacity;
            m->span_bytes = report.span_bytes;
            m->retention_slots = report.retention_slots;
            m->handoff_gaps = report.handoff_gaps;
            m->last_positions = n;
            return;
        }
    }
    Qwen4Decoder::PromptPrefix prefix(*m->decoder);
    for (int j = 0; j < n; j += kForwardWidth) {
        DecodeTokenReport report;
        std::string why;
        if (m->elastic && j) m->stream->safe_point(dropped);
        const int count = std::min<int>(kForwardWidth, n - j);
        int64_t input[kForwardWidth];
        int32_t chosen[kForwardWidth];
        std::copy_n(tokens + j, count, input);
        if (feed == Feed::Prefill && n >= 64 && j + count < n) {
            if (!prefix.forward(input, count, report, why)) throw std::runtime_error(why);
        } else if (count == 1) {
            // The measured path of a single position. Its attention and selection stay in one submission a
            // layer, which the column kernels do not offer. A greedy round always keeps its first position.
            if (!m->decoder->step(input[0], chosen[0], report, why)) throw std::runtime_error(why);
        } else if (!m->decoder->forward(input, count, chosen, report, why)) {
            throw std::runtime_error(why);
        }
        account(report);
        for (int c = 0; c < count; ++c) {
            if (m->dump || m->dump_routes) write_dumps(m, c);
            const int index = j + c - (n - rows);
            if (index < 0) continue;
            if (next) next[index] = chosen[c];
            if (logits) {
                float *row = logits + static_cast<size_t>(index) * m->vocab;
                const uint16_t *words = m->decoder->logits() + static_cast<size_t>(c) * m->vocab;
                for (int i = 0; i < m->vocab; ++i) row[i] = bf16_value(words[i]);
            }
        }
        m->last_positions = feed == Feed::Verify ? count : n;
    }
    m->reversible = feed == Feed::Verify;
    m->verified = verified;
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

// A new prompt, append or restored session keeps cached bytes but clears protection.
void clear_prefill(stbl_model *m) {
    if (m->protection_limit) m->protection_limit = m->stream->cache().protect_decode(false);
    m->prefill_spans = m->span_capacity = m->span_bytes = 0;
    m->retention_slots = m->handoff_gaps = 0;
}

void end_block(stbl_model *m) {
    m->verified = m->reversible = false;
    m->last_positions = 0;
    m->proposed.clear();
    m->predictions.clear();
}

// matched: the drafts that were right, or nothing when the caller only knows what it keeps.
int keep_prefix(stbl_model *m, int keep, std::optional<size_t> matched) {
    return guarded(m, [&] {
        // Check before the decoder drops anything, so the caller can still correct the call.
        if (m->verified && matched && !DraftRule::consistent(m->predictions.size(), keep, *matched))
            throw std::runtime_error("kept positions and matched drafts contradict the verified round");
        if (keep != m->last_positions) {
            std::string why;
            if (!m->reversible) throw std::runtime_error("cannot drop committed positions");
            if (!m->decoder->rollback(keep, why)) throw std::runtime_error(why);
        }
        if (m->verified) m->mtp->verdict(keep, matched);
        m->verified = false;
        m->last_positions = keep;
        return 0;
    });
}

int predict(stbl_model *m, int token, int *ids, float *conf, const VerifyPrice *price) {
    return guarded(m, [&] {
        if (!m->mtp) throw std::runtime_error("no draft head: open with STBL_DSPARK=1");
        if (!ids || !conf || !m->decoder->position() || token < 0 || token >= m->vocab)
            throw std::runtime_error("draft requires a prefix, token and output buffers");
        if (price && (!std::isfinite(price->fixed) || !std::isfinite(price->slope) || !std::isfinite(price->draft)))
            throw std::runtime_error("invalid verify price");
        std::unique_lock<std::mutex> busy;
        if (m->elastic) busy = m->elastic->enter();
        prepare_kv(m, 0, false, 0);
        end_block(m);
        // A zero-draft decision or a failed projection can leave the hint
        // unclaimed. A main-layer acquire cannot retire group 1 holds.
        struct DraftScope {
            stbl_model *model;
            ~DraftScope() {
                model->drafting = false;
                if (model->decoder->config().prefetch_on_fill) model->stream->cache().drop_prefetch();
            }
        } scope{m};
        m->drafting = true;
        std::string why;
        if (!m->decoder->commit(why)) throw std::runtime_error(why);
        m->predictions = m->mtp->draft(m->decoder->history(), token, price);
        if (price) m->proposed.push_back(token);
        const auto n = m->predictions.size();
        // run.py and bench_suite.py allocate seven entries. The verifier
        // supplies the eighth position (the anchor) itself.
        for (size_t i = 0; i < kForwardWidth - 1; ++i) {
            ids[i] = i < n ? m->predictions[i].token : -1;
            conf[i] = i <= n ? 0.0f : std::numeric_limits<float>::quiet_NaN();
            if (price && i < n) m->proposed.push_back(ids[i]);
        }
        return static_cast<int>(n);
    });
}

stbl_model *open_library(const char *path, int ctx, int expert_slots, char *err, int errlen, bool with_limits) {
    try {
        auto m = std::make_unique<stbl_model>();
        open_model(m.get(), path, ctx, expert_slots, with_limits);
        return m.release();
    } catch (const std::exception &e) {
        if (err && errlen > 0) snprintf(err, static_cast<size_t>(errlen), "%s", e.what());
        fprintf(stderr, "stbl: open failed (%s)\n", e.what());
        return nullptr;
    }
}

}  // namespace

extern "C" {

stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen) {
    return open_library(path, ctx, expert_slots, err, errlen, false);
}

// Older clients set CUDA's implicit 15 GiB server budget even on Metal.
// Long-context auto also opts into sizing when called through stbl_open.
stbl_model *stbl_metal_open_with_limits(const char *path, int ctx, int expert_slots, char *err, int errlen) {
    return open_library(path, ctx, expert_slots, err, errlen, true);
}

int stbl_metal_cache_budget(const stbl_model *m, uint64_t *out, size_t n) {
    if (!m || !m->stream) return 0;
    const auto &b = m->budget;
    const auto cc = m->stream->cache().config_now();
    const uint64_t values[] = {b.available, b.pending, b.headroom, b.host_reserve, cc.slot_cost(),
                               cc.capacity, cc.minimum_slots(), b.cache_max};
    constexpr size_t count = sizeof values / sizeof values[0];
    if (out) std::copy_n(values, std::min(n, count), out);
    return count;
}

// The resident comparison uses the same startup snapshot, before optional retention history.
// Unbudgeted opens report zero pending bytes and no increase over the requested capacity.
int stbl_metal_kv_policy(const stbl_model *m, uint64_t *out, size_t n) {
    if (!m || !m->stream) return 0;
    const auto &p = m->kv_plan;
    const uint64_t values[] = {static_cast<uint64_t>(p.policy), p.hot, p.staging_bytes, p.resident_pending,
                               p.selected_pending, p.resident_slots, p.selected_slots, p.extra_slots()};
    constexpr size_t count = sizeof values / sizeof values[0];
    if (out) std::copy_n(values, std::min(n, count), out);
    return count;
}

void stbl_close(stbl_model *m) { delete m; }

// Capacity in tokens, live cold groups, attention reads, published writes,
// allocated K/V bytes and shared staging bytes. A group contains four rows.
// Two optional words give cumulative store read and write times in nanoseconds
// for a model opened with selection tracing. Snapshot exports are excluded.
int stbl_metal_kv_stats(stbl_model *m, uint64_t *out, size_t count) {
    return guarded(m, [&] {
        const auto stats = m->decoder->kv_stats();
        if (!out || count < 6) throw std::invalid_argument("KV statistics need at least six words");
        std::copy_n(stats.begin(), std::min(count, stats.size()), out);
        return 0;
    });
}

int stbl_step(stbl_model *m, int token, float *logits) {
    return guarded(m, [&] {
        int next = -1;
        forward(m, &token, 1, Feed::Step, logits, &next);
        return next;
    });
}

// logits: n rows of vocab values. next: the greedy token after each position.
int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    return guarded(m, [&] {
        forward(m, tokens, n, Feed::Verify, logits, next);
        return 0;
    });
}

// logits: the last position's. Returns the greedy token after it.
int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    return guarded(m, [&] {
        clear_prefill(m);
        int next = -1;
#ifdef STBL_METAL_PREFILL_TRACE
        PrefillTrace trace(n);
#endif
        forward(m, tokens, n, Feed::Prefill, logits, &next);
        if (m->decode_slru && !m->mtp && m->retention_slots) m->protection_limit = m->stream->cache().protect_decode(true);
#ifdef STBL_METAL_PREFILL_TRACE
        trace.finish(m->stream->config().readers);
#endif
        return next;
    });
}

// Optional Metal diagnostics. A fallback or failed prefill leaves no span
// evidence. Report the effective cache settings, including device defaults.
int stbl_metal_prefill_stats(const stbl_model *m, uint64_t *out, int n) {
    if (!m || !m->stream) return 0;
    const uint64_t values[] = {m->prefill_spans, m->span_capacity, m->span_bytes,
                               m->stream->cache().capacity(), m->stream->parallel_crc()};
    constexpr int count = sizeof values / sizeof values[0];
    if (out && n > 0) std::copy_n(values, std::min(n, count), out);
    return count;
}

uint32_t stbl_metal_decode_protection_limit(const stbl_model *m) {
    return m && m->protection_limit ? m->stream->cache().protection() : 0;
}

// An elastic cache: slots at open, now and at most, segments added and returned, experts dropped with them,
// segments that got no memory, and the nanoseconds all this took between forwards. 0 if the slots are fixed.
int stbl_metal_elastic_slots(const stbl_model *m, uint64_t *out, int n) {
    if (!m || !m->elastic) return 0;
    const auto s = m->elastic->stats();
    const uint64_t values[] = {s.opened, s.now, s.most, s.added, s.removed, s.dropped, s.refused, static_cast<uint64_t>(s.settle_ms * 1e6)};
    constexpr int count = sizeof values / sizeof values[0];
    if (out && n > 0) std::copy_n(values, std::min(n, count), out);
    return count;
}

// A slot's bytes without its exceptions, then the list of all experts' exceptions if there is one.
// Expert read bytes include preloads and prefetches. Only the last two
// fields describe the most recent prefill. Gaps are not reads.
int stbl_metal_expert_io(const stbl_model *m, uint64_t *out, int n) {
    if (!m || !m->stream) return 0;
    const auto &catalog = m->stream->catalog();
    const auto stats = m->stream->cache().stats();
    const uint64_t values[] = {catalog.slot_bytes(), m->stream->slot_exceptions() ? 0 : catalog.exception_bytes(), stats.read_bytes,
                               stats.failed_loads, m->retention_slots, m->handoff_gaps};
    constexpr int count = sizeof values / sizeof values[0];
    if (out && n > 0) std::copy_n(values, std::min(n, count), out);
    return count;
}

// A long call commits each full chunk before starting the next one.
int stbl_rollback(stbl_model *m, int keep) { return keep_prefix(m, keep, {}); }

// k: the first rejected draft, or the number verified when none was. A negative one becomes too large
// to pass the check of a verified round. The token the model wanted there would only label a leaf.
int stbl_rollback_path(stbl_model *m, int keep, int leaf, int k, int) {
    if (!leaf) return keep_prefix(m, keep, static_cast<size_t>(k));
    return guarded(m, []() -> int { throw std::runtime_error("STBL_QW_LEAF is unavailable on Metal"); });
}

int stbl_draft(stbl_model *m, int token, int *ids, float *conf) { return predict(m, token, ids, conf, nullptr); }
int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double slope, double draft) {
    const VerifyPrice price{a, slope, draft};
    return predict(m, token, ids, conf, &price);
}
int stbl_draft_lazy(const stbl_model *m) { return m && m->lazy; }
int stbl_draft_leaf(const stbl_model *, int *, int *) { return 0; }
void stbl_draft_alt(const stbl_model *m, int *alt) {
    if (m && alt) for (const auto &p : m->predictions) *alt++ = p.alternate;
}
void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    if (hits) *hits = m && m->mtp ? m->mtp->hits() : 0;
    if (misses) *misses = m && m->mtp ? m->mtp->misses() : 0;
}
// No leaf state: scripts/bench_suite.py binds this beside stbl_draft_leaf and reads 0 as "none".
int stbl_leaf_stats(const stbl_model *, double *, int) { return 0; }

int stbl_vocab(const stbl_model *m) { return m ? m->vocab : 0; }
int stbl_pos(const stbl_model *m) { return m ? static_cast<int>(m->decoder->position()) : 0; }
int stbl_head_screen_mode(const stbl_model *) { return 0; }

void stbl_reset(stbl_model *m) {
    if (!m) return;
    try {
        m->decoder->restart();
        clear_prefill(m);
        end_block(m);
    } catch (const std::exception &e) { m->err = e.what(); }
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
        const auto size = m->decoder->save_state(dst, cap);
        end_block(m);
        return static_cast<int64_t>(size);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_state_load(stbl_model *m, const void *src, size_t len) {
    return guarded(m, [&] {
        m->decoder->load_state(src, len);
        clear_prefill(m);
        end_block(m);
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
