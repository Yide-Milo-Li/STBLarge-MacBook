// The C entry points of the Metal engine library (stbl/metal/engine/stbl_api.cpp), as stbl/run.py
// calls them.
//
//   test_api CKPT IDS [--host] [--any-shape]
//
// IDS holds at least 16 token IDs, one a line. The test feeds them three ways (stbl_prefill and
// stbl_step, stbl_step_n, and all of them in one stbl_step_n in a second model) and requires the same
// logits and predictions from each. It checks the refusals (a token out of range, a full
// context, rollback past the last block, draft calls without MTP), the counters, and the STBL_DUMP
// and STBL_DUMP_ROUTES files against the logits' run. --host also compares every position with
// the whole-token host decode bit for bit, which holds on a CPU stand-in of the dispatcher and
// not on a device. --any-shape takes the shape from the checkpoint's config.json, for the
// stand-in's small model.

#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/decode_weights.h"
#include "models/qwen4_moe/metal/draft_weights.h"
#include "models/qwen4_moe/metal/expert_stream.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

#include "stbl.h"

extern "C" stbl_model *stbl_metal_open_with_limits(const char *, int, int, char *, int);
extern "C" int stbl_metal_cache_budget(const stbl_model *, uint64_t *, size_t);
extern "C" int stbl_metal_kv_stats(stbl_model *, uint64_t *, size_t);
extern "C" int stbl_metal_kv_policy(const stbl_model *, uint64_t *, size_t);
extern "C" int stbl_metal_prefill_stats(const stbl_model *, uint64_t *, int);
extern "C" int stbl_metal_expert_io(const stbl_model *, uint64_t *, int);
extern "C" uint32_t stbl_metal_decode_protection_limit(const stbl_model *);

using namespace stbl::models::qwen4_moe::metal;
namespace ref = stbl::models::qwen4_moe::metal::reference;

namespace {

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

bool has(const std::string &text, const std::string &part) { return text.find(part) != std::string::npos; }

float widen(uint16_t word) {
    const uint32_t bits = static_cast<uint32_t>(word) << 16;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

std::vector<uint8_t> file_bytes(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// The streams after every layer and the routes of a host step, as the dumps hold them.
struct HostDump : ref::StageSink {
    std::vector<float> streams;
    std::vector<int32_t> routes;
    void stage(int64_t, int, const char *name, ref::StageType, const void *data, size_t count) override {
        if (!strcmp(name, "stream")) {
            for (size_t i = 0; i < count; ++i) streams.push_back(widen(static_cast<const uint16_t *>(data)[i]));
        } else if (!strcmp(name, "routes")) {
            routes.insert(routes.end(), static_cast<const int32_t *>(data), static_cast<const int32_t *>(data) + count);
        }
    }
};

struct Opened {
    stbl_model *m = nullptr;
    Opened(const std::string &ckpt, int ctx, int slots, bool limited = false) {
        char err[512] = "";
        auto open = limited ? stbl_metal_open_with_limits : stbl_open;
        m = open(ckpt.c_str(), ctx, slots, err, sizeof err);
        check(m != nullptr, std::string("stbl_open: ") + err);
    }
    ~Opened() { stbl_close(m); }
};

}  // namespace

// Fails that many reads of the engine, whose byte source calls pread. The engine is linked into
// this program, so its calls resolve here.
static std::atomic<int> failing_reads{0};
// Or one read of a single file: the read `bad_read` counted from 1, with other bytes if bad_bytes is set.
static std::atomic<uint64_t> bad_file{0};
static std::atomic<int> file_reads{0}, bad_read{0};
static std::atomic<bool> bad_bytes{false};
extern "C" ssize_t pread(int fd, void *dst, size_t bytes, off_t offset) {
    using Read = ssize_t (*)(int, void *, size_t, off_t);
    static const Read real = reinterpret_cast<Read>(dlsym(RTLD_NEXT, "pread"));
    struct stat st;
    if (bad_file && !fstat(fd, &st) && uint64_t(st.st_ino) == bad_file && ++file_reads == bad_read) {
        if (!bad_bytes) return errno = EIO, -1;
        const ssize_t n = real(fd, dst, bytes, offset);
        if (n > 0) static_cast<uint8_t *>(dst)[n / 2] ^= 1;
        return n;
    }
    int left = failing_reads.load();
    while (left > 0 && !failing_reads.compare_exchange_weak(left, left - 1)) {}
    if (left <= 0) return real(fd, dst, bytes, offset);
    errno = EIO;
    return -1;
}

static std::vector<uint8_t> save(stbl_model *m) {
    std::vector<uint8_t> bytes(stbl_state_size(m));
    check(!bytes.empty() && stbl_state_save(m, bytes.data(), bytes.size()) == int64_t(bytes.size()), "state_save");
    return bytes;
}

#if defined(STBL_DECODE_FIXTURE) && !defined(__APPLE__)
// Only the host fixture accepts a synthetic available-memory snapshot.
static uint64_t test_slot_boundary(const std::string &ckpt, int context) {
    setenv("STBL_CACHE_HEADROOM_GIB", "0.5", 1);
    setenv("STBL_CACHE_RESERVE_GIB", "0.25", 1);
    setenv("STBL_METAL_PREFILL_RETAIN", "0", 1);
    uint64_t b[8] = {};
    {
        Opened baseline(ckpt, context, 0, true);
        check(stbl_metal_cache_budget(baseline.m, b, 8) == 8 && b[6] && b[6] < b[5], "minimum slot budget");
    }
    const uint64_t exact = b[1] + b[2] + b[3] + b[6] * b[4];
    for (const char *retain : {"0", "1"}) {
        setenv("STBL_METAL_PREFILL_RETAIN", retain, 1);
        setenv("STBL_METAL_TEST_AVAILABLE_BYTES", std::to_string(exact).c_str(), 1);
        {
            Opened fit(ckpt, context, 0, true);
            uint64_t actual[8] = {};
            check(stbl_metal_cache_budget(fit.m, actual, 8) == 8 && actual[1] == b[1] && actual[5] == b[6],
                  "optional history displaced a required slot");
        }
        setenv("STBL_METAL_TEST_AVAILABLE_BYTES", std::to_string(exact - 1).c_str(), 1);
        char why[512] = {};
        auto *too_small = stbl_metal_open_with_limits(ckpt.c_str(), context, 0, why, sizeof why);
        if (too_small) {
            stbl_close(too_small);
            throw std::runtime_error("opened one byte below minimum cache boundary");
        }
        check(has(why, "not enough memory"), "wrong refusal at minimum cache boundary");
    }
    setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "17179869184", 1);
    std::cout << "PASS minimum cache boundary with retention off and on\n";
    return b[1];
}

static void test_auto_headroom(const std::string &ckpt, const int *prompt, int n) {
    setenv("STBL_METAL_KV_POLICY", "auto", 1);
    setenv("STBL_METAL_KV_HOT", "4", 1);  // A stale fixed window must not force early spill.
    setenv("STBL_CACHE_RESERVE_GIB", "2", 1);
    setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "5905580032", 1);  // 5.5 GiB covers the pool but not the session reserve.
    setenv("STBL_METAL_KV_DIR", (ckpt + "/config.json").c_str(), 1);
    char error[512] = {};
    auto *fallback = stbl_open(ckpt.c_str(), 65536, 96, error, sizeof error);
    if (fallback) stbl_close(fallback);
    check(!fallback && has(error, "STBL_METAL_KV_DIR"), "fallback spent the session reserve");
    unsetenv("STBL_METAL_KV_DIR");
    Opened limited(ckpt, 65536, 96);
    auto *m = limited.m;
    uint64_t p[9] = {}, b[8] = {}, kv[6] = {}, spans[5] = {};
    p[8] = 99;
    check(stbl_metal_kv_policy(m, p, 9) == 8 && p[8] == 99 && p[0] == 2 && p[1] == 32768 && p[2],
          "auto layout or policy ABI");
    check(stbl_metal_cache_budget(m, b, 8) == 8 && b[3] == (2ull << 30) &&
          b[5] == p[6] && p[5] == 96 && p[6] == 96 && !p[7],
          "auto changed the fixed capacity");
    std::vector<float> logits(stbl_vocab(m)), control(logits.size());
    // Other programs took the remaining headroom after startup. A prefill must still work.
    setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "0", 1);
    const int expected = stbl_prefill(m, prompt, n, control.data());
    check(expected >= 0 && stbl_metal_prefill_stats(m, spans, 5) == 5 && !spans[0], "no fallback under pressure");
    const auto state = save(m);
    stbl_reset(m);
    setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "17179869184", 1);
    check(stbl_prefill(m, prompt, n, logits.data()) == expected && save(m) == state &&
          !memcmp(control.data(), logits.data(), logits.size() * sizeof(float)), "pressure fallback changed output");
    check(stbl_metal_prefill_stats(m, spans, 5) == 5 && spans[0] && spans[3] == p[6], "did not recover scratch");
    check(!stbl_metal_kv_stats(m, kv, 6) && !kv[1] && !kv[2] && !kv[3] && !kv[5], "short auto prompt touched cold KV");
    stbl_reset(m);
    setenv("STBL_METAL_LAYER_PREFILL", "0", 1);
    setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "5905580032", 1);
    FILE *log = tmpfile();
    const int saved = dup(STDERR_FILENO);
    check(log && saved >= 0 && dup2(fileno(log), STDERR_FILENO) >= 0, "capture headroom warning");
    const int actual = stbl_prefill(m, prompt, n, nullptr);
    fflush(stderr);
    check(dup2(saved, STDERR_FILENO) >= 0, "restore stderr");
    close(saved);
    rewind(log);
    char warning[1024] = {};
    const size_t len = fread(warning, 1, sizeof warning - 1, log);
    fclose(log);
    check(actual == expected && len && has(warning, "limited VM headroom"), "no warning with layer prefill off");
    setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "17179869184", 1);
    unsetenv("STBL_METAL_KV_POLICY");
    std::cout << "PASS auto KV budget, pressure fallback and recovery with exact state and logits\n";
}
#endif

static void check_retention(const std::string &ckpt, const int *prompt, int n, bool expect_cold) {
    setenv("STBL_METAL_PREFILL_RETAIN", "1", 1);
    setenv("STBL_METAL_DECODE_SLRU", "1", 1);
    Opened limited(ckpt, n, 0, true);
    auto *m = limited.m;
    std::vector<float> logits(stbl_vocab(m)), control(logits.size());
    setenv("STBL_METAL_LAYER_PREFILL", "0", 1);
    const int expected = stbl_prefill(m, prompt, n, control.data());
    check(expected >= 0, "chunked full context");
    check(!stbl_metal_decode_protection_limit(m), "chunked prefill activated segmented LRU");
    const auto state = save(m);
    stbl_reset(m);
    setenv("STBL_METAL_LAYER_PREFILL", "1", 1);
    check(stbl_prefill(m, prompt, n, logits.data()) == expected && save(m) == state &&
          !memcmp(control.data(), logits.data(), logits.size() * sizeof(float)), "budgeted retention changed the output");
    if (expect_cold) {
        uint64_t kv[6] = {};
        check(!stbl_metal_kv_stats(m, kv, 6) && kv[0] == 4 && kv[1] && kv[2] && kv[3],
              "budgeted retention did not exercise cold KV");
    }
    uint64_t io[6] = {};
    check(stbl_metal_expert_io(m, io, 6) == 6 && io[4] && !io[3], "budgeted full-context retention did not run");
    uint64_t budget[8] = {};
    check(stbl_metal_cache_budget(m, budget, 8) == 8 && budget[5] &&
          stbl_metal_decode_protection_limit(m) == budget[5] * 3 / 4, "wrong decode protection limit");
    check(stbl_state_load(m, state.data(), state.size()) == 0 && !stbl_metal_decode_protection_limit(m),
          "session load retained decode protection");
    stbl_reset(m);
    check(stbl_prefill(m, prompt, n, nullptr) == expected && stbl_metal_decode_protection_limit(m),
          "second retained prefill lost decode protection");
    stbl_reset(m);
    check(!stbl_metal_decode_protection_limit(m), "reset retained decode protection");
    std::cout << "PASS retained full context with automatic cache limits\n";
}

// Run last. A context exactly as long as the prompt used to leave no
// allowance for the recency table even when the cache hit the user's cap.
static void test_limited_retention(const std::string &ckpt, const std::vector<int> &ids, uint64_t slot, bool fixture) {
    constexpr int n = 17;
    int prompt[n];
    for (int i = 0; i < n; ++i) prompt[i] = ids[i % ids.size()];
    char cap[64];
    snprintf(cap, sizeof cap, "%.17g", slot * (fixture ? 96.5 : 512.5) / (1ULL << 30));
    setenv("STBL_CACHE_MAX_GIB", cap, 1);
    setenv("STBL_METAL_PREFETCH_FILL", "0", 1);
    setenv("STBL_METAL_LAYER_PREFILL_BYTES", "67108864", 1);
    setenv("STBL_METAL_LAYER_PREFILL", "1", 1);
    setenv("STBL_DSPARK", "0", 1);
#if defined(STBL_DECODE_FIXTURE) && !defined(__APPLE__)
    if (fixture) {
        setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "17179869184", 1);
        setenv("STBL_METAL_KV_HOT", "0", 1);
        const auto resident = test_slot_boundary(ckpt, n);
        check_retention(ckpt, prompt, n, false);
        setenv("STBL_METAL_KV_HOT", "4", 1);
        check(test_slot_boundary(ckpt, n) != resident, "cache limits ignored the tiered KV layout");
        check_retention(ckpt, prompt, n, true);
        test_auto_headroom(ckpt, prompt, n);
        return;
    }
#endif
    check_retention(ckpt, prompt, n, false);
}

// `slots` is the expert cache's capacity. It must stay below the model's expert count: the
// manifest and warm checks need a cache that loads on demand.
static void test_state(const std::string &ckpt, const std::vector<int> &ids, int pos, int slots) {
    std::vector<uint8_t> saved, after;
    std::vector<uint64_t> keys;
    int next;
    std::vector<float> logits;
    {
        Opened a(ckpt, pos + 2, slots);
        auto *m = a.m;
        check(stbl_pos(m) == 0 && !stbl_head_screen_mode(m), "initial position and screen");
        check(stbl_prefill(m, ids.data(), pos, nullptr) >= 0 && stbl_pos(m) == pos, "state prefill");
        saved = save(m);
        check(stbl_state_save(m, saved.data(), saved.size() - 1) < 0, "short destination");
        logits.resize(stbl_vocab(m));
        next = stbl_step(m, ids[pos], logits.data());
        after = save(m);
        check(next >= 0 && stbl_pos(m) == pos + 1, "step after save");
        const auto reject = [&](const void *data, size_t len, const char *why) {
            check(stbl_state_load(m, data, len) < 0 && has(stbl_error(m), why), std::string("bad session: ") + why);
            check(stbl_pos(m) == pos + 1 && save(m) == after, "a failed load changed the sequence");
        };
        reject(saved.data(), saved.size() - 1, "size");
        reject(nullptr, 0, "short");
        auto bad = saved;
        bad.back() ^= 1;
        reject(bad.data(), bad.size(), "CRC");
        bad = saved;
        bad[bad.size() / 2] ^= 1;
        reject(bad.data(), bad.size(), "CRC");
        bad = saved;
        bad[16] ^= 1;
        reject(bad.data(), bad.size(), "model");
        memcpy(bad.data(), "STBLSES2", 8);
        reject(bad.data(), bad.size(), "CUDA");
        keys.resize(stbl_cache_keys(m, nullptr, 0));
        check(!keys.empty() && stbl_cache_keys(m, keys.data(), keys.size()) == int(keys.size()), "manifest");
        stbl_reset(m);
        check(!stbl_pos(m) && stbl_cache_keys(m, nullptr, 0) == int(keys.size()), "reset lost the cache");
        // The step before the reset left one position a rollback could keep.
        check(stbl_rollback(m, 1) < 0, "a rollback kept a position of the sequence before the reset");
        // Another token at position 0: every row a session holds now differs from the saved
        // one, and the engine has a forward of one position again, which the load must forget.
        check(stbl_step(m, (ids[0] + 1) % stbl_vocab(m), nullptr) >= 0 && stbl_pos(m) == 1, "step before the reload");
        check(stbl_state_load(m, saved.data(), saved.size()) == 0 && stbl_pos(m) == pos, "reload");
        check(stbl_rollback(m, 1) < 0, "a rollback kept a position of the forward before the load");
        std::vector<float> got(logits.size());
        check(stbl_step(m, ids[pos], got.data()) == next && !memcmp(got.data(), logits.data(), got.size() * 4)
              && save(m) == after, "state, token or logits changed on continuation");
    }
    {
        Opened b(ckpt, pos + 1, slots);
        const int free = stbl_cache_free_slots(b.m);
        check(stbl_cache_warm(b.m, keys.data(), keys.size()) == int(keys.size()), "cache warm");
        check(stbl_cache_free_slots(b.m) == free - int(keys.size()), "free slots after warm");
        check(!stbl_state_load(b.m, saved.data(), saved.size()), "another fitting context");
        std::vector<float> got(logits.size());
        check(stbl_step(b.m, ids[pos], got.data()) == next && !memcmp(got.data(), logits.data(), got.size() * 4),
              "changed context changed the continuation");
        // A model that never ran the sequence has only what the session carried. The logits of
        // one step do not read every block: the index projections of an open group are read
        // when the group closes, so the state after the step is compared as well.
        check(save(b.m) == after, "a session loaded into another model continued to another state");
    }
    Opened small(ckpt, pos - 1, slots);
    check(stbl_state_load(small.m, saved.data(), saved.size()) < 0 && has(stbl_error(small.m), "context"), "short context");
}

// A read that fails once ends the sequence, not the model: a reset or a session load goes on.
static void test_failed_read(const std::string &ckpt, const std::vector<int> &ids, int slots) {
    Opened a(ckpt, 8, slots);
    auto *m = a.m;
    std::vector<float> want(stbl_vocab(m)), got(want.size());
    check(stbl_prefill(m, ids.data(), 3, nullptr) >= 0, "prefill before the fault");
    const auto saved = save(m);
    const int next = stbl_step(m, ids[3], want.data());
    const auto after = save(m);
    const auto fail = [&] {
        failing_reads = 1;
        check(stbl_step(m, ids[4], nullptr) == -1 && has(stbl_error(m), "stage rows") && failing_reads == 0, "a failed read was missed");
        check(stbl_step(m, ids[4], nullptr) == -1 && has(stbl_error(m), "takes no more") && !stbl_state_size(m),
              "a failed sequence took another token");
    };
    const auto go_on = [&](const char *how) {
        check(stbl_pos(m) == 3 && stbl_step(m, ids[3], got.data()) == next && got == want && save(m) == after,
              std::string("another continuation after a failed read and ") + how);
    };
    fail();
    stbl_reset(m);
    check(stbl_pos(m) == 0 && stbl_prefill(m, ids.data(), 3, nullptr) >= 0, std::string("prefill after a failed read: ") + stbl_error(m));
    go_on("a reset");
    fail();
    check(stbl_state_load(m, saved.data(), saved.size()) == 0, std::string("load after a failed read: ") + stbl_error(m));
    go_on("a load");
    // What the load refuses after its header leaves an empty sequence, not the failed one.
    fail();
    auto bad = saved;
    bad.back() ^= 1;
    check(stbl_state_load(m, bad.data(), bad.size()) < 0 && has(stbl_error(m), "CRC") && stbl_pos(m) == 0 &&
          stbl_prefill(m, ids.data(), 3, nullptr) >= 0, "a refused load after a failed read");
    go_on("a refused load");
    std::cout << "PASS reset and load after a failed read\n";
}

static void test_mtp_store(const std::string &path) {
    namespace cache = stbl::metal::cache;
    namespace weights = stbl::metal::weights;
    using namespace stbl::metal::compute;
    std::string why;
    CkptMeta g;
    ModelShape s;
    ComputeError err;
    weights::Error we;
    std::unique_ptr<weights::WeightStore> store;
    std::unique_ptr<Dispatcher> d;
    check(g.open(path, why) && config_shape(g, s, err), "fixture shape");
    check(weights::WeightStore::open(path, {path + ".f11", path + ".f11res"}, weights::qwen4_moe_registry_spec(), store, we),
          "fixture store");
    const char *root = getenv("STBL_METAL_ROOT");
    check(root && *root, "set STBL_METAL_ROOT for the MTP fixture");
    check(Dispatcher::create(std::string(root) + "/metal/compute/kernels.metal", "", d, err), "dispatcher");
    MtpWeights mtp;
    check(stage_mtp_weights(*d, *store, s, mtp, err) && mtp.resident.size() == 29, "MTP staging");
    ExpertStreamConfig cfg;
    cfg.include_mtp = true;
    cfg.capacity = s.top_k * 3;
    cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
    std::unique_ptr<ExpertStream> stream;
    if (!ExpertStream::open(*d, *store, cfg, stream, why)) throw std::runtime_error(why);
    auto &slots_cache = stream->cache();
    cache::RouteLease leases[2];
    for (uint32_t group : {0u, 1u}) {
        cache::ExpertKey key{group, 0, 0};
        auto &lease = leases[group];
        check(slots_cache.acquire(&key, 1, lease, why) && slots_cache.wait(lease, -1, why) == cache::WaitResult::kReady, "expert read");
        std::vector<ReadyExpertSlot> slots;
        check(stream->ready_slots(lease, slots, why) && slots.size() == 1, "slot handoff");
        weights::ExpertDescriptor desc;
        check(store->locate_expert(group ? weights::ExpertGroup::kMtp : weights::ExpertGroup::kMain, 0, 0, desc, we), "expert");
        std::vector<uint8_t> source(desc.slot_range.length);
        check(store->read_into(desc.slot_range, source.data(), source.size(), we), "read expected slot");
        auto *base = static_cast<const uint8_t *>(stream->slots().contents());
        check(!memcmp(base + lease.slots()[0].buffer_offset, source.data(), source.size()), "wrong expert group");
        if (group) check(memcmp(base + leases[0].slots()[0].buffer_offset, source.data(), source.size()), "aliased MTP weights");
    }
    for (auto &lease : leases) slots_cache.release(lease);
    std::cout << "PASS MTP stage and independent F11 bindings\n";
}

// A sequence decoded in rounds of 1 to 8 positions: the anchor and the first drafts for the others.
struct DraftRun {
    std::vector<int> tokens;       // greedy, one after each position from the prompt's last on
    std::vector<float> logits;     // of every kept position after the prompt
    std::vector<uint8_t> state;
    std::vector<int> drafts;       // of every round, kept or not
};

// Goes on until `known` has as many tokens as wanted. Every other round verifies `known` itself, so
// that whole blocks are kept and flushed. `price` lets the draft rule choose, which the clock decides.
static void draft_rounds(stbl_model *m, DraftRun &run, size_t want, const std::vector<int> &known, bool price) {
    const size_t vocab = stbl_vocab(m);
    for (int round = 0; run.tokens.size() < want; ++round) {
        int block[8] = {run.tokens.back()}, drafts[7], next[8];
        float conf[7];
        const int made = price ? stbl_draft_auto(m, block[0], drafts, conf, 1.0, 0.001, 0.0) : stbl_draft(m, block[0], drafts, conf);
        check(made >= 0 && (price || made == 7), std::string("drafts: ") + stbl_error(m));
        run.drafts.insert(run.drafts.end(), drafts, drafts + made);
        const size_t at = run.tokens.size();
        int width = std::min<int>(price ? made + 1 : round % 8 + 1, int(want - at));
        for (int i = 1; i < width; ++i) block[i] = !price && round % 2 && at + i - 1 < known.size() ? known[at + i - 1] : drafts[i - 1];
        std::vector<float> rows(vocab * width);
        check(stbl_step_n(m, block, width, rows.data(), next) == 0, std::string("verify: ") + stbl_error(m));
        int keep = 1;
        while (keep < width && block[keep] == next[keep - 1]) ++keep;
        check(stbl_rollback_path(m, keep, 0, keep - 1, -1) == 0, std::string("rollback: ") + stbl_error(m));
        run.tokens.insert(run.tokens.end(), next, next + keep);
        run.logits.insert(run.logits.end(), rows.begin(), rows.begin() + size_t(keep) * vocab);
    }
}

// The draft rule's words end a session, before its CRC. They start from a bandwidth that each open measures.
static bool same_session(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    constexpr size_t tail = sizeof(stbl::metal::engine::DraftRule::Saved) + sizeof(uint32_t);
    return a.size() == b.size() && a.size() > tail && !memcmp(a.data(), b.data(), a.size() - tail);
}

static void same_output(const DraftRun &a, const DraftRun &b, const std::string &what) {
    check(a.tokens == b.tokens, what + ": other tokens");
    check(a.logits.size() == b.logits.size() && !memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)), what + ": other logits");
}

// STBL_METAL_DRAFT_Q4 may change the drafts, but not the output, the session or an engine without drafts.
// hot: the KV window, 0 for the resident cache.
static void test_draft_q4(const std::string &ckpt, const std::vector<int> &ids, const std::string &hot, int slots) {
    constexpr int kPrompt = 11;
    constexpr size_t kTokens = 30, kHalf = 6;  // rounds of every width fit after the half
    const int ctx = kPrompt + int(kTokens) + 8;
    std::vector<int> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[i] = ids[i % ids.size()];
    const auto start = [&](stbl_model *m) {
        DraftRun run{{stbl_prefill(m, prompt.data(), kPrompt, nullptr)}, {}, {}};
        check(run.tokens[0] >= 0, std::string("prefill: ") + stbl_error(m));
        return run;
    };
    setenv("STBL_METAL_KV_DIR", "/tmp", 1);
    DraftRun plain;
    setenv("STBL_DSPARK", "0", 1);
    {
        Opened a(ckpt, ctx, slots);
        plain = start(a.m);
        std::vector<float> row(stbl_vocab(a.m));
        while (plain.tokens.size() < kTokens) {
            plain.tokens.push_back(stbl_step(a.m, plain.tokens.back(), row.data()));
            check(plain.tokens.back() >= 0, std::string("step: ") + stbl_error(a.m));
            plain.logits.insert(plain.logits.end(), row.begin(), row.end());
        }
    }
    setenv("STBL_DSPARK", "1", 1);
    setenv("STBL_METAL_KV_HOT", hot.c_str(), 1);
    const std::string kv = ", window " + hot;
    setenv("STBL_METAL_DRAFT_Q4", "0", 1);
    Opened exact(ckpt, ctx, slots);
    setenv("STBL_METAL_DRAFT_Q4", "1", 1);
    Opened cheap(ckpt, ctx, slots);
    stbl_model *const models[] = {exact.m, cheap.m};
    DraftRun half[2], whole[2];
    for (int on : {0, 1}) {
        half[on] = start(models[on]);
        draft_rounds(models[on], half[on], kHalf, plain.tokens, false);
        half[on].state = save(models[on]);
        whole[on] = half[on];
        draft_rounds(models[on], whole[on], kTokens, plain.tokens, false);
        whole[on].state = save(models[on]);
        same_output(whole[on], plain, std::string("drafts with STBL_METAL_DRAFT_Q4=") + (on ? "1" : "0") + kv);
    }
    check(same_session(half[0].state, half[1].state) && same_session(whole[0].state, whole[1].state),
          "the draft weights changed the session" + kv);
    for (int on : {0, 1}) {  // each goes on with the other's session
        DraftRun other = half[!on];
        check(stbl_state_load(models[on], other.state.data(), other.state.size()) == 0, std::string("load: ") + stbl_error(models[on]));
        draft_rounds(models[on], other, kTokens, plain.tokens, false);
        same_output(other, plain, "a session of the other setting" + kv);
        check(save(models[on]) == whole[!on].state, "a session of the other setting continued to another state" + kv);
    }
    // The attention kernels give the same bits, so they must not change a single 4-bit draft either. Equal
    // output alone would not show a draft that was scored without its experts.
    {
        const char *attention = "STBL_METAL_COMPACT_QSA", *given = getenv(attention);
        const std::string before = given ? given : "0";
        setenv(attention, before == "1" ? "0" : "1", 1);
        Opened other(ckpt, ctx, slots);
        DraftRun run = start(other.m);
        draft_rounds(other.m, run, kHalf, plain.tokens, false);
        draft_rounds(other.m, run, kTokens, plain.tokens, false);
        setenv(attention, before.c_str(), 1);
        same_output(run, plain, std::string("4-bit drafts with the other ") + attention + kv);
        check(run.drafts == whole[1].drafts, std::string(attention) + " changed the 4-bit drafts" + kv);
    }
    stbl_reset(cheap.m);
    DraftRun priced = start(cheap.m);
    draft_rounds(cheap.m, priced, kHalf, plain.tokens, true);
    plain.tokens.resize(priced.tokens.size());
    plain.logits.resize(priced.logits.size());
    same_output(priced, plain, "priced drafts" + kv);
    unsetenv("STBL_METAL_KV_HOT");
    std::cout << "PASS " << kTokens << " tokens, logits and sessions with and without 4-bit drafts, widths 1 to 8" << kv << "\n";
}

// STBL_METAL_DECODE_FADE may change which experts stay in the cache, but not the output, the drafts or the session.
// part: STBL_METAL_DRAFT_Q4 (0: the cache holds draft experts too), or "plain" for an engine without drafts.
static void test_decode_fade(const std::string &ckpt, const std::vector<int> &ids, const std::string &part, int slots) {
    constexpr int kPrompt = 11;
    constexpr size_t kHalf = 10, kTokens = 24;
    const int ctx = kPrompt + int(kTokens) + 8;
    std::vector<int> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[i] = ids[i % ids.size()];
    const auto keys = [](stbl_model *m) {
        std::vector<uint64_t> k(stbl_cache_keys(m, nullptr, 0));
        check(stbl_cache_keys(m, k.data(), int(k.size())) == int(k.size()), "cache keys");
        return k;
    };
    const auto sorted = [](std::vector<uint64_t> k) {
        std::sort(k.begin(), k.end());
        return k;
    };
    const auto start = [&](stbl_model *m) {
        DraftRun run{{stbl_prefill(m, prompt.data(), kPrompt, nullptr)}, {}, {}, {}};
        check(run.tokens[0] >= 0 && !stbl_metal_decode_protection_limit(m), std::string("prefill: ") + stbl_error(m));
        return run;
    };
    std::vector<uint64_t> held[2];
    if (part == "plain") {
        setenv("STBL_DSPARK", "0", 1);
        std::vector<int> tokens[2];
        for (int on : {0, 1}) {
            setenv("STBL_METAL_DECODE_FADE", on ? "1" : "0", 1);
            Opened a(ckpt, ctx, slots);
            tokens[on] = start(a.m).tokens;
            while (tokens[on].size() < kTokens) tokens[on].push_back(stbl_step(a.m, tokens[on].back(), nullptr));
            check(!stbl_metal_decode_protection_limit(a.m), "uses were counted without drafts");
            held[on] = keys(a.m);
        }
        check(tokens[0] == tokens[1] && held[0] == held[1], "STBL_METAL_DECODE_FADE changed an engine without drafts");
        std::cout << "PASS STBL_METAL_DECODE_FADE has no effect without drafts\n";
        return;
    }
    setenv("STBL_DSPARK", "1", 1);
    setenv("STBL_METAL_DRAFT_Q4", part.c_str(), 1);
    const std::string what = "STBL_METAL_DECODE_FADE with STBL_METAL_DRAFT_Q4=" + part;
    // Without guesses, then with them. Each engine closes before the next one opens, and only keys, output and sessions are kept.
    DraftRun half[2], whole[2];
    for (const char *guesses : {"0", "1"}) {
        setenv("STBL_METAL_PREFETCH_DECODE", guesses, 1);
        for (int on : {0, 1}) {
            setenv("STBL_METAL_DECODE_FADE", on ? "1" : "0", 1);
            Opened a(ckpt, ctx, slots);
            DraftRun run = start(a.m);
            draft_rounds(a.m, run, kHalf, {}, false);
            check(stbl_metal_decode_protection_limit(a.m) == uint32_t(slots) * 3 / 4, what + ": no protection or count in decode");
            half[on] = run;
            half[on].state = save(a.m);
            draft_rounds(a.m, run, kTokens, {}, false);
            held[on] = keys(a.m);
            run.state = save(a.m);
            whole[on] = run;
            if (*guesses == '0' || !on) continue;

            // The other setting's session goes on here. The cache keeps what it has, in the same order.
            DraftRun other = half[0];
            check(stbl_state_load(a.m, other.state.data(), other.state.size()) == 0, std::string("load: ") + stbl_error(a.m));
            check(!stbl_metal_decode_protection_limit(a.m) && keys(a.m) == held[1], what + ": a load moved the cache");
            draft_rounds(a.m, other, kTokens, {}, false);
            same_output(other, whole[0], what + ", a session of the other setting");
            // Another prompt in this cache, and in one warmed from its keys.
            stbl_reset(a.m);
            const auto left = keys(a.m);
            DraftRun again = start(a.m);
            draft_rounds(a.m, again, kTokens, {}, false);
            same_output(again, whole[0], what + ", a second turn");
            Opened warmed(ckpt, ctx, slots);
            check(stbl_cache_warm(warmed.m, left.data(), int(left.size())) == slots && keys(warmed.m) == left, what + ": the keys do not warm a cache");
        }
        same_output(whole[0], whole[1], what);
        check(whole[0].drafts == whole[1].drafts && same_session(half[0].state, half[1].state) && same_session(whole[0].state, whole[1].state),
              what + ": other drafts or another session");
        check(held[0].size() == size_t(slots) && held[1].size() == size_t(slots), what + ": the cache is not full");
        check(sorted(held[0]) != sorted(held[1]), what + " evicted the same experts as without");
    }
    std::cout << "PASS " << kTokens << " tokens, logits, drafts and sessions, " << what << "\n";
}

// The copies count as memory still to allocate, and there are none without drafts.
static void test_draft_budget(const std::string &ckpt) {
#if defined(STBL_DECODE_FIXTURE) && !defined(__APPLE__)
    constexpr int ctx = 64;
    CkptMeta meta;
    ModelShape s;
    stbl::metal::compute::ComputeError error;
    std::string why;
    check(meta.open(ckpt, why) && config_shape(meta, s, error), "cannot read the shape");
    setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "17179869184", 1);
    setenv("STBL_CACHE_HEADROOM_GIB", "0.5", 1);
    // A list of all exceptions or a retention table would change with the experts in the cache.
    setenv("STBL_METAL_SLOT_EXCEPTIONS", "1", 1);
    setenv("STBL_METAL_PREFILL_RETAIN", "0", 1);
    uint64_t pending[2][2];
    for (int drafts : {0, 1}) for (int on : {0, 1}) {
        setenv("STBL_DSPARK", drafts ? "1" : "0", 1);
        setenv("STBL_METAL_DRAFT_Q4", on ? "1" : "0", 1);
        Opened a(ckpt, ctx, 0, true);
        uint64_t b[8] = {};
        check(stbl_metal_cache_budget(a.m, b, 8) == 8, "budget");
        pending[drafts][on] = b[1];
    }
    check(pending[0][0] == pending[0][1], "4-bit drafts took memory without drafts");
    check(pending[1][1] - pending[1][0] == DraftWeights::bytes(s), "the budget misses the draft weights");
    for (const char *name : {"STBL_METAL_SLOT_EXCEPTIONS", "STBL_METAL_PREFILL_RETAIN", "STBL_CACHE_HEADROOM_GIB"}) unsetenv(name);
    std::cout << "PASS " << DraftWeights::bytes(s) << " bytes of draft weights in the budget, none without drafts\n";
#else
    (void)ckpt;  // needs a synthetic amount of memory
#endif
}

// A draft expert that cannot be read, or not as stored, ends the open and names itself.
static void test_failed_draft_experts(const std::string &ckpt, int slots) {
    CkptMeta meta;
    ModelShape s;
    stbl::metal::compute::ComputeError error;
    std::string why;
    check(meta.open(ckpt, why) && config_shape(meta, s, error), "cannot read the shape");
    char name[16];
    snprintf(name, sizeof name, "/L%02zu.f11", s.qsa.size());
    struct stat st;
    check(!stat((ckpt + ".f11" + name).c_str(), &st), "no file of draft experts");
    bad_file = st.st_ino;
    const auto reads = [&](const char *drafts) {
        setenv("STBL_DSPARK", drafts, 1);
        file_reads = 0;
        Opened a(ckpt, 16, slots);
        return file_reads.load();
    };
    // Without drafts only the sample check reads the file.
    setenv("STBL_METAL_DRAFT_Q4", "1", 1);
    const int sample = reads("0"), all = reads("1");
    check(all == sample + 2 * int(s.experts), "expected two reads for each draft expert");
    for (bool flip : {false, true}) for (int at : {sample + 1, sample + int(s.experts), all}) {
        file_reads = 0, bad_read = at, bad_bytes = flip;
        char err[512] = "";
        auto *m = stbl_open(ckpt.c_str(), 16, slots, err, sizeof err);
        if (m) stbl_close(m);
        check(!m && has(err, "4-bit draft weights") && has(err, "expert ") && has(err, flip ? "CRC32C" : "pread failed"),
              std::string("a bad read of a draft expert: ") + err);
    }
    bad_read = 0;
    check(reads("1") == all, "the next open differs");
    bad_file = 0;
    std::cout << "PASS " << s.experts << " draft experts read once at open, failed and flipped reads refused\n";
}

int main(int argc, char **argv) try {
    unsetenv("STBL_METAL_KV_POLICY");
    unsetenv("STBL_METAL_KV_HOT");
    check(argc >= 3, "expected a checkpoint directory and a file of token IDs");
    const std::string ckpt = argv[1];
    bool with_host = false, any_shape = false, boundary = false;
    std::string draft_q4, decode_fade;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--host")) with_host = true;
        else if (!strcmp(argv[i], "--any-shape")) any_shape = true;
        else if (!strcmp(argv[i], "--state-boundary")) boundary = true;
        else if (!strcmp(argv[i], "--draft-q4") && i + 1 < argc) draft_q4 = argv[++i];
        else if (!strcmp(argv[i], "--decode-fade") && i + 1 < argc) decode_fade = argv[++i];
        else if (!strcmp(argv[i], "--mtp-store")) {
            test_mtp_store(ckpt);
            return 0;
        }
        else throw std::runtime_error(std::string("unknown argument ") + argv[i]);
    }
    std::vector<int> ids;
    {
        std::ifstream in(argv[2]);
        for (int id; in >> id;) ids.push_back(id);
    }
    const int ctx = 16;
    check(ids.size() >= static_cast<size_t>(ctx), "the test takes 16 token IDs");
    if (any_shape) setenv("STBL_METAL_ANY_SHAPE", "1", 1);
    if (!draft_q4.empty()) {
        if (draft_q4 != "open") {
            test_draft_q4(ckpt, ids, draft_q4, any_shape ? 96 : 160);
            return 0;
        }
        if (any_shape) test_draft_budget(ckpt);
        test_failed_draft_experts(ckpt, any_shape ? 96 : 160);
        return 0;
    }
    if (!decode_fade.empty()) {
        test_decode_fade(ckpt, ids, decode_fade, any_shape ? 96 : 160);
        return 0;
    }
    stbl_reset(nullptr);
    check(!stbl_state_size(nullptr) && !stbl_pos(nullptr) && !stbl_cache_keys(nullptr, nullptr, 0) &&
          !stbl_cache_free_slots(nullptr), "empty session counters");
    check(stbl_state_save(nullptr, nullptr, 0) < 0 && stbl_state_load(nullptr, nullptr, 0) < 0 &&
          stbl_cache_warm(nullptr, nullptr, 0) < 0, "null session accepted");
    for (const char *opt : {"STBL_QW_LEAF", "STBL_PF_FAST"}) {
        char why[256] = {};
        setenv(opt, "1", 1);
        check(!stbl_open(ckpt.c_str(), ctx, 64, why, sizeof why) && has(why, opt), opt);
        unsetenv(opt);
    }
    const std::pair<const char *, const char *> malformed[] = {
        {"STBL_METAL_LAYER_PREFILL", "on"}, {"STBL_METAL_LAYER_PREFILL_BYTES", "64M"},
        {"STBL_METAL_PREFILL_PIPELINE", "2"}, {"STBL_METAL_PREFILL_RETAIN", "bad"},
        {"STBL_METAL_PREFILL_BATCH_SWIGLU", "yes"}, {"STBL_METAL_DECODE_SLRU", "bad"},
        {"STBL_METAL_PREFILL_DENSE_AHEAD", "true"}, {"STBL_METAL_PREFILL_WIDE", "16"},
        {"STBL_METAL_PREFILL_EXPERTS_AHEAD", "2"}, {"STBL_METAL_PREFILL_READS_AHEAD", "on"},
        {"STBL_METAL_PREFETCH_DECODE", "x"}, {"STBL_METAL_GUESS_GATE", "on"}, {"STBL_METAL_KEEP_WARM", "2"},
        {"STBL_METAL_COMPACT_QSA", "2"},
        {"STBL_METAL_DECODE_FADE", "on"},
        {"STBL_METAL_DRAFT_Q4", "2"}, {"STBL_METAL_EARLY_EXPERTS", "2"}};
    for (const auto &[opt, value] : malformed) {
        const char *given = getenv(opt);
        const std::string kept = given ? given : "";
        char why[256] = {};
        setenv(opt, value, 1);
        check(!stbl_open(ckpt.c_str(), ctx, 64, why, sizeof why) && has(why, opt), std::string(opt) + "=" + value + " opened");
        given ? setenv(opt, kept.c_str(), 1) : unsetenv(opt);
    }
    const int slots = any_shape ? 96 : 160;
    test_failed_read(ckpt, ids, slots);
    test_state(ckpt, ids, 3, slots);
    test_state(ckpt, ids, 13, slots);
    if (boundary) {
        CkptMeta meta;
        ModelShape shape;
        stbl::metal::compute::ComputeError error;
        std::string why;
        check(meta.open(ckpt, why) && config_shape(meta, shape, error), "cannot read the indexer budget");
        // One group beyond the budget is where the indexer first drops rows.
        const uint64_t first = uint64_t{shape.index_budget} + shape.index_ratio;
        check(first > 1 && first < 1u << 30, "invalid indexer boundary");
        std::vector<int> input(first + 1);
        for (size_t i = 0; i < input.size(); ++i) input[i] = ids[i % ids.size()];
        // Keep demand loading enabled while avoiding repeated evictions
        // on the way to the first selected group. This is the smallest default
        // capacity: a Mac with 48 GiB swapped during a run with 5,120 slots.
        const uint64_t all = uint64_t{shape.experts} * shape.qsa.size();
        check(all > 64, "the model has too few experts for a demand-loaded cache");
        const int slots = static_cast<int>(std::min<uint64_t>(all - 1, 3840));
        test_state(ckpt, input, first - 1, slots);
        test_state(ckpt, input, first, slots);
        std::cout << "PASS state before and after index selection at " << first << " visible rows\n";
    }

    // What cannot open says why and leaves nothing behind.
    char err[512] = "";
    check(stbl_open((ckpt + ".missing").c_str(), ctx, 0, err, sizeof err) == nullptr && err[0], "a missing checkpoint opened");
    err[0] = 0;
    check(stbl_open(ckpt.c_str(), 0, 0, err, sizeof err) == nullptr && has(err, "context"), "a context of no positions opened");

    setenv("STBL_METAL_PREFETCH_FILL", "bad", 1);
    check(stbl_open(ckpt.c_str(), ctx, 64, err, sizeof err) == nullptr && has(err, "STBL_METAL_PREFETCH_FILL"),
          "invalid prefetch mode accepted");
    unsetenv("STBL_METAL_PREFETCH_FILL");

    char pattern[] = "/tmp/stbl_api.XXXXXX";
    check(mkdtemp(pattern) != nullptr, "mkdtemp");
    const std::string dir = pattern, dump_path = dir + "/streams", routes_path = dir + "/routes";

    // A store that convert.py has not verified is refused, before anything of the checkpoint is read.
    for (const char *suffix : {".f11", ".f11res"}) {
        const std::string store = dir + "/ckpt" + suffix, pending = store + "/.stbl_run_meta.json";
        check(mkdir(store.c_str(), 0700) == 0 && std::ofstream(pending).put('{').flush().good(), "cannot write " + pending);
        err[0] = 0;
        check(stbl_open((dir + "/ckpt").c_str(), ctx, 0, err, sizeof err) == nullptr && has(err, store + " is not verified"),
              std::string("an unverified store opened: ") + err);
        unlink(pending.c_str()), rmdir(store.c_str());
    }

    // Null model and null output pointer guards.
    check(stbl_step(nullptr, ids[0], nullptr) == -1 && stbl_vocab(nullptr) == 0 && has(stbl_error(nullptr), "null"),
          "null model guards");
    check(stbl_timing(nullptr, nullptr, 9) == 0, "stbl_timing null model");
    check(!stbl_metal_cache_budget(nullptr, nullptr, 0), "cache budget null model");
    check(!stbl_metal_kv_policy(nullptr, nullptr, 0), "KV policy null model");
    check(!stbl_metal_expert_io(nullptr, nullptr, 0), "expert I/O null model");
    stbl_stats(nullptr, nullptr, nullptr);
    stbl_draft_stats(nullptr, nullptr, nullptr);
    stbl_prefetch(nullptr, nullptr);
    stbl_lookahead(nullptr, nullptr);
    uint64_t zero_pf[4] = {9, 9, 9, 9};
    stbl_prefetch(nullptr, zero_pf);
    for (uint64_t value : zero_pf) check(value == 0, "stbl_prefetch null model");
    uint64_t zero_la[4] = {9, 9, 9, 9};
    stbl_lookahead(nullptr, zero_la);
    for (uint64_t value : zero_la) check(value == 0, "stbl_lookahead null model");

    // Opening STBL_DUMP with an unwritable STBL_DUMP_ROUTES fails cleanly and closes STBL_DUMP.
    const std::string leak_dump = dir + "/leak_streams";
    setenv("STBL_DUMP", leak_dump.c_str(), 1);
    setenv("STBL_DUMP_ROUTES", (dir + "/missing/routes").c_str(), 1);
    err[0] = 0;
    check(stbl_open(ckpt.c_str(), ctx, slots, err, sizeof err) == nullptr && has(err, "STBL_DUMP_ROUTES"),
          "unwritable STBL_DUMP_ROUTES opened");
    unlink(leak_dump.c_str());

    // Model A: a prompt of five through stbl_prefill, six single steps, three positions in one
    // stbl_step_n, then steps to the end of the context. Its dumps are kept.
    setenv("STBL_DUMP", dump_path.c_str(), 1);
    setenv("STBL_DUMP_ROUTES", routes_path.c_str(), 1);
    std::vector<std::vector<float>> logits(ctx);
    std::vector<int> next(ctx, -1);
    int vocab = 0;
    uint64_t lookups = 0, batched = 0;
    uint64_t budget[9] = {};
    {
        Opened a(ckpt, ctx, slots);
        stbl_model *m = a.m;
        check(stbl_metal_cache_budget(m, budget, 8) == 8 && !budget[0] && budget[4] && budget[5] == uint64_t(slots),
              "fixed slots should skip memory sampling");
        vocab = stbl_vocab(m);
        check(vocab > 0, "no vocabulary");
        for (auto &row : logits) row.assign(static_cast<size_t>(vocab), -1.0f);

        // A refused token leaves the sequence where it was.
        check(stbl_step(m, vocab, logits[0].data()) == -1 && has(stbl_error(m), "token out of range"), "a token outside the vocabulary was taken");
        check(stbl_step(m, -1, logits[0].data()) == -1, "a negative token was taken");
        check(stbl_step_n(m, ids.data(), 0, nullptr, nullptr) == -1 && has(stbl_error(m), "bad position count"), "no positions were taken");
        check(stbl_step_n(m, ids.data(), ctx + 1, nullptr, nullptr) == -1 && has(stbl_error(m), "context full"), "more positions than the context were taken");
        // Regression: validate context bounds before allocating, and reject null token arrays.
        check(stbl_prefill(m, ids.data(), 1 << 28, nullptr) == -1 && has(stbl_error(m), "context full"),
              "oversized prefill count did not fail with context full");
        check(stbl_step_n(m, nullptr, 1, nullptr, nullptr) == -1 && has(stbl_error(m), "no tokens"),
              "stbl_step_n accepted null tokens");
        check(stbl_prefill(m, nullptr, 1, nullptr) == -1 && has(stbl_error(m), "no tokens"),
              "stbl_prefill accepted null tokens");
        check(stbl_timing(m, nullptr, 9) == 9, "stbl_timing null buffer");
        stbl_stats(m, nullptr, nullptr);
        stbl_draft_stats(m, nullptr, nullptr);
        stbl_prefetch(m, nullptr);
        stbl_lookahead(m, nullptr);

        next[4] = stbl_prefill(m, ids.data(), 5, logits[4].data());
        check(next[4] >= 0, std::string("stbl_prefill: ") + stbl_error(m));
        check(stbl_rollback(m, 5) == 0 && stbl_rollback(m, 4) == -1 && has(stbl_error(m), "cannot drop"), "rollback after a prefill");
        for (int pos = 5; pos < 11; ++pos) {
            next[pos] = stbl_step(m, ids[pos], logits[pos].data());
            check(next[pos] >= 0, std::string("stbl_step: ") + stbl_error(m));
        }
        check(stbl_rollback(m, 1) == 0 && stbl_rollback_path(m, 1, 0, 0, -1) == 0, "a rollback that keeps the step was refused");
        check(stbl_rollback_path(m, 1, 1, 0, -1) == -1, "a kept leaf was taken");
        std::vector<float> three(static_cast<size_t>(3) * vocab);
        check(stbl_step_n(m, ids.data() + 11, 3, three.data(), next.data() + 11) == 0, std::string("stbl_step_n: ") + stbl_error(m));
        for (int j = 0; j < 3; ++j) logits[11 + j].assign(three.begin() + j * vocab, three.begin() + (j + 1) * vocab);
        check(stbl_rollback(m, 4) == -1 && stbl_rollback(m, 3) == 0, "rollback after three positions");
        for (int pos = 14; pos < ctx; ++pos) next[pos] = stbl_step(m, ids[pos], nullptr);  // no logits asked for
        check(next[ctx - 1] >= 0, std::string("stbl_step without logits: ") + stbl_error(m));
        check(stbl_step(m, ids[0], logits[0].data()) == -1 && has(stbl_error(m), "context full"), "a position past the context was taken");

        // No draft head: the calls say so and change nothing.
        int d[8] = {}, depth = 0, leaf = 0;
        float conf[8] = {};
        uint64_t dh = 1, dm = 1;
        check(stbl_draft(m, ids[0], d, conf) == -1 && has(stbl_error(m), "no draft head"), "stbl_draft");
        check(stbl_draft_auto(m, ids[0], d, conf, 0.0, 0.0, 0.0) == -1, "stbl_draft_auto");
        check(stbl_draft_lazy(m) == 0 && stbl_draft_leaf(m, &depth, &leaf) == 0, "stbl_draft_lazy or stbl_draft_leaf");
        stbl_draft_alt(m, d);
        stbl_draft_stats(m, &dh, &dm);
        check(dh == 0 && dm == 0, "stbl_draft_stats");
        double leaf_counts[11] = {};
        check(stbl_leaf_stats(m, leaf_counts, 11) == 0, "stbl_leaf_stats");

        uint64_t hits = 0, misses = 0, pf[4] = {9, 9, 9, 9}, la[4] = {9, 9, 9, 9};
        double sec[16] = {};
        stbl_stats(m, &hits, &misses);
        lookups = hits + misses;
        check(misses > 0 && lookups > 0, "no expert reads");
        uint64_t io[7] = {};
        io[6] = 42;
        check(stbl_metal_expert_io(m, io, 7) == 6 && io[0] <= budget[4] && (io[0] == budget[4]) == bool(io[1]) &&
              io[2] >= misses * io[0] && io[2] <= misses * (budget[4] + (io[1] ? 0 : 2 * 16384)) && !io[3] && !io[4] && !io[5] && io[6] == 42, "expert I/O for demand reads");
        io[1] = 42;
        check(stbl_metal_expert_io(m, io, 1) == 6 && io[1] == 42, "expert I/O wrote past its count");
        check(stbl_timing(m, sec, 16) == 9 && sec[5] > 0.0 && sec[9] == 0.0, "stbl_timing");
        double two[2] = {-1.0, -1.0};
        check(stbl_timing(m, two, 1) == 9 && two[0] >= 0.0 && two[1] == -1.0, "stbl_timing wrote past its count");
        stbl_prefetch(m, pf);
        stbl_lookahead(m, la);
        for (int i = 0; i < 4; ++i) check(pf[i] == 0 && la[i] == 0, "prefetch counters without prefetch");
    }
    unsetenv("STBL_DUMP");
    unsetenv("STBL_DUMP_ROUTES");

    // Model B: size the cache automatically with the same ceiling as A. The
    // same tokens in one stbl_step_n must give the same logits and predictions.
    std::vector<float> all(static_cast<size_t>(ctx) * vocab);
    std::vector<int> nx(ctx, -1);
    {
        setenv("STBL_METAL_PREFETCH_FILL", "0", 1);
        if (any_shape) setenv("STBL_METAL_TEST_AVAILABLE_BYTES", "17179869184", 1);
        setenv("STBL_CACHE_HEADROOM_GIB", "0.5", 1);
        setenv("STBL_CACHE_RESERVE_GIB", "0.25", 1);
        char cap[64];
        snprintf(cap, sizeof cap, "%.17g", budget[4] * (slots + 0.5) / (1ULL << 30));
        setenv("STBL_CACHE_MAX_GIB", cap, 1);
        // Model A packed the output head if this device has the kernels. The logits below must not depend on it.
        setenv("STBL_METAL_F11_HEAD", "0", 1);
        Opened b(ckpt, ctx, 0, true);
        unsetenv("STBL_METAL_F11_HEAD");
        unsetenv("STBL_CACHE_MAX_GIB");
        unsetenv("STBL_CACHE_RESERVE_GIB");
        unsetenv("STBL_CACHE_HEADROOM_GIB");
        if (any_shape) unsetenv("STBL_METAL_TEST_AVAILABLE_BYTES");
        budget[8] = 42;
        check(stbl_metal_cache_budget(b.m, budget, 9) == 8 && budget[0] && budget[1] &&
              budget[2] == (1ULL << 29) && budget[3] == (1ULL << 28) && budget[5] == uint64_t(slots) &&
              budget[6] && budget[7] / budget[4] == uint64_t(slots) && budget[8] == 42 &&
              stbl_cache_free_slots(b.m) == slots, "budgeted cache capacity");
        check(stbl_step_n(b.m, ids.data(), ctx, all.data(), nx.data()) == 0, std::string("stbl_step_n: ") + stbl_error(b.m));
        for (int pos = 4; pos < ctx; ++pos) {
            check(nx[pos] == next[pos], "the prediction at position " + std::to_string(pos) + " depends on how the tokens were fed");
            if (pos >= 14) continue;
            check(!memcmp(all.data() + static_cast<size_t>(pos) * vocab, logits[pos].data(), static_cast<size_t>(vocab) * 4),
                  "the logits at position " + std::to_string(pos) + " depend on how the tokens were fed");
        }
        uint64_t hits = 0, misses = 0;
        stbl_stats(b.m, &hits, &misses);
        batched = hits + misses;
        check(batched > 0 && batched <= lookups, "the larger aligned unions made more lookups");
        check(stbl_rollback(b.m, 9) < 0 && stbl_rollback_path(b.m, 2, 1, 0, -1) < 0 && stbl_pos(b.m) == ctx,
              "rollback crossed the last chunk or accepted a leaf");
        check(stbl_rollback_path(b.m, 2, 0, 0, -1) == 0 && stbl_pos(b.m) == 10, "lost the first chunk");
        std::vector<float> replay(size_t{6} * vocab);
        check(stbl_step_n(b.m, ids.data() + 10, 6, replay.data(), nullptr) == 0 &&
              !memcmp(replay.data(), all.data() + 10 * vocab, replay.size() * 4), "wrong continuation after rollback");
        // One position runs as stbl_step does, which has nothing to roll back.
        check(stbl_rollback(b.m, 5) == 0 && stbl_step_n(b.m, ids.data() + 15, 1, replay.data(), nullptr) == 0 &&
              !memcmp(replay.data(), all.data() + 15 * vocab, size_t(vocab) * 4), "a block of one differs");
        check(stbl_rollback(b.m, 0) == -1 && has(stbl_error(b.m), "cannot drop") && stbl_rollback(b.m, 1) == 0 && stbl_pos(b.m) == ctx,
              "rollback after a block of one");
    }

    // Enable hints on a fresh model. The setting is captured at open.
    {
        setenv("STBL_METAL_PREFETCH_FILL", "1", 1);
        Opened c(ckpt, ctx, slots);
        unsetenv("STBL_METAL_PREFETCH_FILL");
        std::vector<float> hinted(all.size());
        std::vector<int> tokens(ctx, -1);
        check(stbl_step_n(c.m, ids.data(), ctx, hinted.data(), tokens.data()) == 0, "fill decode");
        check(tokens == nx && !memcmp(hinted.data(), all.data(), all.size() * sizeof(float)),
              "cache fill changed logits or predictions");
        uint64_t hits = 0, misses = 0, pf[4] = {}, la[4] = {};
        stbl_stats(c.m, &hits, &misses);
        stbl_prefetch(c.m, pf);
        stbl_lookahead(c.m, la);
        check(hits + misses == batched && (any_shape || pf[0] > 0), "missing lookups or fill reads");
        check(pf[1] + pf[2] + pf[3] <= pf[0] && la[0] == pf[0] && la[1] == pf[1] + pf[2] &&
              la[2] >= la[3] && la[3] == la[1], "inconsistent prefetch counters");
    }

    // Guesses in decode evict and read ahead. They must not show in the output.
    for (const char *on : {"0", "1", "1 with the gate"}) {
        setenv("STBL_METAL_PREFETCH_DECODE", std::string(on, 1).c_str(), 1);
        setenv("STBL_METAL_GUESS_GATE", on[1] ? "1" : "0", 1);
        Opened c(ckpt, ctx, slots);
        unsetenv("STBL_METAL_GUESS_GATE");
        unsetenv("STBL_METAL_PREFETCH_DECODE");
        std::vector<float> guessed(all.size());
        std::vector<int> tokens(ctx, -1);
        uint64_t pf[4] = {};
        for (int round = 0; round < 6; ++round) {
            stbl_reset(c.m);
            check(stbl_step_n(c.m, ids.data(), ctx - 3, guessed.data(), tokens.data()) == 0, "decode with guesses");
            for (int pos = ctx - 3; pos < ctx; ++pos)
                check((tokens[pos] = stbl_step(c.m, ids[pos], guessed.data() + size_t(pos) * vocab)) >= 0, "step with guesses");
            check(tokens == nx && !memcmp(guessed.data(), all.data(), all.size() * sizeof(float)),
                  "guesses changed logits or predictions");
        }
        stbl_prefetch(c.m, pf);
        check(pf[1] + pf[2] + pf[3] <= pf[0] && (pf[0] > 0) == (*on == '1'), "inconsistent guess counters");
        if (pf[0]) std::cout << "PASS guesses in decode, " << pf[0] << " reads, " << pf[1] + pf[2] << " right\n";
    }

    // At the first length eligible to skip unobserved projections, compare
    // against a call that must produce all rows. Include the next decode
    // step to catch changes to the state, history or pending routes.
    {
        constexpr int n = 64;
        const size_t row = static_cast<size_t>(vocab);
        std::vector<int> prompt(n), choices(n, -1);
        for (int i = 0; i < n; ++i) prompt[i] = ids[i % ctx];
        std::vector<float> rows(n * row), reference(row), actual(row);
        int continuation = -1;
        uint64_t hits = 0, misses = 0;
        const std::string full_routes = dir + "/full_routes";
        setenv("STBL_DUMP_ROUTES", full_routes.c_str(), 1);
        {
            Opened full(ckpt, n + 1, 512);
            unsetenv("STBL_DUMP_ROUTES");
            check(stbl_step_n(full.m, prompt.data(), n, rows.data(), choices.data()) == 0, "long stbl_step_n");
            check(!memcmp(rows.data(), all.data(), all.size() * sizeof(float)), "stbl_step_n lost early rows");
            for (int i = 0; i < ctx; ++i) check(choices[i] == nx[i], "stbl_step_n lost early choices");
            continuation = stbl_step(full.m, choices.back(), reference.data());
            check(continuation >= 0, "step after long stbl_step_n");
            stbl_stats(full.m, &hits, &misses);
        }
        Opened prefix(ckpt, n + 1, 512);
        const int last = stbl_prefill(prefix.m, prompt.data(), n, actual.data());
        check(last >= 0 && last == choices.back() && !memcmp(rows.data() + (n - 1) * row, actual.data(), row * sizeof(float)),
              "long prefill changed the final prediction or logits");
        // Without the switch the device decides which way the prompt went.
        uint64_t spans[5] = {};
        check(stbl_metal_prefill_stats(prefix.m, spans, 5) == 5, "prefill statistics");
        const bool layered = spans[0];
        const char *flag = getenv("STBL_METAL_LAYER_PREFILL");
        const bool unset = !flag || !*flag;
        check(unset || layered == !strcmp(flag, "1"), "the prefill did not follow its switch");
        // Fewer than 40 positions: where layers are only the default, chunks take a prompt that continues a sequence or
        // finds most of the cache empty. The rounds are the first prompt after the open, a continued one and a new one.
        for (const int few : {39, 41}) {
            Opened brief(ckpt, n, 512);
            for (const int before : {0, 1, 0}) {
                stbl_reset(brief.m);
                for (int i = 0; i < before; ++i) check(stbl_step(brief.m, prompt[i], nullptr) >= 0, "step before a short prefill");
                const uint64_t free = stbl_cache_free_slots(brief.m);
                check(stbl_prefill(brief.m, prompt.data() + before, few - before, actual.data()) == choices[few - 1] &&
                          !memcmp(rows.data() + (few - 1) * row, actual.data(), row * sizeof(float)),
                      "a short prefill changed the prediction or logits");
                check(stbl_metal_prefill_stats(brief.m, spans, 5) == 5, "prefill statistics");
                const bool chunks = unset && few - before < 40 && (before || free > spans[3] / 2);
                check(bool(spans[0]) == (layered && !chunks), "a short prefill did not go the expected way");
            }
        }
        check(stbl_step(prefix.m, last, actual.data()) == continuation && !memcmp(reference.data(), actual.data(), row * sizeof(float)),
              "long prefill changed the next prediction or logits");
        uint64_t found = 0, loaded = 0;
        stbl_stats(prefix.m, &found, &loaded);
        if (layered) {
            // Derive the union independently from the all-row route dump.
            // The continuation is a separate lookup of every layer's top_k.
            CkptMeta meta;
            ModelShape s;
            stbl::metal::compute::ComputeError error;
            std::string why;
            check(meta.open(ckpt, why) && config_shape(meta, s, error), "cannot read the route dimensions");
            std::ifstream file(full_routes, std::ios::binary);
            std::vector<int32_t> ids((n + 1) * s.qsa.size() * s.top_k);
            check(bool(file.read(reinterpret_cast<char *>(ids.data()), ids.size() * sizeof(int32_t))), "short route dump");
            std::vector<bool> seen(s.qsa.size() * s.experts);
            for (size_t i = 0; i < n * s.qsa.size() * s.top_k; ++i) {
                check(ids[i] >= 0 && uint32_t(ids[i]) < s.experts, "invalid expert in route dump");
                seen[(i / s.top_k % s.qsa.size()) * s.experts + ids[i]] = true;
            }
            const auto minimum = std::count(seen.begin(), seen.end(), true) + s.qsa.size() * s.top_k;
            const auto *limit = getenv("STBL_METAL_LAYER_PREFILL_BYTES");
            check(found + loaded >= minimum && found + loaded <= hits + misses &&
                  ((limit && *limit) || found + loaded == minimum), "wrong layer prefill lookup count");
        } else {
            check(hits == found && misses == loaded && found + loaded > batched,
                  "long prefill changed expert lookups");
        }
        unlink(full_routes.c_str());
        std::cout << "PASS 64-token " << (layered ? "layer-wise" : "chunked") << " prefill and continuation match all-row decode\n";
    }

    // Model C, for a small model only: more slots than the model has experts. Every expert is
    // loaded at open, so no lookup of the same tokens misses, and the predictions are the same.
    if (any_shape) {
        Opened c(ckpt, ctx, 1 << 20);
        std::vector<int> nx(ctx, -1);
        check(stbl_step_n(c.m, ids.data(), ctx, nullptr, nx.data()) == 0, std::string("stbl_step_n: ") + stbl_error(c.m));
        for (int pos = 4; pos < ctx; ++pos) {
            check(nx[pos] == next[pos], "the prediction at position " + std::to_string(pos) + " depends on the experts being resident");
        }
        uint64_t hits = 0, misses = 0;
        stbl_stats(c.m, &hits, &misses);
        check(misses == 0 && hits == batched, "a model with every expert resident read " + std::to_string(misses) + " experts on demand");
    }

    // The dumps: every layer of every position, in order.
    const std::vector<uint8_t> streams = file_bytes(dump_path), routes = file_bytes(routes_path);
    const uint64_t layer_rows = routes.size() / (ctx * 4);  // layers x top_k before deduplication
    check(routes.size() == layer_rows * ctx * 4 && lookups <= layer_rows * ctx, "inconsistent rank count");
    check(!streams.empty() && streams.size() % (static_cast<size_t>(ctx) * 16) == 0, "STBL_DUMP holds " + std::to_string(streams.size()) + " bytes");

    if (with_host) {
        std::string why;
        stbl::metal::compute::ComputeError cerr;
        CkptMeta meta;
        check(meta.open(ckpt, why), why);
        ModelShape s;
        check(any_shape ? config_shape(meta, s, cerr) : model_shape(meta, s, cerr), cerr.format());
        if (any_shape) {
            StDir files;
            check(files.open(ckpt, why), why);
            const StTensor *shard = files.tensor("model.language_model.layers." + std::to_string(s.ple_layer) +
                                                 ".ple.ple_embedding.ngram_embedding.shard_0.weight");
            check(shard && shard->dims.size() == 2, "unexpected n-gram shard");
            s.ngram_rows = static_cast<uint32_t>(shard->dims[1]);
        }
        check(layer_rows == s.qsa.size() * s.top_k, "the lookups a position are not layers x top_k");
        auto source = ref::open_checkpoint(ckpt, why);
        check(source != nullptr, why);
        ref::HostDecoder host;
        check(host.open(s, *source, 0, why), why);
        HostDump want;
        for (int pos = 0; pos < ctx; ++pos) {
            ref::StepResult step;
            check(host.step(ids[pos], step, &want, why), why);
            if (pos < 4) continue;
            check(step.next == next[pos], "position " + std::to_string(pos) + " predicts another token than the host decode");
            if (pos >= 14) continue;
            for (int i = 0; i < vocab; ++i) {
                check(logits[pos][i] == widen(step.logits[i]), "position " + std::to_string(pos) + " has other logits than the host decode");
            }
        }
        check(streams.size() == want.streams.size() * 4 && !memcmp(streams.data(), want.streams.data(), streams.size()),
              "STBL_DUMP is not the host decode's streams");
        check(routes.size() == want.routes.size() * 4 && !memcmp(routes.data(), want.routes.data(), routes.size()),
              "STBL_DUMP_ROUTES is not the host decode's routes");
    }
    unlink(dump_path.c_str());
    unlink(routes_path.c_str());
    rmdir(dir.c_str());
    const char *retain = getenv("STBL_METAL_PREFILL_RETAIN");
    if (any_shape || (retain && !strcmp(retain, "1"))) test_limited_retention(ckpt, ids, budget[4], any_shape);
    std::cout << "PASS engine entry points: " << ctx << " positions fed three ways" << (with_host ? ", equal to the host decode" : "") << "\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
