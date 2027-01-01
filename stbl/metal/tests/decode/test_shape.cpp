#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/draft_config.h"
#include "models/qwen4_moe/metal/expert_stream.h"
#include "metal/engine/cache_limits.h"
#include "metal/engine/kv_policy.h"
#include "metal/compute/validate.h"
#include <cstring>
#include "core/f11_format.h"

#include <cassert>
#include <iostream>
#include <set>

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::metal::compute;

static void test_capacity() {
    DeviceCapabilities caps;
    caps.name = "Apple M5 Pro";
    caps.has_unified_memory = true;
    caps.max_buffer_length_bytes = 30150672384ULL;
    assert(expert_capacity(caps, 1024, 0, 10240) == 4096);
    assert(expert_capacity(caps, 8192, 0, 10496) == 4096);
    assert(expert_capacity(caps, 16384, 0, 10240) == 4096);
    assert(expert_capacity(caps, 16384, 0, 160) == 160);
    assert(expert_capacity(caps, 8192, 5120, 10496) == 5120);
    assert(expert_capacity(caps, 8192, 4096, 10496) == 4096);
    assert(expert_capacity(caps, 16385, 0, 10240) == 3840);
    assert(expert_capacity(caps, 32768, 0, 10496) == 3840);
    // Other copies of weights lower the default, but neither a request nor a model that fits.
    assert(expert_capacity(caps, 32768, 0, 10496, 66) == 3774);
    assert(expert_capacity(caps, 32768, 3840, 10496, 66) == 3840);
    assert(expert_capacity(caps, 32768, 0, 160, 66) == 160);
    assert(expert_capacity(caps, 65536, 0, 10496) == 3840);
    assert(expert_capacity(caps, 32768, 5120, 10496) == 5120);
    assert(expert_capacity(caps, 32768, 2048, 10240) == 2048);
    assert(expert_capacity(caps, 32768, 0, 160) == 160);
    assert(expert_capacity(caps, 32768, 20000, 10496) == 10496);
    caps.has_unified_memory = false;
    assert(expert_capacity(caps, 8192, 0, 10240) == 5120);
    assert(expert_capacity(caps, 32768, 0, 10240) == 5120);
    caps.has_unified_memory = true;
    caps.max_buffer_length_bytes *= 2;
    assert(expert_capacity(caps, 8192, 0, 10496) == 5120);
    assert(expert_capacity(caps, 32768, 0, 10496) == 5120);
    caps.max_buffer_length_bytes /= 2;
    caps.name = "other";
    assert(expert_capacity(caps, 8192, 0, 10240) == 5120);
    assert(expert_capacity(caps, 32768, 0, 10240) == 5120);
}

static void test_kv_policy() {
    using namespace stbl::metal;
    using engine::kv_plan;
    assert(!kv_plan("", "", 65536).hot);
    assert(kv_plan("", "4", 65536).hot == 4);
    assert(kv_plan("tiered", "0", 65536).hot == 32768);
    assert(kv_plan("tiered", "16384", 65536).hot == 16384);
    assert(!kv_plan("resident", "bad", 65536).hot);
    assert(!kv_plan("auto", "4", 32768).hot);
    assert(kv_plan("auto", "bad", 32769).hot == 32768);
    auto near_limit = kv_plan("auto", "", 32769);
    near_limit.prefer_resident_if_cheaper(100, 101);
    assert(!near_limit.hot);
    for (const auto *mode : {"bad", "tiered", ""}) {
        try {
            kv_plan(mode, mode[0] == 'b' ? "4" : "6", 65536);
            assert(false);
        } catch (const std::invalid_argument &) {}
    }

    cache::CacheConfig cc;
    cc.capacity = 3840;
    cc.slot_bytes = 4374528;
    cc.top_k = 64;
    cache::CacheBudget b;
    constexpr uint64_t resident = 3ull << 30, tiered = resident - 703629316, small = tiered - (320ull << 20);
    const auto price = [&](uint32_t hot) -> uint64_t {
        if (hot == 24576) return small + (160ull << 20);
        if (hot == 16384) return small;
        assert(hot == 8192);
        return small - (160ull << 20);
    };
    b.headroom = 5ull << 30;
    b.host_reserve = 2ull << 30;
    b.available = b.headroom + b.host_reserve + resident + 1280 * cc.slot_bytes;
    const auto decide = [&](uint32_t ctx, uint64_t device_cap = UINT64_MAX) {
        auto p = kv_plan("auto", "", ctx);
        engine::choose_kv_window(p, ctx, cc, device_cap, b, resident, tiered, 8, price);
        p.selected_slots = b.slots_that_fit(cc, device_cap);
        return p;
    };
    auto p = decide(65536);
    assert(p.hot == 32768 && p.resident_slots == 1280 && p.selected_slots == 1440 && p.extra_slots() == 160);
    assert(b.pending == tiered && decide(131072).hot == 32768 && decide(131073).hot == 16384);
    // Leaving memory takes an eighth more slots: 160 of them pay at 1,287 resident slots, not at 1,288.
    b.available += 7 * cc.slot_bytes;
    assert(decide(65536).hot == 32768 && decide(65536).extra_slots() == 160);
    b.available += cc.slot_bytes;
    assert(!decide(65536).hot && b.pending == resident && decide(65536).selected_slots == 1288);
    b.available -= 8 * cc.slot_bytes;
    b.cache_max = 1270 * cc.slot_bytes;
    assert(!decide(262144).hot && !decide(65536).extra_slots());
    b.cache_max = 1439 * cc.slot_bytes;
    assert(!decide(65536).hot);
    b.cache_max = 1440 * cc.slot_bytes;
    assert(decide(65536).hot == 32768 && decide(65536).extra_slots() == 160);
    b.cache_max = 0;
    assert(!decide(65536, 1280 * cc.slot_bytes).extra_slots());
    // A constrained expert pool can keep 8K more recent rows without losing a slot.
    const auto cap = 1470 * cc.slot_bytes;
    for (bool user : {true, false}) {
        b.cache_max = user ? cap : 0;
        p = decide(262144, user ? UINT64_MAX : cap);
        assert(p.hot == 24576 && p.selected_slots == 1470 && b.pending == price(24576));
    }
    b.cache_max = 0;
    b.available = b.headroom + b.host_reserve + 1470 * cc.slot_bytes + price(24576);
    b.cache_max = cap;
    assert(decide(262144).hot == 24576);
    --b.available;
    assert(decide(262144).hot == 16384);
    b.cache_max = 0;
    b.available = b.headroom + b.host_reserve + tiered + cc.minimum_slots() * cc.slot_bytes - 1;
    assert(decide(65536).hot == 16384);
    auto rescue = kv_plan("auto", "", 32769);
    engine::choose_kv_window(rescue, 32769, cc, UINT64_MAX, b, tiered, tiered + 1024, 8, price);
    assert(rescue.hot == 16384 && rescue.resident_slots == cc.minimum_slots() - 1);
    b.available = b.headroom + b.host_reserve + price(8192) + cc.minimum_slots() * cc.slot_bytes;
    p = decide(65536);
    assert(p.hot == 8192 && p.selected_slots == cc.minimum_slots() && b.pending == price(8192));
    --b.available;
    assert(decide(65536).selected_slots < cc.minimum_slots());
    auto constrained = cc;
    std::string error;
    assert(!b.limit(constrained, UINT64_MAX, error) && constrained.capacity == cc.capacity);
    constexpr uint64_t gib = 1ull << 30;
    engine::KvHeadroom monitor{3 * gib, 18 * gib, 4 * gib, 32 << 20};
    // Untouched slots are future allocations. A session that has been materialized already
    // reduced available memory and must not be charged again.
    assert(monitor.room(23 * gib, 3 * gib, false) == gib);
    assert(!monitor.room(15 * gib, 3 * gib, false));
    assert(monitor.room(23 * gib - gib / 4, 3 * gib + gib / 4, false) == gib);
    assert(monitor.room(5 * gib, 25 * gib, false) == gib - (32 << 20));
    assert(monitor.room(5 * gib, 25 * gib, true) == gib);
    assert(!monitor.room(gib, 0, true));
}

static void test_cache_budget() {
    using namespace stbl::metal;
    constexpr uint64_t gib = 1ull << 30, slot = 4374528;
    assert(engine::available_bytes(120, 20, 50, 16384) == 150 * 16384);
    for (const auto &bad : {"-1", "inf", "nan", "4GiB", "1e309", "17179869184", " ", "1e-325", "-1e-999"}) {
        try {
            engine::limit_bytes("test", bad);
            assert(false);
        } catch (const std::invalid_argument &) {}
    }
    assert(engine::limit_bytes("test", "4.125") == 4 * gib + gib / 8);
    assert(engine::limit_bytes("test", "0.0e9", true) == 0);
    assert(engine::limit_bytes("test", "1e-10") == 1);
    try {
        engine::limit_bytes("test", "1e-10", true);
        assert(false);
    } catch (const std::invalid_argument &) {}
    try {
        engine::available_bytes(120, 140, 50, 4096);
        assert(false);
    } catch (const std::runtime_error &) {}

    cache::CacheBudget b;
    unsetenv("STBL_CACHE_HEADROOM_GIB");
    unsetenv("STBL_CACHE_RESERVE_GIB");
    unsetenv("STBL_CACHE_MAX_GIB");
    assert(!engine::read_cache_limits(16384, b));
    assert(engine::read_cache_limits(16384, b, true) && b.headroom == 4 * gib + 16384ull * 4096);
    setenv("STBL_CACHE_RESERVE_GIB", "2", 1);
    assert(engine::read_cache_limits(16384, b));
    assert(b.headroom == 4 * gib + 16384ull * 4096 && b.host_reserve == 2 * gib);
    setenv("STBL_CACHE_HEADROOM_GIB", "8.25", 1);
    setenv("STBL_CACHE_MAX_GIB", "10.5", 1);
    assert(engine::read_cache_limits(65536, b));
    assert(b.headroom == 8 * gib + gib / 4 && b.host_reserve == 2 * gib && b.cache_max == 10 * gib + gib / 2);
    setenv("STBL_CACHE_HEADROOM_GIB", "0", 1);
    unsetenv("STBL_CACHE_RESERVE_GIB");
    unsetenv("STBL_CACHE_MAX_GIB");
    assert(engine::read_cache_limits(16384, b) && !b.headroom && !b.host_reserve && !b.cache_max);
    unsetenv("STBL_CACHE_HEADROOM_GIB");

    cache::CacheConfig cc;
    cc.slot_bytes = slot;
    cc.top_k = 64;
    std::string error;
    for (const uint32_t pins : {0u, 8u}) {
        cc.mtp_pins = pins;
        for (const uint32_t prefetch : {0u, 8u}) {
            cc.prefetch_round = prefetch;
            const uint32_t minimum = 128 + pins + prefetch;
            assert(cc.minimum_slots() == minimum);
            b.pending = 2 * gib;
            b.headroom = 8 * gib;
            b.host_reserve = gib;
            b.available = 11 * gib + minimum * slot;
            cc.capacity = 4096;
            assert(b.limit(cc, UINT64_MAX, error) && cc.capacity == minimum);
            assert(!b.remaining(cc.capacity * slot));
            b.available += 120 * 1024;
            assert(b.remaining(cc.capacity * slot) == 120 * 1024);
            b.available -= 120 * 1024;
            // One byte short must fail before any slot allocation, never select the default.
            cc.capacity = 4096;
            --b.available;
            assert(!b.limit(cc, UINT64_MAX, error) && cc.capacity == 4096);
        }
    }
    b.available = 48 * gib;
    assert(b.limit(cc, UINT64_MAX, error) && cc.capacity == 4096);
    b.cache_max = 200 * slot + slot - 1;
    assert(b.limit(cc, UINT64_MAX, error) && cc.capacity == 200);
    assert(b.limit(cc, 180 * slot, error) && cc.capacity == 180);
    b.cache_max = 0;
    b.headroom = UINT64_MAX;
    assert(!b.limit(cc, UINT64_MAX, error));
    b.pending = UINT64_MAX;
    b.available = 0;
    assert(!b.limit(cc, UINT64_MAX, error) && !b.remaining(UINT64_MAX));
}

static void test_bf16_metadata() {
    const DecodeTensor t{"projection", WeightKind::kExpert, {2, 8, 512}};
    stbl::metal::weights::SourceTensorInfo a;
    a.name = t.name;
    a.rank = 3;
    a.experts = 2;
    a.rows = 8;
    a.k = 512;
    a.nbytes = 2 * 8 * 512 * 2;
    a.dtype = DT_BF16;
    ComputeError err;
    assert(check_tensor(t, a, err));
    // Isolate each metadata check, including rank with a valid trailing matrix.
    auto reject = [&](auto field, auto value) {
        auto bad = a;
        bad.*field = value;
        assert(!check_tensor(t, bad, err) && err.field == "source_shape");
    };
    using Info = decltype(a);
    reject(&Info::dtype, ~0u);
    reject(&Info::nbytes, a.nbytes - 2);
    reject(&Info::experts, 1);
    reject(&Info::rows, 4);
    reject(&Info::k, 256);
    auto matrix = a;
    matrix.rank = 2;
    matrix.rows = 2;
    assert(!check_tensor(t, matrix, err) && err.field == "source_shape");
}

static void test_bindings() {
    F11KBindingTable table;
    ComputeError err;
    const uint64_t span = f11::expert_block_bytes(4, 512);
    for (int i = 6856; i >= 0; --i)
        assert(table.insert_validated({i * span, 4, 512, 0, 0}, err));
    F11KBindingToken token;
    assert(table.match({1, 6857 * span, span, span}, 4, 512, 0, 0, err, &token));
    // This range cuts into both neighbors but ends before the third block.
    table.erase_overlapping({span / 2, 4, 512, 0, 0});
    assert(table.size() == 6855 && !table.has_token(span, token, err));
    assert(table.match({1, 6857 * span, 2 * span, span}, 4, 512, 0, 0, err));
    assert(table.insert_validated({span, 4, 512, 0, 0}, err));
    assert(!table.has_token(span, token, err));
    table.erase_overlapping({span + 1, 0, 0, 0, 0});
    assert(table.size() == 6855);
}

static void test_retry_setting() {
    const char *name = "STBL_DRAFT_RETRY";
    const auto retry = [&](const char *value) {
        assert(!(value ? setenv(name, value, 1) : unsetenv(name)));
        return draft_config(0).rule.retry;
    };
    assert(!retry(nullptr) && !retry("") && !retry("0") && retry("1"));
    for (const char *bad : {"2", "-1", "01", "1 ", "on"}) {
        try {
            retry(bad);
            assert(false);
        } catch (const std::invalid_argument &e) {
            assert(e.what() == std::string("invalid ") + name);
        }
    }
    unsetenv(name);
}

int main(int argc, char **argv) {
    assert(argc == 2 || argc == 3);
    test_bindings();
    test_bf16_metadata();
    test_capacity();
    test_kv_policy();
    test_cache_budget();
    test_retry_setting();
    CkptMeta g;
    std::string why;
    assert(g.open(argv[1], why));
    ModelShape s;
    ComputeError err;
    assert(model_shape(g, s, err));
    if (argc == 3) {
        assert(std::string(argv[2]) == "--mtp");
        std::set<std::string> names;
        uint32_t experts = 0;
        for (const auto &t : mtp_tensors(s)) {
            assert(t.name.rfind("mtp.", 0) == 0 && names.insert(t.name).second);
            assert(t.kind == WeightKind::kRaw || t.kind == WeightKind::kExpert);
            if (t.kind == WeightKind::kExpert) ++experts;
            std::cout << t.name << " BF16";
            for (auto n : t.shape) std::cout << ' ' << n;
            std::cout << '\n';
        }
        assert(names.size() == 31 && experts == 2);
        const auto b = draft_bytes(s, 4374528, s.vocab);
        assert(b.step == 141637120.0 + 1017118720.0 && b.slope == 40.0 * 8 * 4374528);
        const auto fewer = draft_bytes(s, 4374528, 8192);
        assert(fewer.fixed == b.fixed && fewer.step == 141637120.0 + 8192 * 4096);
        const auto q4 = draft_bytes(s, 4374528, s.vocab, uint64_t{s.vocab} * 1152, 1769472);
        assert(q4.fixed == b.fixed && q4.slope == b.slope && q4.step == b.step - 8.0 * (4374528 - 1769472) - double(s.vocab) * (4096 - 1152));
        // The output head stays out of the forward's fixed part, as on CUDA.
        auto wide = s;
        wide.vocab *= 2;
        assert(draft_bytes(wide, 4374528, 8192).fixed == b.fixed);
        const auto price = b.price(1e9);
        assert(price.fixed == b.fixed / 1e9 && price.slope == b.slope / 1e9 && price.draft == b.step / 1e9);
        return 0;
    }
    assert(s.ple_layer == 1 && s.qsa.size() == 40 && s.lowrank == 256);
    assert(s.eps == 1e-6f && s.rope_theta == 10000000 && s.rotary_dim == 64);
    for (size_t i = 0; i < s.qsa.size(); ++i) assert(s.qsa[i] == (i % 4 == 3));
    std::set<std::string> names;
    size_t output_projections = 0;
    for (const auto &t : decode_tensors(s)) {
        assert(names.insert(t.name).second);
        if (t.name.find(".self_attn.o_proj.weight") != std::string::npos) {
            assert(t.kind == WeightKind::kResident);
            ++output_projections;
        }
        std::cout << t.name << (t.kind == WeightKind::kHash ? " I64" : " BF16");
        for (auto n : t.shape) std::cout << ' ' << n;
        std::cout << '\n';
    }
    assert(names.size() == 1102 && output_projections == 10);
    stbl::metal::weights::SourceTensorInfo a;
    a.name = "hash";
    a.rank = 1;
    a.vector_length = 3;
    a.nbytes = 24;
    const DecodeTensor hash{"hash", WeightKind::kHash, {3}};
    assert(!check_tensor(hash, a, err));
    a.is_i64 = true;
    assert(check_tensor(hash, a, err));
    a.vector_length = 4;
    assert(!check_tensor(hash, a, err));
    for (const auto &item : g.kv) {
        auto bad = g;
        bad.kv[item.first] = {item.first == "eos_token_id" ? "248320" : "0"};
        assert(!model_shape(bad, s, err));
    }
    for (auto key : {"rms_norm_eps", "rope_parameters.rope_theta", "rope_parameters.partial_rotary_factor"}) {
        for (auto value : {"nan", "inf", "-1"}) {
            auto bad = g;
            bad.kv[key] = {value};
            assert(!model_shape(bad, s, err) && err.message == "invalid rotary parameters or normalization epsilon");
        }
    }
    for (auto ids : {std::vector<std::string>{"1"}, {"41"}, {"2", "3"}}) {
        auto bad = g;
        bad.kv["ple_layer_ids"] = ids;
        assert(!model_shape(bad, s, err));
    }
    g.kv["layer_types"][1] = "full_attention";
    assert(!model_shape(g, s, err));
    g.kv["layer_types"][1] = "linear_attention";
    g.kv["layer_types"][7] = "unknown";
    assert(!model_shape(g, s, err) && s.qsa.empty());
    std::cerr << "PASS shape, tensor inventory and binding index\n";
}
