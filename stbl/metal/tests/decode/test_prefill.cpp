// The oracle uses ordinary reversible forwards. Compare the committed pass
// before a save or a draft has a chance to repair missing prompt rows.
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <new>
#include <set>
#include <tuple>

#include "core/crc32c.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"
#include "models/qwen4_moe/metal/reference/prefill.h"

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::models::qwen4_moe::metal::reference;

// Count the live heap bytes, so the scratch estimate answers to what a pass
// really allocates. The size sits in front of each block, which still ends
// where malloc's does. These decoders run on one thread. Inlined, the header
// arithmetic trips GCC's array bounds warning.
static size_t live_bytes = 0;
constexpr size_t kBlockHeader = alignof(std::max_align_t);

// std::stable_sort takes its buffer from the nothrow form. A sanitizer runtime
// has its own, so replace both.
[[gnu::noinline]] void *operator new(size_t n, const std::nothrow_t &) noexcept {
    if (n > SIZE_MAX - kBlockHeader) return nullptr;
    auto *block = static_cast<char *>(std::malloc(n + kBlockHeader));
    if (!block) return nullptr;
    std::memcpy(block, &n, sizeof n);
    live_bytes += n;
    return block + kBlockHeader;
}

void *operator new(size_t n) {
    if (void *p = operator new(n, std::nothrow)) return p;
    throw std::bad_alloc();
}

[[gnu::noinline]] void operator delete(void *p) noexcept {
    if (!p) return;
    auto *block = static_cast<char *>(p) - kBlockHeader;
    size_t n;
    std::memcpy(&n, block, sizeof n);
    live_bytes -= n;
    std::free(block);
}

void operator delete(void *p, size_t) noexcept { operator delete(p); }
void operator delete(void *p, const std::nothrow_t &) noexcept { operator delete(p); }

namespace {

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

ModelShape shape() {
    ModelShape s;
    s.hidden = 256, s.vocab = 96, s.experts = 32, s.top_k = 4, s.inter = 32, s.shared_inter = 64;
    s.streams = 4, s.lowrank = 32, s.key_heads = 2, s.value_heads = 4, s.linear_dim = 32;
    s.heads = 4, s.kv_heads = 2, s.head_dim = 32, s.rotary_dim = 16;
    s.index_heads = 2, s.index_dim = 32, s.index_budget = 8, s.index_ratio = 4;
    s.ple_layer = 1, s.ngram_parts = 2, s.ngram_rows = 64, s.eos = 3, s.eps = 1e-6f, s.rope_theta = 1e7f;
    s.qsa = {true, false, false, true};
    return s;
}

struct Weights final : WeightSource {
    const uint32_t hidden;
    std::map<std::string, std::vector<uint16_t>> tensors;
    int64_t mult[3] = {127, 853, 1013}, sizes[16], offsets[16];

    explicit Weights(uint32_t width = 256) : hidden(width) {
        for (int i = 0; i < 16; ++i) sizes[i] = 7, offsets[i] = i * 8;
    }
    const int64_t *integers(const std::string &name, size_t n, std::string &) override {
        if (n == 3) return mult;
        CHECK(n == 16);
        return name.find("offsets") != std::string::npos ? offsets : sizes;
    }
    const uint16_t *words(const std::string &name, size_t n, std::string &) override {
        auto &v = tensors[name];
        if (v.empty()) {
            uint32_t seed = 1;
            for (unsigned char c : name) seed = seed * 31 + c;
            const bool embedding = name.find("embed") != std::string::npos;
            v = stbl::metal::compute::make_dense_bf16_vec(n, seed, embedding ? 1.0f : 0.08f);
        }
        CHECK(v.size() == n);
        return v.data();
    }
};

using Ids = std::vector<uint32_t>;
using Hints = std::vector<std::pair<int64_t, Ids>>;

struct Trace final : StageSink {
    using Key = std::tuple<int64_t, int, std::string, StageType>;
    std::map<Key, std::vector<uint8_t>> values;
    std::map<int, std::vector<Ids>> routes;
    std::vector<int> streams;

    void stage(int64_t pos, int layer, const char *name, StageType type, const void *data, size_t count) override {
        const auto *p = static_cast<const uint8_t *>(data);
        const size_t n = count * (type == StageType::kBf16 ? 2 : 4);
        CHECK(values.emplace(Key{pos, layer, name, type}, std::vector<uint8_t>(p, p + n)).second);
        if (!strcmp(name, "stream")) streams.push_back(layer);
        if (!strcmp(name, "routes")) {
            CHECK(type == StageType::kI32);
            const auto *ids = static_cast<const int32_t *>(data);
            routes[layer].emplace_back(ids, ids + count);
        }
    }
};

void same(const StepResult &a, const StepResult &b) {
    CHECK(a.next >= 0 && b.next == a.next && a.logits == b.logits && !a.logits.empty());
}

constexpr uint64_t model = 123;

std::vector<uint8_t> same_state(HostDecoder &a, HostDecoder &b) {
    CHECK(a.position() == b.position() && a.state_size() == b.state_size());
    const auto expected = a.save_state(model), actual = b.save_state(model);
    CHECK(expected.size() == actual.size() && expected.size() > 4);
    const auto crc = [](const auto &v) { return stblcrc::crc32c(0, v.data(), v.size() - 4); };
    CHECK(crc(expected) == crc(actual) && expected == actual);
    return actual;
}

// A cold cache with room for the two newest positions across all layers,
// even while a batch is leased. Derive the expected order from forward(8).
void check_cache(const ModelShape &s, const Trace &expected, const std::map<int, Ids> &acquired,
                 const PrefillPlan &plan, size_t count) {
    for (size_t layer = 0; layer < s.qsa.size(); ++layer) {
        const auto &routes = expected.routes.at(layer);
        CHECK(routes.size() == count);
        std::map<uint32_t, size_t> freq, last;
        for (size_t j = 0; j < routes.size(); ++j) {
            for (size_t r = 0; r < s.top_k; ++r) {
                const auto id = routes[j].at(r);
                ++freq[id];
                last[id] = (j * s.qsa.size() + layer) * s.top_k + r + 1;
            }
        }
        Ids order;
        for (const auto &entry : freq) order.push_back(entry.first);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return freq[a] > freq[b]; });
        CHECK(acquired.at(layer) == order);
        if (count > 8) CHECK(order.size() < count * s.top_k);
        for (size_t j = count - std::min<size_t>(2, count); j < count; ++j) {
            for (auto id : routes[j]) {
                CHECK(std::count_if(plan.slots.begin(), plan.slots.end(), [&](auto &slot) {
                    return !slot.pinned && !slot.key.group && slot.key.layer == layer && slot.key.expert == id &&
                           slot.last_use == last.at(id);
                }) == 1);
            }
        }
    }
    for (const auto &slot : plan.slots) CHECK(!slot.pinned);
}

void compare(Weights &weights, size_t count, size_t width, size_t prefix, int draft, bool eager = false) {
    auto s = shape();
    s.hidden = weights.hidden;
    std::string err;
    HostDecoder oracle, pass, restored;
    Hints hints[2];
    const auto open = [&](HostDecoder &decoder, Hints *log) {
        MtpConfig cfg;
        cfg.norm_per_stream = draft == 2;
        if (log) cfg.hint = [log](int64_t pos, const Ids &ids) { log->emplace_back(pos, ids); };
        if (!decoder.open(s, weights, 1, err, {eager, eager}, draft ? &cfg : nullptr)) throw std::runtime_error(err);
    };
    open(oracle, &hints[0]);
    open(pass, &hints[1]);
    open(restored, nullptr);
    std::vector<int64_t> tokens(count);
    for (size_t j = 0; j < count; ++j) tokens[j] = j % 9 == 7 ? s.eos : (j * 17 + 11) % s.vocab;
    if (prefix) {
        const int64_t old[8] = {6, 11, 3, 4, 5, 22, 23, 24};
        for (auto *decoder : {&oracle, &pass}) {
            std::vector<StepResult> partial;
            CHECK(decoder->forward(old, 8, partial, nullptr, err));
            CHECK(decoder->rollback(prefix, err));
        }
    }
    Trace expected, actual;
    std::vector<StepResult> baseline, results;
    for (size_t j = 0; j < count; j += 8) {
        std::vector<StepResult> chunk;
        CHECK(oracle.forward(tokens.data() + j, std::min<size_t>(8, count - j), chunk, &expected, err));
        baseline.insert(baseline.end(), chunk.begin(), chunk.end());
    }
    oracle.commit();
    PrefillPlan plan;
    plan.dense_width = width;
    plan.pool_slots = 3;
    plan.slots.resize(plan.pool_slots + 2 * s.qsa.size() * s.top_k);
    plan.scratch_bytes = pass.prefill_scratch(count, plan);
    std::map<int, Ids> acquired;
    pass.set_route_sink([&](uint32_t group, uint32_t layer, const Ids &ids) {
        CHECK(group == 0 && layer < s.qsa.size() && !ids.empty() && ids.size() <= plan.pool_slots);
        CHECK(actual.routes.at(layer).size() == count && actual.streams.size() == layer * count);
        auto &v = acquired[layer];
        v.insert(v.end(), ids.begin(), ids.end());
    });
    if (!pass.prefill(tokens.data(), count, plan, results, &actual, err)) throw std::runtime_error(err);
    pass.set_route_sink({});
    CHECK(pass.position() == int64_t(prefix + count) && !pass.rollback(1, err));
    CHECK(hints[0] == hints[1] && hints[1].size() == (draft ? prefix + count - 1 : 0));
    CHECK(results.size() == count && baseline.size() == count);
    for (size_t j = 0; j < count; ++j) same(baseline[j], results[j]);
    CHECK(expected.values == actual.values);
    CHECK(actual.streams.size() == count * s.qsa.size());
    for (size_t i = 0; i < actual.streams.size(); ++i) CHECK(actual.streams[i] == int(i / count));
    check_cache(s, expected, acquired, plan, count);
    restored.load_state(model, same_state(oracle, pass), prefix + count);
    int64_t token = results.back().next;
    if (draft) {
        std::vector<DraftPrediction> a, b;
        CHECK(oracle.draft(token, 7, a, err) && pass.draft(token, 7, b, err));
        CHECK(a.size() == 7 && b.size() == a.size());
        for (size_t i = 0; i < a.size(); ++i) {
            CHECK(a[i].token == b[i].token && a[i].alternate == b[i].alternate);
            CHECK(!memcmp(&a[i].margin, &b[i].margin, sizeof(float)));
        }
    }
    // The pass cannot be undone, but a forward on top of it can, back to the
    // last prompt position. The rings and draft rows must hold there too.
    for (size_t keep : {0, 2}) {
        const int64_t next[] = {token, 5, s.eos, 40, 41};
        std::vector<StepResult> chunk[3];
        HostDecoder *decoders[] = {&oracle, &pass, &restored};
        for (int i = 0; i < 3; ++i) {
            CHECK(decoders[i]->forward(next, 5, chunk[i], nullptr, err) && decoders[i]->rollback(keep, err));
            CHECK(decoders[i]->position() == int64_t(prefix + count + keep));
        }
        for (size_t j = 0; j < 5; ++j) {
            same(chunk[0][j], chunk[1][j]);
            same(chunk[0][j], chunk[2][j]);
        }
        if (keep) token = chunk[0][keep - 1].next;
    }
    for (int j = 0; j < 3; ++j) {
        StepResult a, b, c;
        CHECK(oracle.step(token, a, nullptr, err) && pass.step(token, b, nullptr, err) && restored.step(token, c, nullptr, err));
        same(a, b);
        same(a, c);
        token = a.next;
    }
    same_state(oracle, pass);
    same_state(oracle, restored);
    CHECK(hints[0] == hints[1]);
}

// A second shape exercises all eight ranks and two passes without a save in
// between. Slot zero is a draft expert with the same IDs as a main expert.
void warm_passes() {
    auto s = shape();
    s.top_k = 8;
    s.qsa = {false, false, true};
    s.index_budget = 4;
    Weights weights;
    HostDecoder oracle, pass;
    MtpConfig mtp;
    std::string err;
    CHECK(oracle.open(s, weights, 1, err, {}, &mtp) && pass.open(s, weights, 1, err, {}, &mtp));
    const int64_t tokens[] = {7, 4, 17, 3, 31, 46, 7, 4, 17, 3, 31, 46, 22};
    PrefillPlan plan;
    plan.pool_slots = 1;
    plan.slots.resize(1 + s.experts * s.qsa.size());
    plan.slots.front() = {{1, 0, 0}, 1, true};
    plan.scratch_bytes = pass.prefill_scratch(13, plan);
    for (int round = 0; round < 2; ++round) {
        const auto before = plan.slots;
        std::vector<StepResult> a, b, results;
        CHECK(oracle.forward(tokens, 8, a, nullptr, err));
        CHECK(oracle.forward(tokens + 8, 5, b, nullptr, err));
        oracle.commit();
        CHECK(pass.prefill(tokens, 13, plan, results, nullptr, err));
        CHECK(results.size() == 13);
        for (size_t j = 0; j < results.size(); ++j) same(j < 8 ? a.at(j) : b.at(j - 8), results[j]);
        CHECK(plan.slots[0].pinned && plan.slots[0].key.group == 1 && plan.slots[0].last_use == 1);
        size_t reused = 0;
        for (size_t i = 1; i < plan.slots.size(); ++i) {
            const auto &slot = plan.slots[i];
            CHECK(!slot.pinned && !slot.key.group);
            if (before[i].last_use) {
                CHECK(before[i].key.layer == slot.key.layer && before[i].key.expert == slot.key.expert);
                reused += slot.last_use > before[i].last_use;
            }
        }
        if (round) CHECK(reused > 0);
        // The next pass must not inherit rows from a proposal nobody verified.
        std::vector<DraftPrediction> c, d;
        CHECK(oracle.draft(9, 3, c, err) && pass.draft(9, 3, d, err) && c.size() == 3 && d.size() == 3);
        for (size_t i = 0; i < c.size(); ++i) CHECK(c[i].token == d[i].token);
    }
    same_state(oracle, pass);
}

// Hold the estimate against the heap. GDN runs first, so no K/V row grows
// before the first lease, and its projections are the larger of the two tiles.
void scratch() {
    struct Probe final : StageSink {
        size_t base = 0, tile = 0;
        void stage(int64_t, int, const char *name, StageType, const void *, size_t) override {
            if (!tile && !strcmp(name, "attn_out")) tile = live_bytes - base;
        }
    };
    auto s = shape();
    s.qsa = {false, false, true};
    Weights weights;
    HostDecoder decoder;
    std::string err;
    CHECK(decoder.open(s, weights, 1, err));
    constexpr size_t count = 24;
    int64_t tokens[count];
    for (size_t j = 0; j < count; ++j) tokens[j] = (j * 17 + 11) % s.vocab;
    PrefillPlan plan;
    plan.pool_slots = 5;
    plan.slots.resize(40);
    size_t budget[2], tile[2], leased[2];
    for (int wide = 0; wide < 2; ++wide) {
        plan.dense_width = wide ? 8 : 1;
        budget[wide] = plan.scratch_bytes = decoder.prefill_scratch(count, plan);
        // The first run leaves the token history its capacity.
        for (int run = 0; run < 2; ++run) {
            decoder.restart();
            auto cold = plan;
            std::vector<StepResult> results;
            Probe probe;
            leased[wide] = 0;
            decoder.set_route_sink([&](uint32_t, uint32_t, const Ids &) {
                if (!leased[wide]) leased[wide] = live_bytes - probe.base;
            });
            probe.base = live_bytes;
            CHECK(decoder.prefill(tokens, count, cold, results, &probe, err));
            tile[wide] = probe.tile;
        }
        decoder.set_route_sink({});
    }
    const size_t columns = budget[1] - budget[0];
    CHECK(tile[1] > tile[0] && tile[1] - tile[0] <= columns);
    // During a lease every pass buffer but the projection tile is live. The
    // result headers belong to the caller.
    const size_t others = budget[0] - columns / 7;
    for (size_t bytes : leased) CHECK(bytes > count * sizeof(StepResult) && bytes - count * sizeof(StepResult) <= others);
}

void scheduling() {
    auto s = shape();
    s.top_k = 2;
    const std::vector<Ids> ids = {{3, 1}, {2, 3}, {1, 3}, {0, 2}, {1, 4}, {3, 2}, {3, 4}, {1, 2}, {1, 5}};
    std::vector<RouteSelection> routes(ids.size());
    for (size_t j = 0; j < ids.size(); ++j) {
        routes[j].top_k = 2;
        std::copy(ids[j].begin(), ids[j].end(), routes[j].expert_ids);
    }
    PrefillPlan plan;
    plan.pool_slots = 2;
    plan.slots = {{{1, 0, 3}, 9, true}, {{0, 0, 4}, 2}, {{0, 0, 5}, 3, true}, {}, {}};
    const auto clock = prefill::start_clock(s, true, ids.size(), plan);
    CHECK(clock == 9);
    std::vector<Ids> batches;
    std::set<std::pair<uint32_t, uint32_t>> seen;
    auto &slots = plan.slots;
    prefill::schedule(s, 0, clock, routes, slots, plan.pool_slots,
                      [&](const prefill::Group *batch, size_t n, const prefill::Pair *pairs) {
        CHECK(n == 2 && batch[0].slot != batch[1].slot);
        CHECK(slots[0].pinned && slots[0].key.group == 1 && slots[0].key.expert == 3);
        batches.emplace_back();
        for (size_t i = 0; i < n; ++i) {
            const auto &g = batch[i];
            const auto &slot = slots.at(g.slot);
            CHECK(slot.pinned && !slot.key.group && slot.key.expert == g.id);
            CHECK(g.hit == (g.id == 4 || g.id == 5));
            batches.back().push_back(g.id);
            for (size_t j = 0; j < g.count; ++j) {
                auto p = pairs[g.begin + j];
                CHECK(ids.at(p.column).at(p.rank) == g.id && seen.emplace(p.column, p.rank).second);
                if (j) CHECK(pairs[g.begin + j - 1].column < p.column);
            }
        }
    });
    CHECK((batches == std::vector<Ids>{{4, 5}, {1, 3}, {2, 0}}));
    CHECK(seen.size() == 2 * ids.size());
    for (size_t i = 0; i < slots.size(); ++i) CHECK(slots[i].pinned == (i == 0 || i == 2));
    CHECK(slots[0].last_use == 9 && slots[2].key.expert == 5);
    CHECK(slots[2].last_use == clock + 8 * s.qsa.size() * s.top_k + 2);

    // Every pair still runs with a union larger than the whole cache.
    slots.assign(1, {});
    Ids reads;
    prefill::schedule(s, 0, 0, routes, slots, 1, [&](auto *g, size_t n, auto *) {
        CHECK(n == 1 && g->slot == 0 && !g->hit && slots[0].pinned);
        reads.push_back(g->id);
    });
    CHECK((reads == Ids{1, 3, 2, 4, 0, 5}) && !slots[0].pinned);
    for (int change = 0; change < 3; ++change) {
        auto bad = routes;
        if (change == 0) bad.back().top_k = 1;
        if (change == 1) bad.back().expert_ids[1] = s.experts;
        if (change == 2) bad.back().expert_ids[1] = bad.back().expert_ids[0];
        try {
            prefill::schedule(s, 0, 0, bad, slots, 1, [](auto *, size_t, auto *) { CHECK(false); });
            CHECK(false);
        } catch (const std::invalid_argument &) {}
    }
}

void refusals(Weights &weights) {
    const auto s = shape();
    const int64_t ids[] = {4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::string err;
    HostDecoder decoder, oracle;
    PrefillPlan plan;
    plan.pool_slots = 1;
    plan.slots.resize(2);
    std::vector<StepResult> out(1);
    CHECK(!decoder.prefill(ids, 9, plan, out, nullptr, err));
    CHECK(decoder.open(s, weights, 1, err) && oracle.open(s, weights, 1, err));
    std::vector<StepResult> pending;
    CHECK(!decoder.forward(ids, 9, pending, nullptr, err));
    CHECK(decoder.forward(ids, 4, pending, nullptr, err));
    CHECK(oracle.forward(ids, 2, pending, nullptr, err));
    plan.scratch_bytes = decoder.prefill_scratch(9, plan);
    CHECK(plan.scratch_bytes > decoder.prefill_scratch(8, plan));
    const auto refuse = [&](PrefillPlan bad, const int64_t *tokens, size_t n) {
        err.clear();
        CHECK(!decoder.prefill(tokens, n, bad, out, nullptr, err) && !err.empty());
        CHECK(decoder.position() == 4 && out.size() == 1 && out[0].next == -1);
    };
    refuse(plan, nullptr, 9);
    refuse(plan, ids, 0);
    refuse(plan, ids, SIZE_MAX);
    refuse(plan, ids, INT32_MAX);
    std::vector<int64_t> bad_ids(ids, ids + 9);
    bad_ids.back() = -1;
    refuse(plan, bad_ids.data(), 9);
    bad_ids.back() = s.vocab;
    refuse(plan, bad_ids.data(), 9);
    auto bad = plan;
    --bad.scratch_bytes;
    refuse(bad, ids, 9);
    bad = plan;
    bad.dense_width = 0;
    refuse(bad, ids, 9);
    bad.dense_width = 9;
    refuse(bad, ids, 9);
    bad = plan;
    bad.pool_slots = 0;
    refuse(bad, ids, 9);
    bad = plan;
    bad.slots = {{{0, 0, 1}, 1, true}, {{0, 0, 2}, 2, true}};
    refuse(bad, ids, 9);
    bad.slots[1] = {{0, 0, 1}, 2};
    refuse(bad, ids, 9);
    bad.slots[1] = {{1, 0, 1}, 2};
    refuse(bad, ids, 9);
    bad.slots[1] = {{0, 0, 2}, UINT64_MAX};
    refuse(bad, ids, 9);
    bad = plan;
    bad.slots[0].pinned = true;
    refuse(bad, ids, 9);
    // Positions are 32-bit in the token lists, counting the pending prefix.
    CHECK(decoder.prefill_scratch(INT32_MAX - 4, plan) > plan.scratch_bytes);
    try {
        decoder.prefill_scratch(INT32_MAX - 3, plan);
        CHECK(false);
    } catch (const std::invalid_argument &) {}
    CHECK(decoder.rollback(2, err));
    same_state(oracle, decoder);

    // Fail after the rings and every expert batch have advanced. Neither
    // results nor the simulated cache are published on a numerical error.
    auto &head = weights.tensors.at("lm_head.weight");
    const auto saved = head[0];
    head[0] = 0x7fc0;
    CHECK(!decoder.prefill(ids, 9, plan, out, nullptr, err) && err.find("finite") != std::string::npos);
    head[0] = saved;
    CHECK(out.size() == 1 && !plan.slots[0].last_use && !plan.slots[1].last_use);
    CHECK(!decoder.forward(ids, 1, pending, nullptr, err));
}

}  // namespace

int main() try {
    scheduling();
    warm_passes();
    scratch();
    Weights weights;
    refusals(weights);
    compare(weights, 1, 8, 0, 1);
    compare(weights, 7, 3, 0, 0);
    compare(weights, 8, 8, 0, 2);
    compare(weights, 9, 1, 0, 1);
    compare(weights, 11, 8, 0, 0);
    compare(weights, 12, 5, 0, 1);
    compare(weights, 13, 3, 0, 2);
    compare(weights, 16, 8, 5, 0);
    compare(weights, 17, 7, 3, 2, true);
    compare(weights, 41, 8, 5, 1);
    // At 256 columns the two norm orders agree on every stream the n-gram layer
    // leaves in this fixture. Two columns a thread tell them apart.
    Weights wide(512);
    compare(wide, 19, 5, 3, 1);
    std::cout << "PASS layer-major prefill: 11 prompts, warm passes, grouped leases, scratch, stages, cache, state, drafts, rollback and continuation\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL prefill: " << e.what() << "\n";
    return 1;
}
