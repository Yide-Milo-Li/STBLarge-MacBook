// Offline Qwen4 cache comparison. Use the real reader, slot table and LRU
// for all three runs, with two one-byte blocks standing in for each expert.
#include <charconv>
#include <filesystem>
#include <iostream>
#include <set>

#include "core/crc32c.h"
#include "metal/cache/cache_sim.h"
#include "models/qwen4_moe/metal/prefill_storage.h"
#include "shadow_lru.h"

namespace {

using namespace shadow_lru;
namespace pf = model::reference::prefill;

struct Host : cache::SlotCatalog, cache::ByteSource, cache::SlotBinder {
    const uint32_t experts, fail_key;
    std::vector<uint8_t> buffer;
    Keys victims;
    std::unique_ptr<cache::ExpertCache> c;

    explicit Host(cache::CacheConfig cfg, uint32_t fail = UINT32_MAX)
        : experts(cfg.experts), fail_key(fail), buffer(cfg.capacity * 2) {
        cfg.slot_bytes = 2;
        cfg.readers = 1;
        std::string error;
        if (!cache::ExpertCache::create(cfg, buffer.data(), buffer.size(), *this, *this, *this,
                                        cache::make_lru_policy(), c, error))
            throw std::runtime_error(error);
        c->set_eviction_log(&victims);
    }

    bool locate(const cache::ExpertKey &key, cache::SlotSource &src, std::string &) const override {
        src.offset = 2 * (key.layer * experts + key.expert);
        const uint8_t bytes[] = {uint8_t(key.layer), uint8_t(key.expert)};
        for (unsigned i = 0; i < 2; ++i) src.blocks[i] = {i, 1, stblcrc::crc32c(0, bytes + i, 1)};
        return true;
    }
    int64_t read_at(uint32_t, uint64_t offset, uint8_t *dst, uint64_t bytes, std::string &error) override {
        if (bytes != 2 || offset % 2) {
            error = "invalid simulated slot range";
            return -1;
        }
        if (offset / 2 == fail_key) {
            error = "injected read failure";
            return -1;
        }
        dst[0] = offset / 2 / experts;
        dst[1] = offset / 2 % experts;
        return 2;
    }
    std::string name(uint32_t) const override { return "simulated"; }
    bool bind(const cache::BlockBinding &b, std::string &) override {
        return b.generation && b.buffer_offset < buffer.size() &&
               buffer[b.buffer_offset] == (b.block ? b.key.expert : b.key.layer);
    }
};

template <class F>
void expect_failure(F run, const char *message) {
    try {
        run();
    } catch (const std::exception &e) {
        if (std::string(e.what()).find(message) != std::string::npos) return;
        throw;
    }
    throw std::logic_error(std::string("missing refusal: ") + message);
}

void self_test() {
    cache::CacheConfig cfg;
    cfg.layers = 3;
    cfg.experts = 8;
    cfg.capacity = 4;
    cfg.top_k = 2;
    const Keys initial{0, 1, 2, 3}, target{4, 5, 0, 1};
    Host host(cfg);
    auto &c = *host.c;
    Operations{}.run(c, initial);
    expect_failure([&] { align(c, {0, 1, 1, 3}); }, "invalid target");
    expect_failure([&] { align(c, {0, 1, 2, cfg.layers * cfg.experts}); }, "invalid target");
    expect_failure([&] { align(c, {0, 1, 2}); }, "incompatible occupancy");
    const auto slot = c.find({0, 0, 2});
    const auto gen = c.slot(slot).generation;
    std::string error;
    if (!c.pin(slot, gen, error)) throw std::logic_error(error);
    expect_failure([&] { align(c, target); }, "busy");
    if (!c.unpin(slot, gen, error) || snapshot(c) != initial) throw std::logic_error("pin guard");

    // A naive target sweep evicts 0 and 1 before their turn in the next lease.
    if (align(c, target).missing != 2 || host.victims != Keys{2, 3} || c.pin(slot, gen, error))
        throw std::logic_error("lost survivor or accepted stale generation");
    cache::RouteLease held;
    const cache::ExpertKey key{0, 0, 4};
    if (!c.acquire(&key, 1, held, error) || c.wait(held, -1, error) != cache::WaitResult::kReady)
        throw std::logic_error(error);
    c.quarantine(held);
    expect_failure([&] { align(c, target); }, "quarantined");

    // One failing miss shares its lease with a hit. Neither a pin nor a
    // successful handoff may survive that error.
    Host broken(cfg, 4);
    Operations{}.run(*broken.c, initial);
    expect_failure([&] { align(*broken.c, {4, 0, 1, 3}); }, "injected read failure");
    broken.c->drain();
    if (broken.c->stats().failed_loads != 1) throw std::logic_error("missing read failure");
    for (uint32_t i = 0; i < cfg.capacity; ++i) {
        const auto info = broken.c->slot(i);
        if (info.pins || info.waiters || info.holds) throw std::logic_error("leaked reference");
    }
    expect_failure([&] { align(*broken.c, target); }, "unsupported cache history");
    Host partial(cfg);
    Operations{}.run(*partial.c, {0, 1});
    expect_failure([&] { align(*partial.c, {0, 2}); }, "incompatible cold histories");
    Host warm(cfg);
    const uint64_t preload = 0;
    if (warm.c->warm(&preload, 1, error) != 1) throw std::logic_error(error);
    expect_failure([&] { align(*warm.c, {0}); }, "unsupported cache history");
    cfg.prefetch_round = 1;
    cfg.capacity = 5;
    Host hints(cfg);
    expect_failure([&] { align(*hints.c, {}); }, "unsupported cache history");
    cfg.prefetch_round = 0;
    cfg.mtp_layers = 1;
    Host drafts(cfg);
    expect_failure([&] { align(*drafts.c, {}); }, "unsupported cache history");

    Shadow incomplete(2, 1, 8, 2);
    model::RouteSelection row{2, {1, 2}};
    expect_failure([&] { incomplete.observe(0, 1, row); }, "out-of-order");
    incomplete.observe(0, 0, row);
    expect_failure([&] { incomplete.target(4); }, "missing prompt");
    expect_failure([&] { incomplete.observe(0, 2, row); }, "out-of-order");
    // The first rank of each refused row is valid and must leave no stamp.
    for (const auto &bad : {model::RouteSelection{2, {5, 5}}, model::RouteSelection{2, {5, 8}}})
        expect_failure([&] { incomplete.observe(0, 1, bad); }, "bad or duplicate");
    expect_failure([&] { incomplete.observe(0, 1, {1, {5}}); }, "out-of-order");
    incomplete.observe(0, 1, {2, {3, 1}});
    if (incomplete.target(4) != Keys{1, 2, 3} || incomplete.touches != 3) throw std::logic_error("refused row left a stamp");

    Shadow(32768, 40, 256, 8);
    expect_failure([] { Shadow(32769, 40, 256, 8); }, "unsupported shadow");
    expect_failure([] { Shadow(32768, 41, 256, 8); }, "unsupported shadow");
    expect_failure([] { Shadow(32768, 40, 257, 8); }, "unsupported shadow");
    expect_failure([] { Shadow(32768, 40, 256, 9); }, "unsupported shadow");
}

struct Options {
    std::string trace;
    uint32_t capacity = 4608, span = 776, window = 128;
};

Options parse(int argc, char **argv) {
    Options o;
    std::set<std::string> seen;
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        if (!seen.insert(name).second || i + 1 == argc) throw std::invalid_argument("bad option " + name);
        const std::string value = argv[i + 1];
        if (name == "--trace") {
            o.trace = value;
            continue;
        }
        uint32_t n = 0;
        const auto end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, n);
        if (result.ec != std::errc{} || result.ptr != end || !n) throw std::invalid_argument("expected positive " + name);
        if (name == "--capacity") o.capacity = n;
        else if (name == "--span-limit") o.span = n;
        else if (name == "--window") o.window = n;
        else throw std::invalid_argument("unsupported option " + name);
    }
    if (o.trace.empty() || o.span > 32768 || o.window > 128)
        throw std::invalid_argument("need --trace FILE [--capacity N] [--span-limit 1..32768] [--window 1..128]");
    return o;
}

cache::CacheConfig validate(const Options &o, const cache::RouteTrace &t) {
    const auto &h = t.header;
    const bool synthetic = h.workload == "synthetic" && h.model_revision == "synthetic" &&
                           h.engine_switches.empty() && (h.sample.empty() || h.sample == "synthetic");
    const bool fixture = h.workload == "fixture" && t.version() == 2 && h.source.rfind("STBL_DUMP_ROUTES:", 0) == 0;
    if (!h.synthetic() || !(synthetic || fixture) || h.has_lookahead(1) || h.has_lookahead(2))
        throw std::invalid_argument("need a synthetic or fixture trace without lookahead");
    if (h.first_position || !t.prefill_records || t.prefill_records > 32768 ||
        t.decode_records != 2 * o.window)
        throw std::invalid_argument("need a cold prompt of 1..32768 positions and exactly two decode windows");
    for (size_t i = t.prefill_records; i < t.token_fed.size(); ++i)
        if (t.token_fed[i] != t.token_chosen[i - 1]) throw std::invalid_argument("broken decode token chain");
    cache::CacheConfig cfg;
    cfg.layers = h.layers;
    cfg.experts = h.experts;
    cfg.top_k = std::min(h.experts, model::kForwardWidth * h.top_k);
    cfg.capacity = o.capacity;
    if (cfg.capacity < cfg.pinned_routes * cfg.top_k || cfg.capacity >= h.layers * h.experts)
        throw std::invalid_argument("capacity must cover two route sets and exclude full-catalog preload");
    return cfg;
}

struct Window {
    uint64_t lookups, misses;
    Operations ops;
    Keys victims, lru;

    bool operator==(const Window &w) const {
        return lookups == w.lookups && misses == w.misses && ops.leases == w.ops.leases &&
               ops.peak_pinned == w.ops.peak_pinned && victims == w.victims && lru == w.lru;
    }
};

template <class Run>
Window measure(Host &host, Run run) {
    const auto start = host.c->stats();
    auto ops = run();
    const auto end = host.c->stats();
    const auto misses = end.demand_misses - start.demand_misses;
    if (end.peak_pinned_slots != std::max(start.peak_pinned_slots, ops.peak_pinned) ||
        end.evictions - start.evictions != host.victims.size() || end.loads - start.loads != misses ||
        end.read_bytes - start.read_bytes != 2 * misses || end.lookups - start.lookups != end.hits - start.hits + misses)
        throw std::logic_error("cache accounting mismatch");
    Keys victims;
    victims.swap(host.victims);
    return {end.lookups - start.lookups, misses, ops, std::move(victims), snapshot(*host.c)};
}

// Match the serial layer pool and full-width chunked leases of cache_replay.
// Only the current layer's ranked rows are passed to the shadow.
Window replay(Host &host, const cache::RouteTrace &t, uint32_t start, uint32_t count, uint32_t width,
              Shadow *shadow = nullptr) {
    model::ModelShape s;
    s.experts = t.header.experts;
    s.top_k = t.header.top_k;
    s.qsa.resize(t.header.layers);
    return measure(host, [&] {
        Operations ops;
        std::vector<model::RouteSelection> rows;
        Keys order;
        for (uint32_t pos = start; pos < start + count; pos += width) {
            rows.resize(std::min(width, start + count - pos));
            for (uint32_t layer = 0; layer < s.qsa.size(); ++layer) {
                for (uint32_t i = 0; i < rows.size(); ++i) {
                    rows[i].top_k = s.top_k;
                    std::copy_n(t.route(pos + i, layer), s.top_k, rows[i].expert_ids);
                    if (shadow) shadow->observe(layer, pos + i, rows[i]);
                }
                order.clear();
                const auto base = layer * s.experts;
                if (width > model::kForwardWidth) {
                    std::vector<model::reference::PrefillSlot> slots(s.experts);
                    for (uint32_t e = 0; e < s.experts; ++e) {
                        slots[e].key = {0, layer, e};
                        slots[e].last_use = host.c->find(slots[e].key) != cache::kNoSlot;
                    }
                    pf::schedule(s, layer, 1, rows, slots, host.c->config().top_k,
                                 [&](const pf::Group *groups, size_t n, const pf::Pair *) {
                        for (size_t j = 0; j < n; ++j) order.push_back(base + groups[j].id);
                    });
                } else {
                    for (const auto &g : model::forward_routes(rows.data(), rows.size())) order.push_back(base + g.id);
                }
                ops.run(*host.c, order);
            }
        }
        return ops;
    });
}

struct Run {
    Window prefill, first, steady;
};

Run finish(Host &host, const cache::RouteTrace &t, Window prefill, uint32_t window) {
    return {std::move(prefill), replay(host, t, t.prefill_records, window, 1),
            replay(host, t, t.prefill_records + window, window, 1)};
}

void keys(const Keys &v) {
    std::cout << '[';
    for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
    std::cout << ']';
}

void write(const Window &w) {
    std::cout << R"({"lookups":)" << w.lookups << R"(,"hits":)" << w.lookups - w.misses
              << R"(,"misses":)" << w.misses << R"(,"evictions":)" << w.victims.size()
              << R"(,"read_bytes":)" << w.misses * cache::kSlotBytes << R"(,"leases":)" << w.ops.leases
              << R"(,"peak_pinned":)" << w.ops.peak_pinned << R"(,"victims":)";
    keys(w.victims);
    std::cout << R"(,"resident_lru":)";
    keys(w.lru);
    std::cout << '}';
}

void write(const Run &run) {
    std::cout << R"({"prefill":)";
    write(run.prefill);
    std::cout << R"(,"first_decode":)";
    write(run.first);
    std::cout << R"(,"steady_decode":)";
    write(run.steady);
    std::cout << '}';
}

void compare(const Options &o, const cache::RouteTrace &t) {
    const auto cfg = validate(o, t);
    const auto &h = t.header;
    const uint32_t n = t.prefill_records;
    const auto span = model::prefill_span_capacity(n, o.span, {});
    const auto width = span ? span : model::kForwardWidth;
    Shadow shadow(n, h.layers, h.experts, h.top_k);
    Host candidate(cfg);
    auto prompt = replay(candidate, t, 0, n, width, &shadow);
    Alignment plan;
    auto extra = measure(candidate, [&] {
        plan = align(*candidate.c, shadow.target(cfg.capacity));
        return plan.ops;
    });
    // Freeze the handoff before visiting either continuation or control.
    const auto aligned = finish(candidate, t, std::move(prompt), o.window);
    const auto control = [&](uint32_t step) {
        Host host(cfg);
        return finish(host, t, replay(host, t, 0, n, step), o.window);
    };
    const auto layer = control(width);
    const auto chunked = control(model::kForwardWidth);
    if (!(aligned.prefill == layer.prefill) || shadow.touches != chunked.prefill.lookups ||
        extra.lru != chunked.prefill.lru || !(aligned.first == chunked.first) || !(aligned.steady == chunked.steady))
        throw std::logic_error("control disagreement");

    const auto total = layer.prefill.misses + extra.misses;
    std::cout << R"({"schema":"qwen4-shadow-lru","version":1,"capacity":)" << cfg.capacity
              << R"(,"workload":")" << h.workload << R"(","trace_version":)" << t.version()
              << R"(,"layers":)" << h.layers << R"(,"experts":)" << h.experts << R"(,"top_k":)" << h.top_k
              << R"(,"prefill_records":)" << n << R"(,"window":)" << o.window << R"(,"span_limit":)" << o.span
              << R"(,"span_capacity":)" << span << R"(,"acquire_limit":)" << cfg.top_k
              << R"(,"ids_crc32c":)" << stblcrc::crc32c(0, t.ids.data(), t.ids.size() * sizeof(uint16_t))
              << R"(,"pipeline":false,"cold_start":true,"mtp":false,"prefetch":false,"capture_settings_verified":false)"
              << R"(,"pinned_routes":)" << cfg.pinned_routes << R"(,"pool":)" << h.experts
              << R"(,"slot_bytes":)" << cache::kSlotBytes << R"(,"simulated_slot_bytes":2,"shadow_touches":)" << shadow.touches
              << R"(,"chunked":)";
    write(chunked);
    std::cout << R"(,"layer":)";
    write(layer);
    std::cout << R"(,"aligned":{"missing_keys":)" << plan.missing << R"(,"protect":)";
    keys(plan.protect);
    std::cout << R"(,"alignment":)";
    write(extra);
    std::cout << R"(,"prefill":{"misses":)" << total << R"(,"read_bytes":)" << total * cache::kSlotBytes
              << R"(,"lookups":)" << layer.prefill.lookups + extra.lookups
              << R"(,"hits":)" << layer.prefill.lookups + extra.lookups - total
              << R"(,"peak_pinned":)" << std::max(layer.prefill.ops.peak_pinned, extra.ops.peak_pinned)
              << R"(,"leases":)" << layer.prefill.ops.leases + extra.ops.leases
              << R"(,"evictions":)" << layer.prefill.victims.size() + extra.victims.size()
              << R"(,"more_misses_than_chunked":)" << (total > chunked.prefill.misses ? "true" : "false")
              << R"(},"first_decode":)";
    write(aligned.first);
    std::cout << R"(,"steady_decode":)";
    write(aligned.steady);
    std::cout << "}}\n" << std::flush;
    if (!std::cout) throw std::runtime_error("cannot write report");
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        const auto o = parse(argc, argv);
        if (std::filesystem::file_size(o.trace) > (32u << 20)) throw std::invalid_argument("trace exceeds 32 MiB");
        cache::RouteTrace t;
        std::string error;
        if (!cache::read_route_trace(o.trace, t, error)) throw std::runtime_error(error);
        compare(o, t);
    } catch (const std::exception &e) {
        std::cerr << "shadow_lru: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
