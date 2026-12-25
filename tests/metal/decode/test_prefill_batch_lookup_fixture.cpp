// Run both residency queries through the real layer pass. Membership orders
// the union, so a wrong hint shows up in the leases and the final LRU order.
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <tuple>

#include "models/qwen4_moe/metal/layer_prefill.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace weights = stbl::metal::weights;

namespace {

constexpr char kLookup[] = "STBL_METAL_PREFILL_BATCH_LOOKUP";
constexpr uint32_t kSpan = 2 * kForwardWidth, kPositions = kSpan + 1;

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

struct Result {
    // Position, layer and attempt, then expert, slot and generation in lease order.
    std::vector<std::tuple<uint64_t, uint32_t, uint32_t, std::vector<std::array<uint64_t, 3>>>> commits;
    std::vector<uint64_t> lru, counters;
    std::vector<uint16_t> logits;
    std::vector<uint8_t> state;
    std::vector<int64_t> tokens;
    uint32_t hits = 0, misses = 0;
};

Result run(const Dispatcher &device, const weights::WeightStore &store, const ModelShape &s, const char *flag) {
    require(!(flag ? setenv(kLookup, flag, 1) : unsetenv(kLookup)), "setting lookup option");
    std::string why;
    ComputeError err;
    ExpertStreamConfig cfg;
    cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
    cfg.forward_width = kForwardWidth;
    cfg.include_mtp = true;
    // A third route set lets the tail find some experts of each layer.
    cfg.capacity = 3 * kForwardWidth * s.top_k;
    cfg.sample_store = false;
    std::unique_ptr<ExpertStream> stream;
    require(ExpertStream::open(device, store, cfg, stream, why), why);
    DecodeWeights staged;
    if (!stage_decode_fixture(device, store, s, staged, err)) throw std::runtime_error(err.format());
    Qwen4DecoderConfig options;
    options.context = kPositions + 1;
    std::unique_ptr<Qwen4Decoder> d;
    require(Qwen4Decoder::open(device, store, *stream, std::move(staged), options, d, why), why);

    // Warm the first main layer and the draft layer, which share layer number
    // zero, with different experts. Only the main group may count as resident.
    auto &c = stream->cache();
    for (uint32_t group : {0u, 1u}) {
        std::vector<cache::ExpertKey> keys;
        for (uint32_t id = group; id < s.experts && keys.size() < 2 * s.top_k; id += 2) keys.push_back({group, 0, id});
        cache::RouteLease lease;
        require(c.acquire(keys.data(), keys.size(), lease, why) &&
                c.wait(lease, -1, why) == cache::WaitResult::kReady, why);
        c.release(lease);
    }

    Result out;
    d->set_commit_hook([&](uint64_t position, uint32_t layer, uint32_t attempt, const auto &slots) {
        out.commits.emplace_back(position, layer, attempt, std::vector<std::array<uint64_t, 3>>{});
        for (const auto &slot : slots)
            std::get<3>(out.commits.back()).push_back(
                {slot.expert_id, slot.physical_slot, c.slot(slot.physical_slot).generation});
    });
    int tokens[kPositions], next = -1;
    for (uint32_t j = 0; j < kPositions; ++j) tokens[j] = (13 * j + 7) % s.vocab;
    DecodeTokenReport report;
    require(layer_prefill(*d, tokens, kPositions, 64ull << 20, {kSpan, 0}, next, report), "unexpected fallback");
    require(report.prefill_spans == 2 && d->position() == kPositions, "expected a full span and a tail");
    out.hits = report.hits;
    out.misses = report.demand_misses;
    out.logits.assign(d->logits(), d->logits() + s.vocab);
    out.lru.resize(cfg.capacity);
    out.lru.resize(c.manifest(out.lru.data(), out.lru.size()));

    // The first decoded token starts from whatever the prompt left resident.
    int32_t chosen;
    require(d->step(next, chosen, report, why), why);
    out.tokens = {next, chosen, report.hits, report.demand_misses};
    out.state.resize(d->state_size());
    require(d->save_state(out.state.data(), out.state.size()) == out.state.size(), "short save");
    const auto n = c.stats();
    out.counters = {n.lookups, n.hits, n.demand_misses, n.loads, n.evictions, n.read_bytes, n.failed_loads};
    return out;
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 5, "expected kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT");
    std::string dir = argv[4], why;
    ComputeError err;
    std::unique_ptr<Dispatcher> device;
    if (!Dispatcher::create(argv[1], "", device, err) || !load_decode_libraries(*device, argv[2], argv[3], err) ||
        !load_forward_libraries(*device, argv[2], argv[3], true, err)) throw std::runtime_error(err.format());
    std::unique_ptr<weights::WeightStore> store;
    weights::Error we;
    if (!weights::WeightStore::open(dir, {dir + ".f11", dir + ".f11res"}, weights::qwen4_moe_registry_spec(), store, we))
        throw std::runtime_error(we.format());
    CkptMeta meta;
    ModelShape s;
    require(meta.open(dir, why), why);
    if (!config_shape(meta, s, err)) throw std::runtime_error(err.format());
    s.ngram_rows = 64;  // decode --write-fixture
    for (const char *pipeline : {"0", "1"}) {
        require(!setenv("STBL_METAL_PREFILL_PIPELINE", pipeline, 1), "setting pipeline option");
        require(!unsetenv("STBL_METAL_PREFILL_FAST_PLAN"), "clearing planner option");
        const auto a = run(*device, *store, s, nullptr);
        require(a.hits && a.misses, "the control needs both warm and cold experts");
        const auto compare = [&](const char *lookup) {
            const auto b = run(*device, *store, s, lookup);
            require(b.commits == a.commits, "host planning changed a lease, slot or generation");
            require(b.lru == a.lru && b.counters == a.counters, "host planning changed LRU order or cache counters");
            require(b.logits == a.logits && b.tokens == a.tokens && b.state == a.state,
                    "host planning changed logits, the first decode or its state");
        };
        compare("1");
        require(!setenv("STBL_METAL_PREFILL_FAST_PLAN", "1", 1), "setting planner option");
        compare(nullptr);
        compare("1");
        std::cout << "PASS pipeline=" << pipeline << " commits=" << a.commits.size() << " hits=" << a.hits
                  << " misses=" << a.misses << " with equal leases, LRU order, logits and first decode\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
