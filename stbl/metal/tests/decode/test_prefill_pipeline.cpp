// Run the real cache readers and decoder against the converted four-layer fixture.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "prefill_switches.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace weights = stbl::metal::weights;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static bool retained(const Qwen4Decoder &d) { return d.uncertain_prefill_.valid(); }
    static const auto &current(const Qwen4Decoder &d) { return d.lease_.slots(); }

    // A live lease for the same keys in another order passes the cache's
    // generation checks but maps each job index to the wrong expert.
    static void reverse_lease(Qwen4Decoder &d) {
        std::vector<cache::ExpertKey> keys;
        for (const auto &slot : current(d)) keys.push_back(slot.key);
        std::reverse(keys.begin(), keys.end());
        auto &c = d.stream_.cache();
        c.release(d.lease_);
        std::string why;
        if (!c.acquire(keys.data(), keys.size(), d.lease_, why) || c.wait(d.lease_, -1, why) != cache::WaitResult::kReady)
            throw std::runtime_error(why);
    }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

constexpr char kFlag[] = "STBL_METAL_PREFILL_PIPELINE";
constexpr int kTokens[] = {1, 7, 3, 11, 12, 1, 20, 14, 9};
// Even if all nine positions route to the same three experts, their jobs
// fit one submission. This lets each commit identify exactly one lease.
constexpr uint32_t kWidth = 3;
using Batch = std::vector<uint32_t>;
using Image = std::vector<uint8_t>;

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void refused(F call, const std::string &reason) {
    try {
        call();
    } catch (const std::exception &e) {
        require(std::string(e.what()).find(reason) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error("missing refusal for " + reason);
}

Image save(Qwen4Decoder &d) {
    Image image(d.state_size());
    require(d.save_state(image.data(), image.size()) == image.size(), "short save");
    return image;
}

struct Result {
    int next = -1;
    std::vector<uint16_t> logits;
    Image state;
};

struct Fixture {
    Fixture(Dispatcher &device, const weights::WeightStore &store, const ModelShape &s)
        : device(device), store(store), s(s) {}

    Dispatcher &device;
    const weights::WeightStore &store;
    const ModelShape &s;
    cache::FaultSource faults;
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<Qwen4Decoder> decoder;
    DecodeTokenReport report;
    std::string why;
    std::vector<int> prompt{std::begin(kTokens), std::end(kTokens)};

    void open(uint32_t sets, bool full = false, bool prefetch = true, uint32_t slots = 0) {
        decoder.reset();
        stream.reset();
        faults.disarm();
        ExpertStreamConfig cfg;
        cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
        cfg.forward_width = kForwardWidth;
        cfg.pinned_routes = sets;
        cfg.prefetch_round = prefetch ? s.top_k : 0;
        cfg.include_mtp = true;
        cfg.capacity = slots ? slots : full ? (s.qsa.size() + 1) * s.experts : (sets * kForwardWidth + 2) * s.top_k;
        cfg.sample_store = false;
        cfg.fault_source = &faults;
        require(ExpertStream::open(device, store, cfg, stream, why), why);
        DecodeWeights staged;
        ComputeError err;
        if (!stage_decode_fixture(device, store, s, staged, err)) throw std::runtime_error(err.format());
        Qwen4DecoderConfig options;
        options.context = 64;
        options.slot_wait_ms = 2000;
        options.prefetch_on_fill = prefetch;
        require(Qwen4Decoder::open(device, store, *stream, std::move(staged), options, decoder, why), why);
        decoder->attach_mtp(std::make_unique<MtpDecoder>(*decoder, store, reference::MtpConfig{}), false);
    }

    void arm(uint32_t id, cache::ReadFaultKind kind, uint64_t arg = 0, uint32_t layer = 0) {
        const auto &src = stream->catalog().entry({0, layer, id})->source;
        faults.arm({kind, src.file, src.offset, stream->catalog().slot_bytes(), arg, 1});
    }

    Result run(uint32_t pool = 2 * kWidth, const char *flag = "1") {
        require(!(flag ? setenv(kFlag, flag, 1) : unsetenv(kFlag)), "setting pipeline option");
        Result out;
        require(layer_prefill(*decoder, prompt.data(), prompt.size(), 4ull << 20, out.next, report, pool), "fallback");
        require(decoder->position() == prompt.size(), "wrong position");
        out.logits.assign(decoder->logits(), decoder->logits() + s.vocab);
        out.state = save(*decoder);
        return out;
    }

    void idle(uint32_t quarantined = 0) {
        auto &c = stream->cache();
        c.drain();
        require(c.stats().quarantined_slots == quarantined, "wrong quarantine count");
        for (uint32_t i = 0; i < c.config().capacity; ++i) {
            const auto info = c.slot(i);
            require(!info.pins && !info.waiters && !info.holds, "leaked pin, waiter or hold");
        }
    }

    void check(const Result &expected, const Result &actual) {
        require(expected.next == actual.next && expected.logits == actual.logits && expected.state == actual.state,
                "prediction, logits or MTP session differ from sequential prefill");
        idle();
        decoder->restart();
    }

    void rebind(const ReadyExpertSlot &slot) {
        const auto &b = stream->catalog().entry({0, 0, slot.expert_id})->blocks[0];
        F11KBinding binding{slot.gate_up.weights_slice.offset_bytes, b.rows, b.k, b.exception_base, b.exception_length};
        ComputeError err;
        if (!device.bind_f11_k_block(const_cast<DeviceBuffer &>(stream->slots()), binding, stream->config().block_check, err))
            throw std::runtime_error(err.format());
    }
};

void check_pipeline(Fixture &f, unsigned overlap) {
    select_overlap(overlap);
    require(!unsetenv("STBL_METAL_PREFILL_RETAIN"), "clearing retention option");
    f.open(2, true);
    std::vector<Batch> order;
    f.decoder->set_commit_hook([&](auto, uint32_t layer, auto, const auto &slots) {
        order.emplace_back();
        for (const auto &slot : slots) order.back().push_back(layer * f.s.experts + slot.expert_id);
    });
    const auto expected = f.run(kWidth, nullptr);
    const auto total = f.report.demand_misses;
    require(total && !f.report.hits && f.stream->cache().stats().peak_pinned_slots == kWidth, "default ran ahead");
    require(order.at(1).size() == kWidth && order[1].front() < f.s.experts &&
            std::any_of(order.begin(), order.end(), [](const Batch &b) { return b.size() < kWidth; }), "missing tail");
    f.decoder->restart();
    f.decoder->set_commit_hook({});
    f.check(expected, f.run(kWidth, "01"));
    require(f.stream->cache().stats().peak_pinned_slots == kWidth, "nonliteral switch ran ahead");

    // Every warm lease is ready immediately. Both windows must stay pinned
    // during the retry, but only the current one may supply projection views.
    size_t batch = 0;
    f.decoder->set_commit_hook([&](auto, uint32_t layer, uint32_t attempt, const auto &slots) {
        const auto &c = f.stream->cache();
        const auto &owned = DecoderFaultTest::current(*f.decoder);
        const auto &ids = order.at(batch);
        require(owned.size() == ids.size() && slots.size() == ids.size() && !f.decoder->release_routes(f.why),
                "wrong current lease or early release");
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto info = c.slot(slots[i].physical_slot);
            require(info.pins == 1 && info.generation == owned[i].generation && owned[i].slot == slots[i].physical_slot &&
                    info.key == ids[i] && ids[i] == layer * f.s.experts + slots[i].expert_id, "wrong slot generation");
        }
        const auto pinned = [&](size_t other) {
            return other < order.size() && order[other][0] / f.s.experts == layer &&
                   std::all_of(order[other].begin(), order[other].end(), [&](uint32_t key) {
                       const auto slot = c.find({0, layer, key % f.s.experts});
                       return slot != cache::kNoSlot && c.slot(slot).pins == 1;
                   });
        };
        // While the batch of the lease before this one still runs, that lease keeps the second window.
        if (batch + 1 < order.size() && order[batch + 1][0] / f.s.experts == layer)
            require(pinned(batch + 1) || (overlap & kExperts && batch && pinned(batch - 1)), "next lease not pinned");
        if (!batch && !attempt) f.rebind(slots.front());
        else ++batch;
    });
    f.check(expected, f.run());
    require(batch == order.size() && f.report.rebuilt_batches == 1 && f.report.hits == total &&
            !f.report.demand_misses && f.stream->cache().stats().peak_pinned_slots == 2 * kWidth, "warm retry accounting");

    unsigned attempts = 0;
    f.decoder->set_commit_hook([&](auto, auto, auto, const auto &slots) {
        ++attempts;
        f.rebind(slots.front());
    });
    refused([&] { f.run(); }, "stage commit");
    require(attempts == 2 && f.report.hits == 2 * kWidth, "binding retry reacquired a lease");
    f.idle();
    f.decoder->restart();
    f.decoder->set_commit_hook([&](auto, auto, auto, const auto &slots) {
        auto stale = DecoderFaultTest::current(*f.decoder).front();
        ++stale.generation;
        ReadyExpertSlot view;
        require(!f.stream->ready_slot(stale, view, f.why), "accepted a stale generation");
        f.rebind(slots.front());
        DecoderFaultTest::reverse_lease(*f.decoder);
    });
    refused([&] { f.run(); }, "does not match the scheduled prefill batch");
    f.idle();
    f.decoder->restart();
    f.decoder->set_commit_hook([](auto, auto, auto, const auto &) { throw std::bad_alloc(); });
    refused([&] { f.run(); }, "bad_alloc");
    f.idle();
    f.decoder->restart();
    f.decoder->set_commit_hook({});

    // Regression: memory runs out for good after either tile of the first
    // layer, so the pass cannot format its message either. It must still give
    // up its positions. The one allocation left is submit()'s timing record.
    for (unsigned tile : {1u, 2u}) {
        unsigned completions = 0;
        f.decoder->set_wait_fault([&](auto, uint32_t layer) {
            if (!layer && ++completions == tile) {
                allocations_left = 1;
                keep_failing = true;
            }
            return true;
        });
        bool starved = false;
        try {
            f.run();
        } catch (const std::bad_alloc &) {
            starved = true;
        }
        allocations_left = -1;
        keep_failing = false;
        f.decoder->set_wait_fault({});
        // Tiles that share a submission complete at once, and the pass then goes through.
        require(starved == (completions >= tile) && (!starved || (!f.decoder->position() && f.decoder->history().empty())),
                "a pass without memory kept its positions");
        f.idle();
        f.decoder->restart();
    }
    f.check(expected, f.run(1));
    require(f.report.hits == total, "one-slot fallback lost a route");

    f.open(1);
    f.check(expected, f.run(kWidth));
    require(f.stream->cache().stats().peak_pinned_slots == kWidth, "one route set allowed two leases");

    // Regression: slots outside the pass can take the room of the second
    // lease, as reads left by a timed-out pass do. Leave one lease and one
    // slot, so the read ahead starts a load before it runs out of slots.
    f.open(2, false, false);
    {
        // Disable prefetch so the held leases alone prevent retention.
        constexpr char retain[] = "STBL_METAL_PREFILL_RETAIN";
        require(!setenv(retain, "1", 1), "setting retention option");
        auto &c = f.stream->cache();
        std::vector<cache::RouteLease> held;
        uint32_t left = c.config().capacity - kWidth - 1;
        const uint32_t layers = f.s.qsa.size();
        for (uint32_t row = layers; left; --row) {
            std::vector<cache::ExpertKey> keys;
            for (uint32_t i = 0; i < std::min({left, f.s.experts, c.config().top_k}); ++i)
                keys.push_back(cache::ExpertKey::from_ordinal(layers, row, i));
            left -= keys.size();
            held.emplace_back();
            require(c.acquire(keys.data(), keys.size(), held.back(), f.why) &&
                    c.wait(held.back(), -1, f.why) == cache::WaitResult::kReady, f.why);
        }
        const auto actual = f.run();
        require(!f.report.retention_slots && !f.report.handoff_gaps, "retention used a busy cache");
        require(f.report.hits + f.report.demand_misses == total, "a refused read ahead lost a route");
        for (auto &lease : held) c.release(lease);
        f.check(expected, actual);
        f.check(expected, f.run());
        require(f.report.retention_slots == c.config().capacity - 2 * kWidth, "idle warm cache skipped retention");
        require(!unsetenv(retain), "clearing retention option");
    }

    // At the cache floor, keep a full MTP lease and a disjoint prefetch
    // round live across the cold pass. Main-layer evictions may touch neither.
    std::vector<uint64_t> control_keys;
    Image continued;
    uint32_t misses = 0;
    for (bool pipeline : {false, true}) {
        f.open(2);
        auto &c = f.stream->cache();
        std::vector<cache::ExpertKey> pins, hints;
        for (uint32_t i = 0; i < f.s.top_k; ++i) {
            pins.push_back({1, 0, i});
            hints.push_back({1, 0, i + f.s.top_k});
        }
        cache::RouteLease draft;
        require(c.acquire(pins.data(), pins.size(), draft, f.why) &&
                c.wait(draft, -1, f.why) == cache::WaitResult::kReady && c.prefetch(hints.data(), hints.size(), f.why), f.why);
        c.drain();
        const auto before = c.stats();
        const auto cold = pipeline ? f.run() : f.run(kWidth, "0");
        const auto after = c.stats();
        require(after.evictions && after.lookups - before.lookups == total && f.report.demand_misses == total &&
                after.read_bytes - before.read_bytes >= total * c.config().slot_bytes &&
                (c.config().side_bytes || after.read_bytes - before.read_bytes == total * c.config().slot_bytes) && after.crc_ns > before.crc_ns,
                "cold reads, CRC or evictions");
        for (const auto &p : draft.slots())
            require(c.slot(p.slot).generation == p.generation && c.slot(p.slot).pins == 1, "MTP pin replaced");
        for (const auto &h : hints) require(c.slot(c.find(h)).holds == 1, "prefetch hold replaced");
        c.release(draft);
        c.drop_prefetch();
        // Compare LRU order as well as membership. A different eviction
        // order can turn the first decode's hits into demand reads.
        std::vector<uint64_t> keys(c.config().capacity);
        keys.resize(c.manifest(keys.data(), keys.size()));
        DecodeTokenReport step;
        int32_t chosen;
        require(f.decoder->step(cold.next, chosen, step, f.why), f.why);
        if (!pipeline) {
            control_keys = keys;
            misses = step.demand_misses;
            continued = save(*f.decoder);
        } else {
            require(control_keys == keys && step.demand_misses == misses && save(*f.decoder) == continued,
                    "changed LRU order, first decode misses or continuation state");
        }
        f.check(expected, cold);
    }

    // After the first load fails the other two keys remain resident. They
    // move ahead of the failed key, leaving the same fourth key in batch two.
    f.open(2);
    const auto initial = save(*f.decoder);
    f.arm(order[0][0], cache::ReadFaultKind::kError);
    refused([&] { f.run(); }, "read failed");
    require(f.faults.fired() == 1 && f.report.demand_misses == kWidth, "read ahead before ready");
    refused([&] { f.run(); }, "failed on an earlier token");
    f.idle();
    f.decoder->restart();
    f.arm(order[1][0], cache::ReadFaultKind::kFlip);
    refused([&] { f.run(); }, "crc failed");
    // Overlapping batches end before the wait for the reads does. Then the lease after them may start as well.
    const uint32_t more = f.report.demand_misses - (kWidth + 1);
    require(f.faults.fired() == 1 && f.report.hits == kWidth - 1 && (!more || (overlap & kExperts && more == kWidth)),
            "failed future read retried or ignored");
    f.idle();
    f.decoder->load_state(initial.data(), initial.size());
    f.check(expected, f.run());
    require(f.report.hits && f.report.demand_misses && f.report.hits + f.report.demand_misses == total, "mixed recovery");

    // The next read has started before the current commit and remains in
    // flight after its completion. The next wait must still enforce its deadline.
    f.open(2);
    const cache::ExpertKey later{0, 0, order[1][0]};
    f.arm(later.expert, cache::ReadFaultKind::kStall, 3 * f.decoder->config().slot_wait_ms);
    uint32_t reading = cache::kNoSlot;
    bool completed = false;
    f.decoder->set_commit_hook([&](auto, auto, auto, const auto &) {
        require(f.faults.wait_fired(1, 2000), "next read missing at commit");
        reading = f.stream->cache().find(later);
    });
    f.decoder->set_wait_fault([&](auto, auto) {
        if (reading != cache::kNoSlot) {
            const auto info = f.stream->cache().slot(reading);
            require(info.state == cache::SlotState::kReading && info.waiters == 1, "waited before computing");
            completed = true;
        }
        return true;
    });
    refused([&] { f.run(); }, "expert load timed out");
    const auto late = f.stream->cache().slot(reading);
    require(completed && late.state == cache::SlotState::kReading && !late.waiters, "late destination abandoned");
    f.idle();
    require(f.stream->cache().slot(reading).generation == late.generation, "late read changed generations");
    f.decoder->set_commit_hook({});
    f.decoder->set_wait_fault({});
    f.decoder->restart();
    f.check(expected, f.run());

    // Only the second lease was exposed to the batch that lost its completion.
    unsigned commits = 0, leased = 0;
    Batch exposed;
    f.decoder->set_commit_hook([&](auto, auto, auto, const auto &slots) {
        if (++commits == 2)
            for (const auto &slot : slots) exposed.push_back(slot.physical_slot);
    });
    f.decoder->set_wait_fault([&](auto, uint32_t layer) { return layer != 1 || ++leased != 2; });  // of layer 0
    refused([&] { f.run(); }, "completion was not reported");
    require(exposed.size() == kWidth && f.report.demand_misses + f.report.hits == 3 * kWidth &&
            DecoderFaultTest::retained(*f.decoder), "lost span or future lease");
    f.idle(kWidth);
    for (auto i : exposed) require(f.stream->cache().slot(i).state == cache::SlotState::kQuarantined, "wrong quarantine");
    refused([&] { f.decoder->restart(); }, "not reported");
    refused([&] { f.decoder->load_state(initial.data(), initial.size()); }, "not reported");

    // A wait that exits without a std::exception has the same lifetime
    // obligations. In particular the span must survive stack unwinding.
    f.open(2);
    bool submitted = false;
    f.decoder->set_commit_hook([&](auto, auto, auto, const auto &) { submitted = true; });
    f.decoder->set_wait_fault([&](auto, auto) {
        struct Lost {};
        if (submitted) throw Lost{};
        return true;
    });
    refused([&] { f.run(); }, "unknown exception during layer prefill");
    require(DecoderFaultTest::retained(*f.decoder) && f.decoder->history().empty(), "wait exception lost the span");
    f.idle(kWidth);
    refused([&] { f.decoder->restart(); }, "not reported");
}

// Expert batches that overlap, and expert reads beside the dense tiles. The leases of a layer hold several batches
// each. Five tiles are the fewest that take two submissions if dense tiles share them.
struct Ahead {
    Fixture &f;
    struct Batch {
        uint32_t layer;
        std::vector<cache::SlotInfo> slots;
        std::vector<uint32_t> at;
        bool operator==(const Batch &o) const { return at == o.at; }
    };
    enum class Tile { kRuns, kFails, kLost };
    unsigned overlap = 0;
    std::vector<Batch> batches;     // of the last run, by commit
    size_t ended = 0;               // of them, those whose completion was seen
    bool overlapped = false;        // a batch was committed behind another
    bool crossed = false;           // ... behind one of another lease
    bool early = false;             // experts were looked up between two tiles of their layer
    uint64_t lookups = 0;           // at the first tile of the layer `tiled`
    uint32_t tiled = UINT32_MAX, tiles = 0;
    bool chosen = false;            // the tiles that have just ended are those that `tile` picks a fate for
    bool struck = false;            // a fault was injected
    bool landed = true;             // commits wait for the reads under way, so that the next lease is ready in time

    explicit Ahead(Fixture &f) : f(f) {
        f.prompt.clear();
        for (uint32_t i = 0; i < 4 * kForwardWidth + 1; ++i) f.prompt.push_back(kTokens[i % std::size(kTokens)] + i / std::size(kTokens));
    }
    ~Ahead() { f.prompt.assign(std::begin(kTokens), std::end(kTokens)); }

    void select(unsigned combination, bool retain) {
        overlap = combination;
        select_overlap(overlap);
        require(!setenv("STBL_METAL_PREFILL_RETAIN", retain ? "1" : "0", 1), "setting retention option");
    }

    // No slot of a batch may change hands or lose its pin before the batch has ended. Runs inside a wait,
    // where an allocation must not fail, so it makes none.
    void intact(const Batch &b) const {
        for (size_t i = 0; i < b.at.size(); ++i) {
            const auto now = f.stream->cache().slot(b.at[i]);
            if (!now.pins || now.generation != b.slots[i].generation || now.key != b.slots[i].key)
                throw std::runtime_error("a slot left its batch");
        }
    }

    // `gpu` and `lost` decide by the number of a batch, from 0, whether its completion is an error or is not
    // reported. `commit` runs before each commit. `tile` picks the fate of the second submission for tiles of the
    // last layer, or with reads ahead of the first one that ends while experts of the layer are read.
    void watch(std::function<bool(size_t)> gpu = {}, std::function<bool(size_t)> lost = {},
               std::function<void(size_t)> commit = {}, Tile tile = Tile::kRuns) {
        batches.clear();
        batches.reserve(256);
        ended = tiles = 0;
        tiled = UINT32_MAX;
        overlapped = crossed = early = chosen = struck = false;
        f.decoder->set_commit_hook([this, commit](auto, uint32_t layer, auto, const auto &slots) {
            Batch b{layer, {}, {}};
            for (const auto &slot : slots) {
                b.at.push_back(slot.physical_slot);
                b.slots.push_back(f.stream->cache().slot(slot.physical_slot));
                require(b.slots.back().key == layer * f.s.experts + slot.expert_id, "a batch reads the wrong expert");
            }
            require(batches.size() - ended <= 1, "more batches in flight than allowed");
            if (landed) f.stream->cache().drain();
            if (ended < batches.size()) {
                overlapped = true;
                crossed |= !(batches[ended] == b);
                intact(batches[ended]);
            }
            intact(b);
            batches.push_back(std::move(b));
            if (commit) commit(batches.size() - 1);
        });
        f.decoder->set_device_fault([this, gpu, tile](auto, uint32_t layer) {
            chosen = false;
            if (ended < batches.size()) {
                intact(batches[ended]);
                return struck |= gpu && gpu(ended);
            }
            if (!batches.empty() && batches.back().layer == layer) return false;  // a reduction
            const auto now = f.stream->cache().stats().lookups;
            if (tiled != layer) tiled = layer, tiles = 0, lookups = now;
            early |= now > lookups;
            chosen = ++tiles >= 2 && layer + 1 == f.s.qsa.size() && (now > lookups || !(overlap & kReads));
            return struck |= chosen && tile == Tile::kFails;
        });
        f.decoder->set_wait_fault([this, lost, tile](auto, auto) {
            if (ended == batches.size()) struck |= chosen && tile == Tile::kLost;
            else if (lost && lost(ended)) struck = true;
            else ++ended;
            return !struck;
        });
    }

    // A run with a fault of the device or of a completion. If the test picked a submission that does not exist,
    // it says so.
    void strikes(const std::string &reason, uint32_t pool) {
        refused([&] {
            f.run(pool);
            require(struck, "the fault was never injected");
        }, reason);
    }

    // The run must fail and leave nothing behind, and the next one must be right.
    void fails(const std::string &reason, uint32_t pool, const Result &expected, bool again, bool strike = false) {
        if (strike) strikes(reason, pool);
        else refused([&] { f.run(pool); }, reason);
        f.faults.disarm();
        f.idle();
        f.decoder->restart();
        if (!again) return;
        watch();
        f.check(expected, f.run(pool));
    }
};

constexpr uint32_t kSlots = 100, kNarrow = 16;  // a cache with evictions, and a pool for leases of 8 experts

Result plain(Ahead &t) {
    t.select(0, false);
    t.f.open(2, false, false, kSlots);
    return t.f.run(t.f.s.experts);
}

// Every combination of the switches gives the same output. The overlap alone also keeps every eviction.
void check_ahead(Fixture &f) {
    const uint32_t wide = f.s.experts;
    Ahead t(f);
    const auto expected = plain(t);
    auto arms = overlap_combinations();
    if (arms.front()) arms.insert(arms.begin(), 0);  // the control
    for (bool retain : {false, true}) {
        for (const char *pipeline : {"1", "0"}) {
            std::vector<uint64_t> order;
            uint32_t total = 0, misses = 0, again = 0;
            for (const unsigned arm : arms) {
                const bool experts = arm & kExperts, reads = arm & kReads;
                t.select(arm, retain);
                f.open(2, false, false, kSlots);
                t.watch();
                const auto actual = f.run(wide, pipeline);
                auto &c = f.stream->cache();
                std::vector<uint64_t> keys(kSlots);
                keys.resize(c.manifest(keys.data(), kSlots));
                require(t.overlapped == experts && t.early == reads && t.ended == t.batches.size(), "a switch had no effect");
                require(t.crossed == (experts && *pipeline == '1'), "wrong overlap of leases");
                require(bool(f.report.retention_slots) == retain && c.stats().demand_misses == f.report.demand_misses &&
                        c.stats().evictions, "no retention or no evictions");
                if (!arm) {
                    order = keys;
                    total = f.report.hits + f.report.demand_misses;
                    misses = f.report.demand_misses;
                }
                require(f.report.hits + f.report.demand_misses == total, "a switch changed the number of lookups");
                if (!reads) require(keys == order && f.report.demand_misses == misses, "overlapping batches changed the evictions");
                f.check(expected, actual);
                if (*pipeline == '0') continue;
                // On a warm cache a read ahead must not evict an expert that a later tile of its layer needs.
                t.watch();
                f.check(expected, f.run(wide));
                if (!arm) again = f.report.demand_misses;
                require(f.report.hits && f.report.hits + f.report.demand_misses == total, "a warm run lost a lookup");
                const auto misses = std::to_string(f.report.demand_misses) + " misses instead of " + std::to_string(again);
                require(f.report.demand_misses <= again + (reads ? 2 : 0), misses);
                std::cout << "warm run, retention " << retain << ", " << overlap_name(arm) << ": " << misses << std::endl;
            }
        }
    }
}

// Failures of the first layer. With overlapping batches two are in flight, a third one is encoded and two leases
// are held.
void check_overlap_faults(Fixture &f, unsigned overlap, bool retain) {
    Ahead t(f);
    const auto expected = plain(t);
    t.select(overlap, retain);
    f.open(2, false, false, kSlots);
    t.watch();
    f.check(expected, f.run(kNarrow));
    const auto batches = t.batches;
    const size_t first = std::count_if(batches.begin(), batches.end(), [](const auto &b) { return !b.layer; });
    require(t.crossed == bool(overlap & kExperts) && first > 3, "no overlap of leases in " + std::to_string(first) + " batches");
    for (size_t i = 0; i < first; ++i) {
        t.watch([i](size_t n) { return n == i; });
        t.fails("GPU reported an error", kNarrow, expected, i + 1 == first, true);
    }
    for (size_t i = 0; i < first; ++i) {
        t.watch({}, {}, [i](size_t n) { if (n == i) throw std::runtime_error("before commit"); });
        t.fails("before commit", kNarrow, expected, i + 1 == first);
    }
    // Memory runs out at some allocation of the batches and leases that overlap.
    for (unsigned i = 0; i < 48; i += 3) {
        t.watch({}, {}, [i](size_t n) { if (n == 2) allocations_left = i; });
        bool failed = false;
        try {
            f.run(kNarrow);
        } catch (const std::exception &) {
            failed = true;
        }
        require(failed && allocations_left < 0, "an allocation failure went unnoticed");
        // The simulated device may run a batch on this thread and lose it that way.
        const bool lost = DecoderFaultTest::retained(*f.decoder);
        f.idle(lost ? f.stream->cache().stats().quarantined_slots : 0);
        if (lost) f.open(2, false, false, kSlots);
        else f.decoder->restart();
    }
    t.watch();
    f.check(expected, f.run(kNarrow));

    // A read of each later lease fails or hangs while the batches before it are in flight.
    std::vector<uint32_t> later;
    for (size_t i = 1; i < first; ++i)
        if (!(batches[i] == batches[i - 1])) later.push_back(batches[i].slots.back().key);
    require(later.size() >= 2, "too few leases");
    for (size_t i = 0; i < later.size(); ++i) {
        f.open(2, false, false, kSlots);
        t.watch();
        f.arm(later[i], i % 2 ? cache::ReadFaultKind::kFlip : cache::ReadFaultKind::kError);
        t.fails(i % 2 ? "crc failed" : "read failed", kNarrow, expected, false);
    }
    f.open(2, false, false, kSlots);
    t.watch();
    f.arm(later.back(), cache::ReadFaultKind::kStall, 3 * f.decoder->config().slot_wait_ms);
    t.landed = false;
    t.fails("expert load timed out", kNarrow, expected, true);
    t.landed = true;

    // Exactly the lease of the batch without a completion is withdrawn, and never one that may be read.
    for (size_t i = 0; i < first; ++i) {
        f.open(2, false, false, kSlots);
        t.watch({}, [i](size_t n) { return n == i; });
        t.strikes("completion was not reported", kNarrow);
        f.idle(t.batches.at(i).at.size());
        for (uint32_t slot : t.batches[i].at)
            require(f.stream->cache().slot(slot).state == cache::SlotState::kQuarantined, "wrong quarantine");
        require(DecoderFaultTest::retained(*f.decoder), "lost the span of a running batch");
        refused([&] { f.decoder->restart(); }, "not reported");
    }
}

// Reads for the last layer, also beside its tiles. Their errors must surface, whether or not they have landed when a
// lease takes them over, and a failed tile must not keep them.
void check_read_faults(Fixture &f, unsigned overlap, bool retain) {
    const uint32_t wide = f.s.experts, last = f.s.qsa.size() - 1;
    Ahead t(f);
    const auto expected = plain(t);
    t.select(overlap, retain);
    f.open(2, false, false, kSlots);
    t.watch();
    f.check(expected, f.run(wide));
    const auto of_last = std::find_if(t.batches.begin(), t.batches.end(), [&](const auto &b) { return b.layer == last; });
    const uint32_t ids[] = {uint32_t(of_last->slots.front().key % wide), uint32_t(t.batches.back().slots.back().key % wide)};
    for (uint32_t id : ids) {
        f.open(2, false, false, kSlots);
        t.watch();
        f.arm(id, cache::ReadFaultKind::kError, 0, last);
        t.fails("read failed", wide, expected, false);
    }
    f.open(2, false, false, kSlots);
    t.watch();
    f.arm(ids[1], cache::ReadFaultKind::kFlip, 0, last);
    t.fails("crc failed", wide, expected, false);
    f.open(2, false, false, kSlots);
    t.watch();
    f.arm(ids[1], cache::ReadFaultKind::kStall, 3 * f.decoder->config().slot_wait_ms, last);
    t.landed = false;
    t.fails("expert load timed out", wide, expected, true);
    t.landed = true;

    // A tile fails while the experts of the tiles before it are read.
    for (auto fate : {Ahead::Tile::kFails, Ahead::Tile::kLost}) {
        const bool lost = fate == Ahead::Tile::kLost;
        f.open(2, false, false, kSlots);
        t.watch({}, {}, {}, fate);
        t.strikes(lost ? "completion was not reported" : "GPU reported an error", wide);
        require(t.early == bool(overlap & kReads), "no reads were under way");
        f.idle();
        if (lost) continue;
        f.decoder->restart();
        t.watch();
        f.check(expected, f.run(wide));
    }
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 5, "usage: test_prefill_pipeline kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT");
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
    s.ngram_rows = 64;
    Fixture fixture{*device, *store, s};
    // The parts are independent, so a slow simulator can run them side by side.
    const char *only = std::getenv("STBL_TEST_PART");
    const auto part = [&](const char *name) { return !only || !std::strcmp(only, name); };
    if (part("ahead")) check_ahead(fixture);
    for (const unsigned overlap : overlap_combinations()) {
        if (part("pipeline")) check_pipeline(fixture, overlap);
        for (bool retain : {false, true}) {
            if (part(retain ? "retained-faults" : "overlap-faults")) check_overlap_faults(fixture, overlap, retain);
            if (part(retain ? "retained-read-faults" : "read-faults")) check_read_faults(fixture, overlap, retain);
        }
        std::cout << "PASS " << (only ? only : "all parts") << " with " << overlap_name(overlap) << std::endl;
    }
    std::cout << "PASS prefill pipeline overlap, parity, eviction, reservations, retries, recovery and quarantine\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
