// Run the real cache readers and decoder against the converted four-layer fixture.
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"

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

    void open(uint32_t sets, bool full = false, bool prefetch = true) {
        decoder.reset();
        stream.reset();
        faults.disarm();
        ExpertStreamConfig cfg;
        cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
        cfg.forward_width = kForwardWidth;
        cfg.pinned_routes = sets;
        cfg.prefetch_round = prefetch ? s.top_k : 0;
        cfg.include_mtp = true;
        cfg.capacity = full ? (s.qsa.size() + 1) * s.experts : (sets * kForwardWidth + 2) * s.top_k;
        cfg.sample_store = false;
        cfg.fault_source = &faults;
        require(ExpertStream::open(device, store, cfg, stream, why), why);
        DecodeWeights staged;
        ComputeError err;
        if (!stage_decode_fixture(device, store, s, staged, err)) throw std::runtime_error(err.format());
        Qwen4DecoderConfig options;
        options.context = 32;
        options.slot_wait_ms = 2000;
        options.prefetch_on_fill = prefetch;
        require(Qwen4Decoder::open(device, store, *stream, std::move(staged), options, decoder, why), why);
        decoder->attach_mtp(std::make_unique<MtpDecoder>(*decoder, store, reference::MtpConfig{}), false);
    }

    void arm(uint32_t id, cache::ReadFaultKind kind, uint64_t arg = 0) {
        const auto &src = stream->catalog().entry({0, 0, id})->source;
        faults.arm({kind, src.file, src.offset, stream->catalog().slot_bytes(), arg, 1});
    }

    Result run(uint32_t pool = 2 * kWidth, const char *flag = "1") {
        require(!(flag ? setenv(kFlag, flag, 1) : unsetenv(kFlag)), "setting pipeline option");
        Result out;
        require(layer_prefill(*decoder, kTokens, std::size(kTokens), 4ull << 20, out.next, report, pool), "fallback");
        require(decoder->position() == std::size(kTokens), "wrong position");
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

void check_pipeline(Fixture &f) {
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
        if (batch + 1 < order.size() && order[batch + 1][0] / f.s.experts == layer) {
            for (uint32_t key : order[batch + 1])
                require(c.slot(c.find({0, layer, key % f.s.experts})).pins == 1, "next lease not pinned");
        }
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
        f.decoder->set_wait_fault([&](auto, auto) {
            if (++completions == tile) {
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
        require(starved && !f.decoder->position() && f.decoder->history().empty(),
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
    require(f.faults.fired() == 1 && f.report.hits == kWidth - 1 && f.report.demand_misses == kWidth + 1,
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
    unsigned commits = 0;
    Batch exposed;
    f.decoder->set_commit_hook([&](auto, auto, auto, const auto &slots) {
        if (++commits == 2)
            for (const auto &slot : slots) exposed.push_back(slot.physical_slot);
    });
    f.decoder->set_wait_fault([&](auto, auto) { return commits != 2; });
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
    check_pipeline(fixture);
    std::cout << "PASS prefill pipeline overlap, parity, eviction, reservations, retries, recovery and quarantine\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
