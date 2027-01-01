// Failures of a decoder whose expert slots come and go. After each one nothing may still hold a slot, a segment
// that the device may yet read must stay with its bytes, every other one can go, and a sequence that may start over
// must give the bits of a decoder with fixed slots.
//
//   test_elastic_decoder kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT
//
// CKPT is a converted decode --write-fixture checkpoint.
#include <algorithm>
#include <cstring>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>

#include "core/crc32c.h"
#include "fail_allocation.h"
#include "metal/engine/elastic_slots.h"
#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"

using namespace stbl::metal::compute;
using namespace stbl::metal::engine;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace weights = stbl::metal::weights;

namespace {

using Image = std::vector<uint8_t>;
constexpr int kTokens[] = {1, 7, 3, 11, 12, 1, 20, 14, 9, 25, 4, 30, 6, 17, 2, 19, 8, 22, 5, 10};

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

struct Device {
    std::unique_ptr<Dispatcher> dispatcher;
    std::unique_ptr<weights::WeightStore> store;
    ModelShape shape;
};

struct Result {
    std::vector<int32_t> next;
    Image logits, session;
    bool operator==(const Result &o) const { return next == o.next && logits == o.logits && session == o.session; }
};

// Every slot that a batch of the layer under test was encoded against.
struct Exposed {
    uint32_t slot, expert;
    ReadyProjection blocks[2];
};

struct Rig {
    Device &device;
    const ModelShape &s;
    cache::FaultSource faults;
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<ElasticSlots> elastic;
    std::unique_ptr<Qwen4Decoder> d;
    std::string why;
    std::vector<Exposed> exposed;
    const std::string script;
    const uint32_t layer;  // where the failures happen: right after a script has added a segment
    int starve = 0;        // the change of the slots, counted from 1, that finds no memory for anything

    Rig(Device &device, const std::string &script, bool layers) : device(device), s(device.shape), script(script), layer(layers ? 1 : 0) {
        ExpertStreamConfig cfg;
        cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
        cfg.forward_width = kForwardWidth;
        cfg.include_mtp = true;
        cfg.capacity = (2 * kForwardWidth + 1) * s.top_k;
        cfg.most = script.empty() ? 0 : (s.qsa.size() + 1) * s.experts;
        cfg.segment = 8;
        cfg.sample_store = false;
        cfg.fault_source = &faults;
        require(ExpertStream::open(*device.dispatcher, *device.store, cfg, stream, why), why);
        if (!script.empty()) {
            renew();
            stream->set_safe_point([this](std::vector<uint32_t> &dropped) {
                struct Rearm { ~Rearm() { allocations_left = -1; } } rearm;
                if (starve && !--starve) allocations_left = 0;
                elastic->settle(dropped);
            });
        }
        DecodeWeights staged;
        ComputeError err;
        if (!stage_decode_fixture(*device.dispatcher, *device.store, s, staged, err)) throw std::runtime_error(err.format());
        Qwen4DecoderConfig options;
        options.context = 64;
        options.slot_wait_ms = 1500;
        options.early_jobs = 1;
        options.layer_prefill = true;  // with its read-ahead and retention
        require(Qwen4Decoder::open(*device.dispatcher, *device.store, *stream, std::move(staged), options, d, why), why);
        d->attach_mtp(std::make_unique<MtpDecoder>(*d, *device.store, reference::MtpConfig{}), false);
    }

    // The script from its start, for a stream without extra slots.
    void renew() {
        ElasticOptions options;
        options.script = script;
        elastic = std::make_unique<ElasticSlots>(*stream, options);
    }

    void watch() {
        exposed.clear();
        d->set_commit_hook([this](uint64_t, uint32_t at, uint32_t, const std::vector<ReadyExpertSlot> &slots) {
            if (at == layer)
                for (const auto &slot : slots) exposed.push_back({slot.physical_slot, slot.expert_id, {slot.gate_up, slot.down}});
        });
    }

    // A layer-wise prompt and two forwards, or the same tokens eight at a time.
    Result run(bool layers) {
        Result r;
        std::vector<uint32_t> dropped;
        const auto count = static_cast<uint32_t>(std::size(kTokens) - 4);
        if (layers) {
            DecodeTokenReport report;
            int next = -1;
            require(layer_prefill(*d, kTokens, count, 4ull << 20, next, report), "fell back to chunks");
            r.next.push_back(next);
        }
        for (uint32_t at = layers ? count : 0; at < std::size(kTokens);) {
            const uint32_t n = std::min<uint32_t>(at < count ? kForwardWidth : 2, std::size(kTokens) - at);
            int64_t tokens[kForwardWidth];
            int32_t next[kForwardWidth];
            std::copy_n(kTokens + at, n, tokens);
            DecodeTokenReport report;
            stream->safe_point(dropped);
            if (!d->forward(tokens, n, next, report, why)) throw std::runtime_error(why);
            r.next.insert(r.next.end(), next, next + n);
            at += n;
        }
        const auto *logits = reinterpret_cast<const uint8_t *>(d->logits());
        r.logits.assign(logits, logits + size_t{s.vocab} * 2);
        r.session.resize(d->state_size());
        require(d->save_state(r.session.data(), r.session.size()) == r.session.size(), "short save");
        return r;
    }

    // Takes back every segment that can go. What stays has to have a reason.
    void give_back(const std::string &name, uint32_t quarantined) {
        auto &c = stream->cache();
        const auto &cc = c.config();
        for (uint32_t i = 0; i < cc.most; ++i) {
            const auto info = c.slot(i);
            require(!info.pins && !info.waiters && !info.holds, name + ": leaked pin, waiter or hold");
        }
        require(c.stats().quarantined_slots == quarantined, name + ": " + std::to_string(c.stats().quarantined_slots) + " slots quarantined");
        std::vector<uint32_t> dropped;
        SlotMemory memory;
        while (stream->remove_segment(memory, dropped) != cache::kNoSlot) memory = {};
        uint32_t stay = 0;
        for (uint32_t i = 0; i < cc.segments(); ++i) {
            const uint32_t first = cc.segment_first(i);
            bool there = false, needed = false;
            for (uint32_t k = first; k < first + cc.segment_slots(i); ++k) {
                there |= c.slot(k).state != cache::SlotState::kAbsent;
                needed |= c.slot(k).state == cache::SlotState::kQuarantined;
            }
            require(there == needed, name + (there ? ": a segment stayed without a reason" : ": gave up a quarantined slot"));
            stay += there ? cc.segment_slots(i) : 0;
        }
        require(c.capacity() == cc.capacity + stay, name + ": wrong capacity");
    }
};

// What a failed call has to leave, and how it goes on.
struct Failure {
    const char *name, *reason;
    bool lost = false;  // the completion is unknown: the slots stay for good
    std::function<void(Rig &, uint32_t)> arm;
};

void check(Device &device, bool layers, const Result &expected, uint32_t expert) {
    const auto read_fault = [](cache::ReadFaultKind kind, uint64_t arg = 0) {
        return [kind, arg](Rig &r, uint32_t id) {
            const auto &src = r.stream->catalog().entry({0, r.layer, id})->source;
            r.faults.arm({kind, src.file, src.offset, r.stream->catalog().slot_bytes(), arg, 1});
        };
    };
    const auto after_exposure = [](Rig &r) { return !r.exposed.empty(); };
    const std::vector<Failure> failures = {
        {"a failed read", "read failed", false, read_fault(cache::ReadFaultKind::kError)},
        {"wrong bytes", "crc failed", false, read_fault(cache::ReadFaultKind::kFlip)},
        {"a late read", "timed out", false, read_fault(cache::ReadFaultKind::kStall, 2500)},
        {"a GPU error", "GPU reported an error", false,
         [=](Rig &r, uint32_t) { r.d->set_device_fault([&r, after_exposure](uint64_t, uint32_t) { return after_exposure(r); }); }},
        {"a lost completion", "completion was not reported", true,
         [=](Rig &r, uint32_t) { r.d->set_wait_fault([&r, after_exposure](uint64_t, uint32_t) { return !after_exposure(r); }); }},
        {"no memory for a change", "bad_alloc", false, [](Rig &r, uint32_t) { r.starve = 3; }},
    };
    const std::string kind = layers ? "prompt" : "forward";
    for (const char *script : {"+", "++-", "5"}) {
        uint32_t in_segments = 0;
        for (const Failure &f : failures) {
            const std::string name = kind + ", script " + script + ", " + f.name;
            Rig r(device, script, layers);
            r.watch();
            f.arm(r, expert);
            std::string what;
            try {
                r.run(layers);
            } catch (const std::exception &e) {
                what = e.what();
            }
            r.d->set_device_fault({}), r.d->set_wait_fault({});
            // A new segment that gets no memory is only refused. Giving one back needs a little.
            if (!strcmp(f.reason, "bad_alloc") && strcmp(script, "++-")) {
                require(!r.starve && (what.empty() || what.find(f.reason) != std::string::npos), name + ": " + what);
                require(!what.empty() || script[0] != '+' || r.elastic->stats().refused, name + ": the allocation did not fail");
            } else require(what.find(f.reason) != std::string::npos, name + ": expected \"" + f.reason + "\", got \"" + what + "\"");
            auto &c = r.stream->cache();
            if (!strcmp(f.reason, "timed out")) {
                // The reader still writes to its slot, which keeps its segment until the read has landed.
                const uint32_t slot = c.find({0, r.layer, expert});
                require(slot != cache::kNoSlot && c.slot(slot).state == cache::SlotState::kReading, name + ": the late read gave its slot up");
                std::vector<uint32_t> dropped;
                SlotMemory memory;
                while (r.stream->remove_segment(memory, dropped) != cache::kNoSlot) memory = {};
                require(c.slot(slot).state == cache::SlotState::kReading, name + ": took the slot from its reader");
            }
            c.drain();
            std::set<uint32_t> lost;
            if (f.lost)
                for (const Exposed &e : r.exposed) lost.insert(e.slot);
            r.give_back(name, static_cast<uint32_t>(lost.size()));
            if (f.lost) {
                // The device may still read these bytes.
                for (const Exposed &e : r.exposed) {
                    in_segments += e.slot >= c.config().capacity;
                    const auto &blocks = r.stream->catalog().entry({0, r.layer, e.expert})->source.blocks;
                    for (uint32_t b = 0; b < 2; ++b) {
                        const ReadyProjection &p = e.blocks[b];
                        require(p.weights->valid() && p.weights->id() == p.weights_slice.buffer_id, name + ": freed a buffer that may be in use");
                        const auto *bytes = static_cast<const uint8_t *>(p.weights->contents()) + p.weights_slice.offset_bytes;
                        require(stblcrc::crc32c(0, bytes, p.weights_slice.length_bytes) == blocks[b].crc32c, name + ": changed bytes that may be in use");
                    }
                }
                continue;
            }
            r.faults.disarm();
            r.d->set_commit_hook({});
            r.d->restart();
            r.renew();
            require(r.run(layers) == expected, name + ": another result after a restart");
            r.stream->cache().drain();
            r.give_back(name + ", afterwards", 0);
        }
        // A random script may not have added one in time.
        require(in_segments || script[0] != '+', kind + ", script " + script + ": no lost batch read a slot of a segment");
        std::cout << "PASS " << kind << ", script " << script << ": failed, wrong and late reads, a GPU error, a lost completion (" << in_segments
                  << " of its slots in segments) and no memory\n";
    }
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 5, "usage: test_elastic_decoder kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT");
    const std::string dir = argv[4];
    std::string why;
    Device device;
    ComputeError err;
    if (!Dispatcher::create(argv[1], "", device.dispatcher, err) || !load_decode_libraries(*device.dispatcher, argv[2], argv[3], err) ||
        !load_forward_libraries(*device.dispatcher, argv[2], argv[3], true, err)) throw std::runtime_error(err.format());
    weights::Error we;
    if (!weights::WeightStore::open(dir, {dir + ".f11", dir + ".f11res"}, weights::qwen4_moe_registry_spec(), device.store, we))
        throw std::runtime_error(we.format());
    CkptMeta meta;
    require(meta.open(dir, why), why);
    if (!config_shape(meta, device.shape, err)) throw std::runtime_error(err.format());
    device.shape.ngram_rows = 64;
    for (const bool layers : {true, false}) {
        Rig fixed(device, "", layers);
        fixed.watch();
        const Result expected = fixed.run(layers);
        require(!fixed.exposed.empty(), "no expert at the layer under test");
        check(device, layers, expected, fixed.exposed.front().expert);
    }
    std::cout << "PASS elastic decoder\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
