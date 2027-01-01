// Slots that come and go under the real readers: ExpertStream's segments and the helper thread of
// metal/engine/elastic_slots.h, without a decoder.
//
//   test_elastic_slots KERNELS CKPT [ROUNDS]     20 rounds, below 10 for a build with a sanitizer
//
// KERNELS is kernels.metal and CKPT a converted decode --write-fixture checkpoint. Every slot that a lease names
// must hold its expert's bytes and exceptions, wherever it lies.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>

#include "core/crc32c.h"
#include "metal/engine/elastic_slots.h"
#include "models/qwen4_moe/metal/model_shape.h"

using namespace stbl::metal::compute;
using namespace stbl::metal::engine;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace weights = stbl::metal::weights;

namespace {

constexpr uint32_t kCapacity = 40, kMost = 77, kSegment = 8, kSegments = 5;

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

struct Rig {
    std::unique_ptr<Dispatcher> device;
    std::unique_ptr<weights::WeightStore> store;
    ModelShape shape;
    std::unique_ptr<ExpertStream> stream;
    std::string why;
    std::vector<uint8_t> exceptions;  // the file's

    Rig(const std::string &kernels, const std::string &path) {
        ComputeError err;
        weights::Error we;
        CkptMeta meta;
        require(meta.open(path, why), why);
        require(config_shape(meta, shape, err) && Dispatcher::create(kernels, "", device, err), err.format());
        require(weights::WeightStore::open(path, {path + ".f11", path + ".f11res"}, weights::qwen4_moe_registry_spec(), store, we), we.format());
    }

    void open(ExceptionPlace place, uint32_t most = kMost, uint64_t most_bytes = 0) {
        stream.reset();
        ExpertStreamConfig cfg;
        cfg.shape = {int32_t(shape.hidden), int32_t(shape.inter), shape.experts, shape.top_k};
        cfg.capacity = kCapacity, cfg.most = most, cfg.most_bytes = most_bytes, cfg.segment = kSegment;
        cfg.prefetch_round = 4, cfg.readers = 4;
        cfg.sample_store = false;
        cfg.exceptions = place;
        require(ExpertStream::open(*device, *store, cfg, stream, why), why);
        exceptions.resize(stream->catalog().exception_bytes());
        weights::Error we;
        require(store->read_into({stream->catalog().exception_file(), 0, exceptions.size()}, exceptions.data(), exceptions.size(), we), we.format());
    }

    // The slots of a lease as an encoder gets them, against the store.
    void check(const cache::RouteLease &lease) {
        std::vector<ReadyExpertSlot> ready;
        require(stream->ready_slots(lease, ready, why), why);
        for (size_t i = 0; i < ready.size(); ++i) {
            const auto &key = lease.slots()[i].key;
            weights::ExpertDescriptor want;
            weights::Error we;
            require(store->locate_expert(weights::ExpertGroup::kMain, key.layer, key.expert, want, we), we.format());
            const auto &entry = *stream->catalog().entry(key);
            const ReadyProjection *projections[] = {&ready[i].gate_up, &ready[i].down};
            for (uint32_t b = 0; b < 2; ++b) {
                const ReadyProjection &p = *projections[b];
                const auto inside = [](const DeviceBuffer &buffer, const BufferSlice &s) {
                    return buffer.valid() && s.buffer_id == buffer.id() && s.buffer_bytes == buffer.bytes() &&
                           s.offset_bytes + s.length_bytes <= buffer.bytes();
                };
                require(inside(*p.weights, p.weights_slice) && inside(*p.exceptions, p.exceptions_slice), "a slot lies outside its buffer");
                const auto *bytes = static_cast<const uint8_t *>(p.weights->contents()) + p.weights_slice.offset_bytes;
                require(stblcrc::crc32c(0, bytes, p.weights_slice.length_bytes) == entry.source.blocks[b].crc32c, "a slot holds other bytes");
                const auto *side = static_cast<const uint8_t *>(p.exceptions->contents()) + p.exceptions_slice.offset_bytes;
                if (!stream->slot_exceptions()) side += p.exception_base;
                require(!memcmp(side, exceptions.data() + p.exception_base, p.exception_length), "a slot has other exceptions");
            }
        }
    }

    bool lease(uint32_t layer, const std::set<uint32_t> &experts, cache::RouteLease &out) {
        std::vector<cache::ExpertKey> keys;
        for (uint32_t e : experts) keys.push_back({0, layer, e});
        return stream->cache().acquire(keys.data(), keys.size(), out, why) &&
               stream->cache().wait(out, 20000, why) == cache::WaitResult::kReady;
    }

    // What a decoder does to the cache in one forward: a lease and guesses a layer.
    void forward(std::mt19937 &random) {
        auto &slots = stream->cache();
        const uint32_t layers = shape.qsa.size();
        for (uint32_t layer = 0; layer < layers; ++layer) {
            std::set<uint32_t> experts;
            while (experts.size() < shape.top_k) experts.insert(random() % (random() % 2 ? 12 : shape.experts));
            cache::RouteLease held;
            require(lease(layer, experts, held), why);
            if (layer + 1 < layers) {
                std::vector<cache::ExpertKey> guesses;
                for (uint32_t i = 0; i < 2; ++i) guesses.push_back({0, layer + 1, uint32_t(random() % shape.experts)});
                require(slots.prefetch(guesses.data(), guesses.size(), why), why);
            }
            check(held);
            slots.release(held);
        }
    }
};

void segments(Rig &r, ExceptionPlace place) {
    r.open(place);
    ExpertStream &s = *r.stream;
    const auto cc = s.cache().config();
    require(s.elastic() && cc.most == kMost && cc.segments() == kSegments && cc.segment_slots(kSegments - 1) == 5, "wrong segments");
    SlotMemory memory, small;
    std::vector<uint32_t> dropped;
    require(s.remove_segment(memory, dropped) == cache::kNoSlot, "gave up a segment that is not there");
    require(!s.allocate_segment(kSegments, memory, r.why), "allocated a segment that does not exist");
    require(s.allocate_segment(kSegments - 1, small, r.why) && !s.add_segment(0, std::move(small), r.why), "took a buffer of another size");
    for (uint32_t i = 0; i < kSegments; ++i) {
        require(s.allocate_segment(i, memory, r.why) && s.add_segment(i, std::move(memory), r.why), r.why);
        require(s.allocate_segment(i, memory, r.why) && !s.add_segment(i, std::move(memory), r.why), "added a segment twice");
    }
    require(s.cache().capacity() == kMost && s.segment_bytes() == (kMost - kCapacity) * cc.slot_cost(), "wrong capacity");
    // Every slot of every segment, then the same experts again after the segments have gone and come back.
    for (int round = 0; round < 2; ++round) {
        std::set<uint32_t> used;
        for (uint32_t e = 0; used.size() < (round ? kCapacity : kMost) && e < r.shape.qsa.size() * r.shape.experts; e += r.shape.top_k) {
            std::set<uint32_t> experts;
            for (uint32_t k = 0; k < r.shape.top_k; ++k) experts.insert((e + k) % r.shape.experts);
            cache::RouteLease held;
            require(r.lease(e / r.shape.experts, experts, held), r.why);
            r.check(held);
            for (const auto &slot : held.slots()) used.insert(slot.slot);
            s.cache().release(held);
        }
        require(used.size() == (round ? kCapacity : kMost), "not every slot was used");
        while (s.remove_segment(memory, dropped) != cache::kNoSlot) memory = {};
        require(s.cache().capacity() == kCapacity && dropped.size() == kMost - kCapacity, "segments stayed");
    }
    // Limits of the configuration.
    r.open(place, 1u << 20);
    require(r.stream->cache().config().most == (r.shape.qsa.size()) * r.shape.experts, "more slots than experts");
    r.open(place, kMost, (kCapacity + 9) * cc.slot_bytes + (1u << 20));
    require(r.stream->cache().config().most > kCapacity && r.stream->cache().config().most <= kCapacity + 9, "ignored the limit in bytes");
    r.open(place, kCapacity);
    require(!r.stream->elastic(), "elastic without room");
}

// The helper on samples that the test decides, beside a thread that leases experts all the time.
void helper(Rig &r, int rounds) {
    r.open(ExceptionPlace::kSlots);
    std::atomic<bool> tight{false};
    ElasticOptions options;
    // The policy takes every sample for a second. Few rounds stand for a slow build, which needs longer for some misses.
    const int ms = rounds < 10 ? 250 : 2;
    options.interval = std::chrono::milliseconds(ms);
    options.time_scale = 1000.0 / ms;
    options.sample = [&, compressions = uint64_t{0}](MemorySample &m) mutable {
        m = {};
        m.free = 64ull << 30, m.pressure = 1;
        m.compressions = compressions += tight ? 1000 : 0;
        return true;
    };
    ElasticSlots elastic(*r.stream, options);
    std::mt19937 random(5);
    std::vector<uint32_t> dropped;
    const auto forwards = [&](int n) {
        for (int i = 0; i < n; ++i) {
            const auto busy = elastic.enter();
            elastic.settle(dropped);
            r.forward(random);
        }
    };
    const auto until = [&](const char *what, bool working, auto reached) {
        for (int i = 0; !reached(elastic.stats()); ++i) {
            require(i < 60000, std::string("the helper never ") + what);
            if (working) forwards(1);
            else std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };
    until("grew to the ceiling", true, [](const ElasticStats &s) { return s.now == kMost; });
    forwards(rounds);
    require(r.stream->cache().capacity() == kMost, "slots went back without a reason");
    tight = true;
    until("gave everything back under load", true, [](const ElasticStats &s) { return s.now == kCapacity; });
    forwards(rounds);
    tight = false;
    until("grew again", true, [](const ElasticStats &s) { return s.now > kCapacity + kSegment; });
    MemorySample before, after;
    sample_memory(before);
    const uint64_t extra = r.stream->segment_bytes();
    tight = true;  // and no call comes any more
    until("gave slots back by itself", false, [](const ElasticStats &s) { return s.now == kCapacity; });
#ifdef __APPLE__
    // macOS has to get the memory without any work of the decoder.
    const auto start = std::chrono::steady_clock::now();
    double waited = 0;
    do {
        sample_memory(after);
        waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } while (after.footprint + extra * 3 / 4 > before.footprint && waited < 3);
    std::cout << "idle: " << extra / 1048576 << " MiB returned, footprint " << before.footprint / 1048576 << " to " << after.footprint / 1048576
              << " MiB after " << waited * 1e3 << " ms\n";
    require(after.footprint + extra * 3 / 4 <= before.footprint, "the footprint did not fall while the engine was idle");
#else
    require(extra && !after.footprint, "nothing to give back");
#endif
    r.stream->cache().drop_prefetch();
    const ElasticStats s = elastic.stats();
    require(s.opened == kCapacity && s.most == kMost && s.added == s.removed && s.added >= 2 + kSegments && s.dropped && !s.refused &&
            s.why[size_t(ElasticReason::kCompression)], "wrong statistics");
    std::cout << "helper: " << s.added << " segments added and returned with " << s.dropped << " experts, " << s.late << " of them late, "
              << s.settle_ms << " ms between forwards, longest " << s.longest_ms << ", " << s.helper_ms << " ms of the helper\n";
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 3 || argc == 4, "usage: test_elastic_slots KERNELS CKPT [ROUNDS]");
    Rig r(argv[1], argv[2]);
    segments(r, ExceptionPlace::kSlots);
    segments(r, ExceptionPlace::kList);
    helper(r, argc == 4 ? std::stoi(argv[3]) : 20);
    std::cout << "PASS elastic slots\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
