#include "expert_cache.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include "slot_crc.h"

namespace stbl::metal::cache {

namespace detail {

// One slot being filled. The lookups waiting for it share it and read its outcome.
struct Load {
    ExpertKey key;
    uint64_t key_index = 0;
    uint32_t slot = kNoSlot;
    uint64_t generation = 0;
    SlotSource source;
    bool demand = false;     // a lookup waits for it: read before any prefetch
    bool started = false;    // a reader took it off its queue
    bool cancelled = false;  // a wasted prefetch being read: freed when the read lands, unless a lookup joined
    bool reading = false;    // a reader is moving its bytes
    bool done = false;
    bool ok = false;
    std::string error;
};

}  // namespace detail

using detail::Load;

RouteLease::RouteLease() = default;
RouteLease::~RouteLease() = default;
RouteLease::RouteLease(RouteLease &&) noexcept = default;
RouteLease &RouteLease::operator=(RouteLease &&) noexcept = default;

namespace {

// A guess of a prefetch round, kept until its layer is acquired.
struct Pending {
    ExpertKey key;
    uint64_t key_index = 0;
    uint32_t slot = kNoSlot;
    uint64_t generation = 0;
    bool issued = false;  // the round started a read for it; false: it was cached and is only held
};

// Layer numbers are local to their group, so a message names the draft group.
std::string group_text(const ExpertKey &key) { return key.group == 1 ? "MTP " : ""; }

std::string key_text(const ExpertKey &key) {
    return group_text(key) + "layer " + std::to_string(key.layer) + " expert " + std::to_string(key.expert);
}

uint64_t elapsed_ns(std::chrono::steady_clock::time_point from) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - from).count());
}

}  // namespace

// Uncached reads bypass the file cache only between page boundaries, 16 KiB on Apple silicon.
constexpr uint64_t kPage = 16384;

struct FreeDelete {
    void operator()(uint8_t *p) const { std::free(p); }
};

struct ExpertCache::Impl {
    Impl(const CacheConfig &c, uint8_t *b, uint8_t *s, const SlotCatalog &cat, ByteSource &src, SlotBinder &bind,
         std::unique_ptr<EvictionPolicy> p)
        : cfg(c), buffer(b), side(s), catalog(cat), source(src), binder(bind), policy(std::move(p)), segments(c.segments()) {}

    const CacheConfig cfg;
    uint8_t *const buffer;
    uint8_t *const side;
    // A page-aligned part for each reader, which takes the pages around a slot's side data.
    std::unique_ptr<uint8_t, FreeDelete> side_pages;
    uint64_t side_window() const { return (cfg.side_bytes + kPage - 1) / kPage * kPage + kPage; }
    const SlotCatalog &catalog;
    ByteSource &source;
    SlotBinder &binder;
    const std::unique_ptr<EvictionPolicy> policy;

    // Where the slots of a segment are. Null: the segment is not there.
    struct Memory { uint8_t *buffer = nullptr, *side = nullptr; };
    std::vector<Memory> segments;
    uint64_t offset(uint32_t slot) const { return static_cast<uint64_t>(cfg.place_of(slot)) * cfg.slot_bytes; }
    // A slot's bytes and side area. They stay where they are while the slot is loading.
    Memory memory(uint32_t slot) const {
        const Memory m = slot < cfg.capacity ? Memory{buffer, side} : segments[cfg.segment_of(slot)];
        return {m.buffer + offset(slot), m.side ? m.side + static_cast<uint64_t>(cfg.place_of(slot)) * cfg.side_bytes : nullptr};
    }

    mutable std::mutex mu;
    std::condition_variable work_cv;  // the readers: a load was queued, or the cache is closing
    std::condition_variable done_cv;  // a load finished
    SlotTable table;
    std::vector<std::shared_ptr<Load>> load_of;  // by slot, while it is reading or binding
    std::deque<std::shared_ptr<Load>> demand_q, prefetch_q;
    std::vector<Pending> pending;  // create() reserves a whole round, so recording a guess cannot throw
    uint32_t active = 0;  // loads a reader is working on
    uint32_t demand_reads = 0;  // of them, those that a lookup waits for and whose bytes are still moving
    bool stop = false;
    CacheStats stats;
    uint32_t protection = 0;  // the policy's ceiling, 0: off
    std::vector<uint32_t> *eviction_log = nullptr;
    std::vector<std::thread> threads;

    uint64_t index(const ExpertKey &key) const { return key.ordinal(cfg.layers) * cfg.experts + key.expert; }

    bool check_key(const ExpertKey &key, std::string &error) const {
        if (key.group != 0 && !cfg.mtp_layers) {
            error = "group " + std::to_string(key.group) + " " + key_text(key) + " is outside the cache, which holds group 0 (main) only";
            return false;
        }
        const uint32_t layers = key.group == 0 ? cfg.layers : cfg.mtp_layers;
        if (key.group > 1 || key.layer >= layers || key.expert >= cfg.experts) {
            error = "group " + std::to_string(key.group) + " " + key_text(key) + " is outside the cache's " + std::to_string(layers) + " layers of " +
                    std::to_string(cfg.experts) + " experts";
            return false;
        }
        return true;
    }

    // The catalog's answer, refused if a block leaves the slot.
    bool locate(const ExpertKey &key, SlotSource &out, std::string &error) const {
        std::string why;
        if (!catalog.locate(key, out, why)) {
            error = key_text(key) + ": not in the store: " + why;
            return false;
        }
        for (const BlockSpec &b : out.blocks) {
            if (b.offset > cfg.slot_bytes || b.bytes > cfg.slot_bytes - b.offset) {
                error = key_text(key) + ": the store places a block of " + std::to_string(b.bytes) + " bytes at offset " +
                        std::to_string(b.offset) + " of a slot of " + std::to_string(cfg.slot_bytes) + " bytes";
                return false;
            }
        }
        if (!cfg.side_bytes) return true;
        uint64_t end = 0;
        for (uint32_t b = 0; b < kSlotBlocks; ++b) {
            const uint64_t at = out.side.at[b], bytes = out.side.bytes[b];
            if (at < end || at > cfg.side_bytes || bytes > cfg.side_bytes - at) {
                error = key_text(key) + ": the store places " + std::to_string(bytes) + " side bytes at offset " + std::to_string(at) +
                        " of an area of " + std::to_string(cfg.side_bytes) + " bytes";
                return false;
            }
            end = at + bytes;
        }
        return true;
    }

    // Whether a reader has something to start now. A guess would share the drive with a read that a
    // lookup waits for, so it starts only when there is none.
    bool work_queued() const {
        return !demand_q.empty() || (!prefetch_q.empty() && !demand_reads);
    }

    // Test the reader predicate under the lock. This includes promoted prefetches
    // and partial loads even if a later lookup failed.
    void unlock_and_notify_readers(std::unique_lock<std::mutex> &lock) {
        const bool queued = work_queued();
        lock.unlock();
        if (queued) work_cv.notify_all();
    }

    // Up to three quarters of the slots may hold repeat hits.
    uint32_t protectable() const { return static_cast<uint32_t>(uint64_t{table.capacity()} * 3 / 4); }
    void slots_changed() {
        if (protection) protection = policy->resize(protectable());
    }

    void note_pins() { stats.peak_pinned_slots = std::max(stats.peak_pinned_slots, table.pinned_slots()); }

    // Whether one more guess leaves the slots create() counts for the pinned routes. A wasted guess
    // whose read is under way keeps its slot without a hold until it lands, so it counts as well.
    bool guess_fits() const {
        const size_t spare = size_t{table.capacity()} - size_t{cfg.top_k} * cfg.pinned_routes - cfg.mtp_pins;
        size_t taken = pending.size();
        // Only a cache close to that floor has to look at its slots.
        if (taken + demand_q.size() + prefetch_q.size() + active < spare) return true;
        for (const std::shared_ptr<Load> &load : load_of)
            if (load && table.at(load->slot).waiters == 0 && table.at(load->slot).holds == 0) ++taken;
        return taken < spare;
    }

    // A slot for key in state reading: a free one, else the policy's pick with its key dropped. It
    // may throw only before the slot changes hands.
    bool take_slot(const ExpertKey &key, const char *what, uint32_t &slot, uint64_t &generation, std::string &error) {
        if (table.free_slots() > 0) return table.place_free(index(key), slot, generation, error);
        uint32_t victim = kNoSlot;
        if (!policy->pick([this](uint32_t s) { return table.evictable(s); }, victim)) {
            error = "no slot can be taken for the " + std::string(what) + " of " + key_text(key) + ": all " +
                    std::to_string(table.capacity()) + " are pinned, awaited, held, loading or quarantined";
            return false;
        }
        // Logged first, because growing the log may throw.
        if (eviction_log) eviction_log->push_back(static_cast<uint32_t>(table.at(victim).key));
        if (!table.replace(victim, index(key), generation, error)) {
            if (eviction_log) eviction_log->pop_back();
            return false;
        }
        policy->removed(victim);
        ++stats.evictions;
        slot = victim;
        return true;
    }

    // Queues the read of a slot just given to key. Only a load ends the state reading, so if one
    // cannot be queued the slot goes back to the free list, with its waiter or hold, before the
    // exception leaves.
    std::shared_ptr<Load> start_load(const ExpertKey &key, uint32_t slot, uint64_t generation, const SlotSource &src,
                                     bool demand) {
        try {
            auto load = std::make_shared<Load>();
            load->key = key;
            load->key_index = index(key);
            load->slot = slot;
            load->generation = generation;
            load->source = src;
            load->demand = demand;
            (demand ? demand_q : prefetch_q).push_back(load);
            load_of[slot] = load;
            return load;
        } catch (...) {
            std::string ignored;
            table.abandon(slot, generation, ignored);
            policy->removed(slot);
            throw;
        }
    }

    // A wasted prefetch whose read is under way is wanted after all: it is published when it lands.
    void revive(const std::shared_ptr<Load> &load) {
        if (!load->cancelled) return;
        load->cancelled = false;
        ++stats.revived_reads;
    }

    // A lookup now waits for a load a prefetch started: it moves ahead of every prefetch.
    void promote(const std::shared_ptr<Load> &load) {
        revive(load);
        if (load->demand) return;
        const auto it = load->started ? prefetch_q.end() : std::find(prefetch_q.begin(), prefetch_q.end(), load);
        if (it != prefetch_q.end()) {
            // In this order, so that a push that throws leaves the load on the queue it had.
            demand_q.push_back(load);
            prefetch_q.erase(it);
        }
        load->demand = true;
        if (load->reading) ++demand_reads;
    }

    // Returns a loading slot to the free list and ends its load with `why`.
    void drop_load(const std::shared_ptr<Load> &load, const std::string &why) {
        std::string ignored;
        table.abandon(load->slot, load->generation, ignored);
        policy->removed(load->slot);
        load_of[load->slot].reset();
        load->done = true;
        load->ok = false;
        load->error = why;
        done_cv.notify_all();
    }

    void fail_load(const std::shared_ptr<Load> &load, const char *stage, uint32_t file, uint64_t file_offset,
                   const std::string &detail) {
        drop_load(load, key_text(load->key) + ": " + stage + " failed for slot " + std::to_string(load->slot) +
                            " generation " + std::to_string(load->generation) + ", file " + source.name(file) +
                            " offset " + std::to_string(file_offset) + ": " + detail);
        ++stats.failed_loads;
    }

    // The guesses for the layer of route[0] (all of them with `all`) stop being held. One that
    // the route does not name was wasted: it becomes least recently used, and its read is dropped
    // if no reader has started it, or freed on landing if one has. prefetched[k] is set when rank
    // k of the route holds a slot through one of these guesses.
    void settle(const ExpertKey *route, uint32_t count, bool all, uint8_t *prefetched) {
        size_t kept = 0;
        for (size_t p = 0; p < pending.size(); ++p) {
            const Pending e = pending[p];
            if (!all && (e.key.group != route[0].group || e.key.layer != route[0].layer)) {
                pending[kept++] = e;
                continue;
            }
            table.unhold(e.slot, e.generation);
            if (!e.issued) continue;
            const bool holds_key = table.find(e.key_index) == e.slot && table.at(e.slot).generation == e.generation;
            uint32_t rank = count;
            if (!all)
                for (uint32_t k = 0; k < count && rank == count; ++k)
                    if (route[k].expert == e.key.expert) rank = k;
            if (rank < count) {
                if (holds_key && prefetched) prefetched[rank] = 1;
                continue;
            }
            ++stats.wasted_prefetches;
            if (!holds_key) continue;
            const SlotInfo &info = table.at(e.slot);
            if (info.state == SlotState::kReady) {
                policy->demoted(e.slot);
                continue;
            }
            const std::shared_ptr<Load> load = load_of[e.slot];
            if (info.waiters == 0 && !load->started) {
                // Wherever it waits: a lookup that joined and left again moved it to the demand queue.
                for (auto *queue : {&prefetch_q, &demand_q}) {
                    const auto it = std::find(queue->begin(), queue->end(), load);
                    if (it != queue->end()) queue->erase(it);
                }
                drop_load(load, "cancelled");
                ++stats.cancelled_reads;
                continue;
            }
            policy->demoted(e.slot);
            if (info.waiters == 0 && info.state == SlotState::kReading) load->cancelled = true;
        }
        pending.resize(kept);
    }

    // Ends what a lease holds on its slots: a pin on a ready one, a place among the waiters of one
    // still loading. With `withdraw` a ready slot is quarantined instead.
    void release(const std::vector<LeasedSlot> &slots, const std::vector<std::shared_ptr<Load>> &loads, bool withdraw) {
        std::string ignored;
        for (size_t i = 0; i < slots.size(); ++i) {
            const LeasedSlot &s = slots[i];
            if (s.slot == kNoSlot) continue;
            const std::shared_ptr<Load> &load = loads[i];
            if (load && !load->done) {
                table.drop_waiter(s.slot, s.generation, ignored);
                continue;
            }
            if (load && !load->ok) continue;
            if (!withdraw) {
                table.unpin(s.slot, s.generation, ignored);
                continue;
            }
            const SlotInfo &info = table.at(s.slot);
            if (info.state != SlotState::kReady || info.generation != s.generation) continue;
            if (table.quarantine(s.slot, s.generation, ignored)) policy->removed(s.slot);
        }
    }

    // What a call that queues loads has collected so far. A call that ends before it unlocks, by a
    // refusal or an exception, gives up the pins and waiters no lease took over, and wakes the
    // readers for the loads it did queue. Nothing here allocates, since memory may just have run out.
    struct Scheduling {
        Impl &m;
        std::unique_lock<std::mutex> &lock;
        std::vector<LeasedSlot> slots;
        std::vector<std::shared_ptr<Load>> loads;

        ~Scheduling() {
            if (!lock.owns_lock()) return;
            m.release(slots, loads, false);
            m.unlock_and_notify_readers(lock);
        }
    };

    // One read of a load, and how far it came.
    struct Transfer {
        uint64_t got = 0, ns = 0;
        bool ok = true;
        std::string why;
    };
    void transfer(uint32_t file, uint64_t offset, uint8_t *dst, uint64_t bytes, uint64_t wanted, Transfer &out) {
        const auto t0 = std::chrono::steady_clock::now();
        while (out.ok && out.got < wanted) {
            const int64_t n = source.read_at(file, offset + out.got, dst + out.got, bytes - out.got, out.why);
            if (n == 0) out.why = "short read: " + std::to_string(out.got) + " of " + std::to_string(wanted) + " bytes";
            if (n <= 0) out.ok = false;
            else out.got += static_cast<uint64_t>(n);
        }
        out.ns = elapsed_ns(t0);
    }
    // The whole pages around a slot's side data. The file may end in the last one, after the wanted bytes.
    void fetch_side(const SideSource &src, uint8_t *pages, Transfer &out) {
        const uint64_t from = src.offset / kPage * kPage, wanted = src.offset - from + src.bytes[0] + src.bytes[1];
        transfer(src.file, from, pages, (wanted + kPage - 1) / kPage * kPage, wanted, out);
    }
    // Checks the fetched data and lays it out in the slot's area, which nothing else touches before
    // the slot is published.
    bool place_side(const SideSource &src, const uint8_t *pages, uint8_t *dst, std::string &why) const {
        const uint8_t *from = pages + src.offset % kPage;
        const uint32_t crc = cfg.verify_crc ? slot_crc32c(from, src.bytes[0] + src.bytes[1]) : src.crc32c;
        if (crc != src.crc32c) {
            why = "the side data has CRC32C " + std::to_string(crc) + ", the store records " + std::to_string(src.crc32c);
            return false;
        }
        uint64_t end = 0;
        for (uint32_t b = 0; b < kSlotBlocks; ++b) {
            std::memset(dst + end, 0, src.at[b] - end);
            std::memcpy(dst + src.at[b], from, src.bytes[b]);
            from += src.bytes[b];
            end = src.at[b] + src.bytes[b];
        }
        std::memset(dst + end, 0, cfg.side_bytes - end);
        return true;
    }

    // job(0) .. job(count - 1), at once if the configuration and the platform allow it. Returns after all.
    template <class Job>
    void run_parts(size_t count, Job job) const {
#ifdef __APPLE__
        if (cfg.parallel_crc && count > 1) {
            dispatch_apply_f(count, DISPATCH_APPLY_AUTO, &job, [](void *context, size_t i) { (*static_cast<Job *>(context))(i); });
            return;
        }
#endif
        for (size_t i = 0; i < count; ++i) job(i);
    }

    void reader(uint32_t index);
};

void ExpertCache::Impl::reader(uint32_t index) {
    uint8_t *const pages = side_pages ? side_pages.get() + index * side_window() : nullptr;
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
        work_cv.wait(lock, [this] { return stop || work_queued(); });
        if (stop) return;
        // work_queued() let this reader in, so an empty demand queue means that a guess may start.
        std::deque<std::shared_ptr<Load>> &queue = demand_q.empty() ? prefetch_q : demand_q;
        const std::shared_ptr<Load> load = queue.front();
        queue.pop_front();

        // The last check before bytes move: the slot must still be this load's, and unread.
        std::string detail;
        if (!table.begin_write(load->slot, load->generation, detail)) {
            load->done = true;
            load->ok = false;
            load->error = key_text(load->key) + ": " + detail;
            ++stats.failed_loads;
            done_cv.notify_all();
            continue;
        }
        load->started = load->reading = true;
        ++active;
        demand_reads += load->demand;
        const Memory at = memory(load->slot);
        uint8_t *const dst = at.buffer;
        const SlotSource src = load->source;
        lock.unlock();

        // The side data comes at the same time, or its small read would wait behind the large ones of
        // the other readers.
        Transfer whole, extra;
        run_parts(pages ? 2 : 1, [&](size_t i) {
            if (i == 0) transfer(src.file, src.offset, dst, cfg.slot_bytes, cfg.slot_bytes, whole);
            else fetch_side(src.side, pages, extra);
        });

        lock.lock();
        load->reading = false;
        if (load->demand && --demand_reads == 0 && !prefetch_q.empty()) work_cv.notify_all();
        stats.read_bytes += whole.got + extra.got;
        stats.read_ns += whole.ns + extra.ns;
        if (!whole.ok || !extra.ok) {
            if (!whole.ok) fail_load(load, "read", src.file, src.offset + whole.got, whole.why);
            else fail_load(load, "read", src.side.file, src.side.offset, extra.why);
            --active;
            done_cv.notify_all();
            continue;
        }
        if (load->cancelled && table.at(load->slot).waiters == 0) {
            drop_load(load, "cancelled");
            ++stats.cancelled_reads;
            --active;
            done_cv.notify_all();
            continue;
        }
        table.landed(load->slot, load->generation, detail);
        lock.unlock();

        const char *stage = "crc";
        uint32_t fail_file = src.file;
        uint64_t fail_offset = src.offset;
        bool ok = true, placed = true;
        std::string side_why;
        uint32_t sums[kSlotBlocks] = {};
        auto t0 = std::chrono::steady_clock::now();
        // The slot stays private until every part finishes. Judge in block order, even if a later part
        // finished first.
        run_parts(kSlotBlocks + (pages != nullptr), [&](size_t i) {
            if (i == kSlotBlocks) placed = place_side(src.side, pages, at.side, side_why);
            else if (cfg.verify_crc) sums[i] = slot_crc32c(dst + src.blocks[i].offset, src.blocks[i].bytes);
        });
        for (uint32_t b = 0; b < kSlotBlocks && ok && cfg.verify_crc; ++b) {
            if (sums[b] == src.blocks[b].crc32c) continue;
            detail = "block " + std::to_string(b) + " has CRC32C " + std::to_string(sums[b]) + ", the store records " +
                     std::to_string(src.blocks[b].crc32c);
            fail_offset = src.offset + src.blocks[b].offset;
            ok = false;
        }
        if (ok && !placed) {
            detail = side_why;
            fail_file = src.side.file;
            fail_offset = src.side.offset;
            ok = false;
        }
        const uint64_t crc_ns = elapsed_ns(t0);
        t0 = std::chrono::steady_clock::now();
        uint32_t bound = 0;
        for (uint32_t b = 0; b < kSlotBlocks && ok; ++b) {
            BlockBinding block;
            block.key = load->key;
            block.slot = load->slot;
            block.generation = load->generation;
            block.block = b;
            block.buffer_offset = offset(load->slot) + src.blocks[b].offset;
            block.bytes = src.blocks[b].bytes;
            std::string why;
            if (binder.bind(block, why)) {
                bound |= 1u << b;
                continue;
            }
            stage = "bind";
            detail = "block " + std::to_string(b) + ": " + why;
            fail_offset = src.offset + src.blocks[b].offset;
            ok = false;
        }
        const uint64_t bind_ns = elapsed_ns(t0);

        lock.lock();
        stats.crc_ns += crc_ns;
        stats.bind_ns += bind_ns;
        if (ok) {
            for (uint32_t b = 0; b < kSlotBlocks && ok; ++b)
                if (bound & (1u << b)) ok = table.bound(load->slot, load->generation, b, detail);
            ok = ok && table.publish(load->slot, load->generation, detail);
            if (!ok) stage = "publish";
        }
        if (ok) {
            load_of[load->slot].reset();
            load->done = true;
            load->ok = true;
            ++stats.loads;
            note_pins();
        } else {
            fail_load(load, stage, fail_file, fail_offset, detail);
        }
        --active;
        done_cv.notify_all();
    }
}

ExpertCache::ExpertCache(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

bool ExpertCache::create(const CacheConfig &config, uint8_t *buffer, uint64_t buffer_bytes, const SlotCatalog &catalog,
                         ByteSource &source, SlotBinder &binder, std::unique_ptr<EvictionPolicy> policy,
                         std::unique_ptr<ExpertCache> &out, std::string &error, uint8_t *side,
                         uint64_t side_buffer_bytes) {
    out.reset();
    if (config.capacity == 0 || config.slot_bytes == 0 || config.layers == 0 || config.experts == 0 || config.top_k == 0 ||
        config.pinned_routes == 0) {
        error = "the cache needs a capacity, a slot size, layers, experts, a top_k and pinned_routes above 0";
        return false;
    }
    if (config.top_k > config.experts) {
        error = "top_k " + std::to_string(config.top_k) + " is above the " + std::to_string(config.experts) + " experts of a layer";
        return false;
    }
    const uint64_t layers = uint64_t{config.layers} + config.mtp_layers;
    if (layers > UINT32_MAX / config.experts) {
        error = "a key space of " + std::to_string(layers) + " layers of " + std::to_string(config.experts) + " experts is too large";
        return false;
    }
    if (config.mtp_pins > config.top_k || (config.mtp_pins && !config.mtp_layers)) {
        error = "MTP pins require a draft layer and cannot exceed top_k";
        return false;
    }
    const uint64_t pinned = config.pinned_slots();
    const uint64_t keys = layers * config.experts;
    if (config.capacity < pinned) {
        error = "capacity " + std::to_string(config.capacity) + " is below top_k " + std::to_string(config.top_k) + " x " +
                std::to_string(config.pinned_routes) + " route sets pinned at once plus " + std::to_string(config.mtp_pins) + " MTP pins";
        return false;
    }
    if (config.capacity < config.minimum_slots()) {
        error = "capacity " + std::to_string(config.capacity) + " is below top_k " + std::to_string(config.top_k) + " x " +
                std::to_string(config.pinned_routes) + " route sets pinned at once plus " + std::to_string(config.mtp_pins) +
                " MTP pins plus a prefetch round of " +
                std::to_string(config.prefetch_round);
        return false;
    }
    if (config.readers == 0 || config.readers > 256) {
        error = "the cache takes 1..256 reader threads, not " + std::to_string(config.readers);
        return false;
    }
    if (!buffer || config.slot_bytes > UINT64_MAX / config.capacity ||
        buffer_bytes < static_cast<uint64_t>(config.capacity) * config.slot_bytes) {
        error = "the cache buffer of " + std::to_string(buffer_bytes) + " bytes does not hold " + std::to_string(config.capacity) +
                " slots of " + std::to_string(config.slot_bytes) + " bytes";
        return false;
    }
    if (config.side_bytes && (!side || config.side_bytes > UINT32_MAX ||
                              side_buffer_bytes < static_cast<uint64_t>(config.capacity) * config.side_bytes)) {
        error = "the side buffer of " + std::to_string(side_buffer_bytes) + " bytes does not hold " + std::to_string(config.capacity) +
                " areas of " + std::to_string(config.side_bytes) + " bytes";
        return false;
    }
    if (config.most > config.capacity && !config.segment) {
        error = "a cache that grows from " + std::to_string(config.capacity) + " to " + std::to_string(config.most) +
                " slots needs a segment size";
        return false;
    }
    if (!policy) {
        error = "the cache needs an eviction policy";
        return false;
    }
    auto impl = std::make_unique<Impl>(config, buffer, side, catalog, source, binder, std::move(policy));
    if (!impl->table.init(config.capacity, keys, error, config.segments() ? config.most : 0)) return false;
    impl->policy->reset(impl->table.numbers());
    impl->load_of.resize(impl->table.numbers());
    impl->pending.reserve(config.prefetch_round);
    if (config.side_bytes) {
        impl->side_pages.reset(static_cast<uint8_t *>(std::aligned_alloc(kPage, config.readers * impl->side_window())));
        if (!impl->side_pages) {
            error = "no memory for the readers' side pages";
            return false;
        }
    }
    Impl *raw = impl.get();
    out.reset(new ExpertCache(std::move(impl)));
    for (uint32_t i = 0; i < config.readers; ++i) raw->threads.emplace_back([raw, i] { raw->reader(i); });
    return true;
}

ExpertCache::~ExpertCache() {
    Impl &m = *impl_;
    {
        std::lock_guard<std::mutex> lock(m.mu);
        m.stop = true;
        for (auto *queue : {&m.demand_q, &m.prefetch_q}) {
            for (const std::shared_ptr<Load> &load : *queue) {
                load->done = true;
                load->ok = false;
                load->error = key_text(load->key) + ": the cache was closed";
            }
            queue->clear();
        }
    }
    m.work_cv.notify_all();
    m.done_cv.notify_all();
    for (std::thread &t : m.threads) t.join();
}

bool ExpertCache::acquire(const ExpertKey *keys, uint32_t count, RouteLease &lease, std::string &error) {
    Impl &m = *impl_;
    if (!lease.empty()) {
        error = "acquire needs an empty lease";
        return false;
    }
    if (!keys || count == 0 || count > m.cfg.top_k) {
        error = "acquire takes 1.." + std::to_string(m.cfg.top_k) + " keys, not " + std::to_string(count);
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!m.check_key(keys[i], error)) return false;
        if (keys[i].group != keys[0].group || keys[i].layer != keys[0].layer) {
            error = "acquire takes the keys of one layer, not of layers " + group_text(keys[0]) + std::to_string(keys[0].layer) + " and " +
                    group_text(keys[i]) + std::to_string(keys[i].layer);
            return false;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (keys[j].expert != keys[i].expert) continue;
            error = key_text(keys[i]) + " is named twice, at ranks " + std::to_string(j) + " and " + std::to_string(i);
            return false;
        }
    }

    std::unique_lock<std::mutex> lock(m.mu);
    std::vector<uint8_t> prefetched(count, 0);
    const size_t pending = m.pending.size();
    m.settle(keys, count, false, prefetched.data());
    const bool hinted = m.pending.size() < pending;

    // Everything that can refuse a miss, before any slot changes hands.
    std::vector<SlotSource> sources(count);
    for (uint32_t i = 0; i < count; ++i)
        if (m.table.find(m.index(keys[i])) == kNoSlot && !m.locate(keys[i], sources[i], error)) return false;

    Impl::Scheduling scheduling{m, lock, std::vector<LeasedSlot>(count), std::vector<std::shared_ptr<Load>>(count)};
    std::vector<LeasedSlot> &slots = scheduling.slots;
    std::vector<std::shared_ptr<Load>> &loads = scheduling.loads;
    std::string ignored;
    // The keys that hold a slot are kept first, so the misses below cannot evict them.
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t s = m.table.find(m.index(keys[i]));
        if (s == kNoSlot) continue;
        const SlotInfo &info = m.table.at(s);
        slots[i] = {keys[i], s, info.generation, m.offset(s), true, prefetched[i] != 0};
        if (info.state == SlotState::kReady) {
            m.table.pin(s, info.generation, ignored);
            slots[i].ready = true;
        } else {
            loads[i] = m.load_of[s];
            m.table.add_waiter(s, info.generation, ignored);
            m.promote(loads[i]);
        }
    }
    // Apply hits and misses in rank order, including within each segment of a split LRU.
    for (uint32_t i = 0; i < count; ++i) {
        ++m.stats.lookups;
        if (slots[i].cached) {
            // A guess that came true replaces a miss. It has not been routed twice yet.
            if (slots[i].prefetched) m.policy->inserted(slots[i].slot);
            else m.policy->used(slots[i].slot);
            ++(slots[i].prefetched ? m.stats.prefetch_hits : m.stats.hits);
            if (keys[i].group == 1) ++m.stats.draft_hits;
            if (slots[i].prefetched && !slots[i].ready) ++m.stats.late_prefetch_hits;
            continue;
        }
        uint32_t s = kNoSlot;
        uint64_t generation = 0;
        if (!m.take_slot(keys[i], "demand read", s, generation, error)) return false;
        m.policy->inserted(s);
        m.table.add_waiter(s, generation, ignored);
        loads[i] = m.start_load(keys[i], s, generation, sources[i], true);
        slots[i] = {keys[i], s, generation, m.offset(s), false, false};
        ++m.stats.demand_misses;
        if (keys[i].group == 1) ++m.stats.draft_misses;
        if (hinted) ++m.stats.missed_guesses;
    }
    m.note_pins();
    lease.slots_ = std::move(slots);
    lease.loads_ = std::move(loads);
    m.unlock_and_notify_readers(lock);
    return true;
}

WaitResult ExpertCache::wait(const RouteLease &lease, int64_t timeout_ms, std::string &error) {
    Impl &m = *impl_;
    std::unique_lock<std::mutex> lock(m.mu);
    const auto landed = [&lease] {
        for (const std::shared_ptr<Load> &load : lease.loads_)
            if (load && !load->done) return false;
        return true;
    };
    if (timeout_ms < 0) {
        m.done_cv.wait(lock, landed);
    } else if (!m.done_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), landed)) {
        for (size_t i = 0; i < lease.loads_.size(); ++i) {
            const std::shared_ptr<Load> &load = lease.loads_[i];
            if (!load || load->done) continue;
            error = key_text(load->key) + ": still loading into slot " + std::to_string(load->slot) + " after " +
                    std::to_string(timeout_ms) + " ms";
            break;
        }
        return WaitResult::kTimedOut;
    }
    for (const std::shared_ptr<Load> &load : lease.loads_) {
        if (!load || load->ok) continue;
        error = load->error;
        return WaitResult::kFailed;
    }
    return WaitResult::kReady;
}

void ExpertCache::release(RouteLease &lease) {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    m.release(lease.slots_, lease.loads_, false);
    lease.slots_.clear();
    lease.loads_.clear();
}

void ExpertCache::quarantine(RouteLease &lease) {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    m.release(lease.slots_, lease.loads_, true);
    lease.slots_.clear();
    lease.loads_.clear();
}

bool ExpertCache::prefetch(const ExpertKey *keys, uint32_t count, std::string &error, Admission admission) {
    Impl &m = *impl_;
    if (m.cfg.prefetch_round == 0) {
        error = "prefetch is off: the cache was made with a prefetch round of 0";
        return false;
    }
    if (!keys && count > 0) {
        error = "prefetch needs keys";
        return false;
    }
    for (uint32_t i = 0; i < count; ++i)
        if (!m.check_key(keys[i], error)) return false;

    std::unique_lock<std::mutex> lock(m.mu);
    // The guesses not named earlier in this call and not outstanding already.
    std::vector<uint32_t> fresh;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t k = m.index(keys[i]);
        bool known = false;
        for (uint32_t j : fresh) known = known || m.index(keys[j]) == k;
        for (const Pending &e : m.pending) known = known || e.key_index == k;
        if (!known) fresh.push_back(i);
    }
    if (m.pending.size() + fresh.size() > m.cfg.prefetch_round) {
        error = "a prefetch of " + std::to_string(fresh.size()) + " guesses on top of " + std::to_string(m.pending.size()) +
                " outstanding is above the prefetch round of " + std::to_string(m.cfg.prefetch_round);
        return false;
    }
    // Keep the check and all slot reservations in the same critical section.
    if (admission == Admission::kFreeOnly && m.table.free_slots() < count) return true;
    std::string ignored;
    // First hold the guesses that are cached, so the reads below cannot evict them.
    std::vector<uint32_t> missing;
    for (uint32_t i : fresh) {
        const uint64_t k = m.index(keys[i]);
        const uint32_t s = m.table.find(k);
        if (s == kNoSlot) {
            missing.push_back(i);
            continue;
        }
        const uint64_t generation = m.table.at(s).generation;
        m.table.hold(s, generation, ignored);
        if (!m.guess_fits()) {
            m.table.unhold(s, generation);
            ++m.stats.prefetch_skipped;
            continue;
        }
        // A wasted prefetch still being read is wanted again.
        if (m.load_of[s]) m.revive(m.load_of[s]);
        m.pending.push_back({keys[i], k, s, generation, false});
    }
    bool ok = true;
    Impl::Scheduling scheduling{m, lock, {}, {}};
    for (uint32_t i : missing) {
        SlotSource src;
        if (!m.locate(keys[i], src, error)) {
            ok = false;
            break;
        }
        uint32_t s = kNoSlot;
        uint64_t generation = 0;
        if (!m.guess_fits() || !m.take_slot(keys[i], "prefetch", s, generation, ignored)) {
            ++m.stats.prefetch_skipped;
            continue;
        }
        m.policy->guessed(s);
        m.table.hold(s, generation, ignored);
        m.start_load(keys[i], s, generation, src, false);
        m.pending.push_back({keys[i], m.index(keys[i]), s, generation, true});
        ++m.stats.prefetch_reads;
    }
    m.unlock_and_notify_readers(lock);
    return ok;
}

void ExpertCache::drop_prefetch() {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    m.settle(nullptr, 0, true, nullptr);
}

bool ExpertCache::pin(uint32_t slot, uint64_t generation, std::string &error) {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    if (!m.table.pin(slot, generation, error)) return false;
    m.note_pins();
    return true;
}

bool ExpertCache::unpin(uint32_t slot, uint64_t generation, std::string &error) {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return m.table.unpin(slot, generation, error);
}

void ExpertCache::drain() {
    Impl &m = *impl_;
    std::unique_lock<std::mutex> lock(m.mu);
    m.done_cv.wait(lock, [&m] { return m.demand_q.empty() && m.prefetch_q.empty() && m.active == 0; });
}

const CacheConfig &ExpertCache::config() const { return impl_->cfg; }

uint32_t ExpertCache::capacity() const {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return m.table.capacity();
}

CacheConfig ExpertCache::config_now() const {
    CacheConfig now = impl_->cfg;
    now.capacity = capacity();
    return now;
}

bool ExpertCache::add_segment(uint32_t index, uint8_t *buffer, uint8_t *side, std::string &error) {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    if (index >= m.segments.size() || !buffer || (m.cfg.side_bytes && !side) || m.segments[index].buffer) {
        error = "segment " + std::to_string(index) + " of " + std::to_string(m.segments.size()) +
                (index < m.segments.size() && m.segments[index].buffer ? " is there already" : " needs a number in range and memory");
        return false;
    }
    m.segments[index] = {buffer, m.cfg.side_bytes ? side : nullptr};
    m.table.add(m.cfg.segment_first(index), m.cfg.segment_slots(index));
    m.slots_changed();
    return true;
}

uint32_t ExpertCache::remove_segment(std::vector<uint32_t> &dropped) {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    // The policy's most valuable expert counts as many points as there are slots, the next one less.
    std::vector<uint64_t> worth(m.segments.size());
    uint64_t points = m.table.capacity();
    m.policy->visit([&](uint32_t slot) {
        if (slot >= m.cfg.capacity) worth[m.cfg.segment_of(slot)] += points;
        --points;
    });
    uint32_t least = kNoSlot;
    for (uint32_t i = 0; i < m.segments.size(); ++i) {
        if (!m.segments[i].buffer || (least != kNoSlot && worth[i] >= worth[least])) continue;
        if (m.table.removable(m.cfg.segment_first(i), m.cfg.segment_slots(i))) least = i;
    }
    if (least == kNoSlot) return kNoSlot;
    const uint32_t first = m.cfg.segment_first(least), count = m.cfg.segment_slots(least);
    // Room first: after this nothing throws.
    for (auto *list : {&dropped, m.eviction_log})
        if (list && list->capacity() - list->size() < count) list->reserve(std::max(list->size() + count, 2 * list->size()));
    for (uint32_t s = first; s < first + count; ++s) {
        if (m.table.at(s).state != SlotState::kReady) continue;
        dropped.push_back(static_cast<uint32_t>(m.table.at(s).key));
        if (m.eviction_log) m.eviction_log->push_back(dropped.back());
        m.policy->removed(s);
        ++m.stats.evictions;
    }
    m.table.remove(first, count);
    m.segments[least] = {};
    m.slots_changed();
    return least;
}

CacheStats ExpertCache::stats() const {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    CacheStats s = m.stats;
    s.quarantined_slots = m.table.quarantined_slots();
    return s;
}

uint32_t ExpertCache::protect_decode(bool enabled, bool adaptive) {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return m.protection = m.policy->protect(enabled ? m.protectable() : 0, adaptive);
}

uint32_t ExpertCache::protection() const {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return m.protection;
}

void ExpertCache::missing(uint32_t group, uint32_t layer, std::vector<uint8_t> &out) const {
    Impl &m = *impl_;
    out.assign(m.cfg.experts, 0);
    const uint64_t first = m.index({group, layer, 0});
    std::lock_guard<std::mutex> lock(m.mu);
    for (uint32_t e = 0; e < m.cfg.experts; ++e) out[e] = m.table.find(first + e) == kNoSlot;
}

uint32_t ExpertCache::free_slots() const {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return m.table.free_slots();
}

uint32_t ExpertCache::manifest(uint64_t *keys, uint32_t capacity) const {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    uint32_t n = 0;
    m.policy->visit([&](uint32_t slot) {
        const auto &info = m.table.at(slot);
        if (info.state != SlotState::kReady) return;
        if (keys && n < capacity) keys[n] = ((info.key / m.cfg.experts) << 32) | (info.key % m.cfg.experts);
        ++n;
    });
    return n;
}

bool ExpertCache::idle_order(std::vector<uint32_t> &keys) const {
    Impl &m = *impl_;
    keys.clear();
    std::lock_guard<std::mutex> lock(m.mu);
    if (keys.capacity() < m.table.capacity()) return false;
    m.policy->visit([&](uint32_t slot) {
        if (m.table.evictable(slot)) keys.push_back(static_cast<uint32_t>(m.table.at(slot).key));
    });
    if (keys.size() + m.table.free_slots() == m.table.capacity()) return true;
    keys.clear();
    return false;
}

int ExpertCache::warm(const uint64_t *keys, int count, std::string &error) {
    if (count < 0 || (count && !keys)) {
        error = "bad cache manifest";
        return -1;
    }
    Impl &m = *impl_;
    std::unique_lock<std::mutex> lock(m.mu);
    std::vector<std::shared_ptr<Load>> loads;
    Impl::Scheduling scheduling{m, lock, {}, {}};
    for (int i = 0; i < count && m.table.free_slots(); ++i) {
        const ExpertKey key = ExpertKey::from_ordinal(m.cfg.layers, uint32_t(keys[i] >> 32), uint32_t(keys[i]));
        if (key.layer >= (key.group ? m.cfg.mtp_layers : m.cfg.layers) || key.expert >= m.cfg.experts ||
            m.table.find(m.index(key)) != kNoSlot) continue;
        SlotSource src;
        uint32_t slot;
        uint64_t generation;
        if (!m.locate(key, src, error) || !m.table.place_free(m.index(key), slot, generation, error)) return -1;
        m.policy->demoted(slot);
        loads.push_back(m.start_load(key, slot, generation, src, false));
    }
    m.work_cv.notify_all();
    // Readers publish through the normal CRC and binding checks. Wait on the
    // load itself, since another client can evict the slot as soon as it lands.
    for (const auto &load : loads) {
        m.done_cv.wait(lock, [&] { return load->done; });
        if (!load->ok) {
            error = load->error;
            return -1;
        }
    }
    return static_cast<int>(loads.size());
}

SlotInfo ExpertCache::slot(uint32_t slot) const {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    return slot < m.table.numbers() ? m.table.at(slot) : SlotInfo{};
}

uint32_t ExpertCache::find(const ExpertKey &key) const {
    Impl &m = *impl_;
    std::string ignored;
    if (!m.check_key(key, ignored)) return kNoSlot;
    std::lock_guard<std::mutex> lock(m.mu);
    return m.table.find(m.index(key));
}

bool ExpertCache::set_recency(const ExpertKey &key, Recency recency) {
    Impl &m = *impl_;
    std::string ignored;
    if (!m.check_key(key, ignored)) return false;
    std::lock_guard<std::mutex> lock(m.mu);
    const uint32_t slot = m.table.find(m.index(key));
    if (!m.table.evictable(slot)) return false;
    if (recency == Recency::kMostRecent) m.policy->used(slot);
    else m.policy->demoted(slot);
    return true;
}

void ExpertCache::set_eviction_log(std::vector<uint32_t> *log) {
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mu);
    m.eviction_log = log;
}

}  // namespace stbl::metal::cache
