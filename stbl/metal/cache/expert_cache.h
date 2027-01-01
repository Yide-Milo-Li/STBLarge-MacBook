#pragma once

// The expert cache: routed experts streamed from the store into the slots of one buffer, for the
// Metal kernels to read in place. It knows keys, slots and byte ranges. The store's layout, the
// bytes' source and the device binding reach it through the three interfaces below, so everything
// here runs on any host; the Metal side supplies a catalog over the weight store and a binder that
// calls Dispatcher::bind_f11_k_block. docs/metal/expert-cache.md describes the rules.
//
// One layer's use:
//   acquire(keys)   settles the prefetch issued for the layer, pins the slots that are ready and
//                   starts a demand read for every key that holds no slot
//   wait(lease)     blocks until every slot of the lease is ready, or one failed
//   ... encode, commit and wait for the batch that reads the slots ...
//   release(lease)  ends the pins; quarantine(lease) instead if the batch's completion is uncertain
//   prefetch(keys)  between acquire and the next layer's acquire: reads the guesses for a later
//                   layer whenever no lookup waits for a read, and holds them until that layer's acquire
//
// A cache whose config names `most` can also gain and lose slots while it runs, a segment of them at a
// time, each in a buffer of its own. A segment goes only while nobody depends on any of its slots.
//
// The order of evictions: a layer's cached routes become most recently used, its misses take slots
// in rank order, and so do the routes that a prefetch has read for it. A prefetch that its layer did not
// route becomes least recently used. A slot that is pinned, awaited, held or still loading is never taken.
//
// A load runs on a reader thread: one read of the whole slot into the buffer, its side data if the
// cache has any, a CRC32C of each against the catalog's, then the binder for each block in order. The slot is published
// only when all of that succeeded; otherwise it returns to the free list and every lookup waiting
// on it fails with a message naming the key, the stage, the file and the offset.
//
// Thread safety: every method may be called from any thread. The binder and the byte source's reads
// are called from the reader threads, without the cache's lock, for several slots at once. The
// catalog, and the byte source's name for the message of a failed load, are called under the lock
// and must not call back into the cache.
//
// Exceptions: acquire, prefetch and warm may run out of memory, or the catalog may throw, after they
// started some of their loads. Those loads still land and are published, a key without a load holds
// no slot, and an acquire keeps no pin and leaves its lease empty. The same call can then be made
// again; it finds the published keys cached.

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "eviction.h"
#include "slot_table.h"

namespace stbl::metal::cache {

struct ExpertKey {
    uint32_t group = 0;  // 0: main, 1: MTP. Layer numbers are local to their group.
    uint32_t layer = 0;
    uint32_t expert = 0;

    // The cache and the manifest number draft layers after all main layers.
    uint64_t ordinal(uint32_t main_layers) const { return uint64_t{layer} + (group ? main_layers : 0); }
    static ExpertKey from_ordinal(uint32_t main_layers, uint32_t row, uint32_t expert) {
        return row < main_layers ? ExpertKey{0, row, expert} : ExpertKey{1, row - main_layers, expert};
    }
};

struct BlockSpec {
    uint64_t offset = 0;  // from the start of the slot
    uint64_t bytes = 0;
    uint32_t crc32c = 0;  // of the block's bytes
};

// What a slot needs from a second file, one part a block, back to back from `offset`. Part b is
// copied to at[b] of the slot's side area, and every other byte of the area is zero.
struct SideSource {
    uint32_t file = 0;
    uint64_t offset = 0;
    uint64_t bytes[kSlotBlocks] = {};
    uint64_t at[kSlotBlocks] = {};
    uint32_t crc32c = 0;  // of all parts
};

// Where a key's slot is in the store: slot_bytes bytes of `file` from `offset`.
struct SlotSource {
    uint32_t file = 0;
    uint64_t offset = 0;
    BlockSpec blocks[kSlotBlocks];
    SideSource side;  // read only by a cache with side_bytes
};

class SlotCatalog {
public:
    virtual ~SlotCatalog() = default;
    virtual bool locate(const ExpertKey &key, SlotSource &out, std::string &error) const = 0;
};

class ByteSource {
public:
    virtual ~ByteSource() = default;
    // Reads up to `bytes` bytes of `file` from `offset`. Returns the count read, 0 at the end of
    // the file, or -1 with `error` set.
    virtual int64_t read_at(uint32_t file, uint64_t offset, uint8_t *dst, uint64_t bytes, std::string &error) = 0;
    // The file's name for messages, without its directory.
    virtual std::string name(uint32_t file) const = 0;
};

// One block of a slot whose bytes have landed and passed the CRC check.
struct BlockBinding {
    ExpertKey key;
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint32_t block = 0;
    uint64_t buffer_offset = 0;  // of the block in the cache buffer, or in that of its slot's segment
    uint64_t bytes = 0;
};

class SlotBinder {
public:
    virtual ~SlotBinder() = default;
    // Validates the block and binds it for the device. A slot's blocks arrive in order, and a
    // later block only after the earlier ones succeeded.
    virtual bool bind(const BlockBinding &block, std::string &error) = 0;
};

struct CacheConfig {
    uint32_t capacity = 0;        // slots
    uint64_t slot_bytes = 0;
    uint64_t side_bytes = 0;      // of a slot's area in the side buffer; 0: no side data
    uint32_t layers = 0;          // main layers
    uint32_t experts = 0;
    uint32_t top_k = 0;           // the most keys one acquire takes
    uint32_t pinned_routes = 2;   // route sets that may be pinned at once
    uint32_t prefetch_round = 0;  // the most prefetch guesses outstanding at once; 0 turns prefetch off
    bool prefetch_after_prompt = false;  // no guess is outstanding while a prompt is read
    uint32_t readers = 8;         // reader threads, the read queue depth
    bool verify_crc = true;
    uint32_t mtp_layers = 0;      // zero keeps main-only caches and manifests unchanged
    uint32_t mtp_pins = 0;        // draft experts held alongside the main unions, independent of hints
    bool parallel_crc = false;  // On Apple platforms, check a slot's parts at once and read its side data beside it.
    uint32_t most = 0;            // slots the cache may grow to; not above capacity: it stays as it is
    uint32_t segment = 0;         // slots that come and go together, the last segment up to `most` may have fewer

    // Segment i has segment_slots(i) slots from number segment_first(i) on.
    uint32_t segments() const { return most > capacity && segment ? (most - capacity - 1) / segment + 1 : 0; }
    uint32_t segment_first(uint32_t i) const { return capacity + i * segment; }
    uint32_t segment_slots(uint32_t i) const { return std::min(segment, most - segment_first(i)); }
    uint32_t segment_of(uint32_t slot) const { return (slot - capacity) / segment; }  // of a slot from `capacity` on
    uint32_t place_of(uint32_t slot) const { return slot < capacity ? slot : (slot - capacity) % segment; }  // in its buffer
    uint64_t slot_cost() const { return slot_bytes + side_bytes; }  // memory a slot takes
    uint64_t pinned_slots() const { return uint64_t{top_k} * pinned_routes + mtp_pins; }
    uint64_t minimum_slots() const { return pinned_slots() + prefetch_round; }
};

struct CacheStats {
    uint64_t lookups = 0;            // keys acquired
    uint64_t hits = 0;               // held a slot before the lookup, not through the pending prefetch
    uint64_t prefetch_hits = 0;      // held a slot because the pending prefetch read it
    uint64_t late_prefetch_hits = 0; // of prefetch_hits, those still loading at acquire
    uint64_t missed_guesses = 0;     // demand misses on layers with a pending hint
    uint64_t demand_misses = 0;
    uint64_t prefetch_reads = 0;     // issued
    uint64_t prefetch_skipped = 0;   // no slot could be taken for the guess, or none to spare beside the pinned routes
    uint64_t wasted_prefetches = 0;  // issued, not routed by their layer
    uint64_t cancelled_reads = 0;    // wasted prefetches dropped before or right after their read
    uint64_t revived_reads = 0;      // wasted prefetches still being read when a lookup or a guess asked for them again
    uint64_t evictions = 0;
    uint64_t loads = 0;              // slots published
    uint64_t failed_loads = 0;
    uint64_t read_bytes = 0;
    uint64_t read_ns = 0;            // summed over reader threads
    uint64_t crc_ns = 0;
    uint64_t bind_ns = 0;
    uint32_t quarantined_slots = 0;
    uint32_t peak_pinned_slots = 0;
    uint64_t draft_hits = 0, draft_misses = 0;  // subset of the totals, including prefetch hits
};

struct LeasedSlot {
    ExpertKey key;
    uint32_t slot = kNoSlot;
    uint64_t generation = 0;
    uint64_t buffer_offset = 0;  // of the slot in the cache buffer, or in that of its segment
    bool cached = false;         // the key held a slot before the lookup
    bool prefetched = false;     // ... through the pending prefetch
    bool ready = false;          // the slot was ready when acquire returned: wait() has nothing to wait for on it
};

namespace detail {
struct Load;
}

// The slots of one acquire, in the order of its keys. They are pinned once wait() returns kReady
// and stay pinned until release() or quarantine(). A lease dropped without either keeps its pins
// for the life of the cache.
class RouteLease {
public:
    RouteLease();
    ~RouteLease();
    RouteLease(RouteLease &&) noexcept;
    RouteLease &operator=(RouteLease &&) noexcept;
    RouteLease(const RouteLease &) = delete;
    RouteLease &operator=(const RouteLease &) = delete;

    bool empty() const { return slots_.empty(); }
    const std::vector<LeasedSlot> &slots() const { return slots_; }

private:
    friend class ExpertCache;
    std::vector<LeasedSlot> slots_;
    std::vector<std::shared_ptr<detail::Load>> loads_;  // null for a slot that was ready at acquire
};

enum class WaitResult {
    kReady = 0,
    kFailed = 1,
    kTimedOut = 2,
};

class ExpertCache {
public:
    // `buffer` is capacity x slot_bytes bytes that outlive the cache; slot s is at s x slot_bytes.
    // Refuses a shape with a zero, a capacity below top_k x pinned_routes + mtp_pins + prefetch_round, a
    // buffer too small, and no reader thread. The catalog, the source and the binder must outlive
    // the cache. With side_bytes, `side` is capacity x side_bytes bytes with the same lifetime, and
    // slot s's area there is filled before the slot's blocks are bound.
    static bool create(const CacheConfig &config, uint8_t *buffer, uint64_t buffer_bytes, const SlotCatalog &catalog,
                       ByteSource &source, SlotBinder &binder, std::unique_ptr<EvictionPolicy> policy,
                       std::unique_ptr<ExpertCache> &out, std::string &error, uint8_t *side = nullptr,
                       uint64_t side_buffer_bytes = 0);
    // Waits for the loads in progress. Loads still queued are dropped.
    ~ExpertCache();

    ExpertCache(const ExpertCache &) = delete;
    ExpertCache &operator=(const ExpertCache &) = delete;

    // Looks up 1..top_k distinct keys of one layer, in rank order, into an empty lease. Returns at
    // once: the slots may still be loading. Refuses a key outside the key space (group 1 included in
    // a cache without MTP layers), and fails when a miss finds no slot to take; the lease is then left
    // empty.
    bool acquire(const ExpertKey *keys, uint32_t count, RouteLease &lease, std::string &error);
    // Blocks until every slot of the lease is ready, a load failed, or timeout_ms passed (below 0:
    // no limit). After kFailed the lease must still be released.
    WaitResult wait(const RouteLease &lease, int64_t timeout_ms, std::string &error);
    // Ends the lease's pins and empties it.
    void release(RouteLease &lease);
    // Withdraws the lease's ready slots for good and empties it.
    void quarantine(RouteLease &lease);

    // Hints: keys a later layer may route. A key that holds a slot is held; one that does not is
    // read at prefetch priority if a slot can be taken. All stay held until the acquire of their
    // layer, which demotes the ones it did not route and cancels their reads. A cancelled read that
    // has started keeps its slot until it lands: near the capacity's lower bound, guesses are skipped
    // while such reads fill the room beside the pinned routes. Refuses a key outside the key space
    // and more than prefetch_round guesses outstanding.
    // kFreeOnly skips the whole hint without holding or evicting anything
    // unless count slots are free at admission. Invalid hints still fail.
    enum class Admission { kAllowEviction, kFreeOnly };
    bool prefetch(const ExpertKey *keys, uint32_t count, std::string &error,
                  Admission admission = Admission::kAllowEviction);
    // Settles every outstanding guess as not routed.
    void drop_prefetch();

    // One more consumer of a ready slot, by the generation a lease reported. Refused if the slot
    // has been given to another key since.
    bool pin(uint32_t slot, uint64_t generation, std::string &error);
    bool unpin(uint32_t slot, uint64_t generation, std::string &error);

    // Blocks until no load is queued or running.
    void drain();

    // As created. Its capacity is the number of slots the cache opened with and never goes below.
    const CacheConfig &config() const;
    // The slots now, and config() with that capacity for code that sizes something by it.
    uint32_t capacity() const;
    CacheConfig config_now() const;
    // Adds the slots of a segment that is not there, in memory laid out as create()'s and with the
    // same lifetime until remove_segment() names it. Does not touch the other slots.
    bool add_segment(uint32_t index, uint8_t *buffer, uint8_t *side, std::string &error);
    // Gives up one segment: of those in which every slot is free or evictable, the one whose experts are
    // worth least to the eviction policy. Returns its number, or kNoSlot if there is none now. The cache
    // does not touch its memory afterwards, and no lease can name its slots. The experts that lose
    // their slots count as evictions and are appended to `dropped`, as in the eviction log.
    uint32_t remove_segment(std::vector<uint32_t> &dropped);
    CacheStats stats() const;
    uint32_t free_slots() const;
    // When enabled, up to three quarters of the slots may hold repeat hits.
    // This changes victim preference only. A protected slot remains evictable.
    // Return the ceiling. `adaptive` shrinks the segment while misses are frequent.
    uint32_t protect_decode(bool enabled, bool adaptive = false);
    // The ceiling now: it follows the number of slots.
    uint32_t protection() const;
    // Manifest keys are layer << 32 | expert. Warming uses only free slots and
    // inserts at the cold end. Neither operation changes demand hit counters.
    uint32_t manifest(uint64_t *keys, uint32_t capacity) const;
    int warm(const uint64_t *keys, int count, std::string &error);
    // Like the eviction log, use layer ordinal * experts + expert. Requires
    // space for capacity() keys. A busy or quarantined slot invalidates the snapshot.
    bool idle_order(std::vector<uint32_t> &keys) const;
    // The slot's state now.
    SlotInfo slot(uint32_t slot) const;
    // The slot that holds key, or kNoSlot.
    uint32_t find(const ExpertKey &key) const;
    // out[e] is 1 if expert e of the layer holds no slot. The layer must be inside the key space.
    void missing(uint32_t group, uint32_t layer, std::vector<uint8_t> &out) const;
    // Reorder an evictable key without reading it or counting a lookup.
    // A missing or busy key stays untouched and returns false.
    enum class Recency { kMostRecent, kLeastRecent };
    bool set_recency(const ExpertKey &key, Recency recency);
    // Every evicted key (layer x experts + expert) is appended to `log`, which must outlive the
    // cache or be reset to null.
    void set_eviction_log(std::vector<uint32_t> *log);

private:
    struct Impl;
    explicit ExpertCache(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace stbl::metal::cache
