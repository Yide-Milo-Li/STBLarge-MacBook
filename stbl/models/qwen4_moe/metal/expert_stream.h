#pragma once

// The Metal side of the expert cache (metal/cache/expert_cache.h) for Qwen4's routed experts: a
// catalog over the weight store, a binder that hands each streamed block to the dispatcher, and
// ExpertStream, which owns the cache buffer, the exceptions and the cache itself.
//
// What is checked, and when, follows the CUDA engine (stbl/core/f11_store.cu), which verifies the
// store when it opens it and streams without a check per slot:
//   at open      the store's sample verification: one random expert of every layer file, both
//                blocks, against the checkpoint's words (WeightStore::verify, sample mode)
//   every load   on the reader thread, the CRC32C of each block against the store's index (the
//                cache does this), then a bind by the row records alone
//                (F11KBlockCheck::kRecords): O(rows) instead of the O(rows * k) scan
// ExpertStreamConfig::block_check = kFullScan brings the scan of every code back for a run.
//
// A block's exceptions lie in exc.bin, 0.09 of the 4.3 MB of an expert. ExpertStream keeps them with the
// slot (the cache's side data) or, where that takes less memory, the whole list for all experts.
// Either way a zeroed guard follows them, which the dispatcher requires of every view of a block
// bound by its records (f11_k_records_overrun_bytes, types.h).
//
// With ExpertStreamConfig::most the cache can gain slots while it runs and give them back, in segments
// with buffers of their own. Who decides and when is not the stream's business (metal/engine/elastic_slots.h).
//
// One layer:
//   cache().acquire(keys, n, lease, error)       the layer's routes, in rank order
//   cache().wait(lease, timeout_ms, error)       until every slot is ready
//   ready_slots(lease, slots, error)             the ReadyExpertSlot of each, for the encoders
//   ... encode, commit and wait for the batch ...
//   cache().release(lease)                       or quarantine(lease) if completion is uncertain

#include <stdint.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "metal/cache/cache_budget.h"
#include "metal/cache/expert_cache.h"
#include "metal/cache/fault_source.h"
#include "metal/cache/posix_files.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/routed_experts.h"

namespace stbl::models::qwen4_moe::metal {

inline bool m5_pro_48g(const stbl::metal::compute::DeviceCapabilities &caps) {
    return caps.has_unified_memory && caps.name == "Apple M5 Pro" && caps.max_buffer_length_bytes == 30150672384ULL;
}

// On the 48 GiB M5 Pro, leave 4.17 GiB more headroom than a 5,120-slot
// cache at short contexts and 5.21 GiB more above 16K. Other copies of weights come out of the
// default: `taken` is their memory in slots.
inline uint32_t expert_capacity(const stbl::metal::compute::DeviceCapabilities &caps,
                                uint32_t context, int requested, uint64_t total, uint32_t taken = 0) {
    uint32_t slots = 5120;
    if (requested > 0) slots = static_cast<uint32_t>(requested);
    else if (m5_pro_48g(caps)) slots = context <= 16384 ? 4096 : 3840;
    if (requested <= 0) slots -= std::min(slots, taken);
    return total < slots ? static_cast<uint32_t>(total) : slots;
}

// Where the slot of every main expert, and of every MTP expert if they are included, is in the
// store, read once from the store's catalog so that a lookup under the cache's lock is an array index.
class StoreSlotCatalog final : public stbl::metal::cache::SlotCatalog {
public:
    struct Block {
        int32_t rows = 0;
        int32_t k = 0;
        uint64_t exception_base = 0;  // in the store's exception list
        uint64_t exception_length = 0;
    };
    struct Entry {
        stbl::metal::cache::SlotSource source;
        Block blocks[stbl::metal::cache::kSlotBlocks];
    };

    // Reads every enabled group's expert descriptors. Refuses a store whose slots are not
    // a gate/up block of [2 * inter, hidden] followed by a down block of [hidden, inter], back to
    // back, of one size for all experts, or whose exception ranges leave the list.
    bool load(const stbl::metal::weights::WeightStore &store, const RoutedShape &shape, std::string &error,
              bool include_mtp = false);

    bool locate(const stbl::metal::cache::ExpertKey &key,
                stbl::metal::cache::SlotSource &out,
                std::string &error) const override;
    // Null for a key outside the enabled groups.
    const Entry *entry(const stbl::metal::cache::ExpertKey &key) const;

    uint32_t layers() const { return layers_; }
    uint32_t mtp_layers() const { return mtp_layers_; }
    uint32_t experts() const { return experts_; }
    uint64_t slot_bytes() const { return slot_bytes_; }
    // The layer files, in the order SlotSource::file numbers them.
    const std::vector<std::string> &file_paths() const { return file_paths_; }
    // The shared exception file retains the converter's absolute offsets.
    stbl::metal::weights::FileId exception_file() const { return exception_file_; }
    // Length of the exc.bin prefix addressed by the enabled groups, before the zero guard.
    uint64_t exception_bytes() const { return exception_bytes_; }
    // The side area that holds any one expert's exceptions, each block's with its guard.
    uint64_t side_bytes() const { return side_bytes_; }
    // Reads the exception prefix once and records each expert's CRC32C, which the store's index
    // does not have. A slot's later read is checked against it.
    bool checksum_exceptions(const stbl::metal::weights::WeightStore &store, std::string &error);

private:
    uint32_t layers_ = 0;
    uint32_t mtp_layers_ = 0;
    uint32_t experts_ = 0;
    uint64_t slot_bytes_ = 0;
    std::vector<Entry> entries_;  // [layer * experts + expert]
    std::vector<std::string> file_paths_;
    stbl::metal::weights::FileId exception_file_ = stbl::metal::weights::kInvalidFileId;
    uint64_t exception_bytes_ = 0;
    uint64_t side_bytes_ = 0;
};

// The memory of some slots: their blocks, and their exceptions unless one list holds all.
struct SlotMemory {
    stbl::metal::compute::DeviceBuffer slots, exceptions;
};

// Binds the blocks of streamed slots in the cache buffer and in those of the segments. Called from the cache's
// reader threads, for several slots at once; the dispatcher serializes its own tables.
class MetalSlotBinder final : public stbl::metal::cache::SlotBinder {
public:
    // The dispatcher, the buffer and the catalog must outlive the binder.
    MetalSlotBinder(const stbl::metal::compute::Dispatcher &dispatcher,
                    stbl::metal::compute::DeviceBuffer &slots,
                    const StoreSlotCatalog &catalog,
                    stbl::metal::compute::F11KBlockCheck check);
    // From now on a slot that `config` counts to a segment lies in (*segments)[i].slots.
    void use_segments(std::vector<SlotMemory> *segments, const stbl::metal::cache::CacheConfig &config) {
        segments_ = segments;
        config_ = config;
    }

    // Refuses a block the catalog does not describe at that place (key, block number, size, offset
    // inside its slot), then binds it with the configured check.
    bool bind(const stbl::metal::cache::BlockBinding &block, std::string &error) override;

private:
    const stbl::metal::compute::Dispatcher &dispatcher_;
    stbl::metal::compute::DeviceBuffer &slots_;
    const StoreSlotCatalog &catalog_;
    stbl::metal::compute::F11KBlockCheck check_;
    std::vector<SlotMemory> *segments_ = nullptr;
    stbl::metal::cache::CacheConfig config_;
};

// Whether a reader runs the parts of a load one after the other or at once (macOS only): the read of
// the exceptions beside the slot's, then the CRC32C of each. kMeasured runs them at once where that was
// measured to be faster; the other two are for runs that compare settings. Every part is checked
// before a bind.
enum class SlotCrc : uint8_t { kMeasured, kSerial, kParallel };

// Where the F11 exceptions of cached experts are: in one list of all experts, or with each slot.
// kAuto takes the smaller for the requested capacity.
enum class ExceptionPlace : uint8_t { kAuto, kList, kSlots };

struct ExpertStreamConfig {
    RoutedShape shape = kQwen4RoutedShape;
    uint32_t capacity = 0;        // enough for pinned unions and the prefetch round
    // Slots the cache may grow to, `segment` at a time. 0, or what the store, the limit in bytes (0: none) or
    // the opening capacity leave no room for: it keeps the slots it opens with.
    uint32_t most = 0;
    uint64_t most_bytes = 0;
    uint32_t segment = 64;
    uint32_t pinned_routes = 2;   // route sets that may be pinned at once
    uint32_t prefetch_round = 0;  // 0 turns prefetch off
    bool prefetch_after_prompt = false;
    uint32_t readers = 8;
    stbl::metal::compute::F11KBlockCheck block_check = stbl::metal::compute::F11KBlockCheck::kRecords;
    // F_NOCACHE and no read-ahead on macOS, the setting the drive was measured with.
    bool uncached_reads = true;
    SlotCrc slot_crc = SlotCrc::kMeasured;
    ExceptionPlace exceptions = ExceptionPlace::kAuto;
    // The store's sample verification when the stream opens. A caller that has just run it on the
    // same open store may turn it off.
    bool sample_store = true;
    uint64_t sample_seed = 1;
    // A test's injection (metal/cache/fault_source.h): when set, the cache reads the layer files
    // through it. It must outlive the stream.
    stbl::metal::cache::FaultSource *fault_source = nullptr;
    uint32_t forward_width = 1;  // the main decoder keeps its single-position budget by default
    bool include_mtp = false;
};

// What ExpertStream::load_all read.
struct LoadAllReport {
    uint64_t slots = 0;       // experts this call loaded; the others held a slot already
    uint64_t read_bytes = 0;
    double seconds = 0.0;
};

class ExpertStream {
public:
    // Run once with the actual slot geometry and the bytes of a guarded exception list (0 if the
    // exceptions lie with the slots), before allocating the slot pool.
    using PlanBuffers = std::function<void(const stbl::metal::cache::CacheConfig &, uint64_t exception_bytes)>;
    // Reads the catalog, verifies a sample of the store, allocates the cache buffer
    // (capacity * slot_bytes) and the exceptions' buffer, reads the exceptions, opens the
    // layer files and starts the cache with LRU eviction. `dispatcher` and `store` must outlive
    // the stream. Refuses a shape whose expert count differs from the store's.
    // With a budget, count the exceptions and limit the slots before allocating either buffer.
    static bool open(const stbl::metal::compute::Dispatcher &dispatcher,
                     const stbl::metal::weights::WeightStore &store,
                     const ExpertStreamConfig &config,
                     std::unique_ptr<ExpertStream> &out,
                     std::string &error,
                     stbl::metal::cache::CacheBudget *budget = nullptr,
                     const PlanBuffers &plan = {});
    // Waits for the loads in progress.
    ~ExpertStream();

    ExpertStream(const ExpertStream &) = delete;
    ExpertStream &operator=(const ExpertStream &) = delete;

    stbl::metal::cache::ExpertCache &cache() { return *cache_; }
    const stbl::metal::cache::ExpertCache &cache() const { return *cache_; }
    const StoreSlotCatalog &catalog() const { return catalog_; }
    const ExpertStreamConfig &config() const { return config_; }
    // What config().slot_crc came to on this device.
    bool parallel_crc() const { return parallel_crc_; }
    // The slots the stream opened with. Those of a segment are only reached through ready_slot().
    const stbl::metal::compute::DeviceBuffer &slots() const { return slots_; }
    // Whether each slot has its own exceptions. Slot s then has catalog().side_bytes() bytes of
    // exceptions() from s times that on. Otherwise the buffer holds the enabled exception prefix,
    // followed by the zero guard.
    bool slot_exceptions() const { return slot_exceptions_; }
    const stbl::metal::compute::DeviceBuffer &exceptions() const { return exceptions_; }
    uint64_t exception_guard_bytes() const { return slot_exceptions_ ? 0 : exceptions_.bytes() - catalog_.exception_bytes(); }
    // What the sample verification at open covered; mode kMetadata and passed false if it was off.
    const stbl::metal::weights::VerifyReport &sample_report() const { return sample_report_; }

    // The loader's check before the device reads a slot: the slot must be ready,
    // hold `leased.key` and be of `leased.generation`. Fills both projections with the slot's
    // exceptions, or the global list. The result is valid while the lease's pin lasts.
    bool ready_slot(const stbl::metal::cache::LeasedSlot &leased, ReadyExpertSlot &out, std::string &error) const;
    // Every slot of a lease that wait() reported ready, in the order of the lease's keys. Without
    // that wait, `at_acquire` takes only the slots that were ready and pinned when acquire returned.
    bool ready_slots(const stbl::metal::cache::RouteLease &lease,
                     std::vector<ReadyExpertSlot> &out,
                     std::string &error,
                     bool at_acquire = false) const;

    const stbl::metal::compute::Dispatcher &dispatcher() const { return *dispatcher_; }
    // Whether slots may come and go, and the bytes of all that are there beyond config().capacity.
    bool elastic() const { return cache_->config().segments() != 0; }
    uint64_t segment_bytes() const;
    // The memory of a segment: the part of growing that takes time. From any thread, and it changes nothing
    // that the decoder uses.
    bool allocate_segment(uint32_t index, SlotMemory &out, std::string &error) const;
    // Adds and gives up slots as ExpertCache does. Only the thread that runs the decoder may call them, or
    // another one while no call of the decoder runs. remove_segment() hands out memory that neither the cache
    // nor a batch uses any more, and returns the segment's number, or kNoSlot if none can go now.
    bool add_segment(uint32_t index, SlotMemory &&memory, std::string &error);
    uint32_t remove_segment(SlotMemory &memory, std::vector<uint32_t> &dropped);
    // The decoder's owner sets this to change the slots between forwards. Layer-wise prefill calls it before each
    // layer, when it holds no lease. Experts that lost their slots are appended.
    using SafePoint = std::function<void(std::vector<uint32_t> &dropped)>;
    void set_safe_point(SafePoint call) { safe_point_ = std::move(call); }
    void safe_point(std::vector<uint32_t> &dropped) { if (safe_point_) safe_point_(dropped); }

    // Loads every expert of the catalog, top_k of a layer at a time, and returns once all are ready.
    // With a cache that holds them all nothing is evicted afterwards, so no later lookup misses.
    // Refuses a capacity below the catalog's expert count. Fails on the first load that fails or takes
    // longer than timeout_ms (below 0: no limit), naming it; what was loaded before stays cached.
    // Call it while no lease is out.
    bool load_all(int64_t timeout_ms, LoadAllReport &report, std::string &error);

private:
    ExpertStream() = default;
    // The buffers of a slot and its number in them.
    struct Place { const stbl::metal::compute::DeviceBuffer *slots, *exceptions; uint32_t at; };
    Place place(uint32_t slot) const;

    const stbl::metal::compute::Dispatcher *dispatcher_ = nullptr;
    SafePoint safe_point_;
    ExpertStreamConfig config_;
    bool parallel_crc_ = false;
    bool slot_exceptions_ = false;
    StoreSlotCatalog catalog_;
    stbl::metal::weights::VerifyReport sample_report_;
    stbl::metal::compute::DeviceBuffer slots_;
    stbl::metal::compute::DeviceBuffer exceptions_;
    std::vector<SlotMemory> segments_;  // never resized once the readers run
    stbl::metal::cache::PosixFiles files_;
    std::unique_ptr<MetalSlotBinder> binder_;
    // Last, so it is destroyed first: its reader threads use everything above.
    std::unique_ptr<stbl::metal::cache::ExpertCache> cache_;
};

// The zeroed bytes kept after the exception list of `shape`: the larger overrun bound of its two
// projections, up to a multiple of 16, and never less than the format's slack.
uint64_t exception_list_guard_bytes(const RoutedShape &shape);

}  // namespace stbl::models::qwen4_moe::metal
