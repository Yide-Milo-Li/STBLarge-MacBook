#pragma once

// An expert cache whose slots follow the free memory of the machine (STBL_METAL_ELASTIC_SLOTS=1).
//
// A helper thread samples the memory once a second and asks ElasticPolicy for the slot count. It also does
// everything that takes time: it allocates a segment and writes to each of its pages, so that neither a read
// nor the device waits for memory, and it frees what the cache gave back. The cache itself only changes
// between two forwards, or two layers of a layer-wise prompt, when the thread that runs the model calls
// settle(): a flag to read if there is nothing to do, and otherwise some bookkeeping under the cache's lock.
// While no call runs the model, the helper gives slots back by itself, and follows that with a tiny batch: macOS
// takes the memory of a released buffer only with the next GPU work of the process.

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "metal/engine/elastic_policy.h"
#include "models/qwen4_moe/metal/expert_stream.h"

namespace stbl::metal::engine {

struct ElasticOptions {
    ElasticLimits limits;   // `least`, `most`, `step` and `slot_bytes` come from the stream
    uint64_t planned = 0;   // the footprint the engine will reach with the slots it opened with, 0: not known
    bool print = false;     // one line on stderr at the end
    std::chrono::microseconds interval = std::chrono::seconds(1);
    std::function<bool(MemorySample &)> sample = sample_memory;
    double time_scale = 1;  // seconds that the policy counts for one of the clock, for tests
    // For tests: no helper. Each settle() takes the next character, from the front again after the last:
    // + adds a segment, - gives one back, x fails to allocate one, anything else does nothing. A number in
    // place of them seeds random steps.
    std::string script;
};

struct ElasticStats {
    uint32_t opened = 0, now = 0, most = 0;  // slots
    uint64_t added = 0, removed = 0;         // segments
    uint64_t dropped = 0;                    // experts that lost their slots
    uint64_t refused = 0;                    // segments that got no memory
    uint64_t late = 0;                       // times a segment in use had to stay until a later call
    std::array<uint64_t, kElasticReasons> why = {};  // decisions to give slots back, by ElasticReason
    double settle_ms = 0, longest_ms = 0;    // on the thread that runs the model
    double helper_ms = 0;                    // allocating, writing pages and freeing
};

class ElasticSlots {
public:
    using Stream = stbl::models::qwen4_moe::metal::ExpertStream;
    // The stream must outlive this object and be elastic().
    ElasticSlots(Stream &stream, ElasticOptions options);
    ~ElasticSlots();
    ElasticSlots(const ElasticSlots &) = delete;
    ElasticSlots &operator=(const ElasticSlots &) = delete;

    // A call that runs the model holds this from its first use of an expert to its last.
    std::unique_lock<std::mutex> enter() { return std::unique_lock<std::mutex>(model_); }
    // Called inside that, while no expert is leased. Experts that lost their slots are appended.
    void settle(std::vector<uint32_t> &dropped);
    ElasticStats stats() const;

private:
    using Clock = std::chrono::steady_clock;
    using SlotMemory = stbl::models::qwen4_moe::metal::SlotMemory;
    struct Grown { uint32_t index; SlotMemory memory; };
    static constexpr uint32_t kKeep = UINT32_MAX;

    void run();
    void decide();
    std::optional<Grown> allocate(bool fail = false);
    void shrink(uint32_t target, std::vector<uint32_t> &dropped);
    void scripted(std::vector<uint32_t> &dropped);
    void flush();

    Stream &stream_;
    const ElasticOptions options_;
    ElasticPolicy policy_;  // the helper's

    std::mutex model_;             // taken before mu_
    mutable std::mutex mu_;        // what follows
    std::condition_variable cv_;
    std::atomic<bool> due_{false};  // settle() has something to do
    uint32_t target_ = kKeep;       // slots to come down to
    std::optional<Grown> grown_;    // a segment that waits for settle()
    std::vector<SlotMemory> spent_;  // for the helper to free
    std::vector<bool> present_;      // by segment: in the cache or in grown_
    ElasticStats stats_;
    bool stop_ = false;
    int flushes_ = 0;     // the helper's: batches still to send after a release
    stbl::metal::compute::DeviceBuffer scratch_;  // theirs
    size_t step_ = 0;     // of the script
    std::mt19937 random_;
    std::thread helper_;  // last: it uses everything above
};

}  // namespace stbl::metal::engine
