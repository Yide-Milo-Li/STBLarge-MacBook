#pragma once

// How many slots should the expert cache have now? A rule over samples of the machine's memory, without
// threads, clocks or Metal. docs/metal/expert-cache.md#slots-that-come-and-go explains it.
//
// What one 48 GiB M5 Pro showed (4,096 tokens of code, 512 generated): runs that left 1.09 GiB of free memory or
// more compressed nothing. Runs that left 0.15 and 0.06 GiB compressed 5,594 and up to 318,645 pages of other programs,
// with 13 GiB of cached files that macOS could have dropped. The pressure level stayed normal. So free memory
// without the file cache is the limit and compression the alarm. Constants marked (Mac) are still guesses.

#include <algorithm>
#include <cstdint>

#include "metal/engine/memory_sample.h"

namespace stbl::metal::engine {

struct ElasticLimits {
    uint32_t least = 0, most = 0, step = 0;  // slots: what the engine opened with, the ceiling, one segment
    uint64_t slot_bytes = 0;                 // with the exceptions beside it
    // Free and file-backed memory that stays for the system and other programs: the engine's
    // headroom with --reserve in it, and the sessions that a server will keep.
    uint64_t reserve = 0;
    // Free memory without the file cache. A new segment leaves `free_floor`, and below half a GiB less slots go
    // back, just before compression was seen. 0: no floor, compression alone decides.
    uint64_t free_floor = 3ull << 29;
};

struct ElasticSample {
    double seconds = 0;         // on a clock that only runs forward
    MemorySample memory;
    uint64_t uncommitted = 0;   // what the engine may still touch of its other buffers, such as a growing KV cache
    uint32_t slots = 0;         // now
    bool full = false;          // no slot is free
    uint64_t misses = 0;        // expert reads that a layer waited for, since the cache opened
};

enum class ElasticReason : uint8_t { kNone, kReserve, kCompression, kPressure, kSwap };
constexpr int kElasticReasons = 5;

class ElasticPolicy {
public:
    // Between two steps up. macOS counts free pages in steps of up to a second, so the next sample but one
    // shows the effect of a step for sure.
    static constexpr double kGrowEvery = 2;
    // For as long, memory that was given back may still count as used. Only the alarms act then.
    static constexpr double kReturning = 2;
    // Without growth after the start and after trouble. Doubles with every further trouble while the cache
    // has extra slots, up to the longest, and starts over after twice the longest without any. (Mac)
    static constexpr double kPause = 30, kLongestPause = 600;
    static constexpr double kSettle = 5;  // (Mac)
    // A step up also leaves this much above `reserve`, so that it does not go back at once.
    static constexpr uint64_t kMargin = 1ull << 30;
    static constexpr uint64_t kFreeGap = 1ull << 29;
    // Pages compressed between two samples that do not count: 1 MiB. An idle Mac compresses none for minutes. (Mac)
    static constexpr uint64_t kNoise = 64;
    static constexpr uint64_t kPageBytes = 16384;

    explicit ElasticPolicy(const ElasticLimits &limits) : limits_(limits) {}

    // The slots to have now, `limits.least` plus whole steps or `limits.most`. Takes back at once as much as it
    // thinks right and adds one step at a time.
    uint32_t next(const ElasticSample &s) {
        reason_ = ElasticReason::kNone;
        if (!started_) {
            started_ = true;
            last_ = s;
            grow_at_ = s.seconds + kSettle;
            return s.slots;
        }
        const ElasticSample before = last_;
        last_ = s;
        const uint64_t squeezed = s.memory.compressions - std::min(s.memory.compressions, before.memory.compressions);
        const uint32_t extra = s.slots - std::min(s.slots, limits_.least);
        const uint64_t available = s.memory.available(), wanted = limits_.reserve + s.uncommitted;
        uint64_t give = 0;  // slots
        if (s.memory.swapouts > before.memory.swapouts) {
            reason_ = ElasticReason::kSwap, give = extra;
        } else if (s.memory.pressure >= 2) {
            // A warning asks for half, as macOS repeats it, anything above for all.
            reason_ = ElasticReason::kPressure, give = s.memory.pressure == 2 ? extra / 2 : extra;
        } else if (squeezed > kNoise) {
            reason_ = ElasticReason::kCompression;
            give = std::max<uint64_t>(extra / 2, squeezed * kPageBytes / limits_.slot_bytes);
        } else if (s.seconds >= returned_at_ + kReturning) {
            const uint64_t low = limits_.free_floor - std::min(limits_.free_floor, kFreeGap);
            uint64_t bytes = wanted > available ? wanted - available : 0;
            if (s.memory.free < low) bytes = std::max(bytes, limits_.free_floor - s.memory.free);
            if (bytes) reason_ = ElasticReason::kReserve, give = bytes / limits_.slot_bytes + 1;
        }
        if (reason_ != ElasticReason::kNone) {
            if (s.seconds - trouble_at_ > 2 * kLongestPause) pause_ = kPause;
            if (extra) {
                grow_at_ = s.seconds + pause_;
                pause_ = std::min(2 * pause_, kLongestPause);
            } else {
                grow_at_ = std::max(grow_at_, s.seconds + kPause);
            }
            trouble_at_ = s.seconds;
            give = (give + limits_.step - 1) / limits_.step * limits_.step;
            give = std::max<uint64_t>(give, limits_.step);
            if (extra) returned_at_ = s.seconds;
            return give >= extra ? s.slots - extra : down(s.slots - static_cast<uint32_t>(give));
        }
        // A cache that is full and misses less than half a step a second would gain under 2% of the time.
        const uint64_t step = uint64_t{limits_.step} * limits_.slot_bytes;
        if (s.seconds < grow_at_ || s.slots >= limits_.most || !s.full || s.misses - before.misses < limits_.step / 2 ||
            available < wanted + step + kMargin || s.memory.free < limits_.free_floor + step) return s.slots;
        grow_at_ = s.seconds + kGrowEvery;
        return std::min(limits_.most, s.slots + limits_.step);
    }

    // Why the last call wanted fewer slots, or would have if there were any to give.
    ElasticReason reason() const { return reason_; }
    // A step up did not get its memory.
    void refused(double seconds) { grow_at_ = seconds + kPause; }

private:
    // Whole segments: the last one may have fewer slots than a step.
    uint32_t down(uint32_t slots) const { return limits_.least + (slots - limits_.least) / limits_.step * limits_.step; }

    ElasticLimits limits_;
    ElasticSample last_;
    ElasticReason reason_ = ElasticReason::kNone;
    bool started_ = false;
    double grow_at_ = 0, pause_ = kPause, trouble_at_ = -4 * kLongestPause, returned_at_ = -kReturning;
};

}  // namespace stbl::metal::engine
