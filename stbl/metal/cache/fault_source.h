#pragma once

// A byte source that puts one fault into the reads of another, for the fault tests of the expert
// cache and of the streaming replay (docs/metal/moe-replay.md). It sits between the cache and the
// files, so the cache's own handling of a bad read is what runs. Nothing but a test arms it.
//
// A fault names a target: `bytes` bytes of one file from `offset`, the range of one slot. A load of
// the target begins with a read at `offset`; the first `count` loads after arm() are faulted, and
// every read of a faulted load that starts inside the range is treated by the fault's kind:
//   error  the read fails
//   short  the file seems to end `arg` bytes into the range
//   flip   the lowest bit of the byte `arg` bytes into the range is flipped after it was read
//   stall  the load's first read starts `arg` milliseconds late
// Reads outside the range, and loads after the first `count`, go to the inner source untouched.
//
// Thread safety: every method may be called from any thread.

#include <stdint.h>

#include <condition_variable>
#include <mutex>
#include <string>

#include "expert_cache.h"

namespace stbl::metal::cache {

enum class ReadFaultKind : uint32_t {
    kNone = 0,
    kError = 1,
    kShort = 2,
    kFlip = 3,
    kStall = 4,
};

const char *read_fault_name(ReadFaultKind kind);

struct ReadFault {
    ReadFaultKind kind = ReadFaultKind::kNone;
    uint32_t file = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t arg = 0;
    uint32_t count = 1;
};

class FaultSource final : public ByteSource {
public:
    // The source the reads go to. It must outlive this one. Until it is set every read fails.
    void attach(ByteSource &inner);
    // Replaces the armed fault and starts fired() at 0 again.
    void arm(const ReadFault &fault);
    void disarm();
    // The faulted loads that have begun. A stalled load counts before its delay.
    uint32_t fired() const;
    // Blocks until fired() is at least n or timeout_ms passed (below 0: no limit). False on a timeout.
    bool wait_fired(uint32_t n, int64_t timeout_ms) const;

    int64_t read_at(uint32_t file, uint64_t offset, uint8_t *dst, uint64_t bytes, std::string &error) override;
    std::string name(uint32_t file) const override;

private:
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    ByteSource *inner_ = nullptr;
    ReadFault fault_;
    uint32_t left_ = 0;      // loads still to fault
    uint32_t fired_ = 0;
    bool in_fault_ = false;  // the target's load under way is a faulted one
};

}  // namespace stbl::metal::cache
