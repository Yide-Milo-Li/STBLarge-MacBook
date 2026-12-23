#pragma once

// Reads small rows of weight files for the decode: a token's embedding row and the n-gram rows
// of a position. A row is read as the 4 KiB blocks that hold it, so an uncached byte source
// (PosixFiles with F_NOCACHE) sees whole blocks. The reads run on the reader's own threads and
// do not queue behind the expert cache's slot loads.
//
// Thread safety: every method may be called from any thread.

#include <stdint.h>

#include <memory>
#include <string>

#include "metal/cache/expert_cache.h"

namespace stbl::metal::engine {

// `bytes` bytes of `file` from `offset`, into `dst`.
struct RowRead {
    uint32_t file = 0;
    uint64_t offset = 0;
    uint32_t bytes = 0;
    uint8_t *dst = nullptr;
};

enum class RowWait { kReady = 0, kFailed = 1, kTimedOut = 2 };

struct RowStats {
    uint64_t rows = 0;        // read, with or without success
    uint64_t failed = 0;
    uint64_t read_bytes = 0;  // of whole blocks
    uint64_t read_ns = 0;     // summed over reader threads
};

class RowReader {
public:
    static constexpr uint64_t kBlock = 4096;

    // `source` must outlive the reader. At least one thread.
    RowReader(stbl::metal::cache::ByteSource &source, unsigned threads);
    // Waits for the reads under way and drops the queued ones.
    ~RowReader();

    RowReader(const RowReader &) = delete;
    RowReader &operator=(const RowReader &) = delete;

    // Queues the rows and returns a ticket for wait(). Every dst must stay valid until wait()
    // has returned kReady or kFailed for the ticket, or the reader is destroyed. When it throws
    // (out of memory), none of the rows is queued.
    uint64_t submit(const RowRead *rows, size_t count);

    // Blocks until every row of the ticket has landed (kReady), one of them failed (kFailed, once
    // all of them have ended), or timeout_ms passed (below 0: no limit). A failure's message
    // names the stage ("read" or "short read"), the file and the row's offset. kReady and
    // kFailed end the ticket; if multiple threads wait on the same ticket concurrently, one
    // claims that result and the others receive kFailed ("unknown row ticket"). After kTimedOut
    // it can be waited for again.
    RowWait wait(uint64_t ticket, int64_t timeout_ms, std::string &error);

    // Gives a ticket up: its queued rows are dropped, the ones being read run to their end, whose
    // results nobody gets. kReady once none is left, and for a ticket that has already ended; the
    // ticket is then gone. kTimedOut while a read still runs after timeout_ms: its dst must stay
    // valid, and cancel() can be called again. Allocates nothing, so a destructor may call it.
    RowWait cancel(uint64_t ticket, int64_t timeout_ms);

    RowStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace stbl::metal::engine
