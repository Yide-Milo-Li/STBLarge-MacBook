#include "metal/engine/row_reader.h"

#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace stbl::metal::engine {

namespace {

struct Ticket {
    size_t left = 0;  // rows not ended yet
    bool failed = false;
    std::string error;  // of the first row that failed
};

struct Job {
    uint64_t ticket = 0;
    RowRead row;
};

}  // namespace

struct RowReader::Impl {
    stbl::metal::cache::ByteSource &source;
    mutable std::mutex mu;
    std::condition_variable work, done;
    std::deque<Job> queue;
    std::map<uint64_t, std::shared_ptr<Ticket>> tickets;
    std::vector<std::thread> threads;
    uint64_t next_ticket = 1;
    RowStats stats;
    bool stop = false;

    explicit Impl(stbl::metal::cache::ByteSource &s) : source(s) {}

    // Reads the blocks that hold the row and copies the row out. False with a message.
    bool read(const RowRead &row, std::vector<uint8_t> &block, uint64_t &read_bytes, std::string &error) {
        if (row.bytes == 0) {
            read_bytes = 0;
            return true;
        }
        if (!row.dst) {
            error = "null destination for the row of " + source.name(row.file) + " at offset " + std::to_string(row.offset);
            return false;
        }
        // Keep offset + bytes + (kBlock - 1) within uint64_t so block rounding cannot wrap.
        if (row.offset > (UINT64_MAX & ~(kBlock - 1)) - row.bytes) {
            error = "offset overflow reading " + source.name(row.file) + " for the row at offset " + std::to_string(row.offset);
            return false;
        }
        const uint64_t first = row.offset & ~(kBlock - 1);
        const uint64_t need = (row.offset - first) + row.bytes;       // bytes of the span the row needs
        const uint64_t span = (need + kBlock - 1) & ~(kBlock - 1);    // whole blocks
        if (block.size() < span + kBlock) block.resize(span + kBlock);
        // A block-aligned address inside the vector, for a source that reads without a buffer cache.
        uint8_t *buffer = block.data() + (kBlock - reinterpret_cast<uintptr_t>(block.data()) % kBlock) % kBlock;
        uint64_t got = 0;
        while (got < need) {
            std::string why;
            const int64_t n = source.read_at(row.file, first + got, buffer + got, span - got, why);
            if (n < 0) {
                error = "read of " + source.name(row.file) + " failed for the row at offset " + std::to_string(row.offset) + ": " + why;
                return false;
            }
            if (n == 0) {
                error = "short read of " + source.name(row.file) + " for the row at offset " + std::to_string(row.offset) + ": the file ends " +
                        std::to_string(got) + " bytes into the block at " + std::to_string(first);
                return false;
            }
            got += static_cast<uint64_t>(n);
        }
        read_bytes = got;
        memcpy(row.dst, buffer + (row.offset - first), row.bytes);
        return true;
    }

    void run() {
        std::vector<uint8_t> block;
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mu);
                work.wait(lock, [&] { return stop || !queue.empty(); });
                if (stop) return;
                job = queue.front();
                queue.pop_front();
            }
            std::string error;
            uint64_t bytes = 0;
            const auto start = std::chrono::steady_clock::now();
            const bool ok = read(job.row, block, bytes, error);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            std::lock_guard<std::mutex> lock(mu);
            ++stats.rows, stats.failed += !ok, stats.read_bytes += bytes, stats.read_ns += static_cast<uint64_t>(ns);
            const auto it = tickets.find(job.ticket);
            if (it == tickets.end()) continue;
            Ticket &t = *it->second;
            if (!ok && !t.failed) t.failed = true, t.error = error;
            if (--t.left == 0) done.notify_all();
        }
    }
};

RowReader::RowReader(stbl::metal::cache::ByteSource &source, unsigned threads) : impl_(std::make_unique<Impl>(source)) {
    for (unsigned i = 0; i < (threads ? threads : 1); ++i) impl_->threads.emplace_back([this] { impl_->run(); });
}

RowReader::~RowReader() {
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->stop = true;
    }
    impl_->work.notify_all();
    for (auto &t : impl_->threads) t.join();
}

uint64_t RowReader::submit(const RowRead *rows, size_t count) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto &queue = impl_->queue;
    const size_t queued = queue.size();
    const uint64_t ticket = impl_->next_ticket++;
    auto entry = std::make_shared<Ticket>();
    entry->left = count;
    impl_->tickets.emplace(ticket, std::move(entry));
    try {
        for (size_t i = 0; i < count; ++i) queue.push_back({ticket, rows[i]});
    } catch (...) {
        // Without a ticket the caller can neither wait for these rows nor cancel them, so one left
        // behind would write into a dst that is already reused. The lock is held since `queued`
        // was read: no thread has taken a row, and this batch is exactly the queue's tail.
        queue.resize(queued);
        impl_->tickets.erase(ticket);
        throw;
    }
    impl_->work.notify_all();
    return ticket;
}

RowWait RowReader::wait(uint64_t ticket, int64_t timeout_ms, std::string &error) {
    std::unique_lock<std::mutex> lock(impl_->mu);
    auto it = impl_->tickets.find(ticket);
    if (it == impl_->tickets.end()) {
        error = "unknown row ticket " + std::to_string(ticket);
        return RowWait::kFailed;
    }
    // Pin the Ticket via shared_ptr so another concurrent waiter erasing the map entry cannot
    // invalidate the wait predicate.
    const std::shared_ptr<Ticket> t = it->second;
    const auto ended = [&] { return t->left == 0; };
    if (timeout_ms < 0) {
        impl_->done.wait(lock, ended);
    } else if (!impl_->done.wait_for(lock, std::chrono::milliseconds(timeout_ms), ended)) {
        return RowWait::kTimedOut;
    }
    it = impl_->tickets.find(ticket);
    if (it == impl_->tickets.end()) {
        error = "unknown row ticket " + std::to_string(ticket);
        return RowWait::kFailed;
    }
    const bool failed = t->failed;
    // cancel() leaves no message, since it must not allocate.
    if (failed) error = t->error.empty() ? "the row ticket was cancelled" : t->error;
    impl_->tickets.erase(it);
    return failed ? RowWait::kFailed : RowWait::kReady;
}

RowWait RowReader::cancel(uint64_t ticket, int64_t timeout_ms) {
    std::unique_lock<std::mutex> lock(impl_->mu);
    const auto it = impl_->tickets.find(ticket);
    if (it == impl_->tickets.end()) return RowWait::kReady;
    const std::shared_ptr<Ticket> t = it->second;
    auto &queue = impl_->queue;
    const auto kept = std::remove_if(queue.begin(), queue.end(), [&](const Job &job) { return job.ticket == ticket; });
    if (kept != queue.end()) t->failed = true;
    t->left -= static_cast<size_t>(queue.end() - kept);
    queue.erase(kept, queue.end());
    const auto ended = [&] { return t->left == 0; };
    if (ended()) impl_->done.notify_all();
    if (timeout_ms < 0) impl_->done.wait(lock, ended);
    else if (!impl_->done.wait_for(lock, std::chrono::milliseconds(timeout_ms), ended)) return RowWait::kTimedOut;
    impl_->tickets.erase(ticket);
    return RowWait::kReady;
}

RowStats RowReader::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->stats;
}

}  // namespace stbl::metal::engine
