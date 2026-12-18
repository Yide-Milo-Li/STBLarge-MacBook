#include "fault_source.h"

#include <algorithm>
#include <chrono>
#include <thread>

namespace stbl::metal::cache {

const char *read_fault_name(ReadFaultKind kind) {
    switch (kind) {
    case ReadFaultKind::kNone: return "none";
    case ReadFaultKind::kError: return "error";
    case ReadFaultKind::kShort: return "short";
    case ReadFaultKind::kFlip: return "flip";
    case ReadFaultKind::kStall: return "stall";
    }
    return "?";
}

void FaultSource::attach(ByteSource &inner) {
    std::lock_guard<std::mutex> lock(mu_);
    inner_ = &inner;
}

void FaultSource::arm(const ReadFault &fault) {
    std::lock_guard<std::mutex> lock(mu_);
    fault_ = fault;
    left_ = fault.kind == ReadFaultKind::kNone ? 0 : fault.count;
    fired_ = 0;
    in_fault_ = false;
}

void FaultSource::disarm() {
    arm(ReadFault{});
}

uint32_t FaultSource::fired() const {
    std::lock_guard<std::mutex> lock(mu_);
    return fired_;
}

bool FaultSource::wait_fired(uint32_t n, int64_t timeout_ms) const {
    std::unique_lock<std::mutex> lock(mu_);
    const auto reached = [&] { return fired_ >= n; };
    if (timeout_ms < 0) {
        cv_.wait(lock, reached);
        return true;
    }
    return cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), reached);
}

int64_t FaultSource::read_at(uint32_t file, uint64_t offset, uint8_t *dst, uint64_t bytes, std::string &error) {
    ByteSource *inner = nullptr;
    ReadFault fault;
    bool faulted = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        inner = inner_;
        fault = fault_;
        if (fault.kind != ReadFaultKind::kNone && file == fault.file && offset >= fault.offset &&
            offset - fault.offset < fault.bytes) {
            // A read at the range's first byte begins a load, and decides for the reads that follow it.
            if (offset == fault.offset) {
                in_fault_ = left_ > 0;
                if (in_fault_) {
                    --left_;
                    ++fired_;
                    cv_.notify_all();
                }
            }
            faulted = in_fault_;
        }
    }
    if (!inner) {
        error = "the fault source has no inner source";
        return -1;
    }
    if (!faulted) return inner->read_at(file, offset, dst, bytes, error);

    const uint64_t at = offset - fault.offset;  // of this read in the range
    switch (fault.kind) {
    case ReadFaultKind::kError:
        error = "injected read error";
        return -1;
    case ReadFaultKind::kShort:
        if (at >= fault.arg) return 0;
        return inner->read_at(file, offset, dst, std::min(bytes, fault.arg - at), error);
    case ReadFaultKind::kStall:
        if (at == 0) std::this_thread::sleep_for(std::chrono::milliseconds(fault.arg));
        return inner->read_at(file, offset, dst, bytes, error);
    case ReadFaultKind::kFlip: {
        const int64_t n = inner->read_at(file, offset, dst, bytes, error);
        if (n > 0 && fault.arg >= at && fault.arg - at < static_cast<uint64_t>(n)) dst[fault.arg - at] ^= 0x01;
        return n;
    }
    case ReadFaultKind::kNone:
        break;
    }
    return inner->read_at(file, offset, dst, bytes, error);
}

std::string FaultSource::name(uint32_t file) const {
    ByteSource *inner = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu_);
        inner = inner_;
    }
    return inner ? inner->name(file) : "file " + std::to_string(file);
}

}  // namespace stbl::metal::cache
