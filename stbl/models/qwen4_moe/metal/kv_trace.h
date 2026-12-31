#pragma once

// Optional diagnostics. One decoder writes completed logical selections in submission order.
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <unistd.h>

#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <system_error>

namespace stbl::models::qwen4_moe::metal {

class KvTrace {
    static constexpr uint64_t limit = uint64_t{1} << 30;  // qsa_layout's maximum context
    const uint64_t begin_ = bound("STBL_METAL_KV_TRACE_BEGIN", 0);
    const uint64_t end_ = bound("STBL_METAL_KV_TRACE_END", limit);
    uint64_t queries_ = 0, events_ = 0, anchor_ = limit;
    uint64_t last_read_ = 0;
    bool sampled_ = false;
    int fd_ = -1;

    static uint64_t bound(const char *key, uint64_t fallback) {
        const char *s = std::getenv(key);
        if (!s) return fallback;
        const char *end = s + std::strlen(s);
        uint64_t value;
        const auto result = std::from_chars(s, end, value);
        if (result.ec != std::errc{} || result.ptr != end || value > limit)
            throw std::invalid_argument(std::string("invalid ") + key);
        return value;
    }

    static std::string label(const char *name) {
        if (!name || !*name || std::strspn(name, "abcdefghijklmnopqrstuvwxyz_") != std::strlen(name))
            throw std::invalid_argument("invalid KV trace label");
        return name;
    }

    // Without its trailer the reader refuses the file, so no lost record goes unnoticed.
    void abandon() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }

    void write_line(const std::string &line) {
        size_t offset = 0;
        while (offset < line.size()) {
            const auto n = ::write(fd_, line.data() + offset, line.size() - offset);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                const int error = n < 0 ? errno : EIO;
                abandon();
                throw std::system_error(error, std::generic_category(), "write KV trace");
            }
            offset += static_cast<size_t>(n);
        }
    }

public:
    explicit KvTrace(const std::string &path) {
        if (begin_ >= end_ || path.empty() || path.find('\0') != std::string::npos)
            throw std::invalid_argument("invalid KV trace range or path");
        const auto header = "[\"kv2\"," + std::to_string(begin_) + "," + std::to_string(end_) + "]\n";
        do {
            fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        } while (fd_ < 0 && errno == EINTR);
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "create exclusive KV trace");
        write_line(header);
    }

    KvTrace(const KvTrace &) = delete;
    KvTrace &operator=(const KvTrace &) = delete;

    // The reader requires a matching trailer even if the last complete line was a valid event.
    void finish() {
        if (fd_ < 0) return;
        write_line("[\"end\"," + std::to_string(queries_) + "," + std::to_string(events_) + "]\n");
        const int fd = fd_;
        fd_ = -1;
        if (::close(fd)) throw std::system_error(errno, std::generic_category(), "close KV trace");
    }

    ~KvTrace() {
        try {
            if (!std::uncaught_exceptions()) finish();
        } catch (...) {
            // Only an explicit finish() can report final I/O errors to the caller.
        }
        abandon();
    }

    // position includes the column offset. Never split a tile or an MTP anchor chain.
    void selection(const char *phase, uint32_t layer, uint64_t position, uint32_t column, uint32_t width,
                   const uint32_t *blocks, uint32_t entries) try {
        const auto kind = label(phase);
        if (column >= width || width > 8 || position < column || position >= limit ||
            position - column + width > limit || !blocks ||
            !entries || entries > position / 128 + 1)
            throw std::invalid_argument("invalid KV trace selection");
        if (kind != "mtp_extend") anchor_ = kind == "mtp" ? position : limit;
        const uint64_t base = kind == "mtp_extend" ? anchor_ : position - column;
        if (base == limit) throw std::invalid_argument("missing MTP trace anchor");
        if (base < begin_ || base >= end_) return;
        std::string line = "[\"q\",\"" + kind + "\"," + std::to_string(layer) + "," + std::to_string(position) +
                           "," + std::to_string(column) + "," + std::to_string(width) + ",[";
        for (size_t i = 0; i < size_t{entries} * 5; ++i) {
            if (i) line += ',';
            line += std::to_string(blocks[i]);
        }
        write_line(line + "]]\n");
        ++queries_;
    } catch (...) {
        abandon();
        throw;
    }

    // Main and draft share one expert cache. A speculative read may complete
    // between phases, outside both timing intervals. Count it only once.
    void experts(const char *phase, uint64_t position, uint64_t before, uint64_t after) {
        if (sampled_ && before > last_read_) event("experts", position, before - last_read_);
        event(phase, position, after - before);
        last_read_ = after;
        sampled_ = true;
    }

    // Keep all prefix changes even for a bounded trace so replay knows what was committed.
    void event(const char *name, uint64_t position, uint64_t count) try {
        const auto kind = label(name);
        if (kind == "reset" || kind == "load" || kind == "commit" || kind == "mtp_commit" || kind == "rollback")
            anchor_ = limit;
        write_line("[\"" + kind + "\"," + std::to_string(position) + "," + std::to_string(count) + "]\n");
        ++events_;
    } catch (...) {
        abandon();
        throw;
    }
};

}  // namespace stbl::models::qwen4_moe::metal
