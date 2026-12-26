#include "models/qwen4_moe/metal/kv_store.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <random>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "core/crc32c.h"

namespace stbl::models::qwen4_moe::metal {
namespace {

struct File {
    explicit File(int descriptor) : fd(descriptor) {}
    File(const File &) = delete;
    File &operator=(const File &) = delete;
    ~File() {
        if (fd >= 0) ::close(fd);
    }
    int fd;
};

template <class F>
int retry_interrupted(F operation) {
    int result;
    do {
        result = operation();
    } while (result < 0 && errno == EINTR);
    return result;
}

void check_space(int fd, uint64_t bytes) {
    struct statvfs fs;
    if (retry_interrupted([&] { return ::fstatvfs(fd, &fs); }) < 0)
        throw std::system_error(errno, std::generic_category(), "KV store cannot check available space");
    const uint64_t unit = fs.f_frsize ? fs.f_frsize : fs.f_bsize;
    // This is a snapshot, not a reservation. Quotas and concurrent users can
    // still make a later write fail, even in the middle of a record.
    if (!unit || fs.f_bavail < 1 + (bytes - 1) / unit)
        throw std::system_error(ENOSPC, std::generic_category(), "KV store capacity exceeds available space");
}

// The two payloads stay contiguous on disk. Bind the trailing CRC32C to
// the expected identity so even a complete record copied from another
// position, layer or generation fails validation.
uint32_t seed(uint64_t generation, uint64_t group, size_t block_bytes) {
    const uint64_t identity[] = {generation, group, block_bytes};
    return stblcrc::crc32c(0, identity, sizeof identity);
}

uint32_t checksum(uint32_t crc, const void *keys, const void *values, size_t bytes) {
    crc = stblcrc::crc32c(crc, keys, bytes);
    return stblcrc::crc32c(crc, values, bytes);
}

void transfer(int fd, off_t offset, iovec *parts, int count, bool write) {
    while (count) {
        const ssize_t n = write ? ::pwritev(fd, parts, count, offset) : ::preadv(fd, parts, count, offset);
        if (n < 0) {
            const int error = errno;
            if (error == EINTR) continue;
            const std::string operation = write ? "KV store write" : "KV store read";
            throw std::system_error(error, std::generic_category(), operation + " at byte " + std::to_string(offset));
        }
        if (!n)
            throw std::runtime_error(std::string(write ? "KV store stalled write" : "KV store truncated") +
                                     " at byte " + std::to_string(offset));
        offset += n;
        // A short transfer can stop inside a row or even inside the CRC.
        size_t done = static_cast<size_t>(n);
        while (count && done >= parts->iov_len) {
            done -= parts->iov_len;
            ++parts;
            --count;
        }
        if (done) {
            parts->iov_base = static_cast<uint8_t *>(parts->iov_base) + done;
            parts->iov_len -= done;
        }
    }
}

void verify_write(int fd, off_t offset, size_t bytes, uint32_t crc, uint32_t expected, uint64_t group) {
    // One read for the 8 KiB QSA payload and its checksum. Larger shapes
    // use the same bounded scratch, independently of the context length.
    uint8_t scratch[8 * 1024];
    uint32_t stored;
    while (bytes) {
        const size_t n = std::min(bytes, sizeof scratch);
        iovec parts[] = {{scratch, n}, {&stored, sizeof stored}};
        transfer(fd, offset, parts, n == bytes ? 2 : 1, false);
        crc = stblcrc::crc32c(crc, scratch, n);
        offset += static_cast<off_t>(n);
        bytes -= n;
    }
    if (crc != expected || stored != expected)
        throw std::runtime_error("KV store write CRC32C mismatch for group " + std::to_string(group));
}

}  // namespace

KvStore::KvStore(const std::string &directory, uint64_t max_groups, size_t row_bytes) : max_groups_(max_groups) {
    if (directory.empty() || directory.find('\0') != std::string::npos)
        throw std::runtime_error("KV store needs a valid scratch directory");
    // Darwin rejects a vectored transfer whose lengths sum past 32 bits. Refuse
    // such a row here, not at the first eviction.
    constexpr size_t kMaxRow = (std::numeric_limits<int32_t>::max() - sizeof(uint32_t)) / 8;
    if (!row_bytes || row_bytes % sizeof(uint16_t) || row_bytes > kMaxRow)
        throw std::runtime_error("KV store invalid BF16 row size");
    block_bytes_ = 4 * row_bytes;
    record_bytes_ = 2 * block_bytes_ + sizeof(uint32_t);
    if (!max_groups || max_groups > std::numeric_limits<off_t>::max() / record_bytes_)
        throw std::runtime_error("KV store group capacity out of range");

    // Pin the directory across creation and unlink, including for relative paths.
    File dir{retry_interrupted([&] { return ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC); })};
    if (dir.fd < 0) throw std::system_error(errno, std::generic_category(), "KV store cannot open scratch directory");
    std::random_device random;
    File file{-1};
    std::string name;
    do {
        name = ".stbl-kv-" + std::to_string((uint64_t{random()} << 32) | random());
        file.fd = retry_interrupted([&] {
            return ::openat(dir.fd, name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        });
    } while (file.fd < 0 && errno == EEXIST);
    if (file.fd < 0) throw std::system_error(errno, std::generic_category(), "KV store cannot create private spill file");
    if (retry_interrupted([&] { return ::unlinkat(dir.fd, name.c_str(), 0); }) < 0)
        throw std::system_error(errno, std::generic_category(), "KV store cannot unlink private spill file");
#if defined(__APPLE__)
    // A cached spill would compete with the hot window, and read-ahead is wasted
    // on sparse groups. The trailing CRC leaves most records off a page boundary,
    // so the kernel may still pass them through its cache.
    if (retry_interrupted([&] { return ::fcntl(file.fd, F_NOCACHE, 1); }) < 0 ||
        retry_interrupted([&] { return ::fcntl(file.fd, F_RDAHEAD, 0); }) < 0)
        throw std::system_error(errno, std::generic_category(), "KV store cannot turn off file caching");
#endif
    check_space(file.fd, max_groups * record_bytes_);
    // The OS can reuse both a descriptor and an unlinked file's name.
    static std::atomic<uint64_t> next_generation{1};
    generation_ = next_generation.fetch_add(1, std::memory_order_relaxed);
    fd_ = std::exchange(file.fd, -1);
}

KvStore::~KvStore() { ::close(fd_); }

void KvStore::append(const void *keys, const void *values) {
    if (!keys || !values) throw std::runtime_error("KV store append needs keys and values");
    if (groups_ == max_groups_) throw std::runtime_error("KV store group capacity exhausted");
    const off_t offset = static_cast<off_t>(groups_ * record_bytes_);
    const uint32_t start = seed(generation_, groups_, block_bytes_);
    uint32_t crc = checksum(start, keys, values, block_bytes_);
    iovec parts[] = {{const_cast<void *>(keys), block_bytes_}, {const_cast<void *>(values), block_bytes_}, {&crc, sizeof crc}};
    transfer(fd_, offset, parts, 3, true);
    verify_write(fd_, offset, 2 * block_bytes_, start, crc, groups_);
    ++groups_;
}

void KvStore::read(uint64_t group, void *keys, void *values) const {
    if (group >= groups_) throw std::runtime_error("KV store unpublished group " + std::to_string(group));
    if (!keys || !values) throw std::runtime_error("KV store read needs keys and values");
    uint32_t crc;
    iovec parts[] = {{keys, block_bytes_}, {values, block_bytes_}, {&crc, sizeof crc}};
    transfer(fd_, static_cast<off_t>(group * record_bytes_), parts, 3, false);
    if (checksum(seed(generation_, group, block_bytes_), keys, values, block_bytes_) != crc)
        throw std::runtime_error("KV store CRC32C mismatch for group " + std::to_string(group));
}

}  // namespace stbl::models::qwen4_moe::metal
