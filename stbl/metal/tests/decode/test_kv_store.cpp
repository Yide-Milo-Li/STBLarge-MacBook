// Exercise the linked store against real, unlinked files. Only the test
// executable interposes the two vectored calls to force exact short counts.
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <vector>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/kv_store.h"

using stbl::models::qwen4_moe::metal::KvStore;
static_assert(!std::is_copy_constructible_v<KvStore> && !std::is_copy_assignable_v<KvStore>);

namespace {

using Io = ssize_t (*)(int, const iovec *, int, off_t);

struct Script {
    std::vector<int> steps;  // Positive limits the transfer, zero stalls it, negative sets errno.
    size_t calls = 0;
    int fd = -1;
    int flip_part = -1;

    ssize_t run(Io real, int file, const iovec *parts, int count, off_t offset) {
        if (!real || count > 3) std::abort();
        fd = file;
        const size_t step = calls++;
        if (step >= steps.size()) {
            const ssize_t n = real(file, parts, count, offset);
            if (flip_part >= 0 && flip_part < count && n > 0)
                static_cast<uint8_t *>(parts[flip_part].iov_base)[0] ^= 1;
            return n;
        }
        if (steps[step] <= 0) {
            errno = -steps[step];
            return errno ? -1 : 0;
        }
        size_t left = static_cast<size_t>(steps[step]);
        iovec limited[3];
        int used = 0;
        while (used < count && left) {
            const size_t n = std::min(left, parts[used].iov_len);
            limited[used] = {parts[used].iov_base, n};
            left -= n;
            ++used;
        }
        return real(file, limited, used, offset);
    }
};

thread_local Script reads, writes;

}  // namespace

extern "C" ssize_t preadv(int fd, const iovec *parts, int count, off_t offset) {
    static const Io real = reinterpret_cast<Io>(dlsym(RTLD_NEXT, "preadv"));
    return reads.run(real, fd, parts, count, offset);
}

extern "C" ssize_t pwritev(int fd, const iovec *parts, int count, off_t offset) {
    static const Io real = reinterpret_cast<Io>(dlsym(RTLD_NEXT, "pwritev"));
    return writes.run(real, fd, parts, count, offset);
}

namespace {

void check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
void refused(const char *why, F fn, int error = 0) {
    try {
        fn();
    } catch (const std::runtime_error &e) {
        const auto *sys = dynamic_cast<const std::system_error *>(&e);
        if (strstr(e.what(), why) && (!error || (sys && sys->code().value() == error))) return;
        throw;
    }
    throw std::runtime_error(std::string("expected failure: ") + why);
}

struct Scratch {
    std::string dir, other;

    Scratch() {
        const char *tmp = getenv("TMPDIR");
        dir = std::string(tmp ? tmp : "/tmp") + "/stbl-kv.XXXXXX";
        check(mkdtemp(dir.data()), "mkdtemp");
        other = dir + "/.stbl-kv-0";
        std::ofstream(other) << "keep";
    }

    void check_files() const {
        size_t count = 0;
        for (const auto &entry : std::filesystem::directory_iterator(dir)) {
            check(entry.path() == other, "spill file still has a name");
            ++count;
        }
        std::string contents;
        std::getline(std::ifstream(other), contents);
        check(count == 1 && contents == "keep", "unrelated file changed");
    }

    ~Scratch() {
        ::unlink(other.c_str());
        ::rmdir(dir.c_str());
    }
};

void round_trip(const Scratch &scratch, size_t row) {
    constexpr size_t groups = 67;
    const size_t block = 4 * row;
    std::vector<uint8_t> dense(groups * 2 * block), out(2 * block + 3, 0xee);
    std::mt19937 random(241);
    for (auto &b : dense) b = static_cast<uint8_t>(random());
    KvStore store(scratch.dir, groups, row);
    scratch.check_files();
    auto compare = [&](size_t i) {
        const auto *expected = dense.data() + 2 * block * i;
        auto *keys = out.data() + 1, *values = keys + block + 1;
        reads = {};
        allocations_left = 0;
        store.read(i, keys, values);
        allocations_left = -1;
        check(reads.calls == 1, "a complete group required more than one read");
        check(!memcmp(keys, expected, block) && !memcmp(values, expected + block, block), "BF16 bytes changed");
        check(out.front() == 0xee && out[block + 1] == 0xee && out.back() == 0xee, "output overrun");
    };
    for (size_t i = 0; i < groups; ++i) {
        const auto *keys = dense.data() + 2 * block * i;
        allocations_left = 0;
        store.append(keys, keys + block);
        allocations_left = -1;
        check(store.groups() == i + 1, "wrong published length");
        compare(random() % (i + 1));
    }
    for (size_t i = groups; i-- > 0;) compare(i);
    scratch.check_files();
}

void invalid(const Scratch &s) {
    refused("directory", [&] { KvStore store("", 1, 2); });
    refused("directory", [&] { KvStore store(s.dir + '\0' + "suffix", 1, 2); });
    refused("directory", [&] { KvStore store(s.dir + "/missing", 1, 2); }, ENOENT);
    refused("directory", [&] { KvStore store(s.other, 1, 2); }, ENOTDIR);
    // The third row makes a record of just over 2 GiB, too long for one transfer on macOS.
    for (size_t row : {size_t{0}, size_t{3}, size_t{1} << 28, SIZE_MAX - 1})
        refused("row size", [&] { KvStore store(s.dir, 1, row); });
    const uint64_t last = std::numeric_limits<off_t>::max() / (8 * 2 + sizeof(uint32_t));
    for (uint64_t capacity : {uint64_t{0}, last + 1, UINT64_MAX})
        refused("capacity", [&] { KvStore store(s.dir, capacity, 2); });

    // This size fits off_t but exceeds free space. Both open descriptors
    // must be released if the constructor fails after unlinking the file.
    const int a = ::open(s.dir.c_str(), O_RDONLY), b = ::dup(a);
    check(a >= 0 && b >= 0, "descriptor baseline");
    ::close(b);
    ::close(a);
    refused("space", [&] { KvStore store(s.dir, last, 2); }, ENOSPC);
    for (int fd : {a, b}) check(::fcntl(fd, F_GETFD) < 0 && errno == EBADF, "failed open leaked a descriptor");
    s.check_files();

    KvStore store(s.dir, 1, 2);
    uint16_t k[4]{}, v[4]{};
    refused("unpublished", [&] { store.read(0, k, v); });
    refused("append", [&] { store.append(nullptr, v); });
    refused("append", [&] { store.append(k, nullptr); });
    check(!store.groups(), "failed append published a group");
    store.append(k, v);
    refused("capacity", [&] { store.append(k, v); });
    refused("unpublished", [&] { store.read(1, k, v); });
    refused("unpublished", [&] { store.read(UINT64_MAX, k, v); });
    refused("read", [&] { store.read(0, nullptr, v); });
    refused("read", [&] { store.read(0, k, nullptr); });
    check(store.groups() == 1, "invalid access changed the published length");
}

void io_faults(const Scratch &s) {
    KvStore store(s.dir, 2, 8);
    uint8_t k[32], v[32], a[32], b[32];
    for (size_t i = 0; i < sizeof k; ++i) {
        k[i] = static_cast<uint8_t>(i);
        v[i] = static_cast<uint8_t>(~i);
    }
    auto compare = [&](uint64_t i) {
        store.read(i, a, b);
        check(!memcmp(a, k, sizeof k) && !memcmp(b, v, sizeof v), "short transfer lost bytes");
    };
    // Hit a row boundary exactly, cross the K/V boundary, then split the CRC.
    writes = {{-EINTR, 8, 25, -EINTR, 32, 1}};
    reads = {{1, -EINTR, 63, 2}};
    store.append(k, v);
    check(writes.calls == 7 && reads.calls == 5, "short write or verification not retried");
    reads = {{-EINTR, 32, 31, -EINTR, 3}};
    compare(0);
    check(reads.calls == 6, "short read not retried");

    for (int error : {ENOSPC, EDQUOT, EIO, 0}) {
        writes = {{35, -error}};
        refused("write", [&] { store.append(v, k); }, error);
        check(store.groups() == 1, "partially written group published");
        refused("unpublished", [&] { store.read(1, a, b); });
        compare(0);
    }
    writes = {};
    reads = {{2, -EIO}};
    refused("read", [&] { store.append(v, k); }, EIO);
    check(store.groups() == 1, "failed readback published the group");
    // Check both halves of publication: the payload must match the input
    // and the on-disk CRC must be the one a later read will expect.
    for (int part : {0, 1}) {
        reads = {};
        reads.flip_part = part;
        refused("CRC32C", [&] { store.append(v, k); });
        check(store.groups() == 1, "failed verification published the group");
    }
    reads = {};
    store.append(k, v);
    compare(1);
    reads = {{-EINTR, 5, -ETIMEDOUT}};
    refused("read", [&] { store.read(0, a, b); }, ETIMEDOUT);
    compare(0);
}

void integrity(const Scratch &s) {
    uint8_t k[8]{1, 2}, v[8]{3, 4}, a[8], b[8];
    uint8_t record[sizeof k + sizeof v + sizeof(uint32_t)];
    int fd;
    {
        KvStore store(s.dir, 2, 2);
        store.append(k, v);
        store.append(k, v);
        fd = writes.fd;
        struct stat st;
        check(!::fstat(fd, &st) && S_ISREG(st.st_mode) && !st.st_nlink && !(st.st_mode & 0077), "spill is not private");
        const int flags = ::fcntl(fd, F_GETFD);
        check(flags >= 0 && (flags & FD_CLOEXEC), "spill survives exec");
        check(st.st_size == 2 * sizeof record, "wrong spill length");
        check(::pread(fd, record, sizeof record, 0) == sizeof record, "read raw group");
        check(!memcmp(record, k, sizeof k) && !memcmp(record + sizeof k, v, sizeof v), "wrong physical K/V order");
        {
            KvStore peer(s.dir, 1, 2);
            peer.append(k, v);
            check(writes.fd != fd, "two layers share a file");
            check(::pwrite(writes.fd, record, sizeof record, 0) == sizeof record, "copy another layer's group");
            refused("CRC32C", [&] { peer.read(0, a, b); });
            store.read(0, a, b);
        }
        for (size_t i : {size_t{0}, sizeof k, sizeof record - 1}) {
            const uint8_t bad = record[i] ^ 1;
            check(::pwrite(fd, &bad, 1, static_cast<off_t>(i)) == 1, "flip bit");
            refused("CRC32C", [&] { store.read(0, a, b); });
            check(::pwrite(fd, record + i, 1, static_cast<off_t>(i)) == 1, "restore bit");
            store.read(0, a, b);
        }
        // Identical payloads rule out a checksum over just the K/V bytes.
        check(::pwrite(fd, record, sizeof record, sizeof record) == sizeof record, "copy wrong group");
        refused("CRC32C", [&] { store.read(1, a, b); });
        check(!::ftruncate(fd, 2 * sizeof record - 1), "truncate checksum");
        refused("truncated", [&] { store.read(1, a, b); });
        store.read(0, a, b);
        check(!::ftruncate(fd, sizeof k + 1), "truncate payload");
        refused("truncated", [&] { store.read(0, a, b); });
    }
    check(::fcntl(fd, F_GETFD) < 0 && errno == EBADF, "spill descriptor leaked");
    KvStore fresh(s.dir, 1, 2);
    check(!fresh.groups(), "reset retained a group");
    fresh.append(k, v);
    check(::pwrite(writes.fd, record, sizeof record, 0) == sizeof record, "copy stale generation");
    refused("CRC32C", [&] { fresh.read(0, a, b); });
}

}  // namespace

int main() {
    try {
        Scratch scratch;
        invalid(scratch);
        for (size_t row : {2u, 18u, 1024u, 3074u}) round_trip(scratch, row);
        io_faults(scratch);
        integrity(scratch);
        scratch.check_files();
        std::cout << "KV store: byte comparisons, fault handling and cleanup passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "KV store test failed: " << e.what() << '\n';
        return 1;
    }
}
