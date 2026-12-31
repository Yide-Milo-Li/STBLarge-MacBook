// Compare the exact words visible to every query with a dense history. Write
// each candidate tile contiguously as the Metal projections do, then keep a
// random prefix. Rejected rows have different bytes when their positions recur.
#include <dlfcn.h>
#include <errno.h>
#include <sys/uio.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "models/qwen4_moe/metal/kv_cache.h"

using namespace stbl::models::qwen4_moe::metal;
using stbl::metal::engine::SessionState;

namespace {

using Io = ssize_t (*)(int, const iovec *, int, off_t);
int failing_read = -1, failing_write = -1;  // calls before one fails, negative for none

ssize_t transfer(Io real, int &left, int error, int fd, const iovec *parts, int count, off_t offset) {
    if (left >= 0 && left-- == 0) {
        errno = error;
        return -1;
    }
    return real(fd, parts, count, offset);
}

constexpr size_t row = 16;
constexpr size_t context = 521;
using Bytes = std::vector<uint8_t>;

void check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

template<class F>
void refused(F f) {
    try {
        f();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("invalid operation accepted");
}

struct Fixture {
    Bytes keys, values;
    KvCache cache;
    explicit Fixture(uint32_t hot, const std::string &dir, bool time_io = false)
        : keys(KvCache::rows(hot) * row), values(keys.size()),
          cache({hot, dir}, context, row, keys.data(), values.data(), time_io) {}

    SessionState image(size_t n) {
        SessionState file(1, 2);
        cache.session(file, n);
        return file;
    }
};

Bytes save(const SessionState &file, size_t n) {
    Bytes data(file.bytes(n));
    check(file.save(std::vector<int64_t>(n, 1), data.data(), data.size()) == data.size(), "short save");
    return data;
}

// Fill one row of the ring and of the dense reference with the same new bytes.
void write_row(Fixture &f, uint64_t physical, Bytes &k, Bytes &v, uint64_t position, std::mt19937 &rng) {
    for (size_t i = 0; i < row; ++i) {
        k[position * row + i] = f.keys[physical * row + i] = static_cast<uint8_t>(rng());
        v[position * row + i] = f.values[physical * row + i] = static_cast<uint8_t>(rng());
    }
}

void random_history(uint32_t hot, const std::string &dir) {
    Fixture f(hot, dir);
    KvGather gather;
    std::mt19937 rng(130 + hot);
    Bytes k(context * row), v(k.size()), staged_k(k.size()), staged_v(k.size());
    uint32_t n = 0;
    size_t wrapped = 0, rejected = 0;
    // Every row this query may attend to, through the map.
    const auto query = [&](uint32_t q) {
        const uint32_t entries = q / 128 + 1;
        std::vector<uint32_t> blocks(5 * entries), map(32 * entries, 0xffffffffu);
        for (uint32_t p = 0; p <= q; ++p) {
            const auto b = p / 128;
            blocks[5 * b] = b;
            blocks[5 * b + 1 + p % 128 / 32] |= 1u << (p % 32);
        }
        gather.map(f.cache, q, blocks.data(), entries, map.data());
        for (uint32_t p = 0; p <= q; ++p) {
            const bool cold = map[p / 4] & KvGather::kCold;
            const auto off = ((map[p / 4] & ~KvGather::kCold) + p % 4) * row;
            check(cold == (p / 4 < f.cache.cold()), "wrong tier");
            check(!std::memcmp((cold ? staged_k : f.keys).data() + off, k.data() + p * row, row), "wrong key");
            check(!std::memcmp((cold ? staged_v : f.values).data() + off, v.data() + p * row, row), "wrong value");
        }
    };
    const auto begin = [&](uint32_t first) {
        gather.begin(f.cache, first, context / 4, staged_k.data(), staged_v.data());
    };
    while (n < context) {
        // An MTP draft writes up to seven rows past the committed prefix, one
        // submission each, so its rows wrap one by one. Every row is dropped.
        if (rng() % 4 == 0) {
            const uint32_t end = std::min<uint32_t>(n + 1 + rng() % 7, context);
            for (uint32_t q = n; q < end; ++q) {
                check(f.cache.fits(q, 1), "draft row refused");
                write_row(f, f.cache.offset(q), k, v, q, rng);
                begin(q);
                query(q);
            }
        }
        const uint32_t width = std::min<uint32_t>(1 + rng() % 8, context - n);
        const auto start = f.cache.offset(n);
        check(f.cache.fits(n, 8), "forward refused");
        check((!n || !f.cache.fits(n - 1, 1)) && !f.cache.fits(4 * f.cache.cold() + hot + 12, 1), "ring overrun accepted");
        for (uint32_t i = 0; i < width; ++i) write_row(f, start + i, k, v, n + i, rng);
        begin(n);
        const auto reads = f.cache.reads();
        for (uint32_t q = n; q < n + width; ++q) query(q);
        check(gather.used() == f.cache.cold() && f.cache.reads() - reads == gather.used(), "duplicate reads in one tile");
        const uint32_t keep = rng() % (width + 1);
        f.cache.commit(n, keep);
        rejected += width - keep;
        n += keep;
        wrapped += f.cache.offset(n) < start;
        check(f.cache.cold() == (n > hot ? (n - hot) / 4 : 0), "committed cold length");
        if (n % 13 && n != context) continue;
        SessionState dense(1, 2);
        dense.add(k.data(), n * row);
        dense.add(v.data(), n * row);
        const auto expected = save(dense, n);
        check(save(f.image(n), n) == expected, "resident and tiered session bytes differ");
        f.cache.reset();
        std::fill(f.keys.begin(), f.keys.end(), 0);
        std::fill(f.values.begin(), f.values.end(), 0);
        std::vector<int64_t> history;
        f.image(n).load(expected.data(), expected.size(), n, 3, history);
        check(history.size() == n && save(f.image(n), n) == expected, "restore mismatch");
    }
    check(wrapped && rejected, "test did not wrap or reject");
    check(!f.cache.read_ns() && !f.cache.write_ns(), "timed untraced operations");
    refused([&] { f.cache.commit(n, 1); });
    f.cache.reset();
    check(!f.cache.cold(), "stale cold file after reset");
}

void sparse(const std::string &dir) {
    Fixture f(4, dir, true);
    for (uint32_t n = 0; n < 264; n += 8) f.cache.commit(n, 8);
    KvGather gather;
    std::array<uint8_t, 4 * row> k{}, v{};
    gather.begin(f.cache, 264, 1, k.data(), v.data());
    // The first selected block is not block zero. The closing block is empty.
    uint32_t blocks[] = {1, 0, 0, 15, 0, 2, 0, 0, 0, 0};
    uint32_t map[64] = {};
    gather.map(f.cache, 264, blocks, 2, map);
    check(map[16] == KvGather::kCold && gather.used() == 1, "empty closing block read an extra group");
    check(f.cache.read_ns() && f.cache.write_ns(), "missing store timings");
    blocks[1] = 15;
    refused([&] { gather.map(f.cache, 264, blocks, 2, map); });
    blocks[1] = 0;
    blocks[6] = 1u << 9;
    refused([&] { gather.map(f.cache, 264, blocks, 2, map); });
    blocks[6] = 0;
    blocks[5] = 1;
    refused([&] { gather.map(f.cache, 264, blocks, 2, map); });
}

void transactional_load(const std::string &dir) {
    Fixture f(4, dir, true);
    f.cache.commit(0, 8);
    const auto write_ns = f.cache.write_ns();
    const auto before = save(f.image(8), 8);
    std::vector<int64_t> history{2};
    auto candidate = f.image(8);
    uint8_t other = 43;
    candidate.add(&other, 1);
    candidate.add_pair(0, [](uint8_t *) {}, [](const uint8_t *) -> SessionState::Publish {
        throw std::runtime_error("the draft store ran out of space");
    });
    auto incoming = save(candidate, 8);
    incoming[32 + 8 * sizeof(int64_t)] ^= 1;
    const auto crc = stblcrc::crc32c(0, incoming.data(), incoming.size() - sizeof(uint32_t));
    std::memcpy(incoming.data() + incoming.size() - sizeof crc, &crc, sizeof crc);
    other = 42;
    refused([&] { candidate.load(incoming.data(), incoming.size(), 8, 3, history); });
    check(f.cache.write_ns() == write_ns && !f.cache.read_ns(), "failed restore or snapshot affected store timings");
    check(other == 42 && history == std::vector<int64_t>{2} && save(f.image(8), 8) == before,
          "failed restore replaced a live block");
    SessionState empty(1, 2);
    empty.add(nullptr, 0);
    empty.add(nullptr, 0);
    const auto cleared = save(empty, 0);
    f.image(0).load(cleared.data(), cleared.size(), 0, 3, history);
    check(history.empty() && !f.cache.cold() && save(f.image(0), 0) == cleared, "empty restore kept old groups");
}

void faults(const std::string &dir) {
    Fixture f(4, dir);
    std::mt19937 rng(77);
    Bytes k(24 * row), v(k.size());
    const auto forward = [&](uint32_t first) {
        for (uint32_t i = 0; i < 8; ++i) write_row(f, f.cache.offset(first) + i, k, v, first + i, rng);
    };
    forward(0);
    failing_write = 0;
    refused([&] { f.cache.commit(0, 8); });
    check(!f.cache.cold() && !f.cache.writes(), "failed write published a group");
    f.cache.commit(0, 8);
    // The second of two groups fails. The prefix must not advance, and a
    // retry must not write the first one again.
    forward(8);
    failing_write = 1;
    refused([&] { f.cache.commit(8, 8); });
    check(f.cache.cold() == 2 && f.cache.fits(8, 8), "failed commit moved the prefix");
    f.cache.commit(8, 8);
    check(f.cache.cold() == 3 && f.cache.writes() == 3, "retry repeated a group");

    KvGather gather;
    std::array<uint8_t, 8 * row> staged_k{}, staged_v{};
    uint32_t blocks[] = {0, 0xff, 0, 0, 0}, map[32] = {};
    gather.begin(f.cache, 16, 2, staged_k.data(), staged_v.data());
    failing_read = 1;
    refused([&] { gather.map(f.cache, 16, blocks, 1, map); });
    check(gather.used() == 1, "failed read claimed a staging group");
    // The same gather can continue. The lost group must be read again.
    gather.map(f.cache, 16, blocks, 1, map);
    check(gather.used() == 2 && !std::memcmp(staged_k.data(), k.data(), staged_k.size()) &&
              !std::memcmp(staged_v.data(), v.data(), staged_v.size()), "stale group after a failed read");
    blocks[1] = 0xfff;
    refused([&] { gather.map(f.cache, 16, blocks, 1, map); });  // a third group exceeds the bound
}

void prefill_reuse(const std::string &dir) {
    Fixture f(4, dir);
    std::mt19937 rng(482);
    Bytes k(context * row), v(k.size()), keys(12 * row), values(keys.size());
    KvGather gather;
    uint32_t n = 0;
    const auto advance = [&] {
        for (uint32_t i = 0; i != 8; ++i)
            write_row(f, f.cache.offset(n) + i, k, v, n + i, rng);
        f.cache.commit(n, 8);
        n += 8;
    };
    const auto begin = [&](bool reuse) { gather.begin(f.cache, n, 3, keys.data(), values.data(), reuse); };
    const auto read = [&](uint32_t group, uint32_t column = 0) {
        uint32_t blocks[] = {0, 15u << (4 * group), 0, 0, 0}, map[32]{};
        gather.map(f.cache, n + column, blocks, 1, map);
        check((map[group] & KvGather::kCold) != 0, "cold group mapped to ring");
        return (map[group] & ~KvGather::kCold) * row;
    };
    const auto verify = [&](uint32_t group, size_t at) {
        check(at <= keys.size() - 4 * row && !std::memcmp(keys.data() + at, k.data() + group * 4 * row, 4 * row) &&
              !std::memcmp(values.data() + at, v.data() + group * 4 * row, 4 * row), "staged group changed under a reader");
    };
    advance();
    advance();
    begin(false);
    for (uint32_t g = 0; g < 3; ++g) verify(g, read(g));
    advance();
    begin(true);
    const auto first = read(0);
    const auto second = read(3, 1);
    verify(4, read(4, 2));
    verify(0, first);
    verify(3, second);
    check(read(0, 3) == first && gather.used() == 3 && f.cache.reads() == 5, "wrong replacement or hit count");
    refused([&] { read(2, 4); });

    advance();
    begin(true);
    failing_read = 0;
    refused([&] { read(5); });
    check(!gather.used(), "failed replacement pinned a slot");
    verify(0, read(0));
    verify(5, read(5, 1));
    check(f.cache.reads() == 7, "failed replacement left a valid old tag");
    advance();
    begin(false);
    verify(0, read(0));
    check(f.cache.reads() == 8, "crossed the prefill span boundary");
    const auto image = save(f.image(n), n);
    advance();
    begin(true);
    verify(0, read(0));
    std::vector<int64_t> history;
    f.image(n - 8).load(image.data(), image.size(), n - 8, 3, history);
    n -= 8;
    advance();
    advance();
    begin(true);
    verify(0, read(0));
    check(f.cache.reads() == 9, "staging survived a new store generation");
}

void draft_reuse(const std::string &dir) {
    Fixture f(4, dir);
    f.cache.commit(0, 8);
    f.cache.commit(8, 7);
    const auto image = save(f.image(15), 15);
    KvGather gather;
    std::array<uint8_t, 8 * row> keys{}, values{};
    uint32_t blocks[] = {0, 0, 0, 0, 0}, map[32] = {};
    const auto query = [&](uint32_t pos) {
        gather.begin(f.cache, pos, 2, keys.data(), values.data());
        blocks[1] = (1u << (pos + 1)) - 1;
        gather.map(f.cache, pos, blocks, 1, map);
        check(gather.used() == 2 && map[0] == KvGather::kCold && map[1] == (KvGather::kCold | 4), "draft group map");
        if (pos >= 16) check(map[4] == 0, "draft extension kept the old hot address across wrap");
    };
    query(15);
    failing_read = 0;
    for (uint32_t pos = 16; pos < 22; ++pos) query(pos);
    check(f.cache.reads() == 2 && failing_read == 0, "read the anchor again");
    refused([&] { query(15); });  // a second draft must read its own anchor
    query(15);
    std::vector<int64_t> history;
    f.image(15).load(image.data(), image.size(), 15, 3, history);
    refused([&] { gather.map(f.cache, 15, blocks, 1, map); });
    query(16);
    check(f.cache.reads() == 6, "reused staging across a restore at the same prefix");

    // The main layers and MTP share one gather. Another cache at the same
    // position and prefix differs only in the generation of its store.
    Fixture other(4, dir);
    std::fill(other.keys.begin(), other.keys.end(), 0xee);
    std::fill(other.values.begin(), other.values.end(), 0xee);
    other.cache.commit(0, 8);
    other.cache.commit(8, 7);
    query(15);
    gather.begin(other.cache, 15, 2, keys.data(), values.data());
    blocks[1] = 0xffff;
    gather.map(other.cache, 15, blocks, 1, map);
    check(keys[0] == 0xee && other.cache.reads() == 2, "a cache used the staging of another one");
    query(16);
    const auto *k = image.data() + 32 + 15 * sizeof(int64_t);
    check(f.cache.reads() == 10 && !std::memcmp(keys.data(), k, keys.size()) &&
              !std::memcmp(values.data(), k + 15 * row, values.size()), "a draft kept the staging of another cache");
}

}  // namespace

extern "C" ssize_t preadv(int fd, const iovec *parts, int count, off_t offset) {
    static const Io real = reinterpret_cast<Io>(dlsym(RTLD_NEXT, "preadv"));
    return transfer(real, failing_read, EIO, fd, parts, count, offset);
}

extern "C" ssize_t pwritev(int fd, const iovec *parts, int count, off_t offset) {
    static const Io real = reinterpret_cast<Io>(dlsym(RTLD_NEXT, "pwritev"));
    return transfer(real, failing_write, ENOSPC, fd, parts, count, offset);
}

int main() try {
    const auto *tmp = std::getenv("TMPDIR");
    const std::string dir = tmp && *tmp ? tmp : "/tmp";
    for (const auto hot : {4, 8, 12, 32, 124, 128, 132}) random_history(hot, dir);
    sparse(dir);
    prefill_reuse(dir);
    draft_reuse(dir);
    faults(dir);
    transactional_load(dir);
    std::cout << "PASS tiered KV wrap, drafts, rollback, gather, faults, canonical bytes and atomic load\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
