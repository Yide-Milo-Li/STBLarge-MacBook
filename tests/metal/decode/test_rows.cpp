// The row reader and the token rows of a position.
//
//   test_rows [--ckpt DIR --ids FILE [--positions N] [--any-shape]]
//
// Without --ckpt: rows of temporary files against their bytes, several tickets at once, a row
// past the end of a file, an injected read error, short read and stall, and a submit that runs
// out of memory. With it: the embedding row and the sixteen n-gram rows of the first N token IDs
// in FILE and of random histories with segment starts, against the checkpoint's mapped bytes and
// against the rows the host decode reads.

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <new>
#include <stdexcept>
#include <thread>

#include "metal/cache/fault_source.h"
#include "metal/cache/posix_files.h"
#include "metal/engine/row_reader.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"
#include "models/qwen4_moe/metal/token_rows.h"
#include "safetensors.h"

using namespace stbl::metal::engine;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace ref = stbl::models::qwen4_moe::metal::reference;

namespace {

// Allocations this thread may still make before one fails; below 0: no limit. Per thread, so that
// the reader's own threads never see the injected failure.
thread_local int64_t allocations_left = -1;

}  // namespace

// Not inlined: GCC would see malloc() beside operator delete and warn of a mismatched pair.
__attribute__((noinline)) void *operator new(size_t bytes) {
    if (allocations_left == 0) throw std::bad_alloc();
    if (allocations_left > 0) --allocations_left;
    if (void *p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void operator delete(void *p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void *p, size_t) noexcept { std::free(p); }

namespace {

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

std::vector<uint8_t> write_file(const std::string &path, size_t bytes, uint64_t seed) {
    std::vector<uint8_t> data(bytes);
    for (size_t i = 0; i < bytes; ++i) data[i] = static_cast<uint8_t>(mix(seed + i));
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(bytes));
    check(out.good(), "cannot write " + path);
    return data;
}

bool has(const std::string &text, const std::string &part) { return text.find(part) != std::string::npos; }

void reader_cases(bool uncached) {
    char pattern[] = "/tmp/stbl_rows.XXXXXX";
    check(mkdtemp(pattern) != nullptr, "mkdtemp");
    const std::string dir = pattern;
    const std::vector<std::vector<uint8_t>> data = {write_file(dir + "/a.bin", 3 * 4096 + 100, 1), write_file(dir + "/b.bin", 5000, 2)};
    cache::PosixFiles files;
    std::string error;
    check(files.open({dir + "/a.bin", dir + "/b.bin"}, uncached, error), error);
    cache::FaultSource faults;
    faults.attach(files);
    RowReader reader(faults, 4);

    const auto fetch = [&](const std::vector<RowRead> &want, std::vector<std::vector<uint8_t>> &out) {
        std::vector<RowRead> rows = want;
        out.assign(rows.size(), {});
        for (size_t i = 0; i < rows.size(); ++i) {
            out[i].assign(rows[i].bytes + 2, 0xee);  // a guard byte on either side
            rows[i].dst = out[i].data() + 1;
        }
        return reader.submit(rows.data(), rows.size());
    };
    const auto same = [&](const std::vector<RowRead> &want, const std::vector<std::vector<uint8_t>> &got) {
        for (size_t i = 0; i < want.size(); ++i) {
            const auto &file = data[want[i].file];
            if (memcmp(got[i].data() + 1, file.data() + want[i].offset, want[i].bytes) != 0) return false;
            if (got[i].front() != 0xee || got[i].back() != 0xee) return false;
        }
        return true;
    };

    // Inside a block, across two, a whole block, the file's partial last block, its last bytes.
    const std::vector<RowRead> plain = {{0, 0, 256, nullptr},    {0, 4000, 300, nullptr}, {0, 8192, 4096, nullptr},
                                        {0, 12288, 100, nullptr}, {1, 4990, 10, nullptr},  {0, 5, 1, nullptr},
                                        {0, 4095, 4098, nullptr}};
    std::vector<std::vector<uint8_t>> got;
    check(reader.wait(fetch(plain, got), -1, error) == RowWait::kReady && same(plain, got), "plain rows: " + error);
    check(reader.stats().rows == plain.size() && reader.stats().failed == 0 && reader.stats().read_bytes >= 4096 * plain.size() - 4096 * 2, "row counts");

    // Many tickets at once, waited for in the reverse order.
    std::vector<std::vector<RowRead>> wants(40);
    std::vector<std::vector<std::vector<uint8_t>>> gots(40);
    std::vector<uint64_t> tickets;
    for (size_t t = 0; t < wants.size(); ++t) {
        for (int i = 0; i < 17; ++i) {
            const uint64_t r = mix(t * 100 + i);
            const uint32_t file = r % 2, bytes = 1 + (r >> 8) % 600;
            wants[t].push_back({file, (r >> 20) % (data[file].size() - bytes), bytes, nullptr});
        }
        tickets.push_back(fetch(wants[t], gots[t]));
    }
    for (size_t t = wants.size(); t-- > 0;) {
        check(reader.wait(tickets[t], -1, error) == RowWait::kReady && same(wants[t], gots[t]), "concurrent tickets: " + error);
    }
    check(reader.wait(tickets[0], 0, error) == RowWait::kFailed && has(error, "unknown row ticket"), "a ticket ended twice");

    // A row past the end of the file, beside one that is fine.
    const std::vector<RowRead> past = {{1, 4999, 2, nullptr}, {0, 100, 50, nullptr}};
    check(reader.wait(fetch(past, got), -1, error) == RowWait::kFailed && has(error, "short read") && has(error, "b.bin") &&
              has(error, "offset 4999"), "row past the end: " + error);
    check(!memcmp(got[1].data() + 1, data[0].data() + 100, 50), "the row beside a failed one did not land");

    // An injected error and an injected short read name the file and the row; the next read is fine.
    const std::vector<RowRead> one = {{0, 4100, 64, nullptr}}, two = {{0, 8200, 64, nullptr}};
    faults.arm({cache::ReadFaultKind::kError, 0, 4096, 4096, 0, 1});
    check(reader.wait(fetch(one, got), -1, error) == RowWait::kFailed && has(error, "read of a.bin failed") && has(error, "offset 4100") &&
              faults.fired() == 1, "injected error: " + error);
    check(reader.wait(fetch(one, got), -1, error) == RowWait::kReady && same(one, got), "read after an injected error");
    faults.arm({cache::ReadFaultKind::kShort, 0, 8192, 4096, 10, 1});
    check(reader.wait(fetch(two, got), -1, error) == RowWait::kFailed && has(error, "short read of a.bin") && has(error, "offset 8200"),
          "injected short read: " + error);
    check(reader.wait(fetch(two, got), -1, error) == RowWait::kReady && same(two, got), "read after an injected short read");

    // A stalled read: the wait times out, and the ticket is still there afterwards.
    faults.arm({cache::ReadFaultKind::kStall, 0, 0, 4096, 300, 1});
    const std::vector<RowRead> slow = {{0, 16, 32, nullptr}};
    const uint64_t ticket = fetch(slow, got);
    check(reader.wait(ticket, 20, error) == RowWait::kTimedOut, "a stalled row did not time out");
    check(reader.wait(ticket, -1, error) == RowWait::kReady && same(slow, got), "a stalled row did not land");
    check(reader.stats().failed == 3, "failed row count");

    // A cancelled ticket: the row being read ends and lands, the queued ones are dropped.
    {
        RowReader single(faults, 1);
        faults.arm({cache::ReadFaultKind::kStall, 0, 0, 4096, 300, 1});
        std::vector<std::vector<uint8_t>> out(3, std::vector<uint8_t>(32, 0xee));
        std::vector<RowRead> rows = {{0, 16, 32, out[0].data()}, {0, 4100, 32, out[1].data()}, {1, 64, 32, out[2].data()}};
        const uint64_t late = single.submit(rows.data(), rows.size());
        check(faults.wait_fired(1, 5000), "the stalled row did not start");
        check(single.cancel(late, 0) == RowWait::kTimedOut, "a row under way ended with its ticket");
        check(single.cancel(late, -1) == RowWait::kReady && !memcmp(out[0].data(), data[0].data() + 16, 32), "the row under way did not land");
        check(single.stats().rows == 1 && out[1] == std::vector<uint8_t>(32, 0xee) && out[2] == out[1], "a cancelled row was read");
        check(single.wait(late, 0, error) == RowWait::kFailed && has(error, "unknown row ticket"), "a cancelled ticket was left");
        check(single.cancel(late, 0) == RowWait::kReady, "an ended ticket cannot be cancelled");
        check(single.wait(single.submit(&rows[1], 1), -1, error) == RowWait::kReady && !memcmp(out[1].data(), data[0].data() + 4100, 32),
              "a row after a cancelled ticket: " + error);
    }

    // Regression: a submit that runs out of memory at any of its allocations queues none of its rows
    // and leaves the other tickets alone. One thread reads in order, so a row left behind would have
    // been read, and counted, by the time a later ticket ends.
    {
        RowReader single(faults, 1);
        // Keeps the thread busy, so that `kept` still has queued rows when the submits fail.
        faults.arm({cache::ReadFaultKind::kStall, 0, 0, 4096, 300, 1});
        const std::vector<RowRead> before = {{0, 16, 32, nullptr}, {0, 4100, 64, nullptr}, {1, 64, 32, nullptr}};
        std::vector<std::vector<uint8_t>> before_got;
        std::vector<RowRead> rows = before;
        for (const RowRead &row : before) before_got.emplace_back(row.bytes + 2, 0xee);
        for (size_t i = 0; i < rows.size(); ++i) rows[i].dst = before_got[i].data() + 1;
        const uint64_t kept = single.submit(rows.data(), rows.size());
        check(faults.wait_fired(1, 5000), "the stalled row did not start");

        // Fail the first allocation, then the second, and so on until one submit gets through. The
        // batch is large enough for the queue itself to allocate several times.
        std::vector<uint8_t> landed(1000, 0xee);
        std::vector<RowRead> batch(landed.size());
        for (size_t i = 0; i < batch.size(); ++i) batch[i] = {0, 4096 + i, 1, landed.data() + i};
        size_t failures = 0;
        uint64_t after = 0;
        while (!after) {
            allocations_left = static_cast<int64_t>(failures);
            try {
                after = single.submit(batch.data(), batch.size());
            } catch (const std::bad_alloc &) {
                ++failures;
            }
            allocations_left = -1;
        }
        check(failures > 4, "no submit failed between two rows");

        check(single.wait(kept, -1, error) == RowWait::kReady && same(before, before_got), "a ticket queued before a failed submit: " + error);
        check(single.wait(after, -1, error) == RowWait::kReady && !memcmp(landed.data(), data[0].data() + 4096, landed.size()),
              "a ticket queued after a failed submit: " + error);
        check(single.stats().rows == before.size() + batch.size(), "a failed submit left rows queued");
        for (uint64_t t = kept + 1; t < after; ++t)
            check(single.wait(t, 0, error) == RowWait::kFailed && has(error, "unknown row ticket"), "a failed submit left its ticket");
    }

    // Two rows of a ticket that both fail: the ticket reports the first. One thread reads them in order.
    {
        RowReader single(faults, 1);
        std::vector<RowRead> both = {{1, 5005, 4, nullptr}, {1, 5010, 4, nullptr}};
        uint8_t sink[8];
        both[0].dst = sink, both[1].dst = sink + 4;
        check(single.wait(single.submit(both.data(), both.size()), -1, error) == RowWait::kFailed && has(error, "offset 5005"),
              "the first of two failed rows: " + error);
        check(single.stats().failed == 2, "two failed rows");
    }

    // Regression: two threads waiting on the same ticket concurrently must not hit a UAF; one
    // claims completion and the other reports the ticket as unknown.
    {
        faults.arm({cache::ReadFaultKind::kStall, 0, 0, 4096, 80, 1});
        const std::vector<RowRead> shared = {{0, 32, 48, nullptr}};
        const uint64_t ticket = fetch(shared, got);
        std::atomic<int> ready_count{0}, unknown_count{0}, started{0};
        std::string errs[2];
        RowWait results[2];
        auto waiter = [&](int idx) {
            ++started;
            results[idx] = reader.wait(ticket, -1, errs[idx]);
            if (results[idx] == RowWait::kReady) ++ready_count;
            else if (results[idx] == RowWait::kFailed && has(errs[idx], "unknown row ticket")) ++unknown_count;
        };
        std::thread t0(waiter, 0), t1(waiter, 1);
        t0.join(), t1.join();
        check(started == 2 && ready_count == 1 && unknown_count == 1 && same(shared, got),
              "concurrent wait on one ticket: " + errs[0] + " | " + errs[1]);
    }

    // Edge cases: zero-byte row with null dst succeeds, while null dst or wrapping offset fails.
    {
        const RowRead empty{0, 0, 0, nullptr};
        check(reader.wait(reader.submit(&empty, 1), -1, error) == RowWait::kReady, "zero-byte row: " + error);
        uint8_t sink[32] = {};
        const RowRead wrap{0, UINT64_MAX - 16, 32, sink};
        check(reader.wait(reader.submit(&wrap, 1), -1, error) == RowWait::kFailed && has(error, "overflow"),
              "wrapping offset: " + error);
        const RowRead null_dst{0, 0, 16, nullptr};
        check(reader.wait(reader.submit(&null_dst, 1), -1, error) == RowWait::kFailed && has(error, "null destination"),
              "null destination: " + error);
    }

    files.close();
    for (const char *name : {"/a.bin", "/b.bin"}) unlink((dir + name).c_str());
    rmdir(dir.c_str());
    std::cout << "PASS row reader" << (uncached ? ", uncached" : "") << "\n";
}

struct Rows : ref::StageSink {
    std::map<int64_t, std::vector<uint16_t>> e;
    std::map<int64_t, std::vector<int32_t>> index;
    void stage(int64_t pos, int, const char *name, ref::StageType, const void *data, size_t count) override {
        if (!strcmp(name, "ple_e")) e[pos].assign(static_cast<const uint16_t *>(data), static_cast<const uint16_t *>(data) + count);
        if (!strcmp(name, "ple_rows")) index[pos].assign(static_cast<const int32_t *>(data), static_cast<const int32_t *>(data) + count);
    }
};

void checkpoint_rows(const std::string &dir, const std::string &ids_path, size_t positions, bool any_shape) {
    std::string why;
    stbl::metal::compute::ComputeError err;
    CkptMeta meta;
    check(meta.open(dir, why), "config: " + why);
    ModelShape s;
    check(any_shape ? config_shape(meta, s, err) : model_shape(meta, s, err), err.format());
    StDir files;
    check(files.open(dir, why), why);
    const std::string root = "model.language_model.", table = root + "layers." + std::to_string(s.ple_layer) + ".ple.ple_embedding.";
    const auto range = [&](const std::string &name) {
        const StTensor *t = files.tensor(name);
        check(t != nullptr, "missing " + name);
        return stbl::metal::weights::ByteRange{static_cast<uint32_t>(t->shard), t->offset, t->nbytes};
    };
    if (any_shape) s.ngram_rows = static_cast<uint32_t>(files.tensor(table + "ngram_embedding.shard_0.weight")->dims[1]);
    auto source = ref::open_checkpoint(dir, why);
    check(source != nullptr, why);
    TokenRowSources src;
    src.embedding = range(root + "embed_tokens.weight");
    for (uint32_t i = 0; i < s.ngram_parts; ++i) src.ngrams.push_back(range(table + "ngram_embedding.shard_" + std::to_string(i) + ".weight"));
    src.hash.mult = source->integers(table + "layer_multipliers", 3, why);
    src.hash.off = source->integers(table + "ngram_heads_offsets", 16, why);
    src.hash.vsz = source->integers(table + "ngram_heads_vocab_sizes", 16, why);
    src.hash.eos = s.eos;
    check(src.hash.mult && src.hash.off && src.hash.vsz, why);

    std::vector<int64_t> ids;
    {
        std::ifstream in(ids_path);
        for (int64_t id; in >> id;) ids.push_back(id);
    }
    check(positions > 0 && ids.size() >= positions, "not enough token IDs in " + ids_path);

    cache::PosixFiles bytes;
    check(bytes.open(files.paths, true, why), why);
    RowReader reader(bytes, 8);
    const size_t d = s.hidden, part = d / kNgramRows;
    const uint16_t *embed = source->words(root + "embed_tokens.weight", size_t{s.vocab} * d, why);
    check(embed != nullptr, why);
    std::vector<const uint16_t *> shards;
    for (uint32_t i = 0; i < s.ngram_parts; ++i) {
        shards.push_back(source->words(table + "ngram_embedding.shard_" + std::to_string(i) + ".weight", size_t{s.ngram_rows} * part, why));
        check(shards.back() != nullptr, why);
    }
    std::vector<uint16_t> e(d), ngram(d);
    RowRead reads[kTokenRows];
    int64_t rows[kNgramRows];
    std::vector<double> ticket_us;
    const auto fetch = [&](const int64_t *history, int64_t pos) {
        std::fill(e.begin(), e.end(), 0xeeee), std::fill(ngram.begin(), ngram.end(), 0xeeee);
        check(plan_token_rows(s, src, history, pos, e.data(), ngram.data(), reads, rows, why), why);
        const auto start = std::chrono::steady_clock::now();
        check(reader.wait(reader.submit(reads, kTokenRows), 30000, why) == RowWait::kReady, why);
        ticket_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
        check(!memcmp(e.data(), embed + static_cast<size_t>(history[pos]) * d, d * 2), "embedding row at position " + std::to_string(pos));
        for (uint32_t i = 0; i < kNgramRows; ++i) {
            const uint16_t *want = shards[static_cast<size_t>(rows[i] / s.ngram_rows)] + static_cast<size_t>(rows[i] % s.ngram_rows) * part;
            check(!memcmp(ngram.data() + i * part, want, part * 2), "n-gram row " + std::to_string(i) + " at position " + std::to_string(pos));
        }
    };

    // The host decode's own rows for the token IDs.
    ref::HostDecoder host;
    Rows sink;
    check(host.open(s, *source, 0, why), why);
    for (size_t pos = 0; pos < positions; ++pos) {
        ref::StepResult step;
        check(host.step(ids[pos], step, &sink, why), why);
        fetch(ids.data(), static_cast<int64_t>(pos));
        check(ngram == sink.e.at(static_cast<int64_t>(pos)), "rows differ from the host decode's at position " + std::to_string(pos));
        for (uint32_t i = 0; i < kNgramRows; ++i) check(rows[i] == sink.index.at(static_cast<int64_t>(pos))[i], "row index");
    }
    // Random histories: any token, and the segment token at one position in five.
    uint64_t segments = 0;
    for (uint64_t trial = 0; trial < 400; ++trial) {
        std::vector<int64_t> history(1 + mix(trial) % 6);
        for (size_t i = 0; i < history.size(); ++i) {
            const uint64_t r = mix(trial * 16 + i + 7);
            history[i] = r % 5 == 0 ? static_cast<int64_t>(s.eos) : static_cast<int64_t>((r >> 8) % s.vocab);
            segments += history[i] == static_cast<int64_t>(s.eos);
        }
        fetch(history.data(), static_cast<int64_t>(history.size() - 1));
    }
    check(segments > 0, "no random history held the segment token");

    std::vector<int64_t> bad = {static_cast<int64_t>(s.vocab)};
    check(!plan_token_rows(s, src, bad.data(), 0, e.data(), ngram.data(), reads, rows, why) && has(why, "vocabulary"), "token outside the vocabulary accepted");
    TokenRowSources wrong = src;
    wrong.embedding.length -= 2;
    check(!plan_token_rows(s, wrong, ids.data(), 0, e.data(), ngram.data(), reads, rows, why), "short embedding range accepted");
    wrong = src, wrong.ngrams.pop_back();
    check(!plan_token_rows(s, wrong, ids.data(), 0, e.data(), ngram.data(), reads, rows, why), "missing shard accepted");
    wrong = src;
    for (auto &shard : wrong.ngrams) shard.length -= 2;
    check(!plan_token_rows(s, wrong, ids.data(), 0, e.data(), ngram.data(), reads, rows, why) && has(why, "row count"), "short shards accepted");

    std::sort(ticket_us.begin(), ticket_us.end());
    const RowStats stats = reader.stats();
    std::cout << "rows " << stats.rows << " failed " << stats.failed << " read_bytes " << stats.read_bytes << " mean_read_us "
              << static_cast<double>(stats.read_ns) / 1e3 / static_cast<double>(stats.rows) << " ticket_us median " << ticket_us[ticket_us.size() / 2]
              << " p90 " << ticket_us[ticket_us.size() * 9 / 10] << "\n";
    std::cout << "PASS token rows: " << positions << " positions against the host decode, 400 random histories against the mapped bytes\n";
}

}  // namespace

int main(int argc, char **argv) try {
    bool any_shape = false;
    std::string ckpt, ids;
    size_t positions = 16;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            check(i + 1 < argc, arg + " needs a value");
            return std::string(argv[++i]);
        };
        if (arg == "--any-shape") any_shape = true;
        else if (arg == "--ckpt") ckpt = value();
        else if (arg == "--ids") ids = value();
        else if (arg == "--positions") positions = std::stoul(value());
        else throw std::runtime_error("unknown argument " + arg);
    }
    reader_cases(false);
    reader_cases(true);
    if (!ckpt.empty()) checkpoint_rows(ckpt, ids, positions, any_shape);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
