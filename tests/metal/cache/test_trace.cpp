// Host tests for route traces: the file format, the STBL_GUESS_LOG converter, the synthetic
// generator and the reuse statistics. Usage: test_trace --tmp DIR (an existing directory).

#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "core/crc32c.h"
#include "metal/cache/guess_log.h"
#include "metal/cache/route_trace.h"
#include "metal/cache/synth_trace.h"
#include "metal/cache/trace_stats.h"

using namespace stbl::metal::cache;

namespace {

int g_failures = 0;
int g_checks = 0;
std::string g_tmp;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_failures;                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
        }                                                                             \
    } while (0)

// The call failed and its message holds every fragment.
#define CHECK_REFUSED(ok, error, ...)                                                          \
    do {                                                                                       \
        ++g_checks;                                                                            \
        bool matched_ = !(ok);                                                                 \
        for (const char *f_ : {__VA_ARGS__}) matched_ = matched_ && (error).find(f_) != std::string::npos; \
        if (!matched_) {                                                                       \
            ++g_failures;                                                                      \
            fprintf(stderr, "FAIL %s:%d: expected a refusal naming [%s], got %s: %s\n", __FILE__, __LINE__, \
                    #__VA_ARGS__, (ok) ? "success" : "refusal", (error).c_str());              \
        }                                                                                      \
    } while (0)

std::string tmp_path(const std::string &name) { return g_tmp + "/" + name; }

// Runs f in a child process and returns its result, or -1 when the child did not exit by itself:
// a call that reads out of bounds or throws then fails a check instead of stopping the test.
int in_child(const std::function<int()> &f) {
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) _exit(f());
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) return -1;
    return WEXITSTATUS(status);
}

std::vector<uint8_t> read_bytes(const std::string &path) {
    std::vector<uint8_t> b;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return b;
    int c;
    while ((c = fgetc(f)) != EOF) b.push_back(static_cast<uint8_t>(c));
    fclose(f);
    return b;
}

void write_bytes(const std::string &path, const std::vector<uint8_t> &b) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) return;
    if (!b.empty()) fwrite(b.data(), 1, b.size(), f);
    fclose(f);
}

bool exists(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (f) fclose(f);
    return f != nullptr;
}

template <typename T>
void put(std::vector<uint8_t> &b, uint64_t offset, T v) {
    memcpy(b.data() + offset, &v, sizeof v);
}

template <typename T>
T get(const std::vector<uint8_t> &b, uint64_t offset) {
    T v;
    memcpy(&v, b.data() + offset, sizeof v);
    return v;
}

// Recomputes the trailing CRC32C after a test patched the bytes before it.
void fix_crc(std::vector<uint8_t> &b) {
    const uint32_t crc = stblcrc::crc32c(0, b.data(), b.size() - 4);
    put(b, b.size() - 4, crc);
}

uint64_t header_bytes(const RouteTrace &t) {
    const RouteTraceHeader &h = t.header;
    return 48 + 5 * 4 + h.model_revision.size() + h.workload.size() + h.source.size() + h.engine_revision.size() +
           h.engine_switches.size() + static_cast<uint64_t>(h.layers) * h.experts * 4;
}

uint64_t ids_bytes(const RouteTrace &t) { return (static_cast<uint64_t>(t.header.layers) * t.header.top_k * 2 + 3) & ~3ull; }

uint64_t record_bytes(const RouteTrace &t) {
    const uint64_t scores = static_cast<uint64_t>(t.header.layers) * t.header.experts * 4;
    return 8 + ids_bytes(t) + (t.header.has_lookahead(1) ? scores : 0) + (t.header.has_lookahead(2) ? scores : 0);
}

uint64_t id_offset(const RouteTrace &t, uint64_t record, uint32_t layer, uint32_t rank) {
    return header_bytes(t) + record * record_bytes(t) + 8 + (static_cast<uint64_t>(layer) * t.header.top_k + rank) * 2;
}

// A valid trace with distinct ids per route and nonzero scores where a look-ahead layer exists.
RouteTrace make_trace(uint32_t L, uint32_t E, uint32_t K, uint64_t prefill, uint64_t decode, uint32_t flags, uint32_t first = 0) {
    RouteTrace t;
    RouteTraceHeader &h = t.header;
    h.flags = flags;
    h.layers = L;
    h.experts = E;
    h.top_k = K;
    h.first_position = first;
    h.model_revision = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
    h.workload = "chat";
    h.source = "test";
    h.engine_revision = "abc123";
    h.engine_switches = "STBL_PREFETCH=28";
    h.bias.resize(static_cast<uint64_t>(L) * E);
    for (uint64_t i = 0; i < h.bias.size(); ++i) h.bias[i] = 0.125f * static_cast<float>(i % 3);
    t.prefill_records = prefill;
    t.decode_records = decode;
    for (uint64_t r = 0; r < t.records(); ++r)
        for (uint32_t l = 0; l < L; ++l) {
            const uint32_t base = static_cast<uint32_t>((r * 5 + l * 11) % E);
            for (uint32_t k = 0; k < K; ++k) t.ids.push_back(static_cast<uint16_t>((base + k) % E));
        }
    for (uint32_t d = 1; d <= 2; ++d) {
        if (!h.has_lookahead(d)) continue;
        std::vector<float> &v = d == 1 ? t.lookahead1 : t.lookahead2;
        for (uint64_t r = 0; r < t.records(); ++r)
            for (uint32_t l = 0; l < L; ++l)
                for (uint32_t e = 0; e < E; ++e)
                    v.push_back(l + d < L ? 0.25f + 0.5f * static_cast<float>((r + l + e + d) % 13) : 0.0f);
    }
    return t;
}

bool same_trace(const RouteTrace &a, const RouteTrace &b) {
    const RouteTraceHeader &x = a.header, &y = b.header;
    return x.flags == y.flags && x.layers == y.layers && x.experts == y.experts && x.top_k == y.top_k &&
           x.first_position == y.first_position && x.model_revision == y.model_revision && x.workload == y.workload &&
           x.source == y.source && x.engine_revision == y.engine_revision && x.engine_switches == y.engine_switches && x.bias == y.bias &&
           a.prefill_records == b.prefill_records && a.decode_records == b.decode_records && a.ids == b.ids &&
           a.lookahead1 == b.lookahead1 && a.lookahead2 == b.lookahead2 && x.sample == y.sample && a.token_fed == b.token_fed &&
           a.token_chosen == b.token_chosen;
}

// ---- route trace file -------------------------------------------------------------------------------

void test_round_trip() {
    for (uint32_t flags : {0u, kTraceLookahead1, kTraceLookahead2, kTraceLookahead1 | kTraceLookahead2, kTraceSynthetic}) {
        for (uint32_t K : {3u, 4u}) {  // 3 layers x 3 ids leaves 2 bytes of padding
            const RouteTrace t = make_trace(3, 16, K, 2, 3, flags, 5);
            std::string error;
            const std::string p = tmp_path("rt.trace");
            CHECK(write_route_trace(p, t, error));
            CHECK(!exists(p + ".tmp"));
            RouteTrace back;
            CHECK(read_route_trace(p, back, error));
            CHECK(same_trace(t, back));
            CHECK(back.position(0) == 5 && back.kind(1) == RecordKind::kPrefill && back.kind(2) == RecordKind::kDecode);
            const std::vector<uint8_t> first = read_bytes(p);
            CHECK(first.size() == header_bytes(t) + t.records() * record_bytes(t) + 4);
            CHECK(write_route_trace(p, back, error));
            CHECK(read_bytes(p) == first);
        }
    }
}

// Version 2: the sample's name and each position's tokens. A trace without them stays version 1.
void test_tokens() {
    std::string error;
    const std::string p = tmp_path("tokens.trace");
    for (uint32_t flags : {0u, kTraceLookahead1}) {
        RouteTrace t = make_trace(3, 16, 3, 2, 4, flags, 7);
        CHECK(t.version() == 1);
        CHECK(write_route_trace(p, t, error));
        const std::vector<uint8_t> plain = read_bytes(p);
        CHECK(plain[8] == 1);  // the version field of a trace without tokens

        t.header.sample = "en-story";
        for (uint64_t r = 0; r < t.records(); ++r) {
            t.token_fed.push_back(static_cast<int32_t>(r * 7 + 3));
            t.token_chosen.push_back(r == 1 ? -1 : static_cast<int32_t>(r * 3 + 100000));
        }
        CHECK(t.version() == 2 && validate_route_trace(t, error));
        CHECK(write_route_trace(p, t, error));
        const std::vector<uint8_t> with = read_bytes(p);
        CHECK(with[8] == 2);
        CHECK(with.size() == plain.size() + 4 + t.header.sample.size() + t.records() * 8);
        RouteTrace back;
        CHECK(read_route_trace(p, back, error));
        CHECK(same_trace(t, back) && back.version() == 2 && back.token_fed[5] == 38 && back.token_chosen[1] == -1);
        CHECK(write_route_trace(p, back, error) && read_bytes(p) == with);

        // The tokens of record 2 sit after its position and kind.
        const uint64_t at = header_bytes(t) + 4 + t.header.sample.size() + 2 * (record_bytes(t) + 8) + 8;
        std::vector<uint8_t> b = with;
        put(b, at, uint32_t{0xfffffffeu});  // a fed token of -2
        fix_crc(b);
        write_bytes(p, b);
        CHECK_REFUSED(read_route_trace(p, back, error), error, "record 2", "is not a token");
        b = with;
        put(b, 8, uint32_t{3});
        fix_crc(b);
        write_bytes(p, b);
        CHECK_REFUSED(read_route_trace(p, back, error), error, "unsupported version 3");
        // A version 2 file cut short, and one read as version 1, do not have the size their header describes.
        write_bytes(p, std::vector<uint8_t>(with.begin(), with.end() - 9));
        CHECK_REFUSED(read_route_trace(p, back, error), error, "the header describes");
        b = with;
        put(b, 8, uint32_t{1});
        fix_crc(b);
        write_bytes(p, b);
        CHECK(!read_route_trace(p, back, error));

        RouteTrace bad = t;
        bad.token_chosen.pop_back();
        CHECK_REFUSED(validate_route_trace(bad, error), error, "fed and", "chosen tokens");
        bad = t;
        bad.token_fed.pop_back(), bad.token_chosen.pop_back();
        CHECK_REFUSED(validate_route_trace(bad, error), error, "not one of each");
        bad = t;
        bad.token_chosen[3] = -2;
        CHECK_REFUSED(validate_route_trace(bad, error), error, "record 3", "is not a token");
        bad = t;
        bad.token_fed.clear(), bad.token_chosen.clear();
        CHECK_REFUSED(write_route_trace(p, bad, error), error, "names a sample");
        bad.header.sample.assign(kMaxTraceString + 1, 's');
        CHECK_REFUSED(validate_route_trace(bad, error), error, "sample is");
    }
}

// trace_head keeps the header, the prefill records and the first decode records, with whatever
// the trace holds for them: a head of a trace with tokens still has them, so it stays valid with
// its sample's name.
void test_head() {
    std::string error;
    for (uint32_t flags : {0u, kTraceLookahead1 | kTraceLookahead2}) {
        for (bool tokens : {false, true}) {
            RouteTrace t = make_trace(3, 16, 3, 2, 4, flags, 7);
            if (tokens) {
                t.header.sample = "en-story";
                for (uint64_t r = 0; r < t.records(); ++r) {
                    t.token_fed.push_back(static_cast<int32_t>(r + 10));
                    t.token_chosen.push_back(static_cast<int32_t>(r + 11));
                }
            }
            const RouteTrace h = trace_head(t, 3);
            CHECK(validate_route_trace(h, error));
            CHECK(h.prefill_records == 2 && h.decode_records == 3 && h.version() == t.version() && h.header.sample == t.header.sample);
            CHECK(h.header.first_position == 7 && h.header.bias == t.header.bias && h.header.flags == t.header.flags);
            CHECK(h.ids.size() == 5 * 3 * 3 && std::equal(h.ids.begin(), h.ids.end(), t.ids.begin()));
            CHECK(h.lookahead1.size() == (flags ? 5u * 3 * 16 : 0u) && std::equal(h.lookahead1.begin(), h.lookahead1.end(), t.lookahead1.begin()));
            CHECK(h.lookahead2.size() == h.lookahead1.size() && std::equal(h.lookahead2.begin(), h.lookahead2.end(), t.lookahead2.begin()));
            CHECK(h.token_fed.size() == (tokens ? 5u : 0u) && h.token_chosen.size() == h.token_fed.size());
            if (tokens) CHECK(h.token_fed.back() == 14 && h.token_chosen.back() == 15);
            // The head reads back as itself.
            const std::string p = tmp_path("head.trace");
            RouteTrace back;
            CHECK(write_route_trace(p, h, error) && read_route_trace(p, back, error) && same_trace(h, back));
            // Every decode record, or more than the trace has, is the trace; none leaves the prompt.
            CHECK(same_trace(trace_head(t, 4), t) && same_trace(trace_head(t, 9), t));
            const RouteTrace none = trace_head(t, 0);
            CHECK(validate_route_trace(none, error) && none.records() == 2 && none.ids.size() == 2 * 3 * 3);
        }
    }
}

void test_truncated() {
    const RouteTrace t = make_trace(3, 16, 3, 1, 2, kTraceLookahead1);
    std::string error;
    const std::string p = tmp_path("trunc.trace");
    CHECK(write_route_trace(p, t, error));
    const std::vector<uint8_t> full = read_bytes(p);
    for (uint64_t cut : {uint64_t{0}, uint64_t{4}, uint64_t{30}, uint64_t{60}}) {
        write_bytes(p, std::vector<uint8_t>(full.begin(), full.begin() + cut));
        RouteTrace back;
        CHECK_REFUSED(read_route_trace(p, back, error), error, "truncated");
    }
    const uint64_t full_bytes = full.size();  // one type for the list: size_t is not uint64_t on macOS
    for (uint64_t cut : {header_bytes(t) + 3, header_bytes(t) + record_bytes(t), full_bytes - 2, full_bytes - 1}) {
        write_bytes(p, std::vector<uint8_t>(full.begin(), full.begin() + cut));
        RouteTrace back;
        const std::string size = "the file has " + std::to_string(cut) + " bytes";
        CHECK_REFUSED(read_route_trace(p, back, error), error, "the header describes", size.c_str());
    }
    std::vector<uint8_t> longer = full;
    longer.push_back(0);
    write_bytes(p, longer);
    RouteTrace back;
    CHECK_REFUSED(read_route_trace(p, back, error), error, "the header describes");
}

void test_crc() {
    const RouteTrace t = make_trace(3, 16, 4, 1, 2, kTraceLookahead1 | kTraceLookahead2);
    std::string error;
    const std::string p = tmp_path("crc.trace");
    CHECK(write_route_trace(p, t, error));
    std::vector<uint8_t> b = read_bytes(p);
    b[header_bytes(t) + record_bytes(t) + 8 + ids_bytes(t) + 17] ^= 0x10;
    write_bytes(p, b);
    RouteTrace back;
    CHECK_REFUSED(read_route_trace(p, back, error), error, "CRC32C mismatch");
    // A damaged record position is reported as a CRC mismatch first.
    CHECK(write_route_trace(p, t, error));
    b = read_bytes(p);
    b[header_bytes(t)] ^= 1;
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "CRC32C mismatch");
}

void test_bad_ids() {
    const RouteTrace t = make_trace(3, 16, 4, 1, 2, 0);
    const std::string p = tmp_path("ids.trace");
    std::string error;
    CHECK(write_route_trace(p, t, error));
    const std::vector<uint8_t> good = read_bytes(p);
    RouteTrace back;

    std::vector<uint8_t> b = good;
    put<uint16_t>(b, id_offset(t, 1, 2, 0), 16);
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "record 1 ", "layer 2", "rank 0", "not below experts 16");

    b = good;
    put<uint16_t>(b, id_offset(t, 2, 0, 3), get<uint16_t>(b, id_offset(t, 2, 0, 1)));
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "record 2 ", "layer 0", "rank 3", "appears twice");

    // The writer refuses what the reader would, and leaves nothing behind.
    RouteTrace dup = t;
    dup.ids[1] = dup.ids[0];
    const std::string q = tmp_path("never.trace");
    remove(q.c_str());
    remove((q + ".tmp").c_str());
    CHECK_REFUSED(write_route_trace(q, dup, error), error, "refusing to write", "appears twice");
    CHECK(!exists(q) && !exists(q + ".tmp"));
}

void test_header_disagrees() {
    const RouteTrace t = make_trace(3, 16, 3, 2, 3, 0, 7);
    const std::string p = tmp_path("hdr.trace");
    std::string error;
    CHECK(write_route_trace(p, t, error));
    const std::vector<uint8_t> good = read_bytes(p);
    RouteTrace back;
    const uint64_t prefill_at = 32, decode_at = 40;

    std::vector<uint8_t> b = good;
    put<uint64_t>(b, decode_at, 4);
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "the header describes 2 prefill and 4 decode records");

    b = good;  // same size, but the third record says prefill under a header that has 3 prefill records
    put<uint64_t>(b, prefill_at, 3);
    put<uint64_t>(b, decode_at, 2);
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "record 2 ", "says kind 1");

    b = good;
    put<uint32_t>(b, header_bytes(t) + 3 * record_bytes(t), 99);
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "record 3 (position 10, decode)", "says position 99");

    b = good;  // 3 x 3 ids leave 2 bytes of padding
    b[header_bytes(t) + 8 + 18] = 1;
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "record 0 ", "nonzero padding");

    b = good;
    b[0] = 'X';
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "bad magic");

    b = good;
    put<uint32_t>(b, 8, 3);
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "unsupported version 3");

    b = good;
    put<uint32_t>(b, 12, 8);
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "unknown flag bits 8");

    b = good;
    put<uint32_t>(b, 24, 17);  // top_k above experts
    fix_crc(b);
    write_bytes(p, b);
    CHECK_REFUSED(read_route_trace(p, back, error), error, "top_k 17");
}

// Record counts whose sum passes 2^64 - 1: refused by the reader, and by the writer, whose
// records() would wrap to a small count.
void test_record_count_overflow() {
    const RouteTrace t = make_trace(2, 8, 2, 0, 1, 0);
    const std::string p = tmp_path("count.trace");
    std::string error;
    CHECK(write_route_trace(p, t, error));
    std::vector<uint8_t> b = read_bytes(p);
    put<uint64_t>(b, 32, UINT64_MAX);  // prefill_records; decode_records stays 1
    fix_crc(b);
    write_bytes(p, b);
    RouteTrace back;
    CHECK_REFUSED(read_route_trace(p, back, error), error, "the header describes", "more than 2^64");

    RouteTrace wrap = t;  // UINT64_MAX + 2 wraps to the one record the trace holds
    wrap.prefill_records = UINT64_MAX;
    wrap.decode_records = 2;
    remove(p.c_str());
    CHECK_REFUSED(write_route_trace(p, wrap, error), error, "refusing to write", "more than 2^64 - 1 in all");
    CHECK(!exists(p));
}

// Each promise validate_route_trace (and so the writer) keeps, broken once in an otherwise valid trace.
void test_validate_refusals() {
    const RouteTrace good = make_trace(3, 16, 4, 1, 2, kTraceLookahead1);
    std::string error;
    CHECK(validate_route_trace(good, error));
    const auto refused = [&](const std::function<void(RouteTrace &)> &edit) {
        RouteTrace t = good;
        edit(t);
        return !validate_route_trace(t, error);
    };
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.header.layers = 1025; }), error, "layers 1025 is outside 1..1024");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.header.experts = 0; }), error, "experts 0 is outside 1..65535");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.header.model_revision.assign(4097, 'a'); }), error, "model_revision is 4097 bytes");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.header.workload = std::string("ch\0at", 5); }), error, "workload contains a NUL byte");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.prefill_records = t.decode_records = 0, t.ids.clear(), t.lookahead1.clear(); }), error,
                  "the trace has no records");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.header.first_position = UINT32_MAX - 1; }), error,
                  "the last position does not fit in 32 bits");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.header.bias.push_back(0.0f); }), error, "bias has 49 values, not layers * experts = 48");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.header.bias[16 + 2] = INFINITY; }), error, "bias of layer 1, expert 2 is not finite");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.ids.push_back(0); }), error, "ids has 37 values, not records * layers * top_k = 36");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.lookahead1.push_back(0.0f); }), error, "lookahead1 has 145 values, not 144");
    CHECK_REFUSED(!refused([](RouteTrace &t) { t.lookahead2.assign(144, 0.0f); }), error, "lookahead2 has 144 values, not 0");

    // The reader refuses a string length past the limit before it reads the string.
    const std::string p = tmp_path("strings.trace");
    CHECK(write_route_trace(p, good, error));
    std::vector<uint8_t> b = read_bytes(p);
    put<uint32_t>(b, 48, 4097);  // model_revision's length
    fix_crc(b);
    write_bytes(p, b);
    RouteTrace back;
    CHECK_REFUSED(read_route_trace(p, back, error), error, "model_revision length 4097 is more than 4096");
}

void test_lookahead_past_last_layer() {
    RouteTrace t = make_trace(3, 16, 4, 0, 2, kTraceLookahead2);
    t.lookahead2[(1 * 3 + 1) * 16 + 5] = 1.0f;  // record 1, layer 1: layer 3 does not exist
    std::string error;
    const std::string p = tmp_path("la.trace");
    CHECK_REFUSED(write_route_trace(p, t, error), error, "record 1 ", "layer 1", "lookahead 2", "expert 5", "past the last layer");
    t.lookahead2[(1 * 3 + 1) * 16 + 5] = 0.0f;
    t.lookahead2[(1 * 3 + 0) * 16 + 2] = NAN;
    CHECK_REFUSED(write_route_trace(p, t, error), error, "record 1 ", "layer 0", "not finite");
}

void test_lookahead_top() {
    RouteTrace t = make_trace(2, 6, 2, 0, 1, kTraceLookahead1);
    std::fill(t.header.bias.begin(), t.header.bias.end(), 0.0f);
    t.header.bias[6 + 4] = 1.0f;  // layer 1, expert 4
    const float s[6] = {1, 3, 3, 0, 2, 3};
    std::copy(s, s + 6, t.lookahead1.begin());  // record 0, layer 0 scores layer 1
    CHECK((lookahead_top(t, 0, 0, 1, 3) == std::vector<uint32_t>{1, 2, 4}));
    CHECK((lookahead_top(t, 0, 0, 1, 4) == std::vector<uint32_t>{1, 2, 4, 5}));
    CHECK(lookahead_top(t, 0, 0, 1, 99).size() == 6);
    CHECK(lookahead_top(t, 0, 1, 1, 3).empty());  // layer 2 does not exist
    CHECK(lookahead_top(t, 0, 0, 2, 3).empty());  // no L+2 scores
    // A layer whose sum with the distance wraps past 2^32 - 1 is past the last layer as well.
    CHECK(in_child([&] { return lookahead_top(t, 0, UINT32_MAX, 1, 3).empty() ? 0 : 2; }) == 0);
}

// ---- STBL_GUESS_LOG converter ------------------------------------------------------------------------

struct LogBuilder {
    std::vector<uint8_t> b;
    void i32(int32_t v) { b.insert(b.end(), reinterpret_cast<uint8_t *>(&v), reinterpret_cast<uint8_t *>(&v) + 4); }
    void f32(float v) { b.insert(b.end(), reinterpret_cast<uint8_t *>(&v), reinterpret_cast<uint8_t *>(&v) + 4); }
    void u8(uint8_t v) { b.push_back(v); }
};

struct LogEdit {
    // Called per (forward index, layer) record before it is written; may change the fields.
    std::function<void(int fwd, int32_t &il, int32_t &n, int32_t &pos, std::vector<int32_t> &ids, std::vector<float> &next1,
                       std::vector<float> &next2)>
        record;
};

// Writes the STBL_GUESS_LOG the CUDA engine would have written for trace t, cut into forwards of the
// given sizes (which must add up to its records).
std::vector<uint8_t> make_log(const RouteTrace &t, const std::vector<int> &forwards, const LogEdit &edit = {}, int header_k = -1) {
    const RouteTraceHeader &h = t.header;
    const uint32_t L = h.layers, E = h.experts, K = h.top_k;
    LogBuilder w;
    w.i32(static_cast<int32_t>(L));
    w.i32(static_cast<int32_t>(E));
    w.i32(header_k >= 0 ? header_k : static_cast<int32_t>(K));
    for (float v : h.bias) w.f32(v);
    uint64_t record = 0;
    for (size_t f = 0; f < forwards.size(); ++f) {
        const int n = forwards[f];
        for (uint32_t l = 0; l < L; ++l) {
            int32_t il = static_cast<int32_t>(l), nn = n, pos = static_cast<int32_t>(t.position(record));
            std::vector<int32_t> ids;
            std::vector<float> next1, next2;
            for (int j = 0; j < n; ++j) {
                const uint16_t *r = t.route(record + j, l);
                ids.insert(ids.end(), r, r + K);
                for (uint32_t e = 0; e < E; ++e) {
                    next1.push_back(h.has_lookahead(1) ? t.lookahead(record + j, l, 1)[e] : 0.0f);
                    next2.push_back(h.has_lookahead(2) ? t.lookahead(record + j, l, 2)[e] : 0.0f);
                }
            }
            if (edit.record) edit.record(static_cast<int>(f), il, nn, pos, ids, next1, next2);
            w.i32(il);
            w.i32(nn);
            w.i32(pos);
            for (int32_t v : ids) w.i32(v);
            for (uint32_t e = 0; e < 2 * E; ++e) w.u8(static_cast<uint8_t>((e + l) & 1));
            for (float v : next1) w.f32(v);
            for (float v : next2) w.f32(v);
        }
        record += n;
    }
    return w.b;
}

GuessLogOptions log_options(const RouteTrace &t, uint64_t prompt_tokens) {
    GuessLogOptions o;
    o.layers = t.header.layers;
    o.experts = t.header.experts;
    o.top_k = t.header.top_k;
    o.prompt_tokens = prompt_tokens;
    o.model_revision = t.header.model_revision;
    o.workload = t.header.workload;
    o.engine_revision = t.header.engine_revision;
    o.engine_switches = t.header.engine_switches;
    return o;
}

bool convert(const std::vector<uint8_t> &log, const GuessLogOptions &o, RouteTrace &out, std::string &error) {
    const std::string p = tmp_path("guess.log");
    write_bytes(p, log);
    return convert_guess_log(p, o, out, error);
}

void test_convert_round_trip() {
    for (uint32_t flags : {kTraceLookahead1 | kTraceLookahead2, kTraceLookahead2, 0u}) {
        const RouteTrace t = make_trace(4, 16, 4, 9, 3, flags);
        RouteTrace out;
        std::string error;
        CHECK(convert(make_log(t, {8, 1, 1, 1, 1}), log_options(t, 9), out, error));
        RouteTrace want = t;
        want.header.source = out.header.source;
        CHECK(same_trace(want, out));
        CHECK(out.header.source.find("prompt_tokens 9; log records 20") != std::string::npos);
        // Written and read back, the converted trace is unchanged.
        const std::string p = tmp_path("conv.trace");
        RouteTrace back;
        CHECK(write_route_trace(p, out, error) && read_route_trace(p, back, error) && same_trace(out, back));
    }
    // A log that starts after the prompt (prefill not logged) and positions that do not start at 0.
    const RouteTrace t = make_trace(3, 16, 2, 0, 3, kTraceLookahead1, 40);
    RouteTrace out;
    std::string error;
    CHECK(convert(make_log(t, {1, 1, 1}), log_options(t, 12), out, error));
    CHECK(out.header.first_position == 40 && out.prefill_records == 0 && out.decode_records == 3);

    // A forward whose positions pass INT32_MAX (2147483647): converted, and refusals name the
    // positions past it (under UBSan, 32-bit sums would stop the test).
    const RouteTrace w = make_trace(3, 16, 2, 8, 0, kTraceLookahead1, 2147483644u);
    const GuessLogOptions wo = log_options(w, 2147483652ull);
    CHECK(convert(make_log(w, {8}), wo, out, error));
    RouteTrace want = w;
    want.header.source = out.header.source;
    CHECK(same_trace(want, out));
    LogEdit e;
    e.record = [](int, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &, std::vector<float> &n1, std::vector<float> &) {
        if (il == 0) n1[6 * 16 + 3] = NAN;
    };
    CHECK_REFUSED(convert(make_log(w, {8}, e), wo, out, error), error, "log record 0 ", "position 2147483650: layer 1", "not finite");
    e.record = [](int, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &ids, std::vector<float> &, std::vector<float> &) {
        if (il == 1) ids[5 * 2 + 1] = ids[5 * 2];
    };
    CHECK_REFUSED(convert(make_log(w, {8}, e), wo, out, error), error, "log record 1 ", "position 2147483649, rank 1", "appears twice");
    e.record = [](int, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &, std::vector<float> &n1, std::vector<float> &) {
        if (il == 1) std::fill(n1.begin() + 7 * 16, n1.end(), 0.0f);
    };
    CHECK_REFUSED(convert(make_log(w, {8}, e), wo, out, error), error, "log record 1 ", "position 2147483651: layer 2 scores are all zero");
}

void test_convert_refusals() {
    const RouteTrace t = make_trace(4, 16, 4, 3, 3, kTraceLookahead1 | kTraceLookahead2);
    const GuessLogOptions o = log_options(t, 3);
    const std::vector<int> fw = {3, 1, 1, 1};
    RouteTrace out;
    std::string error;

    {  // wrong layer order: layers 1 and 2 of the second forward swapped
        LogEdit e;
        e.record = [](int f, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &, std::vector<float> &, std::vector<float> &) {
            if (f == 1 && (il == 1 || il == 2)) il = 3 - il;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 5 ", "layer 2 where layer 1 was due");
    }
    {  // the header's top_k differs from the expected shape
        CHECK_REFUSED(convert(make_log(t, fw, {}, 5), o, out, error), error, "top_k 5", "expected layers 4, experts 16, top_k 4");
    }
    {  // the header matches but every record holds one id more: the parse loses its alignment
        LogEdit e;
        e.record = [](int, int32_t &, int32_t &, int32_t &, std::vector<int32_t> &ids, std::vector<float> &, std::vector<float> &) {
            ids.push_back(7);
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 0 ");
    }
    {  // a gap between forwards
        LogEdit e;
        e.record = [](int f, int32_t &, int32_t &, int32_t &pos, std::vector<int32_t> &, std::vector<float> &, std::vector<float> &) {
            if (f >= 2) ++pos;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 8 ", "position 5 follows one that ended before position 4");
    }
    {  // a reset back to position 0, as a graph warm-up or a second sequence makes
        LogEdit e;
        e.record = [](int f, int32_t &, int32_t &, int32_t &pos, std::vector<int32_t> &, std::vector<float> &, std::vector<float> &) {
            if (f == 3) pos = 0;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "position 0 follows", "STBL_GRAPH_WARM");
    }
    {  // two positions in one forward after the prompt: a speculative verify forward
        CHECK_REFUSED(convert(make_log(t, {3, 2, 1}), o, out, error), error, "log record 4 ", "speculative verify");
    }
    {  // a forward across the end of the prompt
        CHECK_REFUSED(convert(make_log(t, fw), log_options(t, 2), out, error), error, "log record 0 ", "across the end of the prompt (2 tokens)");
    }
    {  // a forward of more positions than the engine's kMaxPos (8), of none, or at a negative position
        const RouteTrace w = make_trace(4, 16, 4, 9, 1, kTraceLookahead1 | kTraceLookahead2);
        CHECK(convert(make_log(w, {8, 1, 1}), log_options(w, 9), out, error));
        CHECK_REFUSED(convert(make_log(w, {9, 1}), log_options(w, 9), out, error), error, "log record 0 ", "a forward of 9 positions", "not a guess log");
        LogEdit e;
        e.record = [](int f, int32_t &, int32_t &n, int32_t &, std::vector<int32_t> &ids, std::vector<float> &n1, std::vector<float> &n2) {
            if (f == 0) n = 0, ids.clear(), n1.clear(), n2.clear();
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 0 ", "a forward of 0 positions", "not a guess log");
        e.record = [](int f, int32_t &, int32_t &, int32_t &pos, std::vector<int32_t> &, std::vector<float> &, std::vector<float> &) {
            if (f == 0) pos = -8;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 0 ", "3 positions at position -8", "not a guess log");
    }
    {  // n changes within a forward
        LogEdit e;
        e.record = [](int f, int32_t &il, int32_t &n, int32_t &, std::vector<int32_t> &, std::vector<float> &, std::vector<float> &) {
            if (f == 1 && il == 2) n = 2;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 6 ", "its forward has 1");
    }
    {  // an id out of range and a repeated id
        LogEdit e;
        e.record = [](int f, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &ids, std::vector<float> &, std::vector<float> &) {
            if (f == 0 && il == 1) ids[4 + 2] = 16;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 1 ", "position 1, rank 2", "id 16 is outside 0..15");
        e.record = [](int f, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &ids, std::vector<float> &, std::vector<float> &) {
            if (f == 2 && il == 3) ids[3] = ids[0];
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 11 ", "position 4, rank 3", "appears twice");
    }
    {  // look-ahead scores missing in a later forward, and scores past the last layer
        LogEdit e;
        e.record = [](int f, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &, std::vector<float> &n1, std::vector<float> &) {
            if (f == 2 && il == 1) std::fill(n1.begin(), n1.end(), 0.0f);
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 9 ", "layer 2 scores are all zero");
        e.record = [](int f, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &, std::vector<float> &, std::vector<float> &n2) {
            if (f == 1 && il == 2) n2[3] = 0.5f;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 6 ", "past the last layer");
        e.record = [](int f, int32_t &il, int32_t &, int32_t &, std::vector<int32_t> &, std::vector<float> &n1, std::vector<float> &) {
            if (f == 0 && il == 0) n1[1] = INFINITY;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 0 ", "not finite");
    }
    {  // truncated inside a record, and ending between the layers of a forward
        const std::vector<uint8_t> log = make_log(t, fw);
        const uint64_t record_bytes_n1 = 12 + 4 * 4 + 2 * 16 + 2 * 16 * 4;
        CHECK_REFUSED(convert(std::vector<uint8_t>(log.begin(), log.end() - 5), o, out, error), error, "truncated", "log record 15 ");
        CHECK_REFUSED(convert(std::vector<uint8_t>(log.begin(), log.end() - record_bytes_n1), o, out, error), error,
                      "ends inside the forward at position 5", "layer 3");
        CHECK_REFUSED(convert(std::vector<uint8_t>(log.begin(), log.begin() + 10), o, out, error), error, "truncated", "header");
        const uint64_t header = 12 + 4 * 16 * 4;
        CHECK_REFUSED(convert(std::vector<uint8_t>(log.begin(), log.begin() + header), o, out, error), error, "no records");
    }
    {  // an uncached flag that is not 0 or 1 betrays a misaligned parse
        std::vector<uint8_t> log = make_log(t, fw);
        log[12 + 4 * 16 * 4 + 12 + 3 * 4 * 4 + 5] = 7;
        CHECK_REFUSED(convert(log, o, out, error), error, "log record 0 ", "uncached flag 7");
    }
    {  // a later layer of a forward at another position
        LogEdit e;
        e.record = [](int f, int32_t &il, int32_t &, int32_t &pos, std::vector<int32_t> &, std::vector<float> &, std::vector<float> &) {
            if (f == 2 && il == 2) ++pos;
        };
        CHECK_REFUSED(convert(make_log(t, fw, e), o, out, error), error, "log record 10 ",
                      "says 1 positions at position 5; its forward has 1 at position 4");
    }
    {  // a router bias that is not finite
        std::vector<uint8_t> log = make_log(t, fw);
        const float nan = NAN;
        memcpy(log.data() + 12 + (16 + 3) * 4, &nan, 4);
        CHECK_REFUSED(convert(log, o, out, error), error, "the log's router bias of layer 1, expert 3 is not finite");
    }
    {  // options the trace format cannot hold
        GuessLogOptions wide = o;
        wide.experts = 70000;
        CHECK_REFUSED(convert(make_log(t, fw), wide, out, error), error, "experts 70000", "outside the trace format's limits");
        GuessLogOptions long_prompt = o;
        long_prompt.prompt_tokens = 1ull << 32;
        CHECK_REFUSED(convert(make_log(t, fw), long_prompt, out, error), error, "prompt_tokens 4294967296 does not fit in 32 bits");
    }
}

// ---- synthetic generator -----------------------------------------------------------------------------

void test_synthetic() {
    SynthOptions s;
    s.layers = 4;
    s.experts = 32;
    s.top_k = 4;
    s.prefill_tokens = 5;
    s.decode_tokens = 300;
    s.seed = 42;
    RouteTrace a, b, c;
    std::string error;
    CHECK(make_synthetic_trace(s, a, error));
    CHECK(make_synthetic_trace(s, b, error));
    CHECK(same_trace(a, b));
    CHECK(a.header.synthetic() && !a.header.has_lookahead(1) && !a.header.has_lookahead(2));
    CHECK(a.prefill_records == 5 && a.decode_records == 300);
    CHECK(a.header.source.find("seed 42") != std::string::npos);
    const std::string p = tmp_path("synth.trace"), q = tmp_path("synth2.trace");
    CHECK(write_route_trace(p, a, error) && write_route_trace(q, b, error) && read_bytes(p) == read_bytes(q));
    RouteTrace back;
    CHECK(read_route_trace(p, back, error) && same_trace(a, back));
    s.seed = 43;
    CHECK(make_synthetic_trace(s, c, error) && c.ids != a.ids);

    // reuse 1: every route repeats the previous position's set in its layer.
    s.reuse = 1.0;
    CHECK(make_synthetic_trace(s, c, error));
    bool repeats = true;
    for (uint64_t r = 1; r < c.records(); ++r)
        for (uint32_t l = 0; l < s.layers; ++l) {
            std::set<uint16_t> now(c.route(r, l), c.route(r, l) + s.top_k), before(c.route(r - 1, l), c.route(r - 1, l) + s.top_k);
            repeats = repeats && now == before;
        }
    CHECK(repeats);

    // Zipf popularity: a steep exponent concentrates the draws, a zero exponent spreads them.
    const auto spread = [&](double zipf) {
        SynthOptions z = s;
        z.reuse = 0.0;
        z.zipf_s = zipf;
        z.top_k = 2;
        z.experts = 16;
        z.decode_tokens = 4000;
        z.prefill_tokens = 0;
        RouteTrace t;
        std::string err;
        make_synthetic_trace(z, t, err);
        std::vector<uint64_t> count(16, 0);
        for (uint64_t r = 0; r < t.records(); ++r)
            for (uint32_t k = 0; k < 2; ++k) ++count[t.route(r, 0)[k]];
        const auto mm = std::minmax_element(count.begin(), count.end());
        return static_cast<double>(*mm.second) / static_cast<double>(std::max<uint64_t>(*mm.first, 1));
    };
    CHECK(spread(1.2) > 8.0);
    CHECK(spread(0.0) < 1.5);
    // A steep exponent still gives distinct ids.
    SynthOptions steep = s;
    steep.zipf_s = 64.0;
    steep.reuse = 0.0;
    CHECK(make_synthetic_trace(steep, c, error));

    SynthOptions bad = s;
    bad.top_k = 33;
    CHECK_REFUSED(make_synthetic_trace(bad, c, error), error, "top_k");
    bad = s;
    bad.reuse = 1.5;
    CHECK_REFUSED(make_synthetic_trace(bad, c, error), error, "reuse");
    bad = s;
    bad.zipf_s = -1.0;
    CHECK_REFUSED(make_synthetic_trace(bad, c, error), error, "zipf_s");
    bad.zipf_s = NAN;
    CHECK_REFUSED(make_synthetic_trace(bad, c, error), error, "zipf_s");
    bad = s;
    bad.prefill_tokens = 0;
    bad.decode_tokens = 0;
    CHECK_REFUSED(make_synthetic_trace(bad, c, error), error, "not both zero");
    bad = s;
    bad.lookahead = 1.25;
    CHECK_REFUSED(make_synthetic_trace(bad, c, error), error, "lookahead");
    bad.lookahead = -0.5;
    CHECK_REFUSED(make_synthetic_trace(bad, c, error), error, "lookahead");
    bad.lookahead = NAN;
    CHECK_REFUSED(make_synthetic_trace(bad, c, error), error, "lookahead");

    // Look-ahead scores: the ids are those of the same options without them, the last layer's
    // scores are zero, and the top top_k of a layer's scores hold the given share of the next
    // layer's true route.
    s = SynthOptions{};
    s.layers = 4;
    s.experts = 32;
    s.top_k = 4;
    s.prefill_tokens = 5;
    s.decode_tokens = 300;
    s.seed = 42;
    const auto share = [&](double lookahead, RouteTrace &t) {
        SynthOptions with = s;
        with.lookahead = lookahead;
        std::string err;
        if (!make_synthetic_trace(with, t, err)) return -1.0;
        uint64_t found = 0, of = 0;
        for (uint64_t r = 0; r < t.records(); ++r)
            for (uint32_t l = 0; l + 1 < s.layers; ++l) {
                const std::vector<uint32_t> guess = lookahead_top(t, r, l, 1, s.top_k);
                for (uint32_t k = 0; k < s.top_k; ++k, ++of)
                    found += std::find(guess.begin(), guess.end(), t.route(r, l + 1)[k]) != guess.end();
            }
        return static_cast<double>(found) / static_cast<double>(of);
    };
    RouteTrace look, sure;
    const double three_quarters = share(0.75, look);
    CHECK(three_quarters > 0.72 && three_quarters < 0.81);  // 0.75, and a few unboosted experts that score high
    CHECK(look.ids == a.ids && look.header.synthetic() && look.header.has_lookahead(1) && !look.header.has_lookahead(2));
    CHECK(look.lookahead1.size() == look.records() * s.layers * s.experts && look.lookahead2.empty());
    CHECK(look.header.source.find("lookahead 0.75") != std::string::npos && a.header.source.find("lookahead") == std::string::npos);
    bool last_zero = true;
    for (uint64_t r = 0; r < look.records(); ++r)
        for (uint32_t e = 0; e < s.experts; ++e) last_zero = last_zero && look.lookahead(r, s.layers - 1, 1)[e] == 0.0f;
    CHECK(last_zero);
    CHECK(share(1.0, sure) == 1.0);
    RouteTrace again;
    CHECK(share(0.75, again) == three_quarters && same_trace(look, again));
    const std::string lp = tmp_path("synth-look.trace");
    CHECK(write_route_trace(lp, look, error) && read_route_trace(lp, back, error) && same_trace(look, back));
    // More scores than the generator allocates: refused before any allocation.
    bad = s;
    bad.experts = 65535;
    bad.layers = 1024;
    bad.decode_tokens = 8;
    bad.lookahead = 0.5;
    CHECK(in_child([&] {
              RouteTrace big;
              std::string why;
              return !make_synthetic_trace(bad, big, why) && why.find("look-ahead scores (tokens * layers * experts) are more than 268435456") != std::string::npos ? 0 : 2;
          }) == 0);

    // More ids than the generator allocates (here 2^51): refused before any allocation. In a child
    // process, so a regression that tries the allocation fails a check instead of stopping the test.
    bad = s;
    bad.layers = 1024;
    bad.experts = 65535;
    bad.top_k = 65535;
    bad.prefill_tokens = 0;
    bad.decode_tokens = 1ull << 24;
    CHECK(in_child([&] {
              RouteTrace big;
              std::string why;
              return !make_synthetic_trace(bad, big, why) && why.find("ids (tokens * layers * top_k) are more than 1073741824") != std::string::npos ? 0 : 2;
          }) == 0);
}

// ---- statistics --------------------------------------------------------------------------------------

void test_stats_by_hand() {
    RouteTrace t = make_trace(1, 4, 2, 1, 3, 0);
    t.ids = {1, 3, /* decode */ 0, 1, 1, 2, 0, 1};  // the prefill route shares 1 with the first decode route
    const TraceStats st = compute_trace_stats(t);
    // Accesses 0 1 | 1 2 | 0 1: cold 0, 1, 2; the second 1 at distance 0; 0 and 1 at distance 2.
    CHECK(st.accesses == 6 && st.cold_accesses == 3 && st.decode_records == 3);
    CHECK(st.reuse_distance.size() == 3);
    CHECK(st.reuse_distance[0].from == 0 && st.reuse_distance[0].to == 1 && st.reuse_distance[0].count == 1);
    CHECK(st.reuse_distance[1].from == 1 && st.reuse_distance[1].to == 2 && st.reuse_distance[1].count == 0);
    CHECK(st.reuse_distance[2].from == 2 && st.reuse_distance[2].to == 4 && st.reuse_distance[2].count == 2);
    CHECK(st.layers.size() == 1 && st.layers[0].unique_experts == 3);
    CHECK(std::fabs(st.layers[0].previous_overlap - 0.5) < 1e-12);
    const std::string json = trace_stats_json(t, st);
    CHECK(json.find("\"schema\": \"stbl-route-trace-stats\"") != std::string::npos);
    CHECK(json.find("{\"from\": 2, \"to\": 4, \"count\": 2}") != std::string::npos);
    CHECK(json.find("\"unique_experts\": 3, \"previous_overlap\": 0.500000") != std::string::npos);
    CHECK(json.find("\"engine_switches\": \"STBL_PREFETCH=28\"") != std::string::npos);
    // Strings that are not UTF-8 still give valid JSON: Latin-1 e-acute and an encoded surrogate
    // become U+FFFD byte by byte, the euro sign stays.
    RouteTrace u = t;
    u.header.workload = "caf\xe9 \xe2\x82\xac \xed\xa0\x80";
    const std::string uj = trace_stats_json(u, st);
    CHECK(uj.find("\"workload\": \"caf\\ufffd \xe2\x82\xac \\ufffd\\ufffd\\ufffd\"") != std::string::npos);
}

// The Fenwick distances against a direct count on a synthetic trace.
void test_stats_against_direct_count() {
    SynthOptions s;
    s.layers = 3;
    s.experts = 24;
    s.top_k = 3;
    s.prefill_tokens = 4;
    s.decode_tokens = 120;
    s.zipf_s = 0.9;
    s.reuse = 0.4;
    s.seed = 7;
    RouteTrace t;
    std::string error;
    CHECK(make_synthetic_trace(s, t, error));
    std::vector<uint64_t> keys;
    for (uint64_t r = t.prefill_records; r < t.records(); ++r)
        for (uint32_t l = 0; l < s.layers; ++l)
            for (uint32_t k = 0; k < s.top_k; ++k) keys.push_back(static_cast<uint64_t>(l) * s.experts + t.route(r, l)[k]);
    std::vector<uint64_t> hist;
    uint64_t cold = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        size_t j = i;
        while (j > 0 && keys[j - 1] != keys[i]) --j;
        if (j == 0) {
            ++cold;
            continue;
        }
        const uint64_t d = std::set<uint64_t>(keys.begin() + j, keys.begin() + i).size();
        uint64_t b = 0;
        while ((d >> b) != 0) ++b;
        if (hist.size() <= b) hist.resize(b + 1, 0);
        ++hist[b];
    }
    const TraceStats st = compute_trace_stats(t);
    CHECK(st.cold_accesses == cold);
    CHECK(st.reuse_distance.size() == hist.size());
    for (size_t b = 0; b < std::min(hist.size(), st.reuse_distance.size()); ++b) CHECK(st.reuse_distance[b].count == hist[b]);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 3 || strcmp(argv[1], "--tmp") != 0) {
        fprintf(stderr, "usage: test_trace --tmp DIR\n");
        return 2;
    }
    g_tmp = argv[2];
    const std::pair<const char *, void (*)()> tests[] = {
        {"round_trip", test_round_trip},
        {"tokens", test_tokens},
        {"head", test_head},
        {"truncated", test_truncated},
        {"crc", test_crc},
        {"bad_ids", test_bad_ids},
        {"header_disagrees", test_header_disagrees},
        {"record_count_overflow", test_record_count_overflow},
        {"validate_refusals", test_validate_refusals},
        {"lookahead_past_last_layer", test_lookahead_past_last_layer},
        {"lookahead_top", test_lookahead_top},
        {"convert_round_trip", test_convert_round_trip},
        {"convert_refusals", test_convert_refusals},
        {"synthetic", test_synthetic},
        {"stats_by_hand", test_stats_by_hand},
        {"stats_against_direct_count", test_stats_against_direct_count},
    };
    for (const auto &t : tests) {
        const int before = g_failures;
        t.second();
        printf("%s %s\n", g_failures == before ? "PASS" : "FAIL", t.first);
    }
    printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
