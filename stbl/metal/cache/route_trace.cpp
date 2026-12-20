#include "route_trace.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <type_traits>

#include "core/crc32c.h"

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "route traces are written in host order, which must be little-endian");

namespace stbl::metal::cache {

namespace {

constexpr uint64_t kFixedHeaderBytes = 8 + 4 + 4 + 4 * 4 + 8 * 2;
constexpr int kStringCount = 5;   // version 1
constexpr int kStringCount2 = 6;  // version 2: and the sample

struct FileCloser {
    void operator()(FILE *f) const {
        if (f) fclose(f);
    }
};
using File = std::unique_ptr<FILE, FileCloser>;

uint64_t ids_bytes(uint32_t layers, uint32_t top_k) { return (static_cast<uint64_t>(layers) * top_k * 2 + 3) & ~3ull; }

uint64_t record_bytes(uint32_t version, uint32_t flags, uint32_t layers, uint32_t experts, uint32_t top_k) {
    const uint64_t scores = static_cast<uint64_t>(layers) * experts * 4;
    return 8 + (version == kTraceVersionTokens ? 8 : 0) + ids_bytes(layers, top_k) + ((flags & kTraceLookahead1) ? scores : 0) +
           ((flags & kTraceLookahead2) ? scores : 0);
}

const char *kind_name(RecordKind kind) { return kind == RecordKind::kPrefill ? "prefill" : "decode"; }

std::string where(const RouteTrace &t, uint64_t record) {
    return "record " + std::to_string(record) + " (position " + std::to_string(t.position(record)) + ", " +
           kind_name(t.kind(record)) + ")";
}

bool check_shape(uint32_t flags, uint32_t layers, uint32_t experts, uint32_t top_k, std::string &error) {
    if (flags & ~kTraceKnownFlags) {
        error = "unknown flag bits " + std::to_string(flags & ~kTraceKnownFlags);
        return false;
    }
    if (layers < 1 || layers > kMaxTraceLayers) {
        error = "layers " + std::to_string(layers) + " is outside 1.." + std::to_string(kMaxTraceLayers);
        return false;
    }
    if (experts < 1 || experts > kMaxTraceExperts) {
        error = "experts " + std::to_string(experts) + " is outside 1.." + std::to_string(kMaxTraceExperts);
        return false;
    }
    if (top_k < 1 || top_k > experts) {
        error = "top_k " + std::to_string(top_k) + " is outside 1..experts (" + std::to_string(experts) + ")";
        return false;
    }
    return true;
}

// Writes bytes and keeps the CRC of everything written.
struct CrcWriter {
    FILE *f;
    uint32_t crc = 0;
    bool ok = true;
    void put(const void *p, size_t n) {
        if (!ok || n == 0) return;
        crc = stblcrc::crc32c(crc, p, n);
        ok = fwrite(p, 1, n, f) == n;
    }
    void u32(uint32_t v) { put(&v, 4); }
    void u64(uint64_t v) { put(&v, 8); }
};

// Reads bytes and keeps the CRC of everything read.
struct CrcReader {
    FILE *f;
    uint32_t crc = 0;
    bool get(void *p, size_t n) {
        if (n == 0) return true;
        if (fread(p, 1, n, f) != n) return false;
        crc = stblcrc::crc32c(crc, p, n);
        return true;
    }
    bool u32(uint32_t &v) { return get(&v, 4); }
    bool u64(uint64_t &v) { return get(&v, 8); }
};

template <typename Header>
auto *header_string(Header &h, int i) {
    decltype(&h.workload) s[kStringCount2] = {&h.model_revision, &h.workload, &h.source, &h.engine_revision, &h.engine_switches, &h.sample};
    return s[i];
}

const char *kStringNames[kStringCount2] = {"model_revision", "workload", "source", "engine_revision", "engine_switches", "sample"};

}  // namespace

bool validate_route_trace(const RouteTrace &t, std::string &error) {
    const RouteTraceHeader &h = t.header;
    if (!check_shape(h.flags, h.layers, h.experts, h.top_k, error)) return false;
    for (int i = 0; i < kStringCount2; ++i) {
        const std::string &s = *header_string(h, i);
        if (s.size() > kMaxTraceString) {
            error = std::string(kStringNames[i]) + " is " + std::to_string(s.size()) + " bytes, more than " + std::to_string(kMaxTraceString);
            return false;
        }
        if (s.find('\0') != std::string::npos) {
            error = std::string(kStringNames[i]) + " contains a NUL byte";
            return false;
        }
    }
    // records() wraps past 2^64 - 1, and the reader refuses such a header.
    if (t.prefill_records > UINT64_MAX - t.decode_records) {
        error = std::to_string(t.prefill_records) + " prefill and " + std::to_string(t.decode_records) +
                " decode records are more than 2^64 - 1 in all";
        return false;
    }
    const uint64_t records = t.records();
    if (records == 0) {
        error = "the trace has no records";
        return false;
    }
    if (records - 1 > UINT32_MAX - static_cast<uint64_t>(h.first_position)) {
        error = "the last position does not fit in 32 bits";
        return false;
    }
    const uint64_t per_layer_scores = static_cast<uint64_t>(h.layers) * h.experts;
    if (h.bias.size() != per_layer_scores) {
        error = "bias has " + std::to_string(h.bias.size()) + " values, not layers * experts = " + std::to_string(per_layer_scores);
        return false;
    }
    for (uint64_t i = 0; i < h.bias.size(); ++i) {
        if (!std::isfinite(h.bias[i])) {
            error = "bias of layer " + std::to_string(i / h.experts) + ", expert " + std::to_string(i % h.experts) + " is not finite";
            return false;
        }
    }
    if (t.ids.size() != records * h.layers * h.top_k) {
        error = "ids has " + std::to_string(t.ids.size()) + " values, not records * layers * top_k = " +
                std::to_string(records * h.layers * h.top_k);
        return false;
    }
    for (uint32_t d = 1; d <= 2; ++d) {
        const std::vector<float> &v = d == 1 ? t.lookahead1 : t.lookahead2;
        const uint64_t want = h.has_lookahead(d) ? records * per_layer_scores : 0;
        if (v.size() != want) {
            error = "lookahead" + std::to_string(d) + " has " + std::to_string(v.size()) + " values, not " + std::to_string(want);
            return false;
        }
    }

    if (t.token_fed.size() != t.token_chosen.size() || (!t.token_fed.empty() && t.token_fed.size() != records)) {
        error = "the trace has " + std::to_string(t.token_fed.size()) + " fed and " + std::to_string(t.token_chosen.size()) +
                " chosen tokens, not one of each for its " + std::to_string(records) + " records or none";
        return false;
    }
    if (t.token_fed.empty() && !h.sample.empty()) {
        error = "a trace without tokens names a sample";
        return false;
    }
    for (uint64_t r = 0; r < t.token_fed.size(); ++r) {
        if (t.token_fed[r] < 0 || t.token_chosen[r] < -1) {
            error = where(t, r) + ": token " + std::to_string(t.token_fed[r] < 0 ? t.token_fed[r] : t.token_chosen[r]) + " is not a token";
            return false;
        }
    }

    // Distinct ids within a route: stamp[e] holds the last route (counted from 1) that used e.
    std::vector<uint64_t> stamp(h.experts, 0);
    uint64_t route_number = 0;
    for (uint64_t r = 0; r < records; ++r) {
        for (uint32_t l = 0; l < h.layers; ++l) {
            ++route_number;
            const uint16_t *ids = t.route(r, l);
            for (uint32_t k = 0; k < h.top_k; ++k) {
                const std::string at = where(t, r) + ", layer " + std::to_string(l) + ", rank " + std::to_string(k);
                if (ids[k] >= h.experts) {
                    error = at + ": id " + std::to_string(ids[k]) + " is not below experts " + std::to_string(h.experts);
                    return false;
                }
                if (stamp[ids[k]] == route_number) {
                    error = at + ": id " + std::to_string(ids[k]) + " appears twice in the route";
                    return false;
                }
                stamp[ids[k]] = route_number;
            }
        }
        for (uint32_t d = 1; d <= 2; ++d) {
            if (!h.has_lookahead(d)) continue;
            for (uint32_t l = 0; l < h.layers; ++l) {
                const float *s = t.lookahead(r, l, d);
                const bool past_last = l + d >= h.layers;
                for (uint32_t e = 0; e < h.experts; ++e) {
                    if (!std::isfinite(s[e]) || (past_last && s[e] != 0.0f)) {
                        error = where(t, r) + ", layer " + std::to_string(l) + ", lookahead " + std::to_string(d) + ", expert " +
                                std::to_string(e) + (past_last ? ": nonzero score past the last layer" : ": score is not finite");
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool write_route_trace(const std::string &path, const RouteTrace &t, std::string &error) {
    if (!validate_route_trace(t, error)) {
        error = "refusing to write an invalid trace: " + error;
        return false;
    }
    const RouteTraceHeader &h = t.header;
    const std::string tmp = path + ".tmp";
    File f(fopen(tmp.c_str(), "wb"));
    if (!f) {
        error = "cannot create " + tmp + ": " + strerror(errno);
        return false;
    }
    CrcWriter w{f.get()};
    w.put(kTraceMagic, sizeof kTraceMagic);
    const uint32_t version = t.version();
    w.u32(version);
    w.u32(h.flags);
    w.u32(h.layers);
    w.u32(h.experts);
    w.u32(h.top_k);
    w.u32(h.first_position);
    w.u64(t.prefill_records);
    w.u64(t.decode_records);
    for (int i = 0; i < (version == kTraceVersionTokens ? kStringCount2 : kStringCount); ++i) {
        const std::string &s = *header_string(h, i);
        w.u32(static_cast<uint32_t>(s.size()));
        w.put(s.data(), s.size());
    }
    w.put(h.bias.data(), h.bias.size() * 4);
    const uint64_t id_count = static_cast<uint64_t>(h.layers) * h.top_k;
    const uint64_t pad = ids_bytes(h.layers, h.top_k) - id_count * 2;
    const uint8_t zeros[4] = {0, 0, 0, 0};
    const uint64_t scores = static_cast<uint64_t>(h.layers) * h.experts;
    for (uint64_t r = 0; r < t.records() && w.ok; ++r) {
        w.u32(static_cast<uint32_t>(t.position(r)));
        w.u32(static_cast<uint32_t>(t.kind(r)));
        if (version == kTraceVersionTokens) {
            w.put(&t.token_fed[r], 4);
            w.put(&t.token_chosen[r], 4);
        }
        w.put(t.route(r, 0), id_count * 2);
        w.put(zeros, pad);
        if (h.has_lookahead(1)) w.put(t.lookahead(r, 0, 1), scores * 4);
        if (h.has_lookahead(2)) w.put(t.lookahead(r, 0, 2), scores * 4);
    }
    const uint32_t crc = w.crc;
    w.u32(crc);
    const bool closed = fclose(f.release()) == 0;
    if (!w.ok || !closed) {
        error = "cannot write " + tmp + ": " + strerror(errno);
        remove(tmp.c_str());
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        error = "cannot rename " + tmp + " to " + path + ": " + strerror(errno);
        remove(tmp.c_str());
        return false;
    }
    return true;
}

bool read_route_trace(const std::string &path, RouteTrace &out, std::string &error) {
    out = RouteTrace{};
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        error = "cannot stat " + path + ": " + strerror(errno);
        return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(st.st_size);
    File f(fopen(path.c_str(), "rb"));
    if (!f) {
        error = "cannot open " + path + ": " + strerror(errno);
        return false;
    }
    CrcReader rd{f.get()};
    const std::string truncated = "truncated: the file ends inside its header (" + std::to_string(file_bytes) + " bytes)";
    char magic[8];
    uint32_t version = 0;
    RouteTraceHeader &h = out.header;
    if (!rd.get(magic, 8)) {
        error = truncated;
        return false;
    }
    if (memcmp(magic, kTraceMagic, 8) != 0) {
        error = "not a route trace (bad magic)";
        return false;
    }
    if (!rd.u32(version) || !rd.u32(h.flags) || !rd.u32(h.layers) || !rd.u32(h.experts) || !rd.u32(h.top_k) ||
        !rd.u32(h.first_position) || !rd.u64(out.prefill_records) || !rd.u64(out.decode_records)) {
        error = truncated;
        return false;
    }
    if (version != kTraceVersion && version != kTraceVersionTokens) {
        error = "unsupported version " + std::to_string(version) + " (this reader takes " + std::to_string(kTraceVersion) + " and " +
                std::to_string(kTraceVersionTokens) + ")";
        return false;
    }
    const bool tokens = version == kTraceVersionTokens;
    if (!check_shape(h.flags, h.layers, h.experts, h.top_k, error)) return false;
    uint64_t header_bytes = kFixedHeaderBytes;
    for (int i = 0; i < (tokens ? kStringCount2 : kStringCount); ++i) {
        uint32_t n = 0;
        if (!rd.u32(n)) {
            error = truncated;
            return false;
        }
        if (n > kMaxTraceString) {
            error = std::string(kStringNames[i]) + " length " + std::to_string(n) + " is more than " + std::to_string(kMaxTraceString);
            return false;
        }
        std::string *s = header_string(h, i);
        s->resize(n);
        if (!rd.get(s->data(), n)) {
            error = truncated;
            return false;
        }
        header_bytes += 4 + n;
    }
    const uint64_t scores = static_cast<uint64_t>(h.layers) * h.experts;
    header_bytes += scores * 4;

    // The size the header promises, checked before anything is allocated for the records.
    const uint64_t per_record = record_bytes(version, h.flags, h.layers, h.experts, h.top_k);
    const uint64_t records = out.prefill_records + out.decode_records;
    const bool overflow = out.prefill_records > UINT64_MAX - out.decode_records || records > (UINT64_MAX - header_bytes - 4) / per_record;
    if (overflow || header_bytes + records * per_record + 4 != file_bytes) {
        error = "the header describes " + std::to_string(out.prefill_records) + " prefill and " + std::to_string(out.decode_records) +
                " decode records (" + (overflow ? std::string("more than 2^64") : std::to_string(header_bytes + records * per_record + 4)) +
                " bytes in all), but the file has " + std::to_string(file_bytes) + " bytes";
        return false;
    }

    h.bias.resize(scores);
    if (!rd.get(h.bias.data(), scores * 4)) {
        error = truncated;
        return false;
    }
    const uint64_t id_count = static_cast<uint64_t>(h.layers) * h.top_k;
    const uint64_t pad = ids_bytes(h.layers, h.top_k) - id_count * 2;
    out.ids.resize(records * id_count);
    if (h.has_lookahead(1)) out.lookahead1.resize(records * scores);
    if (h.has_lookahead(2)) out.lookahead2.resize(records * scores);
    if (tokens) out.token_fed.resize(records), out.token_chosen.resize(records);

    // Record headers and padding that disagree with the file are reported after the CRC: a CRC
    // mismatch says more about a damaged file than the first field it happened to damage.
    std::string structure_error;
    for (uint64_t r = 0; r < records; ++r) {
        uint32_t position = 0, kind = 0;
        uint8_t padding[4] = {0, 0, 0, 0};
        bool ok = rd.u32(position) && rd.u32(kind);
        if (ok && tokens) ok = rd.get(&out.token_fed[r], 4) && rd.get(&out.token_chosen[r], 4);
        ok = ok && rd.get(out.ids.data() + r * id_count, id_count * 2) && rd.get(padding, pad);
        if (ok && h.has_lookahead(1)) ok = rd.get(out.lookahead1.data() + r * scores, scores * 4);
        if (ok && h.has_lookahead(2)) ok = rd.get(out.lookahead2.data() + r * scores, scores * 4);
        if (!ok) {
            error = "read error in " + where(out, r);
            return false;
        }
        if (!structure_error.empty()) continue;
        if (position != out.position(r)) {
            structure_error = where(out, r) + ": the record says position " + std::to_string(position);
        } else if (kind != static_cast<uint32_t>(out.kind(r))) {
            structure_error = where(out, r) + ": the record says kind " + std::to_string(kind) + "; the header puts " +
                              std::to_string(out.prefill_records) + " prefill records first";
        } else if (padding[0] | padding[1] | padding[2] | padding[3]) {
            structure_error = where(out, r) + ": nonzero padding after the ids";
        }
    }
    const uint32_t computed = rd.crc;
    uint32_t stored = 0;
    if (fread(&stored, 1, 4, f.get()) != 4) {
        error = "read error in the CRC";
        return false;
    }
    if (stored != computed) {
        char buf[96];
        snprintf(buf, sizeof buf, "CRC32C mismatch: the file says %08x, its bytes give %08x", stored, computed);
        error = buf;
        return false;
    }
    if (!structure_error.empty()) {
        error = structure_error;
        return false;
    }
    return validate_route_trace(out, error);
}

RouteTrace trace_head(const RouteTrace &t, uint64_t decode_records) {
    if (decode_records >= t.decode_records) return t;
    RouteTrace out;
    out.header = t.header;
    out.prefill_records = t.prefill_records;
    out.decode_records = decode_records;
    const uint64_t records = out.records();
    // Each vector is empty or holds a fixed count of values for every record.
    const auto head = [&](const auto &all, uint64_t per_record) {
        using Vector = std::decay_t<decltype(all)>;
        return all.empty() ? Vector() : Vector(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(records * per_record));
    };
    out.ids = head(t.ids, static_cast<uint64_t>(t.header.layers) * t.header.top_k);
    const uint64_t scores = static_cast<uint64_t>(t.header.layers) * t.header.experts;
    out.lookahead1 = head(t.lookahead1, scores);
    out.lookahead2 = head(t.lookahead2, scores);
    out.token_fed = head(t.token_fed, 1);
    out.token_chosen = head(t.token_chosen, 1);
    return out;
}

std::vector<uint32_t> lookahead_top(const RouteTrace &t, uint64_t record, uint32_t layer, uint32_t distance, uint32_t n) {
    const RouteTraceHeader &h = t.header;
    // layer + distance could wrap past 2^32 - 1 and pass for a layer below layers.
    if (!h.has_lookahead(distance) || layer >= h.layers || distance >= h.layers - layer || record >= t.records()) return {};
    const float *s = t.lookahead(record, layer, distance);
    const float *bias = h.bias.data() + static_cast<uint64_t>(layer + distance) * h.experts;
    std::vector<uint32_t> o(h.experts);
    std::iota(o.begin(), o.end(), 0u);
    n = std::min(n, h.experts);
    std::partial_sort(o.begin(), o.begin() + n, o.end(), [&](uint32_t a, uint32_t b) {
        const float va = s[a] + bias[a], vb = s[b] + bias[b];
        return va > vb || (va == vb && a < b);
    });
    o.resize(n);
    return o;
}

}  // namespace stbl::metal::cache
