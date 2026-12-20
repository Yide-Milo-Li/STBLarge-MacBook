#include "trace_stats.h"

#include <stdio.h>

#include <vector>

namespace stbl::metal::cache {

namespace {

// Counts marks at access times; prefix(i) is the number of marks at times below i.
class Fenwick {
public:
    explicit Fenwick(uint64_t n) : tree_(n + 1, 0) {}
    void add(uint64_t i, int64_t v) {
        for (++i; i < tree_.size(); i += i & (~i + 1)) tree_[i] += v;
    }
    int64_t prefix(uint64_t i) const {
        int64_t s = 0;
        for (; i > 0; i -= i & (~i + 1)) s += tree_[i];
        return s;
    }

private:
    std::vector<int64_t> tree_;
};

// The length of the well-formed UTF-8 sequence that starts at s[i] (RFC 3629: no overlong form,
// no surrogate, nothing past U+10FFFF), or 0 if none does.
size_t utf8_length(const std::string &s, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return 1;
    size_t n = 0;
    uint32_t cp = 0, least = 0;
    if (c >= 0xc2 && c <= 0xdf) n = 2, cp = c & 0x1f, least = 0x80;
    else if (c >= 0xe0 && c <= 0xef) n = 3, cp = c & 0x0f, least = 0x800;
    else if (c >= 0xf0 && c <= 0xf4) n = 4, cp = c & 0x07, least = 0x10000;
    else return 0;
    if (s.size() - i < n) return 0;
    for (size_t k = 1; k < n; ++k) {
        const unsigned char d = static_cast<unsigned char>(s[i + k]);
        if ((d & 0xc0) != 0x80) return 0;
        cp = cp << 6 | (d & 0x3f);
    }
    if (cp < least || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return 0;
    return n;
}

// A JSON string. A trace's strings are bytes, and JSON text is UTF-8: a byte that does not start a
// well-formed UTF-8 sequence is written as U+FFFD.
std::string quote(const std::string &s) {
    std::string out = "\"";
    for (size_t i = 0; i < s.size();) {
        const char c = s[i];
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
            ++i;
        } else if (u < 0x20) {
            char buf[8];
            snprintf(buf, sizeof buf, "\\u%04x", u);
            out += buf;
            ++i;
        } else if (const size_t n = utf8_length(s, i)) {
            out.append(s, i, n);
            i += n;
        } else {
            out += "\\ufffd";
            ++i;
        }
    }
    return out + "\"";
}

std::string number(double v) {
    char buf[32];
    snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

}  // namespace

TraceStats compute_trace_stats(const RouteTrace &t) {
    const RouteTraceHeader &h = t.header;
    const uint32_t L = h.layers, E = h.experts, K = h.top_k;
    TraceStats st;
    st.decode_records = t.decode_records;
    st.layers.assign(L, LayerStats{});
    st.accesses = t.decode_records * L * K;

    constexpr uint64_t kNever = UINT64_MAX;
    std::vector<uint64_t> last(static_cast<uint64_t>(L) * E, kNever);
    std::vector<uint8_t> used(static_cast<uint64_t>(L) * E, 0);
    std::vector<uint64_t> buckets;
    std::vector<uint64_t> overlap_sum(L, 0);
    Fenwick marks(st.accesses);
    uint64_t time = 0;
    for (uint64_t r = t.prefill_records; r < t.records(); ++r) {
        for (uint32_t l = 0; l < L; ++l) {
            const uint16_t *route = t.route(r, l);
            if (r > t.prefill_records) {
                const uint16_t *prev = t.route(r - 1, l);
                for (uint32_t k = 0; k < K; ++k)
                    for (uint32_t i = 0; i < K; ++i)
                        if (route[k] == prev[i]) ++overlap_sum[l];
            }
            for (uint32_t k = 0; k < K; ++k, ++time) {
                const uint64_t key = static_cast<uint64_t>(l) * E + route[k];
                used[key] = 1;
                if (last[key] == kNever) {
                    ++st.cold_accesses;
                } else {
                    const uint64_t distance = static_cast<uint64_t>(marks.prefix(time) - marks.prefix(last[key] + 1));
                    uint64_t b = 0;
                    while (b < 64 && (distance >> b) != 0) ++b;  // 0 -> 0, 1 -> 1, 2..3 -> 2, 4..7 -> 3, ...
                    if (buckets.size() <= b) buckets.resize(b + 1, 0);
                    ++buckets[b];
                    marks.add(last[key], -1);
                }
                marks.add(time, 1);
                last[key] = time;
            }
        }
    }
    for (uint32_t l = 0; l < L; ++l) {
        for (uint32_t e = 0; e < E; ++e) st.layers[l].unique_experts += used[static_cast<uint64_t>(l) * E + e];
        if (t.decode_records > 1)
            st.layers[l].previous_overlap = static_cast<double>(overlap_sum[l]) / (static_cast<double>(t.decode_records - 1) * K);
    }
    for (uint64_t b = 0; b < buckets.size(); ++b) {
        ReuseBucket rb;
        rb.from = b == 0 ? 0 : 1ull << (b - 1);
        rb.to = 1ull << b;
        rb.count = buckets[b];
        st.reuse_distance.push_back(rb);
    }
    return st;
}

std::string trace_stats_json(const RouteTrace &t, const TraceStats &st) {
    const RouteTraceHeader &h = t.header;
    std::string j = "{\n";
    j += "  \"schema\": \"stbl-route-trace-stats\",\n  \"schema_version\": 1,\n";
    j += "  \"trace\": {\n";
    j += "    \"format_version\": " + std::to_string(t.version()) + ",\n";
    if (t.version() == kTraceVersionTokens) j += "    \"sample\": " + quote(h.sample) + ",\n";  // a trace without tokens reports as before
    j += "    \"synthetic\": " + std::string(h.synthetic() ? "true" : "false") + ",\n";
    j += "    \"model_revision\": " + quote(h.model_revision) + ",\n";
    j += "    \"workload\": " + quote(h.workload) + ",\n";
    j += "    \"source\": " + quote(h.source) + ",\n";
    j += "    \"engine_revision\": " + quote(h.engine_revision) + ",\n";
    j += "    \"engine_switches\": " + quote(h.engine_switches) + ",\n";
    j += "    \"layers\": " + std::to_string(h.layers) + ",\n";
    j += "    \"experts\": " + std::to_string(h.experts) + ",\n";
    j += "    \"top_k\": " + std::to_string(h.top_k) + ",\n";
    j += "    \"first_position\": " + std::to_string(h.first_position) + ",\n";
    j += "    \"prefill_records\": " + std::to_string(t.prefill_records) + ",\n";
    j += "    \"decode_records\": " + std::to_string(t.decode_records) + ",\n";
    j += "    \"lookahead1\": " + std::string(h.has_lookahead(1) ? "true" : "false") + ",\n";
    j += "    \"lookahead2\": " + std::string(h.has_lookahead(2) ? "true" : "false") + "\n";
    j += "  },\n";
    j += "  \"accesses\": " + std::to_string(st.accesses) + ",\n";
    j += "  \"cold_accesses\": " + std::to_string(st.cold_accesses) + ",\n";
    j += "  \"layers\": [\n";
    for (size_t l = 0; l < st.layers.size(); ++l) {
        j += "    {\"layer\": " + std::to_string(l) + ", \"unique_experts\": " + std::to_string(st.layers[l].unique_experts) +
             ", \"previous_overlap\": " + number(st.layers[l].previous_overlap) + "}" + (l + 1 < st.layers.size() ? ",\n" : "\n");
    }
    j += "  ],\n";
    j += "  \"reuse_distance\": [\n";
    for (size_t b = 0; b < st.reuse_distance.size(); ++b) {
        const ReuseBucket &rb = st.reuse_distance[b];
        j += "    {\"from\": " + std::to_string(rb.from) + ", \"to\": " + std::to_string(rb.to) + ", \"count\": " + std::to_string(rb.count) +
             "}" + (b + 1 < st.reuse_distance.size() ? ",\n" : "\n");
    }
    j += "  ]\n}\n";
    return j;
}

}  // namespace stbl::metal::cache
