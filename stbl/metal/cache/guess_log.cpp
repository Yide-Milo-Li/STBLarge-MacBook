#include "guess_log.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

#include <cmath>
#include <memory>
#include <vector>

namespace stbl::metal::cache {

namespace {

// The most positions one CUDA engine forward routes: kMaxPos in stbl/core/engine_types.h. forward()
// refuses more, and a batched forward (core/conc.cu) lays its sequences out in kMaxPos columns. A
// larger n means the parse has lost its alignment or the file is not a guess log.
constexpr int32_t kMaxForwardPositions = 8;

struct FileCloser {
    void operator()(FILE *f) const {
        if (f) fclose(f);
    }
};

class LogReader {
public:
    explicit LogReader(FILE *f) : f_(f) {}
    // Reads n bytes; false at the end of the file or on a read error.
    bool get(void *p, size_t n) {
        const size_t got = fread(p, 1, n, f_);
        offset_ += got;
        return got == n;
    }
    bool at_end() {
        const int c = fgetc(f_);
        if (c == EOF) return true;
        ungetc(c, f_);
        return false;
    }
    bool failed() const { return ferror(f_) != 0; }
    uint64_t offset() const { return offset_; }

private:
    FILE *f_;
    uint64_t offset_ = 0;
};

std::string at_record(uint64_t index, uint64_t offset) {
    return "log record " + std::to_string(index) + " (byte " + std::to_string(offset) + ")";
}

// "position p": a forward's first position (never negative once its header is checked) plus j, in
// 64 bits, since the 32-bit sum can pass INT32_MAX.
std::string position_name(int32_t first, uint64_t j) { return "position " + std::to_string(static_cast<uint64_t>(first) + j); }

bool all_zero(const float *v, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i)
        if (v[i] != 0.0f) return false;
    return true;
}

}  // namespace

bool convert_guess_log(const std::string &log_path, const GuessLogOptions &opt, RouteTrace &out, std::string &error) {
    out = RouteTrace{};
    std::unique_ptr<FILE, FileCloser> file(fopen(log_path.c_str(), "rb"));
    if (!file) {
        error = "cannot open " + log_path + ": " + strerror(errno);
        return false;
    }
    if (opt.layers < 1 || opt.layers > kMaxTraceLayers || opt.experts < 1 || opt.experts > kMaxTraceExperts || opt.top_k < 1 ||
        opt.top_k > opt.experts) {
        error = "the expected shape (layers " + std::to_string(opt.layers) + ", experts " + std::to_string(opt.experts) + ", top_k " +
                std::to_string(opt.top_k) + ") is outside the trace format's limits";
        return false;
    }
    if (opt.prompt_tokens > UINT32_MAX) {
        error = "prompt_tokens " + std::to_string(opt.prompt_tokens) + " does not fit in 32 bits";
        return false;
    }
    LogReader rd(file.get());
    const uint32_t L = opt.layers, E = opt.experts, K = opt.top_k;
    const auto read_error = [&](const std::string &what) {
        error = rd.failed() ? "read error in " + what + ": " + strerror(errno) : "truncated: the file ends inside " + what;
        return false;
    };

    int32_t file_header[3];
    if (!rd.get(file_header, sizeof file_header)) return read_error("the log's header");
    if (file_header[0] != static_cast<int32_t>(L) || file_header[1] != static_cast<int32_t>(E) || file_header[2] != static_cast<int32_t>(K)) {
        error = "the log's header says layers " + std::to_string(file_header[0]) + ", experts " + std::to_string(file_header[1]) +
                ", top_k " + std::to_string(file_header[2]) + "; expected layers " + std::to_string(L) + ", experts " +
                std::to_string(E) + ", top_k " + std::to_string(K);
        return false;
    }
    RouteTraceHeader &h = out.header;
    h.layers = L;
    h.experts = E;
    h.top_k = K;
    h.bias.resize(static_cast<uint64_t>(L) * E);
    if (!rd.get(h.bias.data(), h.bias.size() * 4)) return read_error("the log's router bias");
    for (uint64_t i = 0; i < h.bias.size(); ++i) {
        if (!std::isfinite(h.bias[i])) {
            error = "the log's router bias of layer " + std::to_string(i / E) + ", expert " + std::to_string(i % E) + " is not finite";
            return false;
        }
    }

    // One forward's records, kept until its last layer arrives: [layer][position][...].
    std::vector<int32_t> fwd_ids;
    std::vector<float> fwd_next[2];
    std::vector<uint64_t> fwd_record(L), fwd_offset(L);
    std::vector<uint8_t> uncached(2 * static_cast<size_t>(E));
    std::vector<uint64_t> stamp(E, 0);
    uint64_t route_number = 0;

    bool started = false, have_flags = false;
    bool present[2] = {false, false};
    uint64_t next_position = 0;
    uint32_t expected_layer = 0;
    int32_t fwd_n = 0, fwd_pos = 0;
    uint64_t record_index = 0;
    const uint64_t P = opt.prompt_tokens;

    for (;; ++record_index) {
        const uint64_t record_offset = rd.offset();
        const std::string at = at_record(record_index, record_offset);
        if (rd.at_end()) {
            if (rd.failed()) return read_error(at);
            if (expected_layer != 0) {
                error = "the log ends inside the forward at position " + std::to_string(fwd_pos) + ": layer " +
                        std::to_string(expected_layer) + " and after are missing";
                return false;
            }
            break;
        }
        int32_t rh[3];
        if (!rd.get(rh, sizeof rh)) return read_error(at);
        const int32_t il = rh[0], n = rh[1], pos = rh[2];
        if (il != static_cast<int32_t>(expected_layer)) {
            error = at + ": layer " + std::to_string(il) + " where layer " + std::to_string(expected_layer) + " was due" +
                    (expected_layer ? " (the forward at position " + std::to_string(fwd_pos) + ")" : " (a forward starts at layer 0)");
            return false;
        }
        if (expected_layer == 0) {
            if (n < 1 || n > kMaxForwardPositions || pos < 0) {
                error = at + ": a forward of " + std::to_string(n) + " positions at position " + std::to_string(pos) +
                        " (the log is misaligned or not a guess log)";
                return false;
            }
            if (started && static_cast<uint64_t>(pos) != next_position) {
                error = at + ": the forward at position " + std::to_string(pos) + " follows one that ended before position " +
                        std::to_string(next_position) +
                        "; a reset, a graph warm-up (STBL_GRAPH_WARM), a second sequence or a rejected draft. Capture one sequence";
                return false;
            }
            if (static_cast<uint64_t>(pos) < P && static_cast<uint64_t>(pos) + n > P) {
                error = at + ": the forward at position " + std::to_string(pos) + " covers " + std::to_string(n) +
                        " positions across the end of the prompt (" + std::to_string(P) + " tokens); check --prompt-tokens";
                return false;
            }
            if (static_cast<uint64_t>(pos) >= P && n != 1) {
                error = at + ": a forward of " + std::to_string(n) + " positions at position " + std::to_string(pos) +
                        ", after the prompt (" + std::to_string(P) +
                        " tokens): a speculative verify forward. Capture with MTP drafting off, or check --prompt-tokens";
                return false;
            }
            fwd_n = n;
            fwd_pos = pos;
            fwd_ids.clear();
            for (auto &v : fwd_next) v.clear();
        } else if (n != fwd_n || pos != fwd_pos) {
            error = at + ": layer " + std::to_string(il) + " says " + std::to_string(n) + " positions at position " + std::to_string(pos) +
                    "; its forward has " + std::to_string(fwd_n) + " at position " + std::to_string(fwd_pos);
            return false;
        }
        fwd_record[il] = record_index;
        fwd_offset[il] = record_offset;
        // The forward's buffers grow by one layer per record, so a record header cannot make the
        // converter allocate more than one layer past the bytes it has read.
        fwd_ids.resize(static_cast<uint64_t>(il + 1) * n * K);
        for (auto &v : fwd_next) v.resize(static_cast<uint64_t>(il + 1) * n * E);

        int32_t *ids = fwd_ids.data() + static_cast<uint64_t>(il) * n * K;
        if (!rd.get(ids, static_cast<uint64_t>(n) * K * 4)) return read_error(at);
        for (int32_t j = 0; j < n; ++j) {
            ++route_number;
            for (uint32_t k = 0; k < K; ++k) {
                const int32_t id = ids[static_cast<uint64_t>(j) * K + k];
                const auto which = [&] { return at + ", " + position_name(pos, j) + ", rank " + std::to_string(k); };
                if (id < 0 || static_cast<uint32_t>(id) >= E) {
                    error = which() + ": id " + std::to_string(id) + " is outside 0.." + std::to_string(E - 1);
                    return false;
                }
                if (stamp[id] == route_number) {
                    error = which() + ": id " + std::to_string(id) + " appears twice in the route";
                    return false;
                }
                stamp[id] = route_number;
            }
        }
        if (!rd.get(uncached.data(), uncached.size())) return read_error(at);
        for (size_t i = 0; i < uncached.size(); ++i) {
            if (uncached[i] > 1) {
                error = at + ": uncached flag " + std::to_string(uncached[i]) + " is not 0 or 1 (the log is misaligned: wrong top_k or experts?)";
                return false;
            }
        }
        for (int d = 0; d < 2; ++d) {
            float *s = fwd_next[d].data() + static_cast<uint64_t>(il) * n * E;
            if (!rd.get(s, static_cast<uint64_t>(n) * E * 4)) return read_error(at);
            for (uint64_t i = 0; i < static_cast<uint64_t>(n) * E; ++i) {
                if (!std::isfinite(s[i])) {
                    error = at + ", " + position_name(pos, i / E) + ": layer " + std::to_string(il + d + 1) +
                            " score of expert " + std::to_string(i % E) + " is not finite";
                    return false;
                }
            }
        }

        if (++expected_layer < L) continue;

        // The forward is complete. Its first one decides whether the log carries each look-ahead:
        // the engine writes zeros for a distance it did not score.
        if (!have_flags) {
            for (int d = 0; d < 2; ++d)
                for (uint32_t l = 0; l + d + 1 < L && !present[d]; ++l)
                    present[d] = !all_zero(fwd_next[d].data() + static_cast<uint64_t>(l) * n * E, static_cast<uint64_t>(n) * E);
            have_flags = true;
            h.flags = (present[0] ? kTraceLookahead1 : 0) | (present[1] ? kTraceLookahead2 : 0);
            h.first_position = static_cast<uint32_t>(pos);
        }
        for (int d = 0; d < 2; ++d) {
            for (uint32_t l = 0; l < L; ++l) {
                for (int32_t j = 0; j < n; ++j) {
                    const float *s = fwd_next[d].data() + (static_cast<uint64_t>(l) * n + j) * E;
                    const bool scored = l + d + 1 < L;
                    const bool zero = all_zero(s, E);
                    if (scored && present[d] == zero) {
                        error = at_record(fwd_record[l], fwd_offset[l]) + ", " + position_name(pos, j) + ": layer " +
                                std::to_string(l + d + 1) + " scores are " + (zero ? "all zero" : "present") +
                                ", unlike the log's first forward";
                        return false;
                    }
                    if (!scored && !zero) {
                        error = at_record(fwd_record[l], fwd_offset[l]) + ", " + position_name(pos, j) +
                                ": nonzero look-ahead " + std::to_string(d + 1) + " scores past the last layer";
                        return false;
                    }
                }
            }
        }
        for (int32_t j = 0; j < n; ++j) {
            for (uint32_t l = 0; l < L; ++l) {
                const int32_t *src = fwd_ids.data() + (static_cast<uint64_t>(l) * n + j) * K;
                for (uint32_t k = 0; k < K; ++k) out.ids.push_back(static_cast<uint16_t>(src[k]));
            }
            for (int d = 0; d < 2; ++d) {
                if (!present[d]) continue;
                std::vector<float> &dst = d == 0 ? out.lookahead1 : out.lookahead2;
                for (uint32_t l = 0; l < L; ++l) {
                    const float *s = fwd_next[d].data() + (static_cast<uint64_t>(l) * n + j) * E;
                    dst.insert(dst.end(), s, s + E);
                }
            }
            if (static_cast<uint64_t>(pos) + j < P)
                ++out.prefill_records;
            else
                ++out.decode_records;
        }
        started = true;
        next_position = static_cast<uint64_t>(pos) + n;
        expected_layer = 0;
    }
    if (!started) {
        error = "the log has no records";
        return false;
    }
    h.model_revision = opt.model_revision;
    h.workload = opt.workload;
    h.engine_revision = opt.engine_revision;
    h.engine_switches = opt.engine_switches;
    h.source = "stbl guess_log converter v1; prompt_tokens " + std::to_string(P) + "; log records " + std::to_string(record_index) +
               "; log bytes " + std::to_string(rd.offset());
    if (!validate_route_trace(out, error)) {
        error = "the converted trace is invalid: " + error;
        return false;
    }
    return true;
}

}  // namespace stbl::metal::cache
