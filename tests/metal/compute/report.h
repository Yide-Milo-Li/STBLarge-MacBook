#pragma once

// Report helpers shared by the Phase 2 compute tests. They exist so that every exit of a test
// run leaves a report that parses, says what happened in this run, and names no local path.

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "metal/weights/catalog.h"

namespace stbl::metal::compute::report {

constexpr int kSchemaVersion = 3;

inline std::string json_escape(const std::string &s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out += c;
                }
                break;
        }
    }
    out += "\"";
    return out;
}

// JSON has no NaN or Infinity. A nonfinite value is written as null; the caller keeps its raw
// bits in a neighbouring hex field.
inline std::string json_f32(float v) {
    if (!std::isfinite(v)) return "null";
    char buf[32];
    snprintf(buf, sizeof buf, "%.8g", static_cast<double>(v));
    return buf;
}

inline std::string json_f64_sci(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[32];
    snprintf(buf, sizeof buf, "%.6e", v);
    return buf;
}

// Lossless IEEE-754 double serialization (17 significant digits round-trip exactly).
inline std::string json_f64_exact(double v) {
    if (!std::isfinite(v)) return "null";
    if (v == 0.0) v = 0.0;
    char buf[64];
    snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

inline bool parse_u64_strict(const std::string &text, uint64_t &out) {
    if (text.empty()) return false;
    uint64_t v = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (v > (UINT64_MAX - digit) / 10ull) return false;
        v = v * 10ull + digit;
    }
    out = v;
    return true;
}

// A difference count for a comparison that may not have run. Zero means "ran and matched", so a
// skipped comparison is null, never 0.
inline std::string json_count(bool ran, uint64_t count) {
    return ran ? std::to_string(count) : "null";
}

inline std::string utc_now_iso() {
    std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&now, &tm_utc);
    char buf[32];
    strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return buf;
}

inline std::string make_run_id() {
    std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&now, &tm_utc);
    char buf[32];
    strftime(buf, sizeof buf, "%Y%m%dT%H%M%SZ", &tm_utc);
    return std::string(buf) + "-" + std::to_string(static_cast<unsigned long>(getpid()));
}

// Fresh filename-safe run_id guaranteed distinct even across back-to-back calls in one process.
inline std::string make_fresh_run_id() {
    static std::atomic<uint64_t> counter{0};
    const uint64_t seq = ++counter;
    const auto ticks = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint32_t low24 = static_cast<uint32_t>(ticks & 0xffffffull);
    std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&now, &tm_utc);
    char buf[32];
    strftime(buf, sizeof buf, "%Y%m%dT%H%M%SZ", &tm_utc);
    char tail[48];
    snprintf(tail, sizeof tail, "-%lu-%llu-%06x",
             static_cast<unsigned long>(getpid()),
             static_cast<unsigned long long>(seq),
             static_cast<unsigned>(low24));
    return std::string(buf) + tail;
}

inline std::string sha256_hex(const uint8_t *data, size_t len) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    const auto block = [&](const uint8_t *in) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = static_cast<uint32_t>(in[4 * i]) << 24 | static_cast<uint32_t>(in[4 * i + 1]) << 16 |
                   static_cast<uint32_t>(in[4 * i + 2]) << 8 | static_cast<uint32_t>(in[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            w[i] = w[i - 16] + (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
                   w[i - 7] + (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = k + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            k = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += k;
    };
    const size_t full = (len / 64) * 64;
    for (size_t i = 0; i < full; i += 64) block(data + i);
    uint8_t tail[128] = {};
    if (len > full) memcpy(tail, data + full, len - full);
    tail[len - full] = 0x80;
    const size_t tail_len = (len - full + 9 <= 64) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) tail[tail_len - 1 - i] = static_cast<uint8_t>(bit_len >> (8 * i));
    for (size_t i = 0; i < tail_len; i += 64) block(tail + i);
    char hex[65];
    for (int i = 0; i < 8; ++i) snprintf(hex + 8 * i, 9, "%08x", h[i]);
    return std::string(hex, 64);
}

inline std::string sha256_hex(const std::string &bytes) {
    return sha256_hex(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
}

inline bool read_file_bytes(const std::string &path, std::string &out, std::string &err) {
    out.clear();
    err.clear();
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open file: " + path + " (" + strerror(errno) + ")";
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        err = "fstat failed on file: " + path + " (" + strerror(errno) + ")";
        close(fd);
        return false;
    }
    if (S_ISDIR(st.st_mode)) {
        err = "expected a file, got a directory: " + path;
        close(fd);
        return false;
    }
    char buf[65536];
    for (;;) {
        const ssize_t n = read(fd, buf, sizeof buf);
        if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            err = "failed reading file: " + path + " (" + strerror(errno) + ")";
            close(fd);
            return false;
        }
    }
    close(fd);
    return true;
}

inline bool sha256_file_hex(const std::string &path, std::string &out_hex, std::string &err) {
    std::string bytes;
    if (!read_file_bytes(path, bytes, err)) return false;
    out_hex = sha256_hex(bytes);
    return true;
}

// Only the digest leaves the build. The macro is specific to the full and selection executables.
static inline std::string qualification_build() {
#ifdef STBL_QUALIFICATION_SHA
    return STBL_QUALIFICATION_SHA;
#else
    return {};
#endif
}

struct QualificationIdentity {
    std::string build, expert_manifest, expert_index, resident_manifest;

    bool operator==(const QualificationIdentity &b) const {
        return build == b.build && expert_manifest == b.expert_manifest &&
               expert_index == b.expert_index && resident_manifest == b.resident_manifest;
    }

    std::string json() const {
        if (build.empty() || expert_manifest.empty() || expert_index.empty() || resident_manifest.empty()) return "null";
        return "{\"build_sha256\":" + json_escape(build) +
               ",\"expert_manifest_sha256\":" + json_escape(expert_manifest) +
               ",\"expert_index_sha256\":" + json_escape(expert_index) +
               ",\"resident_manifest_sha256\":" + json_escape(resident_manifest) + "}";
    }
};

static inline bool capture_qualification_identity(const weights::WeightCatalog &cat, QualificationIdentity &out) {
    std::string err;
    out.build = qualification_build();
    return out.build.size() == 64 &&
           sha256_file_hex(cat.expert_store.manifest_path, out.expert_manifest, err) &&
           sha256_file_hex(cat.expert_store.index_path, out.expert_index, err) &&
           sha256_file_hex(cat.resident_store.manifest_path, out.resident_manifest, err);
}

inline bool safe_identifier(const std::string &text) {
    if (text.empty() || text.size() > 128 || text == "." || text == "..") return false;
    for (unsigned char c : text) {
        if (!(c >= '0' && c <= '9') && !(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') &&
            c != '-' && c != '_' && c != '.') return false;
    }
    return true;
}

inline std::string store_tag_json(const std::string &tag) {
    return safe_identifier(tag) ? json_escape(tag) : "null";
}

inline bool atomic_write_text(const std::string &path, const std::string &text) {
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(getpid()));
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return false;
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        close(fd);
        unlink(tmp.c_str());
        return false;
    }
    const bool ok = (fwrite(text.data(), 1, text.size(), f) == text.size()) && (fflush(f) == 0);
    if (fclose(f) != 0 || !ok) {
        unlink(tmp.c_str());
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    return true;
}

// Replaces the paths a run was given with fixed tokens, so an error message can go into a
// report without naming a directory of the machine that ran it.
class PathRedactor {
public:
    void add(const std::string &path, const std::string &token) {
        if (path.size() < 2) return;  // "." or "/" would match inside ordinary text
        auto pos = entries_.begin();
        while (pos != entries_.end() && pos->first.size() >= path.size()) ++pos;
        entries_.insert(pos, {path, token});  // longest first: "<ckpt>.f11" before "<ckpt>"
    }

    void add_cwd_and_home() {
        if (const char *home = getenv("HOME")) add(home, "<home>");
        char cwd[4096];
        if (getcwd(cwd, sizeof cwd)) {
            add(cwd, "<cwd>");
            char real_buf[4096];
            if (realpath(cwd, real_buf) && strcmp(cwd, real_buf) != 0) {
                add(real_buf, "<cwd>");
            }
        }
    }

    std::string apply(std::string text) const {
        for (const auto &e : entries_) {
            size_t at = 0;
            while ((at = text.find(e.first, at)) != std::string::npos) {
                text.replace(at, e.first.size(), e.second);
                at += e.second.size();
            }
        }
        return text;
    }

private:
    std::vector<std::pair<std::string, std::string>> entries_;
};

struct RunHeader {
    std::string kind;
    std::string run_id;
    std::string started_utc;
    std::string mode;  // left out of the report when empty
    uint64_t seed = 0;
    std::string repo_revision;
    std::string part;  // full checkpoint runs only
    weights::CheckpointRevision checkpoint;
    int schema_version = kSchemaVersion;
    int payload_version = 0;    // emitted only when > 0
    std::string finished_utc;   // when non-empty, used instead of utc_now_iso()
};

// The opening fields of a report, shared by a full report and a failure report. Ends after a
// trailing ",\n" so the caller continues with its own fields.
inline std::string header_json(const RunHeader &h, bool passed) {
    const std::string finished = h.finished_utc.empty() ? utc_now_iso() : h.finished_utc;
    std::string js = "{\n";
    js += "  \"schema_version\": " + std::to_string(h.schema_version) + ",\n";
    if (h.payload_version > 0) {
        js += "  \"payload_version\": " + std::to_string(h.payload_version) + ",\n";
    }
    js += "  \"kind\": " + json_escape(h.kind) + ",\n";
    js += "  \"run_id\": " + json_escape(h.run_id) + ",\n";
    js += "  \"started_utc\": " + json_escape(h.started_utc) + ",\n";
    js += "  \"finished_utc\": " + json_escape(finished) + ",\n";
    js += "  \"status\": " + json_escape(passed ? "passed" : "failed") + ",\n";
    js += std::string("  \"passed\": ") + (passed ? "true" : "false") + ",\n";
    if (!h.mode.empty()) js += "  \"mode\": " + json_escape(h.mode) + ",\n";
    if (!h.part.empty()) js += "  \"part\": " + json_escape(h.part) + ",\n";
    js += "  \"seed\": " + std::to_string(h.seed) + ",\n";
    js += "  \"repo_revision\": " + json_escape(h.repo_revision) + ",\n";
    if (!h.checkpoint.expected.empty()) {
        js += "  \"expected_revision\": " + json_escape(h.checkpoint.expected) + ",\n";
        js += "  \"source_revision\": " + json_escape(h.checkpoint.source) + ",\n";
        js += "  \"source_revision_evidence\": " + json_escape(h.checkpoint.evidence) + ",\n";
    }
    return js;
}

// An "error" object. `message` must already be redacted.
inline std::string error_json(const std::string &stage, const std::string &field, const std::string &message) {
    return "{\"stage\": " + json_escape(stage) + ", \"field\": " + json_escape(field) +
           ", \"message\": " + json_escape(message) + "}";
}

// Writes the report twice: at json_path, where the latest run of a mode is looked up, and under
// runs_dir/run_id, where it is never overwritten. Either path may be empty.
inline bool write_run_reports(const std::string &json_path,
                              const std::string &runs_dir,
                              const std::string &run_id,
                              const std::string &file_name,
                              const std::string &text) {
    bool ok = true;
    if (!json_path.empty() && !atomic_write_text(json_path, text)) {
        fprintf(stderr, "FATAL: failed writing JSON report\n");
        ok = false;
    }
    if (!runs_dir.empty()) {
        const std::string rdir = runs_dir + "/" + run_id;
        mkdir(runs_dir.c_str(), 0755);
        mkdir(rdir.c_str(), 0755);
        if (!atomic_write_text(rdir + "/" + file_name, text)) {
            fprintf(stderr, "FATAL: failed writing versioned JSON report\n");
            ok = false;
        }
    }
    return ok;
}

// The fields of a report after its header, "error" and "report_write", as lines that end in ",\n"
// but the last, which ends in "\n". `passed` is what the report says, which is false when a copy
// of it could not be written. Empty when there are none.
using ReportBody = std::function<std::string(bool passed)>;

// Writes a run's report under runs_dir/run_id and to json_path; either path may be empty.
// `passed` is what the run found and `error` its error object, or null. A report that could not
// be written is a failure of its own, said apart from whatever the run found: the run's own
// result is "passed" and "error", and "report_write" says which copies were written. The copy in
// the runs directory is written first and is this run's own, so it can be rewritten. json_path is
// written once, with what the runs directory's copy came to. False, after saying so, when a copy
// could not be written: the copy that could be says the run failed and which copy is missing.
inline bool persist_run_report(const RunHeader &header,
                               const std::string &json_path,
                               const std::string &runs_dir,
                               const std::string &file_name,
                               bool passed,
                               const std::string &error,
                               const ReportBody &body) {
    const bool want_json = !json_path.empty(), want_runs = !runs_dir.empty();
    const auto render = [&](bool json_written, bool runs_written) {
        const bool written = json_written && runs_written;
        const bool says_passed = passed && written;
        const auto written_json = [](bool wanted, bool ok) { return wanted ? (ok ? "true" : "false") : "null"; };
        std::string js = header_json(header, says_passed);
        js += "  \"error\": ";
        if (passed && !written) {
            js += error_json("report", json_written ? "runs_dir" : "json",
                             std::string("every comparison passed, but the copy of this report ") +
                                 (json_written ? "under --runs-dir" : "at --json") + " could not be written");
        } else {
            js += error;
        }
        js += ",\n  \"report_write\": {\"json\": " + std::string(written_json(want_json, json_written)) +
              ", \"runs_copy\": " + written_json(want_runs, runs_written) + "}";
        const std::string fields = body ? body(says_passed) : std::string();
        return js + (fields.empty() ? "\n" : ",\n" + fields) + "}\n";
    };
    const std::string complete = render(true, true);
    const std::string runs_file = runs_dir + "/" + header.run_id + "/" + file_name;
    const bool runs_ok = !want_runs || write_run_reports("", runs_dir, header.run_id, file_name, complete);
    if (!runs_ok) {
        if (want_json) write_run_reports(json_path, "", header.run_id, file_name, render(true, false));
        fprintf(stderr, "FAIL [report]: the copy of this run's report under --runs-dir could not be written\n");
        return false;
    }
    if (!want_json || write_run_reports(json_path, "", header.run_id, file_name, complete)) return true;
    // The runs directory's copy says every copy was written: it is rewritten to say which was
    // not, or removed when that fails too.
    if (want_runs && !write_run_reports("", runs_dir, header.run_id, file_name, render(false, true))) {
        unlink(runs_file.c_str());
    }
    fprintf(stderr, "FAIL [report]: this run's report could not be written to --json\n");
    return false;
}

// Writes the report of a run that stopped before its comparisons finished, as persist_run_report
// writes every report. `message` must already be redacted.
inline bool write_failure_report(const RunHeader &header,
                                 const std::string &json_path,
                                 const std::string &runs_dir,
                                 const std::string &file_name,
                                 const std::string &stage,
                                 const std::string &field,
                                 const std::string &message) {
    return persist_run_report(header, json_path, runs_dir, file_name, /*passed=*/false,
                              error_json(stage, field, message), [&](bool) {
                                  return header.mode == "full" ? std::string("  \"gate_closed\": false\n")
                                                               : std::string();
                              });
}

struct StrictArgResult {
    bool ok = true;
    std::string error_field;
    std::string error_message;
    // A malformed invocation must not overwrite an input named by a later duplicate option.
    std::vector<std::string> repeated_values;
};

class StrictArgParser {
public:
    static StrictArgResult parse(int argc,
                                 char **argv,
                                 const std::vector<std::pair<const char *, std::string *>> &options,
                                 std::vector<bool> *out_seen = nullptr) {
        StrictArgResult res;
        std::vector<bool> seen(options.size(), false);
        const auto refuse = [&](const char *option, const std::string &why) {
            if (!res.ok) return;
            res.ok = false;
            res.error_field = option + 2;
            res.error_message = "option " + std::string(option) + " " + why;
        };

        for (int i = 1; i < argc; ++i) {
            size_t match = options.size();
            for (size_t j = 0; j < options.size(); ++j) {
                if (strcmp(argv[i], options[j].first) == 0) {
                    match = j;
                    break;
                }
            }
            if (match == options.size()) {
                if (res.ok) {
                    res.ok = false;
                    res.error_field = "arguments";
                    res.error_message = strncmp(argv[i], "--", 2) == 0
                                            ? "unknown option"
                                            : ("argument " + std::to_string(i) + " is not an option");
                }
                continue;
            }
            const bool repeated = seen[match];
            seen[match] = true;
            if (i + 1 >= argc || strncmp(argv[i + 1], "--", 2) == 0) {
                refuse(argv[i], "needs a value");
                continue;
            }
            const char *value = argv[++i];
            if (repeated) {
                refuse(options[match].first, "is given more than once");
                if (strcmp(options[match].first, "--json") && strcmp(options[match].first, "--runs-dir"))
                    res.repeated_values.emplace_back(value);
                // Recover a destination after a missing first value so usage errors replace stale reports.
                if (options[match].second->empty()) *options[match].second = value;
            } else if (*value == '\0') {
                refuse(options[match].first, "needs a value that is not empty");
            } else {
                *options[match].second = value;
            }
        }
        if (out_seen) *out_seen = std::move(seen);
        return res;
    }
};

}  // namespace stbl::metal::compute::report
