#pragma once

// Report helpers shared by the Phase 2 compute tests. They exist so that every exit of a test
// run leaves a report that parses, says what happened in this run, and names no local path.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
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

inline bool atomic_write_text(const std::string &path, const std::string &text) {
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(getpid()));
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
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
};

// The opening fields of a report, shared by a full report and a failure report. Ends after a
// trailing ",\n" so the caller continues with its own fields.
inline std::string header_json(const RunHeader &h, bool passed) {
    std::string js = "{\n";
    js += "  \"schema_version\": " + std::to_string(kSchemaVersion) + ",\n";
    js += "  \"kind\": " + json_escape(h.kind) + ",\n";
    js += "  \"run_id\": " + json_escape(h.run_id) + ",\n";
    js += "  \"started_utc\": " + json_escape(h.started_utc) + ",\n";
    js += "  \"finished_utc\": " + json_escape(utc_now_iso()) + ",\n";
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

// The whole report of a run that stopped before its comparisons finished. `message` must
// already be redacted.
inline std::string failure_report_json(const RunHeader &h,
                                       const std::string &stage,
                                       const std::string &field,
                                       const std::string &message) {
    std::string js = header_json(h, /*passed=*/false);
    if (h.mode == "full") js += "  \"gate_closed\": false,\n";
    js += "  \"error\": {\"stage\": " + json_escape(stage) + ", \"field\": " + json_escape(field) +
          ", \"message\": " + json_escape(message) + "}\n";
    js += "}\n";
    return js;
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

}  // namespace stbl::metal::compute::report
