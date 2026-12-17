#pragma once

// Report helpers shared by the Phase 2 compute tests. They exist so that every exit of a test
// run leaves a report that parses, says what happened in this run, and names no local path.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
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

}  // namespace stbl::metal::compute::report
