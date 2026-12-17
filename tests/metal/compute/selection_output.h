#pragma once

#include <filesystem>
#include <sys/file.h>

#include "report.h"

namespace stbl::metal::compute::report {

// Check both canonical names (including missing leaves) and existing hard links.
// A checkpoint or store directory protects all of its descendants.
inline bool conflicts_with_input(const std::string &output, const std::vector<std::string> &inputs) {
    if (output.empty()) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto absolute = fs::absolute(output, ec);
    if (ec) return true;
    const auto dest = fs::weakly_canonical(absolute, ec);
    if (ec) return true;
    struct stat dst{};
    const bool exists = stat(output.c_str(), &dst) == 0;
    for (const auto &input : inputs) {
        if (input.empty()) continue;
        struct stat src{};
        if (exists && stat(input.c_str(), &src) == 0 && src.st_dev == dst.st_dev && src.st_ino == dst.st_ino) return true;
        const auto input_path = fs::absolute(input, ec);
        if (ec) return true;
        const auto path = fs::weakly_canonical(input_path, ec);
        if (ec || path == dest) return true;
        if (fs::is_directory(path, ec)) {
            const auto rel = dest.lexically_relative(path);
            if (!rel.empty() && *rel.begin() != "..") return true;
        }
    }
    return false;
}

// Claim and publish under a short directory lock. No lock spans input reads,
// compilation or timing. A later claim supersedes the old writer, including
// when the old writer is trying to publish a failure after an archive error.
class LatestReport {
    std::string path_, marker_, token_;
    bool claimed_ = false;
    bool archive_safe_ = true;

    struct Lock {
        int fd;
        explicit Lock(const std::string &path) {
            auto parent = std::filesystem::path(path).parent_path();
            fd = open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY);
            if (fd >= 0 && flock(fd, LOCK_EX) != 0) {
                close(fd);
                fd = -1;
            }
        }
        ~Lock() { if (fd >= 0) close(fd); }
    };

    std::string owner() const {
        char buf[256];
        const ssize_t n = readlink(marker_.c_str(), buf, sizeof buf);
        return n > 0 ? std::string(buf, static_cast<size_t>(n)) : "";
    }

public:
    LatestReport(const std::string &path, const std::string &run_id)
        : path_(path), marker_(path + ".selection-owner"), token_("stbl-run-" + run_id) {}
    LatestReport(const LatestReport &) = delete;
    LatestReport &operator=(const LatestReport &) = delete;

    bool wanted() const { return !path_.empty(); }

    bool archive_safe() const { return archive_safe_; }

    // Protect all explicitly named inputs, including values on a rejected command line.
    bool prepare(std::vector<std::string> inputs, const StrictArgResult &args, const std::string &runs_dir,
                 bool &conflict) {
        inputs.insert(inputs.end(), args.repeated_values.begin(), args.repeated_values.end());
        archive_safe_ = !conflicts_with_input(runs_dir, inputs);
        if (!runs_dir.empty()) inputs.push_back(runs_dir);
        const bool unsafe_latest = conflicts_with_input(path_, inputs);
        conflict = !archive_safe_ || unsafe_latest;
        return !unsafe_latest && claim(inputs);
    }

    // The marker is a private, dangling symlink. Never replace an unrelated file.
    bool claim(const std::vector<std::string> &inputs) {
        if (!wanted()) return true;
        Lock lock(path_);
        if (lock.fd < 0 || conflicts_with_input(path_, inputs) || conflicts_with_input(marker_, inputs)) return false;
        struct stat st{};
        if (lstat(path_.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) return false;
        if (lstat(marker_.c_str(), &st) == 0) {
            if (owner().compare(0, 9, "stbl-run-") != 0 || unlink(marker_.c_str()) != 0) return false;
        }
        if (symlink(token_.c_str(), marker_.c_str()) != 0) return false;
        if (unlink(path_.c_str()) != 0 && errno != ENOENT) {
            unlink(marker_.c_str());
            return false;
        }
        claimed_ = true;
        return true;
    }

    bool publish(const std::string &text) {
        if (!claimed_) return false;
        Lock lock(path_);
        if (lock.fd < 0 || owner() != token_) return false;
        struct stat st{};
        const bool ok = lstat(path_.c_str(), &st) != 0 && errno == ENOENT && atomic_write_text(path_, text);
        unlink(marker_.c_str());
        claimed_ = false;
        return ok;
    }

    ~LatestReport() {
        if (!claimed_) return;
        Lock lock(path_);
        if (lock.fd >= 0 && owner() == token_) unlink(marker_.c_str());
    }
};

struct ReportWriteStatus {
    bool json_wanted = false;
    bool json_written = false;
    bool runs_wanted = false;
    bool runs_written = false;
};

// Persists a report to --runs-dir/<run_id>/<file_name> first and then --json, matching the
// test_real.cpp durability contract: a write failure of either destination records report_write
// on the surviving copy, keeps any prior error on failed runs, and never removes a newer report
// placed at --json by another process.
template <typename RenderFn>
inline bool persist_two_copy_report(LatestReport &latest,
                                    const std::string &runs_dir,
                                    const std::string &run_id,
                                    const std::string &file_name,
                                    bool run_passed,
                                    const std::string &error_json,
                                    const RenderFn &render_fn,
                                    ReportWriteStatus &out_status) {
    const bool want_json = latest.wanted();
    const bool want_runs = !runs_dir.empty();
    out_status = ReportWriteStatus{};
    out_status.json_wanted = want_json;
    out_status.runs_wanted = want_runs;

    const auto flag_json = [](bool wanted, bool ok) -> std::string {
        return wanted ? (ok ? "true" : "false") : "null";
    };
    const auto make_rw_json = [&](bool j_ok, bool r_ok) -> std::string {
        return "{\"json\": " + flag_json(want_json, j_ok) + ", \"runs_copy\": " + flag_json(want_runs, r_ok) + "}";
    };
    const auto make_report_err = [&](const char *field, const std::string &msg) -> std::string {
        return "{\"stage\": \"report\", \"field\": " + json_escape(field) +
               ", \"message\": " + json_escape(msg) + "}";
    };

    const std::string complete = render_fn(run_passed, error_json, make_rw_json(true, true));
    const std::string runs_file = runs_dir + "/" + run_id + "/" + file_name;

    if (want_runs) {
        const auto folder = runs_dir + "/" + run_id;
        const bool runs_ok = latest.archive_safe() && (mkdir(runs_dir.c_str(), 0755) == 0 || errno == EEXIST) &&
                             mkdir(folder.c_str(), 0755) == 0 && atomic_write_text(runs_file, complete);
        if (!runs_ok) {
            if (want_json) {
                const std::string eff_err =
                    run_passed ? make_report_err("runs_dir",
                                                 "every check passed, but the copy of this report under --runs-dir could not be written")
                               : error_json;
                const std::string fallback_text = render_fn(false, eff_err, make_rw_json(true, false));
                out_status.json_written = latest.publish(fallback_text);
            }
            fprintf(stderr, "FAIL [report]: the copy of this run's report under --runs-dir could not be written\n");
            return false;
        }
        out_status.runs_written = true;
    }

    if (want_json) {
        if (!latest.publish(complete)) {
            if (want_runs) {
                const std::string eff_err =
                    run_passed ? make_report_err("json",
                                                 "every check passed, but the copy of this report at --json could not be written")
                               : error_json;
                const std::string rewritten = render_fn(false, eff_err, make_rw_json(false, true));
                if (!atomic_write_text(runs_file, rewritten)) {
                    unlink(runs_file.c_str());
                    out_status.runs_written = false;
                }
            }
            fprintf(stderr, "FAIL [report]: this run's report could not be written to --json\n");
            return false;
        }
        out_status.json_written = true;
    }

    return true;
}

}  // namespace stbl::metal::compute::report
