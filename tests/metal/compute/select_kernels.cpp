#pragma STDC FP_CONTRACT OFF

// Pure C++17 host-only kernel selection decision tool for Phase 2.7.
// Independently validates the full checkpoint gate report, two selection run reports,
// and an optional session manifest, recomputing quantiles and Section 1 gates from raw
// serialized samples without Metal or a checkpoint on disk.

#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "report.h"
#include "selection_output.h"
#include "selection_contract.h"
#include "selection_eval.h"

namespace {

using namespace stbl::metal::compute::report;
using namespace stbl::metal::compute::selection;

std::string render_decision_report(const RunHeader &header,
                                   bool says_passed,
                                   const std::string &error_json,
                                   const std::string &report_write_json,
                                   const SelectionDecision &dec,
                                   const std::string &full_sha,
                                   const std::string &run1_sha,
                                   const std::string &run2_sha,
                                   const std::string *session_sha,
                                   const PathRedactor &redact) {
    std::ostringstream js;
    js << header_json(header, says_passed);
    js << "  \"error\": " << error_json << ",\n";
    js << "  \"report_write\": " << report_write_json << ",\n";
    if (!says_passed && dec.outcome == Outcome::kDecided) {
        // Preserve raw recomputations while withholding promotion on a failed publication.
        SelectionDecision pending = dec;
        pending.outcome = Outcome::kOpen;
        pending.decision_kind = "report_write_failed";
        pending.decision_open = true;
        pending.passed = pending.has_selected_pair = false;
        pending.bf16_speedups.clear();
        pending.sublayer_regressions.clear();
        pending.host_costs.clear();
        js << decision_body_json(pending, full_sha, run1_sha, run2_sha, session_sha, redact);
    } else {
        js << decision_body_json(dec, full_sha, run1_sha, run2_sha, session_sha, redact);
    }
    js << "}\n";
    return js.str();
}

}  // namespace

int main(int argc, char **argv) {
    std::string full_report_path, run1_path, run2_path, session_manifest_path, json_path, runs_dir;

    const std::vector<std::pair<const char *, std::string *>> options = {
        {"--full-report", &full_report_path},
        {"--run1", &run1_path},
        {"--run2", &run2_path},
        {"--session-manifest", &session_manifest_path},
        {"--json", &json_path},
        {"--runs-dir", &runs_dir},
    };
    std::vector<bool> seen;
    const StrictArgResult arg_res = StrictArgParser::parse(argc, argv, options, &seen);
    const bool has_session_flag = seen.size() > 3 && seen[3];

    RunHeader header;
    header.schema_version = kSelectionSchemaVersion;
    header.payload_version = kSelectionPayloadVersion;
    header.kind = kKindSelectionDecision;
    header.run_id = make_fresh_run_id();
    header.started_utc = utc_now_iso();
    header.mode = "select";
#ifdef STBL_REPO_REVISION
    header.repo_revision = STBL_REPO_REVISION;
#else
    header.repo_revision = "unknown";
#endif
    const std::string report_name = "phase2-kernel-selection.json";

    PathRedactor redact;
    redact.add(full_report_path, "<full-report>");
    redact.add(run1_path, "<run1>");
    redact.add(run2_path, "<run2>");
    redact.add(session_manifest_path, "<session-manifest>");
    redact.add(json_path, "<json>");
    redact.add(runs_dir, "<runs-dir>");
    redact.add_cwd_and_home();

    const std::vector<std::string> inputs = {full_report_path, run1_path, run2_path, session_manifest_path};
    LatestReport latest(json_path, header.run_id);
    bool conflict = false;
    const bool claimed = latest.prepare(inputs, arg_res, runs_dir, conflict);

    SelectionDecision dec;
    std::string full_bytes, run1_bytes, run2_bytes, sess_bytes;
    std::string full_sha, run1_sha, run2_sha, sess_sha;

    auto persist_failure = [&](const char *stage, const std::string &field, const std::string &message, int code) -> int {
        header.finished_utc = utc_now_iso();
        fprintf(stderr, "FAIL [%s]: %s\n", stage, redact.apply(message).c_str());
        const std::string err_json = "{\"stage\": " + json_escape(stage) +
                                     ", \"field\": " + json_escape(field) +
                                     ", \"message\": " + json_escape(redact.apply(message)) + "}";
        ReportWriteStatus ws;
        persist_two_copy_report(
            latest, runs_dir, header.run_id, report_name, /*run_passed=*/false, err_json,
            [&](bool says_passed, const std::string &eff_err, const std::string &rw_json) {
                return render_decision_report(
                    header, says_passed, eff_err, rw_json, dec, full_sha, run1_sha, run2_sha,
                    has_session_flag ? &sess_sha : nullptr, redact);
            },
            ws);
        return code;
    };

    if (!arg_res.ok) {
        return persist_failure("usage", arg_res.error_field, arg_res.error_message, 2);
    }
    if (full_report_path.empty() || run1_path.empty() || run2_path.empty()) {
        return persist_failure(
            "usage", "",
            "usage: select_kernels --full-report FILE --run1 FILE --run2 FILE [--session-manifest FILE] [--json FILE] [--runs-dir DIR]",
            2);
    }

    if (conflict) return persist_failure("usage", "json", "output conflicts with a protected input or archive", 2);
    if (!claimed) return persist_failure("report", "json", "could not claim the latest report", 1);

    // Read independent evidence even after a missing file, so a surviving control
    // failure cannot be hidden by an earlier I/O error. Keep the first diagnostic.
    std::string failed_field;
    const auto read_input = [&](const std::string &path, const char *field, std::string &bytes, std::string &sha) {
        std::string err;
        if (read_file_bytes(path, bytes, err)) {
            sha = sha256_hex(bytes);
        } else {
            bytes.clear();
            if (failed_field.empty()) failed_field = field;
        }
    };
    read_input(full_report_path, "full_report", full_bytes, full_sha);
    read_input(run1_path, "run1", run1_bytes, run1_sha);
    read_input(run2_path, "run2", run2_bytes, run2_sha);
    if (has_session_flag) read_input(session_manifest_path, "session_manifest", sess_bytes, sess_sha);

    dec = evaluate_selection(full_bytes, full_sha, run1_bytes, run1_sha, run2_bytes, run2_sha,
                             has_session_flag ? &sess_bytes : nullptr, SelectionPolicy::production());

    if (!failed_field.empty()) {
        dec.issues.insert(dec.issues.begin(), {Outcome::kOpen, "read_input", failed_field,
                                               "could not read the requested evidence file"});
    }
    if (dec.has_full_gate) {
        header.seed = dec.full_gate.seed;
        header.checkpoint = dec.full_gate.checkpoint;
    } else if (dec.has_run1) {
        header.seed = dec.run1.seed;
        header.checkpoint = dec.run1.checkpoint;
    } else if (dec.has_run2) {
        header.seed = dec.run2.seed;
        header.checkpoint = dec.run2.checkpoint;
    }

    header.finished_utc = utc_now_iso();
    const bool ok = (dec.outcome == Outcome::kDecided);
    std::string err_json = "null";
    if (!ok) {
        const std::string stage = dec.issues.empty() ? "selection" : dec.issues[0].stage;
        const std::string field = dec.issues.empty() ? "" : dec.issues[0].field;
        const std::string msg = dec.issues.empty() ? "kernel selection did not reach a decision" : dec.issues[0].message;
        err_json = "{\"stage\": " + json_escape(stage) +
                   ", \"field\": " + json_escape(field) +
                   ", \"message\": " + json_escape(redact.apply(msg)) + "}";
        fprintf(stderr, "FAIL [%s]: %s\n", stage.c_str(), redact.apply(msg).c_str());
    }

    ReportWriteStatus ws;
    const bool wrote = persist_two_copy_report(
        latest, runs_dir, header.run_id, report_name, ok, err_json,
        [&](bool says_passed, const std::string &eff_err, const std::string &rw_json) {
            return render_decision_report(
                header, says_passed, eff_err, rw_json, dec, full_sha, run1_sha, run2_sha,
                has_session_flag ? &sess_sha : nullptr, redact);
        },
        ws);

    if (!ok || !wrote) {
        return 1;
    }
    printf("select_kernels: PASS (selected_pair=%s, decision_kind=%s)\n",
           pair_name(dec.selected_pair), dec.decision_kind.c_str());
    return 0;
}
