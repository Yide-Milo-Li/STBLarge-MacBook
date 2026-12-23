"""Check that decode detects isolated changes to the device forward.

Run with --dry-run to check the mutation sites, or -- RUNNER [ARGS ...] to
build and test each tree. The runner starts in a fresh copy of stbl/ and
tests/metal/. Use absolute paths for external tools and fixtures. A {root}
argument expands to this copy's root. The script appends decode's forward,
rollback and fault options. Supply a multi-layer fixture and at least eight IDs.

STBL_MUTATION_SOURCE names the one changed source relative to the root, or
is empty for the clean run. An out-of-tree build may replace just that object
in a clean build. Never reuse another mutant's object based on timestamps.
Send build logs to stdout, exit 2 on build or setup failure, and otherwise
propagate decode's exit code and stderr (only its FAILED line on mismatch).
With --mtp, the runner receives --mtp-test and runs test_mtp_decoder against
the converted --write-mtp-fixture checkpoint instead of decode.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
MODEL = Path("stbl/models/qwen4_moe/metal")
FORWARD = ("--forward", "8")
LEASE = (*FORWARD, "--fault", "early_release:0:0")
LOCATION = r" differs at position \d+ layer \d+"
IGNORE = shutil.ignore_patterns("build", "__pycache__", "*.o", "*.so", "*.dylib")

CASES = (
    ("gdn-fold", "gdn_columns.cpp", "recurrence(s, view, keep);", "recurrence(s, view, 1);",
     FORWARD, "forward GDN state" + LOCATION),
    ("qsa-prefix", "qsa_columns.cpp", "row.position += i;", "row.position += kForwardWidth - 1;",
     FORWARD, "forward attention output" + LOCATION),
    ("qsa-missing-values", "qsa_columns.cpp", "!project(kvrow, w.v, values)", "false",
     (*FORWARD, "--forced", "1"), "forward attention output" + LOCATION),
    ("qsa-missing-pool", "qsa_columns.cpp", "if ((pos + 1) % s.index_ratio == 0)", "if (false)",
     (*FORWARD, "--forced", "1"), "forward QSA state" + LOCATION),
    ("deferred-fold", "decoder.cpp", "encode_fold(fold, batch, err)", "encode_fold(0, batch, err)",
     ("--forward", "3"), "forward GDN state" + LOCATION),
    # Only an incomplete group survives in the canonical QSA ring.
    ("qsa-ring", "qsa_columns.cpp", "pending + i * slot, slot);", "pending, slot);",
     ("--forward", "3"), "forward QSA state" + LOCATION),
    ("ple-history", "ple_columns.cpp", "at(history, i * bytes), ple_ring_bytes(s)", "history, ple_ring_bytes(s)",
     FORWARD, "forward PLE output" + LOCATION),
    ("ple-ring", "ple_columns.cpp", "pending + i * bytes, bytes);", "pending, bytes);",
     FORWARD, "forward PLE state" + LOCATION),
    # Keep the bound expert and its destination valid, but feed it rank zero's activation.
    ("moe-rank", "forward.cpp", "const auto &view = down ? p.down[pair.rank] : p.gate_up[pair.rank];",
     "auto view = down ? p.down[pair.rank] : p.gate_up[pair.rank]; if (down) view.input = p.down[0].input;",
     FORWARD, "forward MoE output" + LOCATION),
    ("rollback", "forward.cpp", "position_ -= pending_ - keep;", "position_ -= 0;",
     (*FORWARD, "--rollback", "random"), r"forward rollback position differs at position \d+"),
    ("wrong-lease", "decoder.cpp", "lease_layer_ != layer || lease_position_ != position_", "lease_position_ != position_",
     LEASE, "encoding without the layer's lease was not refused"),
    ("wrong-position", "decoder.cpp", "lease_position_ != position_ || ", "",
     LEASE, "a lease from another position was accepted"),
    ("early-release", "decoder.cpp", "if (!lease_read_) {", "if (!lease_read_ && !columns_) {",
     LEASE, "the early release was not refused once"),
    ("stale-binding", "decoder.cpp", "attempt != 0 || !reads_slots", "attempt > 1 || !reads_slots",
     (*FORWARD, "--stale-binding", "0:0:2"), "the stale binding did not fail its token"),
)


MTP = ("--mtp-test",)
MTP_CASES = (
    ("mtp-block", "mtp_decoder.cpp", "if (!bit)", "if (false)", MTP, r"draft mismatch at depth \d+"),
    ("mtp-prefix", "mtp_decoder.cpp", "config_.limit_rows ? reference::draft_rows(s, history) : s.vocab",
     "s.vocab", MTP, r"draft mismatch at depth \d+"),
    ("mtp-gap", "mtp_decoder.cpp", "margins_.push_back(p.margin)", "margins_.push_back(0)",
     MTP, "automatic draft fit mismatch"),
    ("mtp-retry", "mtp_decoder.cpp", "if (round.last) break;", "", MTP, "a retry projected more than it offered"),
    ("mtp-columns-carry", "mtp_decoder.cpp", "h + carry_.size());", "h);", MTP, r"(draft mismatch at depth|state differs for a block) .*"),
    ("mtp-columns-fold", "mtp_decoder.cpp", "fold_qsa_columns(m.shape(), m.qsa_view(0), count);", "", MTP,
     r"(draft mismatch at depth|state differs for a block) .*"),
    ("mtp-columns-embedding", "mtp_decoder.cpp", "dst + size_t{i} * bytes", "dst", MTP,
     r"(draft mismatch at depth|state differs for a block) .*"),
)


def check(runner, options, case=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for name in ("stbl", "tests/metal"):
            shutil.copytree(ROOT / name, root / name, ignore=IGNORE)
        label, source, expected = "baseline " + " ".join(options), "", ""
        if case:
            label, filename, old, new, _, diagnostic = case
            source = (MODEL / filename).as_posix()
            path = root / source
            data = path.read_bytes()
            if data.count(old.encode()) != 1:
                raise RuntimeError(f"{label} needs exactly one mutation site in {source}")
            path.write_bytes(data.replace(old.encode(), new.encode()))
            expected = ("FAIL " if options == MTP else "FAILED ") + diagnostic
        if not runner:
            print(f"staged {label} in {source}")
            return

        cmd = [arg.replace("{root}", str(root)) for arg in runner]
        result = subprocess.run([*cmd, *options], cwd=root, env={**os.environ, "STBL_MUTATION_SOURCE": source},
                                capture_output=True, text=True, timeout=1800)
        failure = result.stderr.strip()
        status = 1 if case else 0
        if result.returncode != status or not re.fullmatch(expected, failure):
            tail = (result.stdout + result.stderr)[-1200:]
            raise RuntimeError(f"{label} expected exit {status} and {expected!r}, got exit {result.returncode}: {tail}")
        print(f"caught {label}: {failure}" if case else f"passed {label}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--case", action="append", choices=[c[0] for c in CASES + MTP_CASES])
    parser.add_argument("runner", nargs="*")
    args = parser.parse_args()
    if args.dry_run == bool(args.runner):
        parser.error("supply either --dry-run or a runner command")
    cases = [c for c in (MTP_CASES if args.mtp else CASES) if not args.case or c[0] in args.case]
    if args.case and len(cases) != len(set(args.case)):
        parser.error("choose cases from the selected suite")
    if args.runner:
        for options in dict.fromkeys(c[4] for c in cases):
            check(args.runner, options)
    for case in cases:
        check(args.runner, case[4], case)


if __name__ == "__main__":
    main()
