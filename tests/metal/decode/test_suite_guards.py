"""What must not pass as a clean suite session: code edited between runs, hidden overrides, results
of another build, and timings without evidence. Uses the stand-in of test_suite_check3.py.

Usage: test_suite_guards.py        (Python, NumPy and git, on any host with POSIX file locks)
"""
import argparse
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import run_decode_session
import run_suite_session as session
from test_suite_check3 import fixture, invoker
from test_suite_session import git

QUIET = dict(compressions=0, pageouts=0, swapins=0, swapouts=0, swap_used_mb=1.0)


def test_check3_overrides(tmp):
    """Check 3 refuses every setting that changes the default protocol, before the first run."""
    *_, calls, env, options = fixture(tmp)
    invoke = invoker(env)

    def full(*args, **kwargs):
        return invoke("check3", "--out", tmp / "out", *options, *args, **kwargs)

    # The suite reads an empty STBL_PREFILL_LAYERWISE as off, so empty is no default.
    full(error="unset STBL_PREFILL_LAYERWISE", STBL_PREFILL_LAYERWISE="")
    full(error="unset MTL_SHADER_VALIDATION", MTL_SHADER_VALIDATION="1")
    full("--allow-changes", error="unrecognized arguments")
    assert not calls.exists() and not (tmp / "out/session.json").exists()


def test_edit_between_runs(tmp):
    """A run of edited sources is run again, even when the edit is gone by the end."""
    root, _, model, _, calls, env, options = fixture(tmp)
    # The stand-in edits its own checkout during the first run with drafts.
    source = root / "stbl/run.py"
    source.write_text(source.read_text(encoding="utf-8") + '''
if os.environ.get("EDIT") and draft:
    Path("stbl/run.py").open("a").write("# edited")
''', encoding="utf-8")
    git(root, "commit", "-qam", "test: edit during a run")
    invoke, out = invoker(env), tmp / "out"

    def short(*args, **kwargs):
        return invoke("run", "--compare-drafts", "--samples", "c-hashtable", "--tokens", "8", "--out", out, *options, *args, **kwargs)

    short(error="tracked files", EDIT="1")
    assert [r.get("pending", False) for r in session.load(out / "session.json")["runs"]] == [False, True]
    short("--resume", error="local changes")
    git(root, "checkout", "-q", "--", "stbl/run.py")
    (model / ".DS_Store").write_bytes(b"Finder")  # does not change the checkpoint
    short("--resume")
    invoke("check", out)
    assert len(calls.read_text().splitlines()) == 5  # four runs and the one repeated
    assert "attempts run again: 1." in (out / "session.md").read_text(encoding="utf-8")


def test_changed_suite(tmp):
    """A modified suite cannot carry the name of Check 2 or hide behind the revision."""
    root, *_, env, options = fixture(tmp)
    with open(root / session.BENCH_SUITE, "a", encoding="utf-8") as f:
        f.write("# changed\n")
    invoke, out = invoker(env), tmp / "out"
    invoke("run", "--compare-drafts", "--allow-changes", "--out", out, *options, STBL_X="1")
    report, text = session.load(out / "session.json"), (out / "session.md").read_text(encoding="utf-8")
    assert report["check"] is None and "Custom short run" in text and "` with local changes" in text and "`STBL_X=1`" in text
    invoke("check", out)
    session.save(out, {**report, "check": 2})
    invoke("check", out, error="Check 2 requires a clean checkout")


def test_check1_of_another_build(tmp):
    """Checks 1 and 2 share a directory only when they ran the same build."""
    *_, env, options = fixture(tmp)
    invoke, out = invoker(env), tmp / "out"
    invoke("run", "--compare-drafts", "--samples", "c-hashtable", "--tokens", "8", "--out", out, *options)
    report = session.load(out / "session.json")
    check1 = {"schema": "stbl-check1", "schema_version": 1, "environment": report["environment"], "library_sha256": report["library_sha256"],
              "tokens": 8, "runs": [{"exit": 0, "npz_sha256": "a"}] * 2, "same_tokens": True, "same_bytes": True, "compare": ["same 8 tokens"]}
    session.write(out / "check1.json", check1)
    invoke("check", out)
    for stale in ({"library_sha256": "0" * 64}, {"environment": {**report["environment"], "revision": "0" * 40}}):
        session.write(out / "check1.json", {**check1, **stale})
        invoke("check", out, error="another revision or library")


def test_production_busy_pattern(tmp):
    """Without --busy, both speed checks see another suite. The process list is replaced: a real
    process with such a name would stop the other sessions of this machine."""
    *_, calls, env, options = fixture(tmp)
    at = options.index("--busy")
    del options[at:at + 2]
    listing = f"{os.getpid()} python3 scripts/bench_suite.py run own\n1 python3 -B scripts/bench_suite.py run /private/out chat\n"
    for action in ("run", "check3"):
        errors = io.StringIO()
        argv = list(map(str, ["runner", action, "--out", tmp / action, *options]))
        with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", argv), contextlib.redirect_stderr(errors), \
                patch.object(run_decode_session, "output", return_value=listing):
            assert session.main() == 1
        assert "not quiet after 0.0 s: bench_suite.py" in errors.getvalue() and "/private" not in errors.getvalue(), errors.getvalue()
        assert not calls.exists() and not (tmp / action / "session.json").exists()


def test_vm_preflight(tmp):
    args = argparse.Namespace(busy="matcher", quiet_seconds=0, allow_busy=False, vm_quiet_seconds=5,
                              allow_battery=False, root=tmp)
    with patch.object(session, "busy", return_value=[]), patch.object(session, "sample", return_value={}), \
            patch.object(session.subprocess, "run") as launch:
        try:
            session.measured(args, [], {}, tmp / "log")
            raise AssertionError("started without VM counters")
        except ValueError as exc:
            assert "preflight" in str(exc)
        launch.assert_not_called()

    machine = dict(power="AC", thermal_warning=False, load_average=0)
    with patch.object(session, "busy", return_value=[]), patch.object(session, "environment", return_value=machine), \
            patch.object(session, "wait_for_vm_quiet", return_value={"stable_seconds": 5}) as wait, \
            patch.object(session, "sample", side_effect=[QUIET, dict(QUIET, pageouts=1)]):
        record, _ = session.measured(args, [sys.executable, "-c", "pass"], {}, tmp / "log")
        wait.assert_called_once_with(session.sample, 5)
    assert record["vm_preflight"]["stable_seconds"] == 5
    assert session.timing_flags(dict(record, decode_tok_s=1, prefill_tok_s=1)) == ["memory pressure"]

    with patch.object(session, "busy", side_effect=[[], ["matcher"]]), patch.object(session, "wait_for_vm_quiet"):
        try:
            session.measured(args, [], {}, tmp / "log")
            raise AssertionError("started despite a competing job during preflight")
        except session.Refused as exc:
            assert "not quiet" in str(exc)


def test_timing_evidence(tmp):
    """A timing is valid only when the host reported its power source and thermal state."""
    record = dict(power="AC", power_at_end="AC", thermal_warning=False, thermal_warning_at_end=False, memory=[QUIET, QUIET], busy=[],
                  memory_growth=session.growth(QUIET, QUIET), most_swap_used_mb=1.0, decode_tok_s=20.0, prefill_tok_s=20.0)
    assert session.timing_flags(record) == []
    assert session.timing_flags({**record, "power_at_end": "unknown"}) == ["power source unavailable"]
    assert session.timing_flags({**record, "thermal_warning": None}) == ["thermal state unavailable"]
    root = tmp / "no-repository"
    root.mkdir()
    with patch.dict(os.environ, {"GIT_CEILING_DIRECTORIES": str(tmp)}):
        assert session.local_changes(str(root)) is None  # a failing git is not a clean checkout


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_") and callable(f)]
    for test in tests:
        with tempfile.TemporaryDirectory() as directory:
            test(Path(directory))
    print(f"PASS test_suite_guards: {len(tests)} tests")
