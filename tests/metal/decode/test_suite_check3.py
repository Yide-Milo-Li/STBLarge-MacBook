"""Exercise the unchanged upstream CLI in a temporary checkout with a CPU stand-in."""
import argparse
import contextlib
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

from cache_policy import m5_defaults
import capacity_scan
import run_suite_session as session
from test_capacity_scan import ScanTests, legacy, previous
from test_suite_entry import bench_suite
from test_suite_session import git

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# bench_suite imports run.py from the selected library's directory. Substitute only
# its model, library and clock so the real decode loop and summary run in subprocesses.
ENGINE = r'''
import __main__ as suite
import ctypes
import itertools
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from test_suite_entry import Tok, ZeroDraft, exported, model, no_proc

_, _, out, name, *_ = sys.argv
draft = os.environ["SUITE_NOSPEC"] == "0"
assert os.environ["STBL_DSPARK"] == str(int(draft))
with open(os.environ["CALLS"], "a") as f:
    print(json.dumps([name, draft, sys.argv[4:], os.getpid()]), file=f)
if os.environ.get("FAIL") == name and draft:
    Path(out, name + ".ids.json").write_text("unfinished")
    sys.exit("interrupted by test")

class VerifyCost:
    def fit(self):
        return 0.0, 0.0

    def add(self, *args):
        pass

def drafts_to_verify(*args):
    raise AssertionError("expected lazy drafts")

class Engine(ZeroDraft):
    def do_draft_auto(self, m, token, d, *args):
        d[0] = model(token, len(self.fed))
        return 1

    def do_rollback_path(self, m, keep, *args):
        del self.fed[len(self.fed) - self.last + keep:]
        return 0

# Include first-token EOS, a capped turn followed by another prompt, and a
# long output that actually reaches its official cap.
ends = {"chat": [2], "tau-airline-113": [520], "lbw-en-98": []}.get(name, [6])
if os.environ.get("ALL_RATED") and name == "chat":
    ends = [6]
ctypes.CDLL = lambda path: Engine(exported(), eos_at=ends)
suite.open = no_proc
suite.time = SimpleNamespace(time=lambda: next(clock) / 100.0)
clock = itertools.count()
'''


def fixture(tmp):
    """A git checkout with the real suite over the stand-in, and the options that select it."""
    root, bench, model, calls = tmp / "checkout", tmp / "bench", tmp / "model", tmp / "calls"
    for folder in (root / "scripts", root / "stbl", bench / "inputs", model):
        folder.mkdir(parents=True)
    (model / "config.json").write_text('{"model_type":"qwen4_moe"}')
    shutil.copyfile(ROOT / session.BENCH_SUITE, root / session.BENCH_SUITE)
    (root / "stbl" / "run.py").write_text(ENGINE, encoding="utf-8")
    lib = root / session.METAL
    lib.write_bytes(b"fake library")
    git(root, "init", "-q")
    git(root, "add", "scripts", "stbl/run.py")
    git(root, "commit", "-qm", "test: fixture")
    for s in bench_suite.SUITE:
        turns = [{"ids": [10, 11, 12], "text": ""}]
        if s["cat"] == "agent":
            turns.append({"ids": [20, 21], "text": ""})
        session.write(bench / "inputs" / (s["name"] + ".json"), {**s, "turns": turns})

    env = {k: v for k, v in os.environ.items() if not k.startswith(("SUITE_", "STBL_"))}
    env.update(PYTHONPATH=os.pathsep.join(map(str, (HERE, ROOT / "stbl"))), CALLS=str(calls),
               SUITE_NOSPEC="1", STBL_DSPARK="0", OPENBLAS_NUM_THREADS="1")
    options = ["--root", root, "--bench", bench, "--model", model, "--lib", session.METAL,
               "--pause", "0", "--busy", "(?!)", "--quiet-seconds", "0"]
    return root, bench, model, lib, calls, env, options


def invoker(env):
    """A call of the runner in its own process that must succeed, or fail with the given message."""
    def invoke(*args, error=None, **extra):
        result = subprocess.run([sys.executable, "-B", HERE / "run_suite_session.py", *args],
                                env={**env, **extra}, text=True, capture_output=True)
        if error:
            assert result.returncode != 0 and error in result.stderr and "Traceback" not in result.stderr, result
        else:
            assert result.returncode == 0, result
        return result.stdout
    return invoke


def check_capacity(invoke, short, full):
    """Pass capacity reports from fake workers through the archive check, relabelled and unchanged."""
    suite = session.load(short / "session.json")
    path = short.parent / "capacity.json"
    memory = suite["environment"]["memory_bytes"]
    scans = ScanTests()
    scans.setUp()
    try:
        automatic, explicit, control, long = (
            scans.invoke("--contexts", "32768", *options, memory=memory)[2]
            for options in (("--capacities", "3840", "--expect-default"), ("--capacities", "3840"),
                            ("--capacities", "5120"), ("65536", "--capacities", "3840", "--expect-default")))
        sweep = scans.invoke("--contexts", "32768", "--capacities", "4096", "4608", "5120", memory=memory)[2]
        with patch.object(capacity_scan, "m5_defaults", lambda context: m5_defaults(context, 2)):
            older = previous(scans.invoke("--contexts", "32768", "--capacities", "4096", "--expect-default",
                                          memory=memory)[2])
    finally:
        scans.doCleanups()

    def verify(report, **options):
        session.write(path, {**report, "platform": "darwin"})
        return invoke("check-phase5", short, full, "--capacity-report", path, **options)

    for report in (automatic, older, explicit, control, long, sweep):
        report.update({key: suite[key] for key in ("library_sha256", "config_sha256")})
    assert "32K at 3840 slots (automatic) passed with matching" in verify(automatic)
    assert "32K at 4096 slots (historical automatic) passed with matching" in verify(older)
    assert "32K and 64K at 3840 slots (automatic) passed with matching" in verify(long)
    assert "32K at 5120 slots (explicit) passed with matching" in verify(control)
    # An explicit scan can try several sizes. Only its 5,120-slot pair is the baseline.
    for report in (sweep, previous(sweep), legacy(sweep)):
        assert "32K at 5120 slots (explicit) passed with matching" in verify(report)
    failed = deepcopy(sweep)
    failed["runs"][5].update(status="swap", fits=False)
    verify(failed, error="no full-context fit (swap)")
    off, on, off64, on64 = long["runs"]
    verify(dict(long, runs=[off, on, off64, dict(on64, status="swap", fits=False)]), error="no full-context fit")
    verify(dict(long, runs=[off, on]), error="missing or invalid off/on pair")
    verify(dict(long, runs=[off64, on64], contexts=[65536]), error="expected one MTP off/on pair at context 32768")
    verify(dict(long, runs=[off, on, off64, dict(on64, capacity=4096)]), error="expected automatic capacity")
    verify(dict(long, chip="Other"), error="different chip")
    verify(dict(older, schema_version=4), error="expected automatic capacity of 3840")
    verify(previous(automatic), error="expected historical automatic capacity of 4096")
    verify(explicit, error="expected one MTP off/on pair at context 32768, capacity 5120")
    for report in (automatic, older):
        for row in report["runs"]:
            row["measured"]["prefill"]["parallel_crc"] = 1
        verify(report, error="CRC")
    old = legacy(control)
    assert "32K at 5120 slots (explicit) passed with matching" in verify(old)
    for key in ("expect_default", "library_sha256", "config_sha256"):
        del old[key]
    assert "Legacy scan has no library or config hashes" in verify(old)
    verify({**explicit, "expect_default": True}, error="does not match an automatic capacity of 3840")
    verify(legacy(automatic), error="automatic capacity is unverified")
    verify({**control, "library_sha256": None}, error="missing or invalid library")
    verify({**control, "library_sha256": "0" * 64}, error="another library or model config")


def check_phase5(invoke, short, full):
    """Use the actual paired suite outputs, with a synthetic Mac host and archived Check 1."""
    reports = []
    for path in (short, full):
        report = session.load(path / "session.json")
        report["environment"].update(chip="Apple M5 Pro", os="test", machine="Test Mac", memory_bytes=48 << 30)
        report["settings"] = {"STBL_BACKEND": "metal"}
        report["settings_sha256"] = session.digest(report["settings"])
        session.save(path, report)
        reports.append(report)
    second, third = reports
    invoke("check-phase5", short, full, error="expected paired Check 1")
    arrays = {name: {"dtype": dtype, "shape": shape, "sha256": "1" * 64}
              for name, dtype, shape in (("prompt_ids", "<i8", [2]), ("ids", "<i8", [256]), ("logits", "<f4", [256, 8]))}
    first = {k: second[k] for k in ("environment", "library", "library_sha256", "config_sha256", "model_metadata_sha256")}
    first.update(schema="stbl-check1", schema_version=2, tokens=256, prompt=session.PROMPT, same_arrays=True, same_tokens=True,
                 same_bytes=False, compare=["same 256 tokens"],
                 runs=[dict(exit=0, drafts=draft, arrays=arrays, npz_sha256=str(int(draft)) * 64) for draft in (False, True)])
    session.write(short / "check1.json", first)
    assert "Paired Checks 1" in invoke("check-phase5", short, full)
    invoke("check-phase5", short, full, "--require-cuda", error="pending")
    invoke("check-phase5", short, full, "--require-valid-timing", error="timing is invalid")
    check_capacity(invoke, short, full)
    arrays["logits"]["shape"][0] = 255
    session.write(short / "check1.json", first)
    invoke("check-phase5", short, full, error="invalid logits array")
    arrays["logits"]["shape"][0] = 256
    session.write(short / "check1.json", first)
    for key in ("model_metadata_sha256", "config_sha256", "library_sha256", "settings_sha256", "suite_sha256"):
        session.save(full, {**third, key: "0" * 64})
        invoke("check-phase5", short, full, error=key)
    for field in ("chip", "revision"):
        session.save(full, {**third, "environment": {**third["environment"], field: "other"}})
        invoke("check-phase5", short, full, error=field)
    session.save(full, {**third, "inputs_sha256": {**third["inputs_sha256"], "en-story": "0" * 64}})
    invoke("check-phase5", short, full, error="prepared inputs differ")
    session.save(full, third)
    # Both modes agree inside Check 3, but one token differs from Check 2.
    for run in third["runs"]:
        if run["sample"] == "en-story":
            directory = full / session.run_dir(1, run["drafts"])
            path = directory / "en-story.ids.json"
            ids = session.load(path)
            ids["gen_ids"][0][0] += 1
            session.write(path, ids)
            run.update(session.raw_run(directory, third, "en-story"))
    session.save(full, third)
    invoke("check-phase5", short, full, error="generated prefix or prompt differs")


def run(tmp):
    root, bench, model, lib, calls, env, options = fixture(tmp)
    invoke, out = invoker(env), tmp / "full"
    assert list(session.SUITE.items()) == [(s["name"], (s["cat"], s["tokens"])) for s in bench_suite.SUITE]

    def full(*args, **kwargs):
        return invoke("check3", "--out", out, *options, *args, **kwargs)

    with patch.object(session.platform, "system", return_value="Darwin"):
        def check_selected(expected):
            picked = bench_suite.backends.pick(backend="metal", model=str(model), where=str(root / "stbl"), system="Darwin",
                                               probe=lambda _: (True, "stand-in"))
            assert session.default_lib(root) == expected and Path(picked.lib) == root / expected

        check_selected(session.METAL)
        lib.rename(root / session.LEGACY)
        # The stand-in library links no Metal framework, which backends.py asks of the old file name.
        with patch.object(bench_suite.backends, "legacy_metal", return_value=True):
            check_selected(session.LEGACY)
        (root / session.LEGACY).rename(lib)
        with patch.dict(os.environ, {"STBL_BACKEND": "cuda"}):
            try:
                session.checked_settings(argparse.Namespace(compare_drafts=True, set=[], action="check3"))
                raise AssertionError("accepted another backend")
            except session.Refused as exc:
                assert "STBL_BACKEND" in str(exc)

    for option in ("--tokens", "--rounds", "--samples", "--suite"):
        full(option, "1", error="unrecognized arguments")
    full(error="no SUITE_WARM", SUITE_WARM="keys.json")
    full(error="no SUITE_REPLAY", SUITE_REPLAY="log")
    full(error="unset SUITE_CTX", SUITE_CTX="2048")
    last = bench / "inputs/lbw-zh-95.json"
    original = last.read_bytes()
    session.write(last, {**session.load(last), "tokens": 512})
    full(error="official category")
    assert not calls.exists()
    session.write(last, {**json.loads(original), "src": ["lbw", 98]})
    full(error="official category")
    last.write_bytes(original)

    full(FAIL="py-lru", error="interrupted by test")
    failed = session.load(out / "session.json")
    assert len(failed["runs"]) == 4 and failed["runs"][-1]["pending"] and "summary" not in failed
    invoke("check", out, error="alternating order")
    last.write_bytes(original + b" ")
    full("--resume", error="changed inputs_sha256")
    last.write_bytes(original)
    lib.write_bytes(b"another library")
    full("--resume", error="changed library_sha256")
    lib.write_bytes(b"fake library")
    full("--resume", "--model", tmp / "other", error="changed model")
    raw = out / "run-1/c-hashtable.ids.json"
    data = raw.read_bytes()
    raw.write_bytes(data + b"\n")
    full("--resume", error="ids_sha256")
    raw.write_bytes(data)
    with session.session_lock(out):
        full("--resume", error="another writer")
    assert len(calls.read_text().splitlines()) == 4
    full("--resume")
    full("--resume", error="incomplete version 3")
    report = session.load(out / "session.json")
    commands = list(map(json.loads, calls.read_text().splitlines()))
    assert len(commands) == 27 and len({c[3] for c in commands}) == 27
    assert all("--tokens" not in c[2] for c in commands)
    assert [(c[0], c[1]) for c in commands[:3] + commands[4:]] == [(s, d) for s in session.SUITE for d in (False, True)]
    assert (out / report["failures"][0]["directory"] / "py-lru.ids.json").read_text() == "unfinished"
    assert report["check"] == 3 and report["summary"]["same_tokens"] and not report["timing_valid"]
    assert report["summary"]["verified_drafts"] > 0
    for draft, mode in ((True, "on"), (False, "off")):
        directory = out / session.run_dir(1, draft)
        assert report["tables"][mode] == bench_suite.summary(directory) + "\n"
        rates = [r["decode_tok_s"] for r in report["runs"] if r["drafts"] == draft and r["decode_tok_s"] is not None]
        assert len(rates) == 12 and report["summary"][mode]["mean_tok_s"] == sum(rates) / len(rates)
        assert session.load(directory / "lbw-en-98.json")["gen_tokens"] == 8192
        assert "no decode rate" in next(r for r in report["runs"] if r["sample"] == "chat" and r["drafts"] == draft)["timing_flags"]
    assert "INVALID TIMING" in invoke("check", out)
    invoke("check", out, "--require-valid-timing", error="timing is invalid")
    # This is the checkpoint just before the first summary. Resume must run
    # both summaries again without launching the model for a 27th success.
    prefix = {k: v for k, v in report.items() if k not in ("summary", "tables", "timing_valid")}
    session.save(out, prefix)
    full("--resume")
    assert len(calls.read_text().splitlines()) == len(commands)
    assert session.load(out / "session.json")["tables"] == report["tables"]
    archive = tmp / "archive"
    invoke("archive", out, archive)
    assert len(list(archive.glob("run-*/*"))) == 26 * 4
    assert (archive / "session.md").read_text(encoding="utf-8").count("Combined mean (12/13") == 2
    stale = archive / "run-1/extra.ids.json"
    stale.write_text("{}")
    invoke("check", archive, error="unexpected suite artifact")
    stale.unlink()
    for target, reason in (("session.md", "session.md disagrees"), ("run-1/chat.log", "log_sha256"),
                           ("run-1-draft/chat.top.npz", "top_sha256"), ("run-1-draft/chat.ids.json", "ids_sha256")):
        path = archive / target
        prev = path.read_bytes()
        path.write_bytes(prev + b"\n")
        invoke("check", archive, error=reason)
        path.write_bytes(prev)

    def mutate(change, reason):
        saved = session.load(out / "session.json")
        change(saved)
        session.write(archive / "session.json", saved)
        invoke("check", archive, error=reason)

    mutate(lambda s: (s.update(tokens=512), s["label"].update(tokens=512)), "all 13 samples")
    mutate(lambda s: s["specs"]["lbw-en-98"].update(cap=512), "unofficial generation cap")
    mutate(lambda s: s["tables"].update(on=s["tables"]["off"]), "upstream summary")
    mutate(lambda s: s["runs"][8].update(timing_flags=[]), "invalid timing flags")
    mutate(lambda s: s.update(timing_valid=True), "invalid timing verdict")
    mutate(lambda s: s.update(schema_version=2), "not a suite session")
    mutate(lambda s: s["runs"].pop(), "alternating order")
    mutate(lambda s: s["runs"][1]["mode"].update(STBL_DSPARK="0"), "draft settings")
    for field, value, message in (("decode_tok_s", 0, "timing"), ("prefill_tokens", 1, "counts")):
        path = archive / "run-1/c-hashtable.json"
        session.write(path, {**session.load(path), field: value})
        session.write(archive / "session.json", report)
        invoke("check", archive, error=message)
        shutil.copyfile(out / "run-1/c-hashtable.json", path)
    path = archive / "run-1/c-hashtable.json"
    row = session.load(path)
    row["turns"][0]["eos"] = False
    session.write(path, row)
    invoke("check", archive, error="generation cap or EOS")
    shutil.copyfile(out / "run-1/c-hashtable.json", path)
    (archive / "run-1/c-hashtable.top.npz").write_bytes(b"invalid")
    invoke("check", archive, error="zip file")

    quiet = dict(compressions=0, pageouts=0, swapins=0, swapouts=0, swap_used_mb=1.0)
    record = dict(report["runs"][0], power="AC", power_at_end="AC", thermal_warning=False, thermal_warning_at_end=False,
                  memory=[quiet, quiet], memory_growth=session.growth(quiet, quiet), most_swap_used_mb=1.0)
    assert session.timing_flags(record) == []
    end = dict(quiet, compressions=2, swapouts=1)
    record.update(memory=[quiet, end], memory_growth=session.growth(quiet, end))
    assert session.timing_flags(record) == ["swap activity", "memory pressure"]
    record.update(power_at_end="battery", thermal_warning_at_end=True, busy=["test"])
    assert session.timing_flags(record)[2:] == ["busy", "battery", "thermal warning"]

    short = tmp / "short"
    invoke("run", "--compare-drafts", "--out", short, *options)
    short_report = session.load(short / "session.json")
    assert short_report["check"] == 2 and short_report["summary"]["same_tokens"]
    assert len(short_report["runs"]) == 8 and (short / "session.md").read_text(encoding="utf-8").count("suite: ") == 8
    for _, _, args, _ in list(map(json.loads, calls.read_text().splitlines()))[27:]:
        assert args[args.index("--tokens") + 1] == "512"
    invoke("check", short)

    # Exercise the strict success path separately from the first-token EOS case.
    clean = tmp / "all-rated"
    argv = list(map(str, ["runner", "check3", "--out", clean, *options]))
    machine = dict(session.environment(), power="AC", thermal_warning=False)
    with patch.dict(os.environ, dict(env, ALL_RATED="1"), clear=True), patch.object(sys, "argv", argv), \
            patch.object(session, "sample", return_value=quiet), patch.object(session, "environment", return_value=machine), \
            contextlib.redirect_stdout(io.StringIO()):
        assert session.main() == 0
    assert invoke("check", clean, "--require-valid-timing").count("Combined mean (13/13") == 2
    check_phase5(invoke, short, clean)
    print("PASS test_suite_check3: upstream run and summary, two full sessions, paired short check, recovery and mutations")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
