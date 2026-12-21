"""Each isolated mutation must build and fail a host draft assertion."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
REF = "stbl/models/qwen4_moe/metal/reference/host_decode.cpp"
RULE = "stbl/metal/engine/draft_rule.h"
CASES = (
    ("projection", REF, "gemv_rounded(fc_h,", "gemv_rounded(fc_e,"),
    ("anchor", REF, "feedback(h, token, col, selection.empty());", "feedback(h, token, col, true);"),
    ("flush", REF, "a.feedback(a.carry, history[p],", "a.feedback(a.carry, history[p - 1],"),
    ("routing", REF, "route_sink(1, 0,", "route_sink(0, 0,"),
    ("margin", REF, "p.margin = word_value(logits[p.token])", "p.margin = 1 + word_value(logits[p.token])"),
    ("decision", RULE, "if (!(next < r.best))", "if (next < r.best)"),
    ("labels", RULE, "cal_.add(v, i + 1 < keep);", "cal_.add(v, i < keep);"),
    ("reload", REF, "m.mtp->rule = a.rule;", "m.mtp->rule.reset();"),
)


def check(case):
    label, source, old, new = case
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("stbl", "tests/metal"):
            shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns("build", "__pycache__"))
        src = root / source
        text = src.read_text()
        assert text.count(old) == 1, label
        src.write_text(text.replace(old, new))
        target = "../../build/metal/decode/test_host_decode"
        cwd = root / "stbl/metal/engine"
        build = subprocess.run(["make", "-s", target], cwd=cwd, capture_output=True, text=True)
        if build.returncode:
            raise RuntimeError(build.stderr)
        run = subprocess.run([target, "--draft"], cwd=cwd, capture_output=True, text=True)
        if run.returncode != 1 or "FAIL " not in run.stderr:
            raise RuntimeError(f"{label} did not fail an assertion, exit {run.returncode}: {run.stderr[:500]}")
        return f"caught {label}: {run.stderr.splitlines()[0]}"


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        for result in pool.map(check, CASES):
            print(result, flush=True)
