"""Each isolated mutation must build and fail a host draft assertion."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
REF = "stbl/models/qwen4_moe/metal/reference/host_decode.cpp"
MTP = "stbl/models/qwen4_moe/metal/reference/mtp.h"
RULE = "stbl/metal/engine/draft_rule.h"
CASES = (
    ("projection", REF, "gemv_rounded(fc_h,", "gemv_rounded(fc_e,"),
    ("anchor", REF, "feedback(h, token, col, selection.empty());", "feedback(h, token, col, true);"),
    ("flush", REF, "a.feedback(a.carry, history[p],", "a.feedback(a.carry, history[p - 1],"),
    ("routing", REF, "route_sink(1, 0,", "route_sink(0, 0,"),
    ("margin", MTP, "p.margin = best - second;", "p.margin = 1 + best - second;"),
    ("decision", RULE, "!(next < r.best)", "(next < r.best)"),
    ("labels", RULE, "cal_.add(v, i < right);", "cal_.add(v, i <= right);"),
    ("cut labels", RULE, "matched.value_or(keep ? keep - 1 : 0);", "keep ? keep - 1 : 0;"),
    ("cut outcome", REF, "a.options.now() - a.round_start, matched);", "a.options.now() - a.round_start);"),
    ("reload", REF, "m.mtp->rule = a.rule;", "m.mtp->rule.reset();"),
    # The draft layer past its feedback, and the two options no small fixture reaches by itself.
    ("stream norm", REF, "hc_norm(options.norm_per_stream ? s : flat, h.data(), norm_h", "hc_norm(flat, h.data(), norm_h"),
    ("mixer", REF, 'a.mixer = residual("mtp.hyper_connection_mixer.", false);', "a.mixer = m.mixer;"),
    ("rows", REF, "a.options.limit_rows ? draft_rows(m.s, m.history) : m.s.vocab;", "m.s.vocab;"),
    # The rule's prices in the modes that measure them.
    ("average", RULE, "avg = 0.9 * avg + 0.1 * seconds;", "avg = seconds;"),
    ("first step", RULE, "update(k ? later_ : first_, seconds);", "update(k ? first_ : later_, seconds);"),
    ("overhead", RULE, "(n ? r.overhead + n * later_ : 0)", "(n ? n * later_ : 0)"),
    ("gate", RULE, "1 + probability(4.0)", "1 + probability(0.0)"),
    ("rate mode", RULE, "config_.dynamic == 2 ? rate_tokens_ / rate_seconds_ * total - tokens : total / tokens", "total / tokens"),
    ("rate", RULE, "rate_tokens_ = 0.97 * rate_tokens_ + keep;", "rate_tokens_ = 0.97 * rate_tokens_ + keep + 1;"),
    ("calibration", RULE, "if (config_.calibrate && config_.margin &&", "if (config_.margin &&"),
    # STBL_DRAFT_RETRY: when a retry comes, what it offers, what it teaches and what ends a streak.
    ("retry setting", RULE, "r.last = config_.retry && streak_.rounds", "r.last = streak_.rounds"),
    ("retry due", RULE, "streak_.rounds >= retry_after(r);", "false;"),
    ("retry gate", RULE, "return r.retry || !config_.margin", "return !config_.margin"),
    ("retry offer", RULE, "if (refused && (!r.retry || r.count)) return false;", "if (refused) return false;"),
    ("retry length", RULE, "r.last = r.last || refused;", "r.last = false;"),
    ("retry stop", REF, "if (round.last) break;", ""),
    ("retry cost", RULE, "share > 0 && share < 1 ? share : 1", "1"),
    ("retry high price", RULE, "share > 0 && share < 1 ? share : 1", "share > 0 ? share : 1"),
    ("retry no price", RULE, "share > 0 && share < 1 ? share : 1", "share < 1 ? share : 1"),
    ("retry back-off", RULE, "std::min(streak_.failed + 1, kRetryDoublings) : 0;", "0u : 0;"),
    ("retry longest wait", RULE, "std::min(streak_.failed + 1, kRetryDoublings) : 0;", "streak_.failed + 1 : 0;"),
    ("retry recovered", RULE, "kRetryDoublings) : 0;", "kRetryDoublings) : streak_.failed;"),
    ("retry streak end", RULE, "            streak_.rounds = 0;\n", ""),
    ("retry paid", RULE, "streak_.paid = true;", ""),
    ("retry paid once", RULE, "std::exchange(streak_.paid, false);", "streak_.paid;"),
    ("retry unpaid", RULE, "elapsed < (right + 1) * streak_.alone", "streak_.alone > 0"),
    ("retry dropped", RULE, "if (keep && right && elapsed", "if (right && elapsed"),
    ("retry forgiven", RULE, "streak_.paid = true;\n            streak_.failed = 0;", "streak_.paid = true;"),
    ("retry first price", RULE, "            update(first_, seconds);\n", ""),
    ("retry later price", RULE, "if (later_ > seconds) update(later_, seconds);", ""),
    ("retry measured", RULE, "std::exchange(streak_.missed, 0u);", "streak_.missed;"),
    ("retry reset", RULE, "rate_seconds_ = 0.22;\n        streak_ = {};", "rate_seconds_ = 0.22;"),
    ("retry load", RULE, "cal_ = candidate;\n        streak_ = {};", "cal_ = candidate;"),
    # What the decoder hands the rule and when it lets go of it.
    ("flush time", REF, "a.rule.start(*price, a.options.now() - a.round_start);", "a.rule.start(*price, 0);"),
    ("round time", REF, "a.rule.finish(a.margins, keep, a.options.now() - a.round_start, matched);", "a.rule.finish(a.margins, keep, 0, matched);"),
    ("blind time", REF, "if (!a.options.rule.margin) a.rule.observe(k, elapsed);", "if (!a.options.rule.margin) a.rule.observe(k, 0);"),
    ("blind stop", REF, "!a.options.rule.margin && !a.rule.worth(round, 0, 0)) break;", "!a.options.rule.margin) a.rule.worth(round, 0, 0);"),
    ("fixed block", REF, "if (price) a.round_pos = m.pos;", "a.round_pos = m.pos;"),
    ("restart", REF, "        a.round_pos = -1;\n        a.rule.reset();", "        a.round_pos = -1;"),
    ("size", REF, "(a.carry.empty() ? s.streams * s.hidden : 0)", "0"),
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
    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(check, CASES):
            print(result, flush=True)
