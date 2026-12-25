"""Stress a pilot-based Qwen4 prefill decision with synthetic routes and cache_replay v2."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import hybrid_screen as screen
from hybrid_screen import EXPERTS, K, LAYERS, SLOTS, WIDTH, WINDOW, WINDOWS, require


TAILS = (128, 256, 512)
PILOT = 512
SPAN = 776
DECODE = 2 * WINDOW
RECORD = struct.Struct(f"<8x{LAYERS * K}H")
SOURCE = 48 + 2 * (4 + len("synthetic"))  # the generator's settings follow the header and two labels
FIXED = tuple(f"hybrid:{t}" for t in TAILS)
PILOT_FIXED = tuple(f"pilot-hybrid:{t}" for t in TAILS)


def observe(pilot):
    """Reduce exactly four completed blocks of ranked IDs. No trace metadata enters the rule."""
    require(len(pilot) == PILOT * RECORD.size, "need exactly one pilot")
    blocks = [set() for _ in range(PILOT // TAILS[0])]
    for pos, ids in enumerate(RECORD.iter_unpack(pilot)):
        blocks[pos // TAILS[0]].update(rank // K * EXPERTS + expert for rank, expert in enumerate(ids))
    coverage = []
    for tail in TAILS:
        step = tail // TAILS[0]
        counts = [len(set.union(*blocks[i:i + step])) for i in range(0, len(blocks), step)]
        coverage.append(dict(tokens=tail, distinct_keys=counts))
    return coverage


def decide(coverage, slots):
    """Commit the remaining calls at position PILOT, before any layer pass."""
    for row in coverage:
        if min(row["distinct_keys"]) >= slots:
            return dict(admitted=True, arm=f"pilot-hybrid:{row['tokens']}")
    return dict(admitted=False, arm="pilot-chunked")


@dataclass(frozen=True)
class Case:
    tokens: int
    seed: int
    zipf: float
    reuse: float
    mutation: str = "none"


def matrix():
    base = [Case(4096, seed, 1, reuse) for seed in (49, 50, 51) for reuse in (.5, .85, .95)]
    lengths = [Case(n, seed, 1, reuse) for n in screen.PROMPTS
               for seed, reuse in ((13007, .5), (25013, .85), (49157, .95))]
    skew = [Case(4096, 13007, z, .5) for z in (0, .5, 1.5, 2)]
    edges = [Case(4097, 13007, 1, .5), Case(8191, 25013, 1, .85), Case(8193, 49157, 1, 1)]
    shifts = [Case(4096, 49, 1, .5, change) for change in ("frozen-tail", "frozen-tail-and-first")]
    return base + lengths + skew + edges + shifts


def record_start(size, n):
    # The generator writes v1 records with no scores, then a four-byte CRC.
    return size - (n + DECODE) * RECORD.size - 4


def generate(tool, case, path):
    subprocess.run([tool, "synth", "--out", path, "--shape", f"{LAYERS},{EXPERTS},{K}",
                    "--prefill", str(case.tokens), "--decode", str(DECODE), "--seed", str(case.seed),
                    "--zipf", str(case.zipf), "--reuse", str(case.reuse)],
                   stdout=subprocess.DEVNULL, check=True, timeout=300)
    # The report repeats these settings, so the generator must have recorded the same ones.
    label = f"stbl synthetic generator v1; zipf_s {case.zipf:.17g}; reuse {case.reuse:.17g}; seed {case.seed}".encode()
    with path.open("rb") as trace:
        trace.seek(SOURCE)
        require(trace.read(4 + len(label)) == struct.pack("<I", len(label)) + label,
                "generator settings differ from the stress case")
    if case.mutation == "none":
        return
    require(case.mutation in ("frozen-tail", "frozen-tail-and-first"), "unknown route mutation")
    # Validate the generator output before replacing its CRC. Change only the ranked IDs.
    subprocess.run([tool, "check", "--trace", path], stdout=subprocess.DEVNULL, check=True, timeout=300)
    data = bytearray(path.read_bytes())
    require(struct.unpack_from("<II", data, 8) == (1, 1) and
            struct.unpack_from("<QQ", data, 32) == (case.tokens, DECODE), "unexpected generator layout")
    start = record_start(len(data), case.tokens)
    boundary = start + case.tokens * RECORD.size
    last = data[boundary - RECORD.size + 8:boundary]
    end = boundary + (WINDOW * RECORD.size if case.mutation == "frozen-tail-and-first" else 0)
    for at in range(boundary - max(TAILS) * RECORD.size, end, RECORD.size):
        data[at + 8:at + RECORD.size] = last
    struct.pack_into("<I", data, len(data) - 4, screen.crc32c(0, data[:-4]))
    path.write_bytes(data)


def schedules(n):
    require(n - PILOT - max(TAILS) - n % WIDTH > WIDTH, "not enough positions for a layer call")

    def chunk(size):
        return dict(path="chunked", positions=size)

    def layer(size):
        return dict(path="layer", positions=size)

    arms = {"chunked": [chunk(n)], "layer": [layer(n)],
            "pilot-chunked": [chunk(PILOT), chunk(n - PILOT)],
            "pilot-layer": [chunk(PILOT), layer(n - PILOT)]}
    for t in TAILS:
        arms[f"hybrid:{t}"] = [layer(n - t), chunk(t)]
        # Start on a full-control tile boundary even when the prompt ends in a partial tile.
        tail = t + n % WIDTH
        arms[f"pilot-hybrid:{t}"] = [chunk(PILOT), layer(n - PILOT - tail), chunk(tail)]
    return arms


def compare(arms):
    chunked = arms["chunked"]
    fallback = arms["pilot-chunked"]
    # An aligned restart must preserve every count and the full cache order.
    require(all(fallback[w] == chunked[w] for w in WINDOWS) and
            fallback["pieces"][-1]["lru_sha256"] == chunked["pieces"][-1]["lru_sha256"],
            "pilot fallback differs from full chunked")
    for name, run in arms.items():
        if name == "chunked":
            continue
        run["vs_chunked"] = screen.delta(run, chunked)
        run["regressions"] = [w for w in WINDOWS[1:] if run["vs_chunked"][w]["misses"] > 0]
        if name != "layer":
            run["vs_layer"] = screen.delta(run, arms["layer"])
        if name.startswith("pilot-"):
            require(run["pieces"][0] == fallback["pieces"][0], "different chunked pilot cost or state")
            run["vs_pilot_chunked"] = screen.delta(run, fallback)
            run["vs_pilot_layer"] = screen.delta(run, arms["pilot-layer"])


def evaluate(replay, case, source, staged):
    evidence = screen.prepare(source, "synthetic", None, staged)
    header = evidence["trace"]
    screen.match(header, version=1, prefill_records=case.tokens, decode_records=DECODE,
                 lookahead1=False, lookahead2=False)
    n = header["prefill_records"]
    calls = schedules(n)
    with staged.open("rb") as trace:
        trace.seek(record_start(staged.stat().st_size, n))
        coverage = observe(trace.read(PILOT * RECORD.size))
    # Freeze all choices before asking the replay for any outcomes.
    decisions = {slots: decide(coverage, slots) for slots in SLOTS}
    args = argparse.Namespace(replay=replay, capacities=SLOTS, span_limit=SPAN)
    runs = {name: screen.replay(args, staged, header, arm, 0, [False]) for name, arm in calls.items()}
    scenarios = []
    for slots in SLOTS:
        arms = {name: rows[slots, False] for name, rows in runs.items()}
        compare(arms)
        decision = decisions[slots]
        chosen = arms[decision["arm"]]
        scenarios.append(dict(capacity=slots, decision=decision, arms=arms,
                              adaptive_regressions=chosen["regressions"]))
    return dict(case=asdict(case), coverage=coverage, scenarios=scenarios, **evidence)


def experiment(replay, tool, case):
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / "synthetic.trace"
        generate(tool, case, source)
        return evaluate(replay, case, source, Path(scratch) / "replay.trace")


def verdict(traces):
    """One failure anywhere vetoes that rule. Reject incomplete or duplicated evidence first."""
    seen = set()
    failures = {name: [] for name in (*FIXED, *PILOT_FIXED, "adaptive")}
    for i, (case, trace) in enumerate(zip(matrix(), traces, strict=True)):
        require(trace["case"] == asdict(case), "wrong stress case or order")
        digest = trace["consumed_ids_sha256"]
        require(digest not in seen, "duplicate consumed routes")
        seen.add(digest)
        for slots, scenario in zip(SLOTS, trace["scenarios"], strict=True):
            screen.match(scenario, capacity=slots)
            arms = scenario["arms"]
            require(arms.keys() == schedules(case.tokens).keys(), "missing or unexpected arm")
            decision = scenario["decision"]
            require(decision == decide(trace["coverage"], slots), "wrong admission decision")
            for name, rejected in failures.items():
                arm = decision["arm"] if name == "adaptive" else name
                reasons = arms[arm]["regressions"]
                if reasons:
                    rejected.append(dict(trace=i, capacity=slots, arm=arm, reasons=reasons))
    return {name: dict(survives=not rejected, failures=rejected) for name, rejected in failures.items()}


def run(replay, tool, jobs):
    binaries = [screen.sha256(path) for path in (replay, tool)]
    cases = matrix()
    require(cases and len(set(cases)) == len(cases), "empty or duplicate stress case")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(experiment, replay, tool, case) for case in cases]
        traces = [task.result() for task in tasks]
    require(binaries == [screen.sha256(path) for path in (replay, tool)], "binary changed during screen")
    return dict(schema="qwen4-prefill-hybrid-adaptive", version=1, simulation=True,
                replay_version=2, replay_sha256=binaries[0], trace_tool_sha256=binaries[1],
                assumptions=screen.ASSUMPTIONS, retention="lru", slot_bytes=screen.SLOT_BYTES,
                pool=EXPERTS, pinned_routes=2, acquire_limit=WIDTH * K, span_limit=SPAN, span_cap=0,
                pipeline=False, capacities=SLOTS, tails=TAILS, window_tokens=WINDOW, pilot_tokens=PILOT,
                traces=traces, candidates=verdict(traces), recommendation=None, default_qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--trace-tool", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    options = [s.partition("=")[0] for s in sys.argv[1:] if s.startswith("--")]
    require(len(options) == len(set(options)), "duplicate option")
    require(args.replay.is_file() and args.trace_tool.is_file(), "expected cache_replay and trace_tool executables")
    require(not args.json.exists() and args.json.parent.is_dir(), "choose a new --json path in an existing directory")
    report = run(args.replay.resolve(), args.trace_tool.resolve(), args.jobs)
    with args.json.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    failures = report["candidates"]["adaptive"]["failures"]
    print(f"{len(report['traces'])} synthetic traces. Adaptive vetoes: {len(failures)}. No recommendation.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError,
            ImportError, subprocess.SubprocessError) as error:
        sys.exit(f"hybrid_adaptive: {error}")
