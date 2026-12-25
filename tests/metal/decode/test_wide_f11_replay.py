"""Check the trace producer, hostile input and the actual simulator dispatches together."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import wide_f11_replay as replay


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def reject(fn, *args):
    try:
        fn(*args)
    except (ValueError, KeyError):
        return
    raise RuntimeError("malformed input accepted")


def encode(rows):
    return io.BytesIO(b"".join(json.dumps(row).encode() + b"\n" for row in rows))


def traces(path, producer):
    subprocess.run([producer, path], check=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    first, summary = rows[0], rows[-1]
    check([row["expert_runs"] for row in rows[:-1]] == [[64], [1, 63], [2, 62], [3, 61], [4]] * 2,
          "merged lease or 64-job boundary")
    check(summary["jobs_per_expert"] == {"65": 8} and summary["retries"] == 2, "wrong fixture")
    replay.extract(encode(rows), io.StringIO())
    for change in ({"expert_jobs": 63}, {"expert_jobs": True}, {"expert_runs": [0, 64]},
                   {"expert_runs": [32, 33]}, {"expert_runs": [64.0]}, {"expert_runs": []},
                   {"expert_jobs": 65, "expert_runs": [65]}, {"kind": "mtp"}, {"dispatches": 2}):
        reject(replay.extract, encode([dict(first, **change), *rows[1:]]), io.StringIO())
    for change in ({"routed_batches": 11}, {"expert_run_count": 15}, {"expert_run_jobs": 519}, {"spans": 0},
                   {"positions": 64}, {"expert_top_k": 7}, {"jobs_by_layer_expert": [65] * 7 + [64]},
                   {"stages": {"routed": {"dispatches": 1039}, "batch_swiglu": {"dispatches": 10}}}):
        reject(replay.extract, encode([*rows[:-1], dict(summary, **change)]), io.StringIO())
    for bad in (rows[:-1], rows + rows, [first, *rows], [summary], rows[1:],
                [{k: v for k, v in row.items() if k not in {"expert_jobs", "expert_runs"}} for row in rows]):
        reject(replay.extract, encode(bad), io.StringIO())
    # Split a run, then merge two experts. Every batch, dispatch and run total
    # still adds up. Only the independent route histogram disagrees.
    for i, sizes in ((0, [32, 32]), (1, [64])):
        changed = [*rows[:-1], dict(summary, expert_run_count=16 + len(sizes) - len(rows[i]["expert_runs"]))]
        changed[i] = dict(rows[i], expert_runs=sizes)
        reject(replay.extract, encode(changed), io.StringIO())
    # Converting both keys to integers would silently discard the first group.
    for groups in ({"65": 1, "065": 8}, {"+65": 8}, {"64": 9}, {"65": 7}, {"26": 20}, {"40": 13},
                   {"520": 1}, {"65": 8.0}, {"-65": -8}, {}, []):
        reject(replay.extract, encode([*rows[:-1], dict(summary, jobs_per_expert=groups)]), io.StringIO())
    # An aborted call can leave dense submissions before the first routed one.
    # A lost line can be dense too. The run totals alone show neither.
    dense = dict(kind="gdn", dispatches=7)
    both = dict(summary, stages=dict(summary["stages"], gdn={"dispatches": 14}))
    replay.extract(encode([dense, dense, *rows[:-1], both]), io.StringIO())
    reject(replay.extract, encode([dense, *rows]), io.StringIO())
    reject(replay.extract, encode([dense, *rows[:-1], both]), io.StringIO())
    for raw in (b"", b'{"positions":3,"positions":4}', b"[" * (4 * 1024 * 1024 + 1)):
        reject(replay.extract, io.BytesIO(raw), io.StringIO())


def exercise(tmp, runner):
    trace, prices = tmp / "mixed.jsonl", tmp / "costs.json"
    for entry in ({"control": [1] * 7}, {"control": [1] * 8, "16": False},
                  {"control": [1] * 8, "32": 0}, {"control": [1] * 8, "64": 2**31},
                  {"control": [1] * 8, "128": 4}, {"16": 1}):
        prices.write_text(json.dumps({"gate_up": {"global": entry}}))
        reject(replay.read_costs, prices, io.StringIO())
    prices.write_text('{"down":{},"down":{}}')
    reject(replay.read_costs, prices, io.StringIO())

    # One long expert per lease, then four shorter runs. A 33-job group
    # should take a 64, two 16s plus a scalar, a 32 plus a scalar, or control.
    rows = [dict(kind="mixed", expert_jobs=33, expert_runs=[33], dispatches=11)] * 4
    rows.append(dict(kind="mixed", expert_jobs=33, expert_runs=[16, 9, 7, 1], dispatches=13))
    rows.append(dict(positions=33, spans=1, expert_layers=1, expert_top_k=5, expert_run_count=8, routed_batches=5,
                     stages={"routed": {"dispatches": 52}, "batch_swiglu": {"dispatches": 5}},
                     expert_run_jobs=165, jobs_per_expert={"33": 4, "16": 1, "9": 1, "7": 1, "1": 1},
                     jobs_by_layer_expert=[33] * 4 + [16, 9, 7, 1]))
    trace.write_bytes(encode(rows).getvalue())
    control = [2] * 8
    prices.write_text(json.dumps({"gate_up": {"global": {"control": control, "64": 3},
                                             "window": {"control": control, "16": 3}},
                                  "down": {"global": {"control": control, "32": 3}}}))
    out = subprocess.check_output([sys.executable, "-B", replay.__file__, "--trace", trace, "--costs", prices,
                                   *runner], text=True)
    sections = out.split("projection=")
    check(len(sections) == 5 and "host simulation" in sections[0] and "_us=" not in out, "wrong evidence label")
    for section, shape, plan, dispatches in zip(sections[1:], ("gate_up", "gate_up", "down", "down"),
                                               ("33/64", "16/16+16/16+1/control", "32/32+1/control", "33/control"),
                                               (10, 16, 14, 26)):
        check(section.startswith(shape) and f"jobs=33 runs=4 plan={plan} " in section and
              "verified=A dispatches=26\n" in section and f"verified=B dispatches={dispatches}\n" in section, section)
        # Each control group decodes the exceptions again, so their share sets the gain of a wide tile.
        low, high = map(float, section.split("exceptions_pct_min_max=")[1].split()[0].split(","))
        check(2 < low <= high < 3, f"exceptions {low} to {high}% in the replay, about 2.6% in real checkpoints")

    # The C++ reader must not trust a truncated or altered spool either.
    header = ("0 " * 11 + "\n") * 4
    for bad in ("65 1 65", "2 1 0", "2 1 1", "3 1 3", "3 1 3 0 1 2 3", "3 1 3 0 1 1 3 extra"):
        trace.write_text(header + bad)
        result = subprocess.run([*runner, "--replay", trace], capture_output=True, text=True)
        check(result.returncode == 1 and "replay" in result.stderr, "invalid spool accepted")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        traces(root / "capture.jsonl", sys.argv[1])
        exercise(root, sys.argv[2:])
    print("PASS replay projections, bindings, tails, fallback and malformed workloads")
