"""Capture cold Qwen4 READY order and a matched ordered route trace outside timed runs."""
import argparse
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import capacity_model
import prefill_bf16 as bf16
from check_prefill_cache import ROLES, SCHEMA, validate_plan
from check_prefill_profile import require
from prefill_arms import Once, canonical, check_library
from prefill_cache_replay import ordered_trace
from prefill_cases import MIXES, fingerprint
from prefill_evidence import read
from prefill_hybrid import read_input
from prefill_profile import benchmark_lock
import run_suite_session as suite


def capture(args):
    out, ckpt, library = args.out.resolve(), args.ckpt.resolve(), args.lib.resolve()
    fixture = args.source == "fixture"
    ids, source = read_input(ckpt, args.ids, args.source)
    model, _ = capacity_model.read_model(ckpt)
    check_library(library, args.arm)
    build = fingerprint(ckpt, library, fixture)
    plan = dict(schema=SCHEMA, input=source, ids=ids, build=build, model=model, schedule=args.schedule, **bf16.fields(vars(args)),
                capacity=args.capacity, context=args.context, first=args.first, steady=args.steady,
                budget=args.budget, arm=args.arm, span_limit=args.span_limit if args.span_limit is not None else len(ids))
    raw_ids = args.ids.read_bytes()
    bf16.check_library(plan, library)
    validate_plan(plan, raw_ids)
    out.mkdir(parents=True, exist_ok=False)
    (out / "input.ids").write_bytes(raw_ids)
    suite.write(out / "plan.json", plan)
    worker = Path(__file__).with_name("prefill_cache_worker.py")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("STBL_", "MOCK_", "P5_", "DYLD_", "MTL_", "METAL_", "SUITE_"))}
    records = {}
    for role in ROLES:
        subprocess.run([sys.executable, "-B", worker, ckpt, library, out, role, str(os.getpid())], env=env, check=True)
        require(build == fingerprint(ckpt, library, fixture), f"{role}: build or checkpoint changed")
        records[role] = read(out / f"{role}.json")
        require(records[role]["plan"] == suite.digest(plan), f"{role}: plan changed")
    data, _, _ = ordered_trace(plan, records["control"], (out / "routes.bin").read_bytes())
    (out / "ordered.trace").write_bytes(data)
    # An interrupted process must never leave a complete bundle.
    suite.write(out / "complete.json", dict(trace=hashlib.sha256(data).hexdigest(),
                                            **{role: suite.digest(row) for role, row in records.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("lib", "ckpt", "ids", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--source", choices=("fixture", *MIXES), required=True)
    parser.add_argument("--schedule", required=True, help="one or more comma-separated chunked:N or layer:N calls")
    parser.add_argument("--capacity", type=int, required=True, help="explicit slots below the main catalog size")
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--first", type=int, default=128)
    parser.add_argument("--steady", type=int, default=128)
    parser.add_argument("--budget", type=int, default=64 << 20, help="layer budget in bytes")
    parser.add_argument("--span-limit", type=int, help="budget limit in positions before cap and tail, required for training inputs "
                        "(fixture default: prompt length)")
    parser.add_argument("--arm", type=canonical, action=Once,
                        help="common layer settings, e.g. pipeline+span-cap=16+short-tail=1 (default: layer)")
    args = bf16.parse_args(parser)
    args.arm = args.arm or "layer"
    if args.span_limit is None and args.source != "fixture":
        # The plan seals this limit. A wrong one is found only after both opens.
        parser.error("training inputs need --span-limit, the positions that --budget allows per span")
    with nullcontext() if args.source == "fixture" else benchmark_lock():
        capture(args)
    print("Captured both opens. Run check_prefill_cache.py for the offline comparison.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, suite.Refused, subprocess.CalledProcessError) as exc:
        sys.exit(f"Cache capture refused: {exc}")
