"""Collect fixed-input decoder profiles. Each width and build gets a fresh process."""
import argparse
from hashlib import file_digest, sha256
from itertools import chain
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from draft_experiment_analysis import count, digest, write_json

ROOT = Path(__file__).resolve().parents[3]
SHADERS = ("metal/compute/kernels.metal", "metal/compute/kernels_dense.metal",
           "models/qwen4_moe/metal/kernels_qwen4.metal", "metal/compute/kernels_columns.metal",
           "models/qwen4_moe/metal/kernels_qwen4_columns.metal",
           "models/qwen4_moe/metal/kernels_qwen4_gdn_columns.metal")
# A forward loads this source by default on the M5 Pro. The runner always sets the option to 0 or 1.
F11_OPTION = "STBL_METAL_F11_COLUMNS"
F11_SHADER = "metal/compute/kernels_f11_columns.metal"
# Also loaded by default there. Checkouts from before this source do not have it.
TILES_SHADER = "metal/compute/kernels_bf16_tiles.metal"


def checksum(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def fingerprint(binary, shaders):
    return dict(binary=checksum(binary), shaders={name: checksum(path) for name, path in shaders.items()})


def child_env(f11_columns):
    """Give the decoder only the engine options that the plan records."""
    if F11_OPTION in os.environ:
        raise ValueError(f"unset {F11_OPTION} and choose its builds with --f11-columns")
    env = {k: v for k, v in os.environ.items() if not k.startswith("STBL_METAL_")}
    return dict(env, **{F11_OPTION: "1" if f11_columns else "0"})


def run_decode(command, raw, lock_wait, env=None):
    # A busy benchmark exits before opening the profile. Keep every refusal
    # in the log, and never retry a partial run or a different lock error.
    deadline = time.monotonic() + lock_wait
    path = raw.with_suffix(".log")
    with path.open("x") as log:
        while True:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            if not result.returncode:
                return
            remaining = deadline - time.monotonic()
            if (result.returncode != 75 or remaining <= 0 or raw.exists() or
                    not path.read_bytes().rstrip().split(b"\n")[-1].startswith(b"Metal benchmark busy:")):
                raise ValueError(f"{raw.name}: decode exited {result.returncode}, see {path}")
            time.sleep(min(1, remaining))


def schedule(plan):
    """Reverse the width sweep and the order within every pair on alternate rounds."""
    widths = plan["widths"]
    if not widths or len(set(widths)) != len(widths):
        raise ValueError("expected distinct forward widths")
    widths = [0] + [count(w, 1, 8) for w in widths]
    arms = list(plan["builds"])
    if arms not in (["a"], ["a", "b"]):
        raise ValueError("expected build a or builds a and b")
    for build in plan["builds"].values():
        digest(build["binary"])
        if set(build["shaders"]) - {F11_SHADER, TILES_SHADER} != set(SHADERS):
            raise ValueError("unexpected shader set")
        # The decoder refuses this pair of options. Stop before the serial runs, which would pass.
        if plan["pair"] == "scalar" and F11_SHADER in build["shaders"]:
            raise ValueError("--pair scalar runs without grouped F11 columns, drop it or --f11-columns")
        for shader in build["shaders"].values():
            digest(shader)
    rounds = count(plan["rounds"], 1)
    if len(arms) == 2 and rounds % 2:
        raise ValueError("alternating A/B needs an even number of rounds")
    for i in range(rounds):
        step = -1 if i % 2 else 1
        for width in widths[::step]:
            for arm in arms[::step]:
                yield f"{i + 1}-{arm}-{width}.jsonl"


def capture(args):
    from forward_profile_analysis import check_header, read_record

    words = args.ids.read_bytes().split()
    if not words or any(not re.fullmatch(rb"[0-9]+", word) for word in words):
        raise ValueError("expected decimal token IDs")
    tokens = count(args.tokens if args.tokens is not None else len(words), 1, min(len(words), count(args.context, 1)))
    ids = b"".join(b"%d\n" % count(int(word)) for word in words[:tokens])
    plan = dict(version=1, ids_sha256=sha256(ids).hexdigest(), tokens=tokens, context=args.context,
                mock=args.mock, capacity=count(args.capacity, 1), readers=count(args.readers, 1),
                preload=args.preload, passes=count(args.passes, 1), pair=args.pair,
                widths=args.widths, rounds=args.rounds, builds={})
    commands = {}
    inputs = {}
    envs = {}
    if "b" in args.f11_columns and args.b is None:
        raise ValueError("--f11-columns b needs --b")
    for arm, binary, root in (("a", args.a, args.root_a), ("b", args.b, args.root_b)):
        if binary is None:
            continue
        grouped = arm in args.f11_columns
        shaders = {name: root / "stbl" / name for name in SHADERS + ((F11_SHADER,) if grouped else ())}
        if (root / "stbl" / TILES_SHADER).exists():
            shaders[TILES_SHADER] = root / "stbl" / TILES_SHADER
        envs[arm] = child_env(grouped)
        inputs[arm] = binary, shaders
        plan["builds"][arm] = fingerprint(binary, shaders)
        commands[arm] = [binary.resolve(), *(shaders[name] for name in SHADERS[:3]),
                         "--ckpt", args.ckpt, "--ids", args.ids,
                         "--tokens", str(tokens), "--context", str(args.context), "--capacity", str(args.capacity),
                         "--readers", str(args.readers), "--passes", str(args.passes), "--mode", "time"]
        if args.mock:
            commands[arm] += ["--mock", "--any-shape"]
        if args.preload:
            commands[arm] += ["--preload"]
        if args.pair:
            commands[arm] += ["--pair", args.pair]
    files = schedule(plan)
    first = next(files)
    args.out.mkdir(parents=True)
    write_json(args.out / "plan.json", plan)
    completed = []
    for name in chain([first], files):
        _, arm, width = Path(name).stem.split("-")
        raw = args.out / name
        command = [*commands[arm], "--forward-profile", raw]
        if width != "0":
            command += ["--forward", width]
        print(f"Capturing {name}", flush=True)
        run_decode(command, raw, count(args.lock_wait), envs[arm])
        # Stop here if the binary ignored an option, before the remaining runs.
        with raw.open(encoding="utf-8") as source:
            check_header(read_record(source, "run"), plan, arm, int(width))
        if fingerprint(*inputs[arm]) != plan["builds"][arm]:
            raise ValueError(f"{name}: decoder or shaders changed during capture")
        completed.append(dict(file=name, sha256=checksum(raw)))
    write_json(args.out / "completed.json", completed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", type=Path, required=True, help="baseline decode executable")
    p.add_argument("--b", type=Path, help="candidate decode executable with the same profile interface")
    p.add_argument("--root-a", type=Path, default=ROOT, help="baseline checkout containing stbl/")
    p.add_argument("--root-b", type=Path, default=ROOT, help="candidate checkout containing stbl/")
    p.add_argument("--f11-columns", nargs="+", choices=("a", "b"), default=[],
                   help=f"builds that run with {F11_OPTION}=1, their checkouts must hold its shader. Others run with 0. "
                        "Not with --pair scalar")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--ids", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new directory for raw captures and logs")
    p.add_argument("--widths", type=int, nargs="+", default=list(range(1, 9)), help="serial is always included")
    p.add_argument("--rounds", type=int, default=2, help="independent repetitions per width and build")
    p.add_argument("--lock-wait", type=int, default=0, help="seconds to retry a busy benchmark lock before each run")
    p.add_argument("--passes", type=int, default=2, help="sequences sharing one expert cache")
    p.add_argument("--tokens", type=int)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--readers", type=int, default=8)
    p.add_argument("--pair", choices=("scalar", "gd"))
    p.add_argument("--preload", action="store_true")
    p.add_argument("--mock", action="store_true", help="CPU fixture checks only, no performance claims")
    args = p.parse_args()
    try:
        capture(args)
        from forward_profile_analysis import analyze
        write_json(args.out / "summary.json", analyze(args.out))
    except (KeyError, ValueError, OSError, TypeError, OverflowError) as exc:
        sys.exit(f"forward profile: {exc}")


if __name__ == "__main__":
    main()
