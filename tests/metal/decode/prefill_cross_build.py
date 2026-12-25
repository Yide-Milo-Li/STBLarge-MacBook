"""Capture forced chunked Qwen4 prefill and two decode windows from independent builds."""
import argparse
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import re
import sys
from time import perf_counter, time_ns
import uuid

import capacity_model
import prefill_bf16 as bf16
from cache_policy import PROFILE_POLICIES
from check_prefill_profile import require
from prefill_arms import HOST_PATHS, Once
import prefill_cases as cases
import prefill_hybrid as hybrid
from prefill_hybrid_abba import MODES, expected_launch
from prefill_profile import benchmark_lock
import run_suite_session as suite


SCHEMA = "stbl-metal-prefill-cross-build-1"
POLICIES = tuple(sorted(set(PROFILE_POLICIES.values())))


def schedule(build, mtp):
    jobs = []
    for drafts in MODES[mtp]:
        # The save/reload checks have their own opens. No state from them reaches a timed worker.
        for parity, order in ((True, "AB"), (False, "ABBA")):
            for side in order:
                jobs.append(dict(side=side, arm="parity" if parity else side, mtp=drafts,
                                 build=suite.digest(build[side])))
    return jobs


def config(context, capacity, mtp, fixture):
    return dict(mode="abba", arm="chunked", prefix=0, pending=False, budget=0, span_cap=0,
                window=2 if fixture else 128, context=context, capacity=capacity, mtp=mtp)


def launch(cfg, mtp, fixture):
    # Older builds ignore the new host options. Pin them off even for the build that recognizes them.
    return dict(expected_launch(cfg, mtp, fixture), **dict.fromkeys(HOST_PATHS.values(), "0"),
                STBL_QW_DRAFT_ROWS="1", STBL_QW_MTP_HNORM="0", STBL_DRAFT_LAZY="1", STBL_DRAFT_ALT="0",
                STBL_DRAFT_RETRY="0", STBL_DRAFT_CAL="1", STBL_CONF_DYN_VER="1", STBL_CONF_MARGIN="1")


def environment(root, cfg, mtp, fixture):
    env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "LANG", "LC_ALL") if k in os.environ}
    return dict(env, STBL_METAL_ROOT=str(root / "stbl"), **launch(cfg, mtp, fixture))


def match_source(binary, model):
    """Catch a library left over from another revision, or installed in the other checkout.

    A clean tree says nothing about an untracked binary. Each opt-in prefill path is read by its own
    variable, so the names compiled in must be those in the sources beside it."""
    name = rb"STBL_METAL_PREFILL_[A-Z0-9_]+"
    source = b"".join(p.read_bytes() for p in (model / "layer_prefill.cpp", *model.glob("prefill_*.h")))
    expected = set(re.findall(b'"(%s)"' % name, source)) - {b"STBL_METAL_PREFILL_TRACE_FILE"}
    require(set(re.findall(name, binary)) == expected, "library was not built from its own checkout")


def fingerprint(root, lib, ckpt, fixture):
    """Resolve engine inputs from this build, never from the checkout running the harness."""
    stbl = root / "stbl"
    model = stbl / "models/qwen4_moe/metal"
    require(root.resolve() == root and lib.resolve() == lib and lib.is_relative_to(root) and lib.is_file(),
            "library must belong to its build root")
    revision = None
    if not fixture:
        require(lib == root / suite.METAL, "use each checkout's installed ordinary Metal library")
        top = suite.output(["git", "-C", root, "rev-parse", "--show-toplevel"]).strip()
        revision = suite.revision(root)
        require(top and Path(top).resolve() == root and revision and suite.local_changes(root) is False,
                "expected a clean build checkout at its own git root")
    binary = lib.read_bytes()
    require(b"STBL_METAL_PREFILL_TRACE_FILE" not in binary and b"STBL_METAL_LAYER_PREFILL" in binary and
            (b"STBL_METAL_ANY_SHAPE" in binary) == fixture, "expected an ordinary library for this backend")
    match_source(binary, model)
    require((bf16.VARIABLE.encode() in binary) == (stbl / "metal/compute/kernels_bf16_tiles.metal").is_file(),
            "library and checkout disagree on BF16 tile support")
    shaders = {}
    for base in (stbl / "metal/compute", model):
        for path in sorted(base.glob("*.metal")):
            require(path.resolve() == path and path.name not in shaders, "aliased shader input")
            shaders[path.name] = suite.sha256_file(path)
    api = stbl / "metal/engine/stbl_api.cpp"
    stream = model / "expert_stream.h"
    require(re.search(r"\buint32_t\s+readers\s*=\s*8\s*;", stream.read_text(encoding="utf-8"))
            and not re.search(r"stream_config\.readers\s*=", api.read_text(encoding="utf-8")),
            "expected the eight-reader source default")
    return dict(revision=revision, root=suite.digest(str(root)), shader_root=suite.digest(str(stbl)),
                library_path=suite.digest(str(lib)), library=hashlib.sha256(binary).hexdigest(), shaders=shaders,
                makefile=suite.sha256_lf(stbl / "metal/engine/Makefile"),
                dispatcher=suite.sha256_lf(stbl / "metal/compute/dispatcher.mm"),
                api=suite.sha256_lf(api), stream=suite.sha256_lf(stream),
                cache=suite.sha256_lf(stbl / "metal/cache/expert_cache.cpp"),
                layer=suite.sha256_lf(model / "layer_prefill.cpp"),
                checkpoint=suite.checkpoint_evidence(str(ckpt)),
                f11=suite.sha256_file(Path(str(ckpt) + ".f11") / "f11.manifest"),
                f11res=suite.sha256_file(Path(str(ckpt) + ".f11res") / "res.manifest"),
                tokenizer=suite.sha256_file(ckpt / "ids.txt" if fixture else cases.tokenizer_path(ckpt)))


def builds(a, fixture):
    result = {}
    for side, (root, lib) in a.paths.items():
        build = fingerprint(root, lib, a.ckpt, fixture)
        for field in ("revision", "library"):
            pin = getattr(a, f"{field}_{side.lower()}")
            if not fixture or pin is not None:
                require(pin == build[field], f"wrong {field} for {side}")
        result[side] = build
    return result


def prepare(a, fixture):
    model, _ = capacity_model.read_model(a.ckpt)
    ids, source = hybrid.read_input(a.ckpt, a.ids, a.source)
    cfg = config(a.context, a.capacity, a.mtp, fixture)
    cfg.update(bf16.fields(vars(a)))
    for _, lib in a.paths.values():
        bf16.check_library(cfg, lib)
    build = builds(a, fixture)
    m = dict(schema=SCHEMA, session=uuid.uuid4().hex, config=cfg, input=source, model=model,
             build=build, jobs=schedule(build, a.mtp), host=suite.host(a), compiler=a.compiler,
             policies=dict(A=a.policy_a, B=a.policy_b), readers=8, os_file_cache="uncontrolled",
             timing_fields=list(cases.TIMING))
    (a.out / "input.ids").write_bytes(a.ids.read_bytes())
    suite.write(a.out / "ids.json", ids)
    suite.write(a.out / "manifest.json", m)
    return m


def capture(a, lock):
    from check_prefill_cross_build import Session, check
    from check_prefill_hybrid import explain, seal

    fixture = a.source == "fixture"
    attempts = []
    a.out.mkdir(parents=True, exist_ok=False)
    journal = a.out / "attempts.json"
    suite.write(journal, attempts)
    try:
        m = prepare(a, fixture)
        session = Session(a.out)
        require(session.identity == suite.digest(m), "changed manifest")
    except (OSError, ValueError, KeyError, suite.Refused) as exc:
        suite.write(a.out / "refused.json", dict(refused=explain(exc)))
        raise

    def ready():
        if not fixture:
            row["host_before"] = suite.host(a)
            session.match_host(row["host_before"])

    for i, job in enumerate(m["jobs"]):
        mode = "parity" if job["arm"] == "parity" else "cold"
        print(f"{i + 1}/{len(m['jobs'])} {job['side']} {mode} mtp={job['mtp']}", flush=True)
        root, lib = a.paths[job["side"]]
        env = environment(root, m["config"], job["mtp"], fixture)
        command = [sys.executable, "-E", "-s", "-B", str(Path(__file__).with_name("prefill_cross_build_worker.py")),
                   str(root), str(lib), str(a.ckpt), str(a.out), str(i), str(os.getpid())]
        log, raw = (a.out / f"{i:03}.{ext}" for ext in ("log", "json"))
        row = dict(seq=i, job=job, manifest=session.identity, started_ns=time_ns(), start=perf_counter())
        attempts.append(row)
        suite.write(journal, attempts)
        try:
            row["health"], _ = suite.measured(a, command, env, log, ready=ready, lock=lock)
            if not fixture:
                row["busy_after"] = len(suite.busy(a.busy))
                row["host_after"] = suite.host(a)
            # A change to the idle build also invalidates the sequence, including after the last A.
            row["verified_build"] = suite.digest(builds(a, fixture))
            require(suite.sha256_file(a.ids) == m["input"]["file_sha256"], "input changed")
        except (OSError, ValueError, suite.Refused) as exc:
            row["refused"] = explain(exc)
            raise
        finally:
            row.update(finished_ns=time_ns(), end=perf_counter())
            for path in (log, raw):
                if path.is_file():
                    row[path.suffix[1:]] = suite.sha256_file(path)
            suite.write(journal, attempts)
        session.accept(i, row)

    suite.write(a.out / "complete.json", seal(a.out))
    result = check(a.out)
    print(f"{result['status']}, {len(attempts)} workers. No default qualification.")
    return result["status"] in ("single", "diagnostic")


def add_pins(p):
    for side in "ab":
        p.add_argument("--revision-" + side, action=Once, help="full git commit")
        p.add_argument("--library-" + side, action=Once, help="ordinary library SHA-256")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ckpt", "ids", "out", "root-a", "root-b"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True, action=Once)
    for side in "ab":
        p.add_argument("--lib-" + side, type=Path, action=Once, help="library relative to its root (fixture)")
        p.add_argument("--policy-" + side, type=int, choices=POLICIES, action=Once,
                       help="expected default cache policy for this revision")
    add_pins(p)
    p.add_argument("--source", choices=("fixture", *cases.MIXES), required=True, action=Once)
    p.add_argument("--context", type=hybrid.decimal, required=True, action=Once)
    p.add_argument("--capacity", type=hybrid.decimal, action=Once, help="force the same positive slots on both sides")
    p.add_argument("--mtp", choices=MODES, action=Once)
    p.add_argument("--compiler", action=Once, help="common compiler version and flags without local paths")
    a = bf16.parse_args(p)
    fixture = a.source == "fixture"
    if sys.platform == "win32":
        p.error("use WSL for fixture capture")
    if not fixture:
        if sys.platform != "darwin" or not (a.compiler or "").strip():
            p.error("production capture needs macOS and --compiler")
        if not all((a.revision_a, a.revision_b, a.library_a, a.library_b)):
            p.error("pin both full revisions and ordinary library digests")
    if a.capacity == 0 or (fixture and a.capacity not in (None, 80)):
        p.error("give a positive fixed capacity (80 for the fixture)")
    a.capacity = a.capacity or (80 if fixture else 0)
    if a.capacity and (a.policy_a or a.policy_b):
        p.error("a fixed capacity cannot test automatic policies")
    if not a.capacity and not (a.policy_a and a.policy_b):
        p.error("supply --policy-a and --policy-b for default opens")
    a.paths = {side: (root, (root / (lib or suite.METAL)).resolve())
               for side, root, lib in (("A", a.root_a, a.lib_a), ("B", a.root_b, a.lib_b))}
    a.mtp, a.compiler = a.mtp or "both", a.compiler or "mock"
    a.root, a.busy = str(cases.ROOT), suite.BUSY
    a.allow_battery = a.allow_changes = a.allow_busy = fixture
    a.quiet_seconds, a.vm_quiet_seconds = (0, 0) if fixture else (600, 60)
    with (nullcontext() if fixture else benchmark_lock()) as lock:
        if not capture(a, lock):
            sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, suite.Refused) as exc:
        sys.exit(str(exc))
