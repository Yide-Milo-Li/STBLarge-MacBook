"""Check admission, recovery before commit and separation from ordinary profile runs."""
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from capacity_probe import backend, prefill_stats
from check_prefill_profile import require
from prefill_cross_build import match_source
from prefill_hybrid_worker import Hybrid, selected
from prefill_worker import bind
from test_prefill_hybrid_single import ROOT, TAIL


LAYER = "STBL_METAL_LAYER_PREFILL"
BUDGET = "STBL_METAL_LAYER_PREFILL_BYTES"
CAP = "STBL_METAL_PREFILL_SPAN_CAP"
TRACE = "STBL_METAL_PREFILL_TRACE_FILE"


@contextmanager
def opened(lib, ckpt):
    err = ct.create_string_buffer(2048)
    model = lib.stbl_open(os.fsencode(ckpt), 16, 80, err, len(err))
    require(model, err.value.decode())
    try:
        ids = list(map(int, (ckpt / "ids.txt").read_text().split()))[:12]
        yield Hybrid(lib, model, ids, dict(mtp=True), 128)
    finally:
        lib.stbl_close(model)


def admission(p):
    lib, m = p.lib, p.model
    ids = (ct.c_int * 11)(*p.ids[:11])
    initial = p.save()

    def pending():
        p.restore(initial)
        p.ok(lib.stbl_step_n(m, p.ids, 5, None, (ct.c_int * 5)()))
        p.position(5)

    # A normal profiler starts without the diagnostic variable. Even the
    # forced chunked arm must stop before it can record a timing.
    pending()
    p.refuse(ids, TAIL.encode(), 5)
    with selected({TAIL: "1", LAYER: "1"}):
        for key, values in (
            (TAIL, ("", "+1", "-1", " 1", "1 ", "0x1", "1x", "3", "11", "4294967295", "4294967296", "9" * 40)),
            (CAP, ("", "4294967296")),
            (BUDGET, ("invalid", "18446744073709551616")),
        ):
            for value in values:
                with selected({key: value}):
                    p.refuse(ids, key.encode(), 5)
        bad = (ct.c_int * 11)(*ids)
        bad[-1] = p.vocab
        p.refuse(bad, b"token out of range", 5)
        p.refuse(p.ids, b"context full", 5)
        for ptr, n, reason in ((None, 11, b"no tokens"), (ids, 0, b"bad position count"),
                               (ids, (1 << 30) + 1, b"bad position count")):
            require(lib.stbl_prefill(m, ptr, n, None) < 0 and reason in lib.stbl_error(m), "invalid input accepted")
        p.ok(lib.stbl_rollback(m, 3))
        kept = p.save().raw
        pending()
        p.ok(lib.stbl_rollback(m, 3))
        require(p.save().raw == kept, "refusal changed pending verification")

        expected = None
        for env, capacity in (({LAYER: "0"}, 0), ({BUDGET: "0"}, 0), ({BUDGET: "1"}, 0), ({CAP: "8"}, 0),
                              ({TAIL: "0"}, 11), ({TAIL: "01"}, 10)):
            pending()
            with selected(env):
                token = p.ok(lib.stbl_prefill(m, ids, len(ids), None))
            p.position(16)
            stats = prefill_stats(lib, m)
            require(stats["span_capacity"] == capacity and stats["spans"] == bool(capacity), f"wrong path {env}")
            result = token, p.save().raw
            if expected is None:
                expected = result
            require(result == expected, f"control or fallback changed output {env}")
            p.refuse(ids, b"context full", 16)
    print("PASS settings, pending rollback, input validation, initial fallback and exact context")


def diagnostics(ckpt, ordinary, single, trace, root):
    def run(lib, env, cap):
        with selected(env), opened(lib, ckpt) as p:
            token = p.ok(lib.stbl_prefill(p.model, p.ids, len(p.ids), p.logits))
            require(prefill_stats(lib, p.model)["span_capacity"] == cap, "unexpected diagnostic schedule")
            return token, bytes(p.logits)

    with selected({TAIL: "bad", LAYER: "1"}):
        # The ordinary layer and trace builds must not even parse the experiment.
        control = run(ordinary, {}, 12)
        path = root / "trace.jsonl"
        require(run(trace, {TRACE: str(path)}, 12) == control, "trace changed output")
        summary = json.loads(path.read_text().splitlines()[-1])
        require(summary["positions"] == 12 and summary["spans"] == 1 and
                summary["attribution"]["span_capacity"] == 12, "trace silently split")
        dumps = ("STBL_DUMP", "STBL_DUMP_ROUTES")
        require(run(ordinary, {k: str(root / k) for k in dumps}, 0) == control, "dump control changed output")
        for key in dumps:
            path = root / (key + ".single")
            require(run(single, {key: str(path), BUDGET: "bad"}, 0) == control, "dump path changed output")
            require(path.stat().st_size and path.read_bytes() == (root / key).read_bytes(), "dump bytes changed")
    print("PASS ordinary layer trace and byte-identical stream and route dumps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ordinary", "lib", "trace", "ckpt"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    model = ROOT / "stbl/models/qwen4_moe/metal"
    match_source(args.ordinary.read_bytes(), model)
    require(TAIL.encode() not in args.ordinary.read_bytes() + args.trace.read_bytes(), "experimental flag leaked")
    try:
        match_source(args.lib.read_bytes(), model)
    except ValueError as exc:
        require("own checkout" in str(exc), str(exc))
    else:
        raise ValueError("cross-build guard accepted the prototype")
    libs = [bind(path) for path in (args.ordinary, args.lib, args.trace)]
    require(all(backend(lib) == "simulated" for lib in libs), "CPU fixture only")
    for key in list(os.environ):
        if key.startswith(("STBL_", "MOCK_")):
            del os.environ[key]
    os.environ.update(STBL_METAL_ROOT=str(ROOT / "stbl"), STBL_METAL_ANY_SHAPE="1", STBL_DSPARK="1",
                      STBL_MTP_DRAFTS="7", MOCK_KERNEL_SHA="1")
    with opened(libs[1], args.ckpt) as probe:
        admission(probe)
    with TemporaryDirectory() as directory:
        diagnostics(args.ckpt, *libs, Path(directory))


if __name__ == "__main__":
    main()
