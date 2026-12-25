"""One fresh ABI open. Only the forced chunked control writes STBL_DUMP_ROUTES."""
import ctypes as ct
import os
from pathlib import Path
import sys
import threading

import capacity_probe
from check_prefill_cache import HISTORY, ROLES, calls, settings, validate_plan
from check_prefill_profile import WINDOWS, require
import prefill_bf16 as bf16
from prefill_cases import ROOT, fingerprint
from prefill_evidence import read
from prefill_worker import Probe, bind, sha
import run_suite_session as suite


def observe(lib, model, plan, control):
    probe = Probe(lib, model, plan["ids"], dict(mtp=False), plan["model"]["vocab"])
    require(probe.free == plan["capacity"], "wrong initial free slot count")
    keys = (ct.c_uint64 * probe.free)()

    def snapshot():
        size = lib.stbl_cache_keys(model, keys, len(keys))
        free = lib.stbl_cache_free_slots(model)
        require(0 <= size <= len(keys) and size + free == len(keys), "incomplete READY manifest")
        prefetch = (ct.c_uint64 * 4)()
        lib.stbl_prefetch(model, prefetch)
        counts = probe.snapshot()
        return dict(pos=lib.stbl_pos(model), ready_mru=keys[:size], free=free, main=counts["main"],
                    draft=counts["draft"], prefetch=list(prefetch))

    def interval(before, n, **fields):
        after = snapshot()
        require(after["pos"] == before["pos"] + n, "wrong retained position")
        delta = [b - a for a, b in zip(before["main"], after["main"], strict=True)]
        return dict(before=before, after=after, delta=delta, **fields)

    result = dict(plan=suite.digest(plan), backend=capacity_probe.backend(lib), history=HISTORY,
                  dump_routes=control, opened=probe.opened, calls=[])
    offset = 0
    for mode, n in calls(plan, control):
        env = settings(plan, mode)
        os.environ.update(env)
        before = snapshot()
        block = ct.byref(probe.ids, offset * ct.sizeof(ct.c_int))
        token = probe.ok(lib.stbl_prefill(model, block, n, probe.logits))
        stats = capacity_probe.prefill_stats(lib, model)
        width = stats["span_capacity"] or capacity_probe.WIDTH
        spans = [min(width, n - i) for i in range(0, n, width)]
        result["calls"].append(interval(before, n, mode=mode, positions=n, offset=offset, settings=env,
                                        token=token, logits=sha(probe.logits), stats=stats, spans=spans))
        offset += n
    # A library ignoring STBL_DSPARK=0 can have zero draft counters.
    probe.drafts(token)
    for name in WINDOWS:
        before = snapshot()
        tokens, logits = [], []
        for _ in range(plan[name]):
            tokens.append(token)
            token = probe.ok(lib.stbl_step(model, token, probe.logits))
            logits.append(sha(probe.logits))
        result[name] = interval(before, plan[name], tokens=tokens, logits=logits, next=token)
    # A state save can commit pending work. Keep it outside all observed intervals.
    result["continued_state"] = sha(probe.save())
    return result


def worker(ckpt, library, out, role):
    plan = read(out / "plan.json")
    validate_plan(plan, (out / "input.ids").read_bytes())
    fixture = plan["input"]["source"] == "fixture"
    require(role in ROLES and fingerprint(ckpt, library, fixture) == plan["build"], "wrong worker or build")
    control = role == "control"
    env = dict(settings(plan, "chunked"), STBL_METAL_ROOT=str(ROOT / "stbl"))
    if fixture:
        env.update(STBL_METAL_ANY_SHAPE="1", MOCK_KERNEL_SHA="1")
    if control:
        env["STBL_DUMP_ROUTES"] = str(out / "routes.bin")
        require(not os.path.lexists(env["STBL_DUMP_ROUTES"]), "refusing to overwrite routes.bin")
    require(not any(k.startswith(("STBL_", "MOCK_", "P5_")) for k in os.environ), "unexpected engine overrides")
    os.environ.update(env)
    lib = bind(library)
    require((capacity_probe.backend(lib) == "simulated") == fixture, "backend does not match input source")
    error = ct.create_string_buffer(4096)
    request = bf16.observe(plan)
    model = lib.stbl_open(os.fsencode(ckpt), plan["context"], plan["capacity"], error, len(error))
    require(model, error.value.decode(errors="replace"))
    try:
        result = observe(lib, model, plan, control)
        result.update(request)
    finally:
        lib.stbl_close(model)
    suite.write(out / f"{role}.json", result)


if __name__ == "__main__":
    # The supervisor's death releases the benchmark lock. Do not keep the model open after it.
    threading.Thread(target=capacity_probe.follow, args=(int(sys.argv[5]),), daemon=True).start()
    worker(*map(Path, sys.argv[1:4]), sys.argv[4])
