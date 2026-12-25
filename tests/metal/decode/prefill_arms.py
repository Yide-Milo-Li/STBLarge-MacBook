"""Explicit prefill settings shared by the ABI, capacity and application workers."""
import argparse
from itertools import combinations
import re

import prefill_bf16 as bf16

SWITCHES = {
    "batch-swiglu": "STBL_METAL_PREFILL_BATCH_SWIGLU",
    "pipeline": "STBL_METAL_PREFILL_PIPELINE",
    "fused-reduce": "STBL_METAL_PREFILL_FUSED_REDUCE",
    "direct-span": "STBL_METAL_PREFILL_DIRECT_SPAN",
}
LIMITS = {
    "span-cap": "STBL_METAL_PREFILL_SPAN_CAP",
    "short-tail": "STBL_METAL_PREFILL_SHORT_TAIL",
}
COALESCE = "STBL_METAL_PREFILL_COALESCE_REDUCE"
HOST_PATHS = {
    "batch-lookup": "STBL_METAL_PREFILL_BATCH_LOOKUP",
    "fast-plan": "STBL_METAL_PREFILL_FAST_PLAN",
}
HOST_COUNTERS = {name.replace("-", "_") + "_layers": key for name, key in HOST_PATHS.items()}
OPTIONS = {"coalesce-reduce": COALESCE, **HOST_PATHS, **LIMITS}


def valid_group(names):
    return "coalesce-reduce" not in names or "fused-reduce" in names


def switches(arm):
    if not isinstance(arm, str):
        raise ValueError("expected a prefill arm name")
    if arm in ("chunked", "layer"):
        return ()
    selected = {}
    for option in arm.split("+"):
        name, sep, value = option.partition("=")
        if name in LIMITS:
            if not re.fullmatch(r"[1-9][0-9]{0,9}", value) or int(value) >= 2**32:
                raise ValueError(f"expected a positive uint32 for {name}")
        elif (name not in SWITCHES and name not in OPTIONS) or sep:
            raise ValueError(f"unknown prefill switch in {arm!r}")
        if name in selected:
            raise ValueError(f"duplicate prefill switch {name}")
        selected[name] = option
    if not valid_group(selected):
        raise ValueError("coalesce-reduce requires fused-reduce")
    return tuple(selected[k] for k in (*SWITCHES, *OPTIONS) if k in selected)


def canonical(arm):
    return "+".join(switches(arm)) or arm


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"repeated {option_string}")
        setattr(namespace, self.dest, values)


def add_arm(parser, option="--arm"):
    parser.add_argument(option, type=canonical, action=Once,
                        help="chunked, layer, or a '+' combination of " +
                        ", ".join([*SWITCHES, "coalesce-reduce (needs fused-reduce)", *HOST_PATHS,
                                   *(k + "=N" for k in LIMITS)]))


def pair(a, b):
    """Only an immediate parent isolates an incremental contribution."""
    before, after = set(switches(a)), set(switches(b))
    if (a != canonical(a) or b != canonical(b) or a == b or b == "chunked" or
            (before and (not before.issubset(after) or len(after - before) != 1))):
        raise ValueError("expected chunked, layer or an immediate parent against a different layer arm")
    return dict(A=a, B=b)


def matrix(arm, mib, tiles=None):
    request = bf16.fields({bf16.FIELD: tiles})
    common = ["--bf16-tiles", bf16.option(request)]
    names = switches(arm)
    if arm == "chunked":
        raise ValueError("select layer or the switches to combine")
    variants = ["chunked", "layer"] + ["+".join(c) for n in range(1, len(names) + 1)
                                       for c in combinations(names, n) if valid_group(c)]
    rows = []
    for b in variants[1:]:
        active = switches(b)
        parents = ["chunked"]
        if active:
            parents.append("layer")
        if len(active) > 1:
            for removed in active:
                parent = tuple(k for k in active if k != removed)
                if valid_group(parent):
                    parents.append("+".join(parent))
        for a in parents:
            rows.append(dict(**pair(a, b), added=[k for k in active if k not in switches(a)],
                             profile=["--against", a, "--arm", b, "--mib", str(mib), *common]))
    arms = {}
    for name in variants:
        args = ["--arm", name, *common]
        budget = [] if name == "chunked" else [str(mib << 20)]
        arms[name] = dict(capacity=args + (["--layer-prefill-bytes"] + budget if budget else []),
                          latency=args + (["--layer-bytes"] + budget if budget else []))
    return dict(arms=arms, pairs=rows, order=dict(time="ABBA", latency="ABBA", trace="AB", capacity="AB"), **request)


def arm_settings(arm, budget):
    if (type(budget) is not int or not 0 <= budget < 2**64 or
            (arm == "chunked") != (budget == 0) or arm != canonical(arm)):
        raise ValueError("give a positive uint64 byte budget for a layer arm only")
    enabled = switches(arm)
    settings = dict(STBL_METAL_LAYER_PREFILL=str(int(bool(budget))), STBL_METAL_LAYER_PREFILL_BYTES=str(budget),
                    **{key: str(int(name in enabled)) for name, key in SWITCHES.items()})
    # Earlier captures omit these options. Keep their settings unchanged.
    for option in enabled:
        name, _, value = option.partition("=")
        if name in OPTIONS:
            settings[OPTIONS[name]] = value or "1"
    return settings


def observed_settings(env):
    keys = ("STBL_METAL_LAYER_PREFILL", "STBL_METAL_LAYER_PREFILL_BYTES", *SWITCHES.values())
    return {k: env.get(k) for k in keys} | {k: env[k] for k in (*OPTIONS.values(), bf16.VARIABLE) if k in env}


def check_library(path, arm):
    """Reject known incompatible builds early. Only the trace can demonstrate activation."""
    binary = path.read_bytes()
    variables = SWITCHES | OPTIONS
    for option in switches(arm):
        name = option.partition("=")[0]
        if variables[name].encode() not in binary:
            raise ValueError(f"library does not recognize the requested switch {name}")
    return SWITCHES["direct-span"].encode() in binary
