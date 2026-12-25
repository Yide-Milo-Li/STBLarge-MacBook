"""Fixed training inputs and experiment definitions for the Qwen4 prefill measurements."""
from pathlib import Path

import prefill_bf16 as bf16
import run_suite_session as suite
from prefill_arms import SWITCHES, arm_settings, pair, switches

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "scripts/prompts_train.json"
MODEL = ROOT / "stbl/models/qwen4_moe"
BUDGETS = (64, 128, 192, 384)
MATRICES = ("screen", "budgets", "crossover", "confirm", "smoke")
RESERVED = ["zh-essay-8", "en-story-6", "code-py-2", "code-swift-1"]
# Use every other prompt. A cycle of a few prompts would repeat dozens of times in 4,096 tokens and
# route to few distinct experts, which can understate the misses of a real prompt.
MIXES = {mix: [key for key in suite.load(TRAIN) if key not in RESERVED and key.startswith("code-") == (mix == "code")]
         for mix in ("prose", "code")}
SCHEMA = "stbl-metal-prefill-4"
TIMING = ("norm", "row_wait", "attention", "router", "expert_read", "compute", "shared", "head", "per_position")


def cases(matrix, mib):
    if matrix not in MATRICES or type(mib) is not int or mib not in BUDGETS or (matrix == "budgets" and mib != 64):
        raise ValueError("invalid matrix or budget")
    lengths = [(4096, 8192)]
    mixes, drafts = ["prose"], [False]
    if matrix == "smoke":
        lengths, mixes, drafts = [(17, 64)], ["fixture"], [False, True]
    if matrix == "crossover":
        lengths = [(n, 8192) for n in (128, 256, 512, 1024, 2048)] + lengths + [(8192, 16384)]
    if matrix == "confirm":
        lengths += [(8192, 16384), (8192, 32768)]
        mixes, drafts = list(MIXES), [False, True]
    return [dict(mix=mix, n=n, context=ctx, mtp=mtp, budget=b << 20)
            for b in (BUDGETS if matrix == "budgets" else [mib])
            for n, ctx in lengths for mix in mixes for mtp in drafts]


def plan_cases(plan):
    rows = cases(plan["matrix"], plan["mib"])
    if plan["matrix"] == "smoke" and "coalesce-reduce" in switches(labels(selection(plan))["B"]):
        # A single reduction dispatch cannot demonstrate command grouping.
        return [dict(row, n=65, context=128) for row in rows]
    return rows


def schedule(plan):
    mode, switch = plan["mode"], plan["switch"]
    if (switch is not None and switch not in SWITCHES) or (selection(plan) and plan["matrix"] == "budgets"):
        raise ValueError("screen budgets without other switches")
    arms = {"time": "ABBA", "trace": "AB", "parity": "P"}[mode]
    return [dict(case=case, arm=arm, index=i, **bf16.fields(plan)) for case in plan_cases(plan)
            for i, arm in enumerate(arms)]


def selection(plan):
    if "arms" not in plan:
        return plan["switch"]
    arms = plan["arms"]
    if plan["switch"] is not None or arms != pair(arms["A"], arms["B"]):
        raise ValueError("invalid explicit prefill comparison")
    return arms


def labels(switch):
    if isinstance(switch, dict):
        return switch
    return pair("layer", switch) if switch else pair("chunked", "layer")


def settings(case, arm, switch, job=None):
    # Same-open parity starts from a forced chunked state.
    name = "chunked" if arm in ("P", "control") else labels(switch)[arm]
    env = arm_settings(name, 0 if name == "chunked" else case["budget"])
    # Preserve the exact manifest and worker settings of the original paired runner.
    # Its launch environment drops every inherited STBL_ variable.
    if switch in (None, "batch-swiglu", "pipeline"):
        for key in ("fused-reduce", "direct-span"):
            del env[SWITCHES[key]]
    elif arm == "P" and any("fused-reduce" in switches(name) for name in labels(switch).values()):
        # The engine loads the reduction shader at open and refuses a later request without it.
        # The worker sets the switch again for the control, A and B before each prefill.
        env[SWITCHES["fused-reduce"]] = "1"
    return dict(STBL_DSPARK=str(int(case["mtp"])), STBL_MTP_DRAFTS="7", STBL_METAL_PREFETCH_FILL="0",
                **env, **bf16.settings(job or {}))


def tokenizer_path(ckpt):
    path = ckpt / "tokenizer.json"
    return path if path.exists() else ckpt / "tokenizer-compat/tokenizer.json"


def engine_identity(ckpt, lib):
    # Hash the store manifests and stat the payloads without warming all the weights.
    shaders = [p for root in (ROOT / "stbl/metal/compute", MODEL / "metal") for p in root.glob("*.metal")]
    return dict(library=suite.sha256_file(lib), shaders={p.name: suite.sha256_file(p) for p in sorted(shaders)},
                checkpoint=suite.checkpoint_evidence(str(ckpt)),
                f11=suite.sha256_file(Path(str(ckpt) + ".f11") / "f11.manifest"),
                f11res=suite.sha256_file(Path(str(ckpt) + ".f11res") / "res.manifest"),
                makefile=suite.sha256_lf(ROOT / "stbl/metal/engine/Makefile"),
                dispatcher=suite.sha256_lf(ROOT / "stbl/metal/compute/dispatcher.mm"))


def fingerprint(ckpt, lib, mock):
    return dict(engine_identity(ckpt, lib),
                tokenizer=suite.sha256_file(ckpt / "ids.txt" if mock else tokenizer_path(ckpt)))


def training_cycle(encode, mix):
    training = suite.load(TRAIN)
    return [token for key in MIXES[mix] for token in encode(training[key] + "\n\n")]


def input_name(case):
    return f"{case['mix']}-{case['n']}.ids"


def inputs(ckpt, out, plan):
    mock = plan["matrix"] == "smoke"
    if mock:
        cycles = {"fixture": [int(x) for x in (ckpt / "ids.txt").read_bytes().split()]}
        revision = version = "fixture"
    else:
        import tokenizers
        tok = tokenizers.Tokenizer.from_file(str(tokenizer_path(ckpt)))
        cycles = {name: training_cycle(lambda s: tok.encode(s, add_special_tokens=False).ids, name)
                  for name in MIXES}
        revision = suite.load(MODEL / "model.json")["revision"]
        version = tokenizers.__version__
    files = {}
    for case in plan_cases(plan):
        name = input_name(case)
        if name in files:
            continue
        cycle = cycles[case["mix"]]
        if not cycle:
            raise ValueError("empty token cycle")
        n = case["n"]
        (out / name).write_bytes(b"".join(b"%d\n" % cycle[i % len(cycle)] for i in range(n)))
        files[name] = dict(count=n, cycle=len(cycle), sha256=suite.sha256_file(out / name))
    return dict(files=files, tokenizer_version=version, registry_revision=revision,
                training_sha256=suite.sha256_lf(TRAIN), keys=MIXES, reserved=RESERVED)


def read_ids(out, case, source, vocab):
    name = input_name(case)
    info = source["files"][name]
    if suite.sha256_file(out / name) != info["sha256"]:
        raise ValueError("input digest changed")
    ids = [int(x) for x in (out / name).read_bytes().split()]
    cycle = info["cycle"]
    if (len(ids) != case["n"] or info["count"] != len(ids) or type(cycle) is not int or cycle <= 0
            or ids[cycle:] != ids[:max(0, len(ids) - cycle)] or any(not 0 <= t < vocab for t in ids)):
        raise ValueError("invalid prefill input")
    return ids
