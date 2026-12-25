"""Opt-in application piece experiments. A host plan is never an observed Metal counter."""

import subprocess
from pathlib import Path

from prefill_arms import LIMITS, SWITCHES, arm_settings


def capacities(args, lengths):
    settings = arm_settings(args.arm, args.layer_bytes)
    fields = [str(args.layer_bytes), settings[SWITCHES["batch-swiglu"]],
              settings.get(LIMITS["span-cap"], "0"), settings.get(LIMITS["short-tail"], "0")]
    data = " ".join([*fields, *map(str, lengths)])
    result = subprocess.check_output([args.root / "plan"], input=data, text=True)
    return dict(zip(lengths, map(int, result.split()), strict=True))


def policies(args, history):
    # Link the host validators that share routed_plan.cpp with the scratch layout.
    # This keeps the helper independent of the linker's dead-code elimination.
    here = Path(__file__).resolve().parent
    stbl = here.parents[2] / "stbl"
    subprocess.run(["c++", "-std=c++17", "-pthread", "-I", stbl,
                    here / "prefill_latency_plan.cpp", stbl / "models/qwen4_moe/metal/routed_plan.cpp",
                    stbl / "metal/compute/validate.cpp", stbl / "metal/weights/catalog.cpp",
                    stbl / "metal/weights/store.cpp", stbl / "safetensors.cpp",
                    "-o", args.root / "plan"], check=True)
    span = capacities(args, [history])[history]
    if not span:
        raise ValueError("the budget and span limits cannot fit a layer span for the prompt history")
    return [dict(name="single", tokens=None), dict(name="adaptive", tokens=None),
            dict(name="fixed", tokens=args.compare_pieces), dict(name="span", tokens=span)]


def check_calls(row, policy, history, prefix, *, interactive):
    """Reconstruct the production loop independently from encoded structural cuts."""
    total = row["prompt_tokens"]
    assert row["cached_tokens"] < history < total
    assert row["history_end"] == (history if row["position"] >= history else 0), "wrong saved history boundary"
    if row["how"] == "fresh, prefix hit":
        assert row["cached_tokens"] == prefix > 0
    new_prefix = prefix if row["how"] == "fresh, prefix new" else 0
    expected_polls = []
    for call in row["calls"]:
        start = call["offset"]
        if start < new_prefix:
            segment, end = "prefix", new_prefix
        elif start < history:
            segment, end = "history", history
        else:
            segment, end = "generation", total
        assert call["segment_end"] == end, "unexpected Engine.prefill boundary"
        eligible = segment != "prefix" and policy["name"] != "single" and (interactive or row["stream"])
        request = None
        if eligible:
            expected_polls.append((start, True))
            rate = call["rate_before"]
            request = policy["tokens"] or (512 if rate is None else max(512, int(rate * 3) // 8 * 8))
        assert call["requested_tokens"] == request, "wrong piece request"
        remaining = end - start
        # serve.Engine absorbs a tail no larger than half a requested piece.
        expected = request if request and remaining > request + request // 2 else remaining
        assert call["length"] == expected, "wrong effective piece length"
        call.update(segment=segment, cancel_before_next_piece=eligible and start + expected < total)
    if row["unfed_tokens"]:
        expected_polls.append((row["position"], False))
    observed = [(p["position"], p["alive"]) for p in row["polls"] if p["phase"] == "prefill"]
    assert observed == expected_polls, "wrong prefill cancellation checks"


def comparison(args, runs):
    """Keep work counts and raw observations separate. No timing verdict on these single runs."""
    lengths = set()
    for run in runs:
        for row in run["turns"]:
            lengths.update(c["length"] for c in row["calls"])
            # Charge only the positions actually processed, including a
            # truncated history when the client left during its first call.
            segments = {}
            for call in row["calls"]:
                key = call["segment"]
                segments[key] = segments.get(key, 0) + call["length"]
            row["segment_tokens"] = segments
            lengths.update(segments.values())
    planned = capacities(args, sorted(lengths))

    def spans(n):
        return (n + planned[n] - 1) // planned[n] if planned[n] else 0

    results = []
    for run in runs:
        for row in run["turns"]:
            calls = row["calls"]
            for call in calls:
                n = call["length"]
                call.update(planned_capacity=planned[n], planned_spans=spans(n))
                if call["metal"] is not None:
                    assert call["metal"]["span_capacity"] == planned[n], "engine and host span plans differ"
            segments = row["segment_tokens"]
            results.append(dict(run=run["name"], case=row["case"], policy=run["piece_policy"]["name"],
                                prompt_sha256=row["prompt_sha256"],
                                cached_tokens=row["cached_tokens"], new_tokens=row["new_tokens"],
                                unfed_tokens=row["unfed_tokens"], repeated_tokens=row.get("repeated_tokens"),
                                calls=len(calls), segments=len(segments), call_seconds=sum(c["seconds"] for c in calls),
                                unsplit_planned_spans=sum(spans(n) for n in segments.values()),
                                planned_spans=sum(c["planned_spans"] for c in calls),
                                observed_spans=None if args.mock else sum(c["metal"]["spans"] for c in calls),
                                ttft_s=row["ttft_s"], first_text_s=row["first_text_s"],
                                cancel_observed_s=row.get("cancel_observed_s"), cancel_engine_s=row.get("cancel_engine_s"),
                                cancel_ready_s=row.get("cancel_ready_s")))
    return results
