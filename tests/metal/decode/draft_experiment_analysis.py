"""Validate a draft capture and price hypothetical fixed depths without loading a model."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

from forward_cost import expected_tokens


MODES = [(None, "serial")] + [(n, mode) for n in (0, 1) for mode in ("serial", "fixed", "auto", "zero")]
# The stbl_timing slots that stbl_api.cpp fills. The CPU adapter fills none.
TIMINGS = dict(row_wait_ms=1, router_ms=3, expert_read_ms=4, compute_ms=5, head_ms=7)


def write_json(path, data):
    content = json.dumps(data, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as out:
        out.write(content + "\n")


def number(x, *, positive=False):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (positive and not x):
        raise ValueError(f"invalid measurement or price {x!r}")
    return x


def count(x, low=0, high=2**31 - 1):
    if type(x) is not int or not low <= x <= high:
        raise ValueError(f"invalid count {x!r}, expected {low}..{high}")
    return x


def fraction(n, d):
    return n / d if d else None


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected a SHA-256 digest")
    return value


def acceptance(rounds, end):
    """An unoffered depth, a rejected prefix and a short budget have different denominators."""
    curve = []
    for depth in range(1, 8):
        eligible = offered = reached = accepted = 0
        for row in rounds:
            if row["position"] + depth >= end:
                continue
            eligible += 1
            if row["proposed"] >= depth:
                offered += 1
                reached += row["kept"] >= depth
                accepted += row["kept"] > depth
        curve.append(dict(depth=depth, eligible=eligible, offered=offered, reached=reached, accepted=accepted,
                          conditional=fraction(accepted, reached), cumulative=fraction(accepted, offered),
                          policy_yield=fraction(accepted, eligible)))
    return curve


def compare_price(tokens, total, serial):
    return dict(tokens_per_round=tokens, round_ms=total, ms_per_token=total / tokens,
                break_even_tokens=total / serial, break_even_round_ms=tokens * serial,
                speedup_vs_serial=tokens * serial / total)


def measured(run, prompt, steps, boundary, serial):
    rounds = run["rounds"]
    mode = run["mode"]
    pos, end = prompt, prompt + steps
    draft = verify = rollback = draft_ema = 0.0
    clipped = positions = labels = 0
    for row in rounds:
        if count(row["position"]) != pos:
            raise ValueError("noncontiguous round positions")
        proposed = count(row["proposed"], 0, 7)
        if (mode == "fixed" and proposed != 7) or (mode in ("serial", "zero") and proposed):
            raise ValueError("proposal count disagrees with mode")
        width = min(1 + proposed, end - pos)
        positions += width
        clipped += 1 + proposed - width
        pos += count(row["kept"], 1, width)
        verify += number(row["verify_ms"], positive=True)
        if mode != "serial":
            draft += number(row["draft_ms"])
            draft_ema = 0.9 * draft_ema + 0.1 * row["draft_ms"]
            rollback += number(row["rollback_ms"])
        elif row["draft_ms"] is not None or row["rollback_ms"] is not None:
            raise ValueError("unexpected serial draft or rollback cost")
        if mode == "auto" and width == 1 + proposed:
            # Accepted drafts and the first rejection. A clipped block gives none.
            labels += min(row["kept"], proposed)
    if pos != end:
        raise ValueError("incomplete decode")
    counters = run["counters"]
    for group in ("main", "draft"):
        for counter in ("hits", "misses"):
            count(counters[group + "_" + counter], high=2**64 - 1)
    for key, value in counters.items():
        if key.endswith("_ms") and value is not None:
            number(value)
    if mode in ("zero", "serial") and (counters["draft_hits"] or counters["draft_misses"]):
        raise ValueError("unexpected MTP expert access without drafting")
    if mode in ("auto", "zero"):
        # Every flush runs inside its draft call. The same average of those
        # calls bounds the saved price and exposes a wrong offset or unit.
        if number(run["flush_ema_ms"]) > draft_ema * (1 + 1e-9):
            raise ValueError("flush average exceeds the draft calls")
    elif run["flush_ema_ms"] is not None:
        raise ValueError("only the automatic path updates the flush average")
    if run["flush_ms"] is not None:
        raise ValueError("standalone flush timing is unavailable")
    if run["calibration_labels"] != (None if run["norm"] is None else labels):
        raise ValueError(f"expected {labels} calibration labels, saved {run['calibration_labels']}")
    prior = run["verify_prior_s"]
    if mode == "auto":
        if not isinstance(prior, list) or len(prior) != 2:
            raise ValueError("missing verification prior")
        number(abs(prior[0]))  # a user's intercept may be negative
        number(prior[1])
    elif prior is not None:
        raise ValueError("only the automatic path has a verification prior")
    n = len(rounds)
    total = (draft + verify + rollback) / n
    return dict(mode=mode, norm=run["norm"], prefill_ms=number(run["prefill_ms"]), rounds=n,
                zero_proposal_rounds=sum(r["proposed"] == 0 for r in rounds) if mode != "serial" else None,
                anchors_at_or_past_selection=sum(r["position"] >= boundary for r in rounds),
                tail_clipped_proposals=clipped, verified_positions=positions, verified_tokens=steps,
                verified_drafts=positions - n, accepted_drafts=steps - n,
                draft_ms_per_round=draft / n if mode != "serial" else None, verify_ms_per_round=verify / n,
                rollback_ms_per_round=rollback / n if mode != "serial" else None,
                flush_ms=run["flush_ms"], flush_ema_ms=run["flush_ema_ms"], counters=counters,
                verify_prior_s=prior, calibration_labels=run["calibration_labels"],
                acceptance=acceptance(rounds, end) if mode != "serial" else None,
                **compare_price(steps / n, total, serial or total))


def scenarios(prices, rounds, end, serial):
    # Hold the same uncensored sample at every depth. These are static
    # full-round scenarios, not a simulation of a different round schedule.
    full = [r for r in rounds if r["position"] + 8 <= end]
    rows = []
    for price in prices:
        if not isinstance(price, dict) or not isinstance(price.get("name"), str) or not price["name"].strip():
            raise ValueError("expected a named scenario")
        if set(price) - {"name", "serial_ms", "verify_ms", "draft_ms", "flush_ms", "acceptance"}:
            raise ValueError("unknown scenario field")
        step = number(price.get("serial_ms", serial), positive=True)
        times = price["verify_ms"]
        if not isinstance(times, list) or len(times) != 8:
            raise ValueError("need eight verification prices")
        curve = price.get("acceptance")
        if "acceptance" in price:
            if not isinstance(curve, list) or len(curve) != 7 or any(number(p) > 1 for p in curve):
                raise ValueError("need seven conditional acceptance probabilities")
        results = []
        for depth, ms in enumerate(times):
            total = number(ms, positive=True) + depth * number(price["draft_ms"]) + number(price["flush_ms"])
            if curve is not None:
                tokens = expected_tokens(depth + 1, curve)
            elif full:
                tokens = sum(min(r["kept"], depth + 1) for r in full) / len(full)
            else:
                tokens = 1 if not depth else None
            result = compare_price(tokens, total, step) if tokens else None
            results.append(dict(depth=depth, estimate=result))
        rows.append(dict(name=price["name"], serial_ms=step, full_rounds=len(full),
                         acceptance_source="supplied" if curve is not None else "fixed", depths=results))
    return rows


def check_state(run, baseline, same_norm, layout):
    state = run["state"]
    digest(state["roundtrip"])
    digest(state["main"])
    count(state["main_bytes"], 1, 2**64 - 1)
    if count(state["layout"]) != layout:
        raise ValueError("wrong session layout")
    for key in ("token_sha256", "logit_sha256"):
        if digest(run[key]) != baseline[key]:
            raise ValueError(f"{key} differs from no-draft serial")
    for key in ("main", "main_bytes"):
        if state[key] != baseline["state"][key]:
            raise ValueError("main state differs from no-draft serial")
    if run["norm"] is not None and digest(state["mtp"]) != same_norm["state"]["mtp"]:
        raise ValueError("MTP state differs from same-norm serial")
    if run["norm"] is None and state["mtp"] is not None:
        raise ValueError("no-draft baseline has MTP state")


def report(data, prices=()):
    if data["format"] != "draft-experiment-v1" or data["backend"] not in ("host", "mock", "metal"):
        raise ValueError("unknown draft experiment format or backend")
    if not data["cases"] or not isinstance(prices, (tuple, list)):
        raise ValueError("need captured cases and a list of scenarios")
    steps = count(data["steps"], 1)
    boundary = count(data["first_selection_rows"], 1)
    base = 2 if data["backend"] == "host" else 1
    cases = []
    for case in data["cases"]:
        prompt = count(case["prompt_tokens"], 1)
        runs = case["runs"]
        if [(r["norm"], r["mode"]) for r in runs] != MODES:
            raise ValueError("incomplete or reordered comparison")
        summaries = []
        serial = None
        for run in runs:
            norm = run["norm"]
            if run["mode"] == "serial":
                same_norm = run
            layout = base if norm is None else base + 1 + count(norm, 0, 1)
            try:
                check_state(run, runs[0], same_norm, layout)
                if any((run["counters"][key] is None) != (data["backend"] == "host") for key in TIMINGS):
                    raise ValueError("component timings disagree with the backend")
                row = measured(run, prompt, steps, boundary, serial)
            except ValueError as exc:
                raise ValueError(f"prompt {len(cases) + 1}, norm {norm}, {run['mode']}: {exc}") from exc
            if serial is None:
                serial = row["ms_per_token"]
            if run["mode"] == "fixed":
                row["scenarios"] = scenarios(prices, run["rounds"], prompt + steps, serial)
            summaries.append(row)
        cases.append(dict(prompt_tokens=prompt, prompt_sha256=digest(case["prompt_sha256"]), runs=summaries))
    return dict(format="draft-analysis-v1", backend=data["backend"], steps=steps, capacity=count(data["capacity"]),
                options=data["options"],
                first_selection_rows=boundary, config_sha256=digest(data["config_sha256"]),
                library_sha256=digest(data["library_sha256"]), scenario_inputs=prices, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--scenarios", type=Path, help="JSON array of hypothetical full-round prices in ms")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        prices = json.loads(args.scenarios.read_text()) if args.scenarios else []
        write_json(args.out, report(json.loads(args.capture.read_text()), prices))
    except (OSError, TypeError, KeyError, ValueError, OverflowError) as exc:
        sys.exit(f"draft_experiment_analysis: {exc}")


if __name__ == "__main__":
    main()
