"""Validate raw serial/forward profiles and compare the same cache pass across builds."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from draft_experiment_analysis import compare_price, count, digest, number
from forward_cost import expected_tokens
from forward_profile import F11_SHADER, checksum, schedule

# Host intervals outside encoding that exist only for a stage. Ranking serves the router and
# the routed experts, so either bound includes it.
STAGE_HOST = dict(qsa=("qsa_select_us",), router_shared=("route_us",), head=("head_us",),
                  routed=("route_us", "lookup_us", "slot_wait_us", "ready_us"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    # DecodeBatchTime stores microseconds as floats, the block uses doubles.
    return math.isclose(x, y, abs_tol=1e-4, rel_tol=1e-6)


def within(small, large):
    return small <= large or close(small, large)


def stage(data, active=True):
    duration = number(data["encode_us"])
    dispatches = count(data["dispatches"])
    require(dispatches > 0 if active else not dispatches and not duration, "invalid stage dispatch count")
    return duration


def inspect_block(b, cfg):
    """Return disjoint host intervals, the overlapping ones each stage owns and its GPU envelopes."""
    wall = number(b["wall_us"], positive=True)
    layers, width = b["layers"], b["width"]
    require(len(layers) == cfg["layers"], "incomplete layer coverage")
    costs = Counter()
    enc = Counter(head=stage(b["head"]))
    envelope = Counter()
    owned = Counter()
    stats = Counter()
    cache = b["cache"]
    for key in ("read_bytes", "read_ns", "crc_ns", "bind_ns", "row_bytes", "row_read_ns", "evictions"):
        stats[key] += count(cache[key], 0, 2**64 - 1)
    for i, layer in enumerate(layers):
        body = layer["body"]
        require(count(layer["layer"]) == i and body in ("qsa", "gdn"), "bad layer order or attention body")
        pairs = count(layer["pairs"], 1)
        unique = count(layer["unique"], cfg["top_k"], min(pairs, cfg["experts"]))
        hits, misses = count(layer["hits"]), count(layer["misses"])
        require(hits + misses == unique and pairs == width * cfg["top_k"], "inconsistent route union")
        stats.update(pairs=pairs, unique=unique, hits=hits, misses=misses, late=count(layer["late"], 0, hits))
        for key in ("route_us", "qsa_select_us", "lookup_us", "slot_wait_us", "row_wait_us", "ready_us"):
            costs[key] += number(layer[key])
        require(body == "qsa" or not layer["qsa_select_us"], "QSA selection on GDN layer")
        entry, exit_ = stage(layer["entry"]), stage(layer["exit"])
        ple = stage(layer["ple"], i == cfg["ple_layer"])
        shared = stage(layer["router_shared"])
        require(ple <= entry and shared <= exit_ and
                layer["ple"]["dispatches"] <= layer["entry"]["dispatches"] and
                layer["router_shared"]["dispatches"] <= layer["exit"]["dispatches"], "nested stage exceeds parent")
        enc["dense_hc"] += (entry - ple) + (exit_ - shared)
        enc["ple"] += ple
        enc["router_shared"] += shared
        enc[body] += stage(layer["attention"])
        enc["routed"] += stage(layer["routed"])
        if i == cfg["ple_layer"]:
            owned["ple"] += layer["row_wait_us"]  # with the embedding when this is layer 0
    # Only a forward after another one in this pass has a retained GDN state to fold.
    folds = bool(cfg["forward"] and b["pos"] and any(layer["body"] == "gdn" for layer in layers))
    fold = stage(b["fold"], folds)
    if folds:
        enc["gdn"] += fold
    for key in ("hits", "misses", "late"):
        require(count(cache[key]) == stats[key], "cache total differs from layer counts")
    require(not cfg["preload"] or not (stats["misses"] or stats["read_bytes"]), "demand read after preload")
    for key in ("slot_wait_us", "row_wait_us"):
        require(close(number(b[key]), costs[key]), "layer wait total differs")
    require(close(number(b["select_us"]), costs["route_us"] + costs["qsa_select_us"]), "selection total differs")
    # The head releases the final lease outside the layer loop.
    require(within(costs["lookup_us"], number(b["lookup_us"])), "lookup total exceeds block")
    costs["lookup_us"] = b["lookup_us"]
    costs["head_us"] = number(b["head_us"])
    for name, keys in STAGE_HOST.items():
        owned[name] += sum(costs[key] for key in keys)

    submissions = b["submits"]
    index = dispatches = 0
    previous = gpu = batch = encoded = 0.0
    for i in range(len(layers) + 1):
        head = i == len(layers)
        require(index < len(submissions), "missing submission")
        split = submissions[index]["part"] == 1
        require(not split or (not head and layers[i]["body"] == "qsa"), "unexpected split submission")
        group_count = 0
        for part in ((1, 2) if split else (0,)):
            require(index < len(submissions), "missing QSA back")
            s = submissions[index]
            index += 1
            require(count(s["layer"]) == i and count(s["part"]) == part, "out-of-order submission")
            group_count += count(s["dispatches"], 1)
            encode = number(s["encode_us"])
            commit = number(s["commit_us"])
            wait = number(s["wait_us"])
            done = number(s["done_us"], positive=True)
            require(commit + wait > 0 and within(previous + encode + commit + wait, done) and within(done, wall),
                    "invalid completion timeline")
            previous = done
            encoded += encode
            costs["commit_us"] += commit
            costs["wait_us"] += wait
            if cfg["mock"]:
                require(s["gpu_us"] is None and s["batch_us"] is None, "synthetic device timing")
                continue
            g = number(s["gpu_us"], positive=True)
            t = number(s["batch_us"], positive=True)
            require(within(g, t) and within(t, commit + wait), "invalid GPU, batch or commit interval")
            gpu += g
            batch += t
            # A split back carries no prior lease. Only the front can contain PLE.
            if i and part != 2:
                envelope["routed"] += g
            if head:
                envelope["head"] += g
            else:
                envelope[layers[i]["body"]] += g
                if not i and folds and part != 2 and layers[i]["body"] != "gdn":
                    envelope["gdn"] += g  # the fold alone
                envelope["dense_hc"] += g
                if i == cfg["ple_layer"] and part != 2:
                    envelope["ple"] += g
                if part != 1:
                    envelope["router_shared"] += g
        own = b["head"]["dispatches"] if head else sum(layers[i][k]["dispatches"] for k in ("entry", "attention", "exit"))
        if i:
            own += layers[i - 1]["routed"]["dispatches"]
        else:
            own += b["fold"]["dispatches"]
        require(own == group_count, "composite dispatch count differs")
        dispatches += group_count
    require(index == len(submissions) and dispatches == count(b["dispatches"]), "unexpected submission or dispatch")
    total_encode = number(b["encode_us"])
    require(close(encoded + costs["ready_us"], total_encode) and within(sum(enc.values()), encoded),
            "invalid encode accounting")
    costs["encode_us"] = total_encode - costs["ready_us"]
    require(costs["encode_us"] >= 0 and sum(costs.values()) <= wall, "host intervals exceed block wall")
    costs["other_us"] = wall - sum(costs.values())
    stats.update(dispatches=dispatches, submissions=index, fold_dispatches=b["fold"]["dispatches"])
    return costs, enc, owned, envelope, stats, gpu, batch


def read_record(source, kind):
    line = source.readline()
    require(line, f"missing {kind} record")
    data = json.loads(line)
    require(data["kind"] == kind, f"expected {kind} record")
    return data


def check_header(cfg, plan, arm, width):
    require(count(cfg["version"]) == 1 and count(cfg["forward"]) == width, "wrong schema or forward width")
    for key in ("tokens", "passes", "context", "capacity", "readers"):
        require(count(cfg[key], 1) == count(plan[key], 1), f"mismatched {key}")
    for key in ("mock", "preload"):
        require(type(cfg[key]) is bool and cfg[key] is plan[key], f"mismatched {key}")
    require(cfg["mock"] or cfg["device"] != "mock-cpu", "mock marked as device")
    require(isinstance(cfg["device"], str) and cfg["device"] and re.fullmatch("[0-9a-f]{1,16}", cfg["model"]),
            "invalid device or model identity")
    require(cfg["pair"] in ("gd", "scalar") and plan["pair"] in (None, cfg["pair"]), "mismatched kernel pair")
    # Serial steps never load the grouped F11 kernels, whatever the option says.
    grouped = plan["builds"][arm]["shaders"].get(F11_SHADER, "") if width else ""
    require(cfg["f11_columns"] == grouped, "grouped F11 kernels differ from the recorded option")
    require(cfg["tokens"] <= cfg["context"], "input exceeds context")
    count(cfg["ple_layer"], 0, count(cfg["layers"], 1) - 1)
    count(cfg["top_k"], 1, count(cfg["experts"], 1))
    count(cfg["vocab"], 1)


def ceiling(total, removable):
    """Amdahl limit if the specified interval vanished and everything else stayed fixed."""
    return total / (total - removable) if total > removable else None


def read_pass(source, cfg, pass_no, ids_hash):
    width, tokens = cfg["forward"] or 1, cfg["tokens"]
    walls = defaultdict(list)
    host, stages, owned, envelope, stats = Counter(), Counter(), Counter(), Counter(), Counter()
    gpu = batch = 0.0
    ids, parity = sha256(), sha256()
    bodies = None
    for pos in range(0, tokens, width):
        b = read_record(source, "block")
        actual = min(width, tokens - pos)
        require(count(b["pass"]) == pass_no and count(b["pos"]) == pos and count(b["width"]) == actual,
                "unexpected pass, position or tail width")
        require(len(b["rows"]) == actual, "missing digest row")
        for fed, prediction, bits in b["rows"]:
            count(fed, 0, cfg["vocab"] - 1)
            count(prediction, 0, cfg["vocab"] - 1)
            require(re.fullmatch("[0-9a-f]{1,16}", bits), "invalid logit digest")
            ids.update(f"{fed}\n".encode())
            parity.update(f"{fed} {prediction} {bits}\n".encode())
        costs, enc, own, bounds, counts, g, t = inspect_block(b, cfg)
        shape = [layer["body"] for layer in b["layers"]]
        require(bodies is None or bodies == shape, "layer types changed")
        bodies = shape
        host.update(costs)
        stages.update(enc)
        owned.update(own)
        envelope.update(bounds)
        stats.update(counts)
        gpu += g
        batch += t
        walls[actual].append(b["wall_us"])
    require(ids.hexdigest() == ids_hash, "input ID digest differs")
    end = read_record(source, "end")
    require(count(end["pass"]) == pass_no, "unexpected pass end")
    final = number(end["final_commit_us"])
    require(final > 0 if cfg["forward"] else final == 0, "invalid final commit")
    result = dict(pass_number=pass_no, blocks=sum(map(len, walls.values())), tail=tokens % width,
                  actual_widths={str(k): len(v) for k, v in walls.items()}, counters=dict(stats))
    if not cfg["mock"]:
        total = sum(map(sum, walls.values())) + final
        host["final_commit_us"] = final
        if "gdn" in bodies:
            owned["gdn"] += final
        result.update(total_us=total, ms_per_token=total / tokens / 1000,
                      block_mean_us={str(k): sum(v) / len(v) for k, v in walls.items()},
                      host_us=dict(host), encode_detail_us=dict(stages), gpu_us=gpu, batch_us=batch,
                      host_speedup_limits={k: ceiling(total, value) for k, value in host.items() if k != "other_us"},
                      gpu_envelope_us=dict(envelope), stage_host_us=dict(owned),
                      stage_speedup_limits={k: ceiling(total, value + owned[k] + envelope[k])
                                            for k, value in stages.items()})
    return result, parity.hexdigest(), bodies


def draft_price(row, width, serial_ms, draft_ms, probability):
    """Count a clipped last proposal and charge all offered positions, including rejections."""
    blocks, tail = row["blocks"], row["tail"]
    offered = width - 1 - (width - tail if tail else 0) / blocks
    price = row["total_us"] / (1000 * blocks) + draft_ms * offered

    def kept(p):
        return expected_tokens(width, [p] * (width - 1), blocks, tail)

    result = compare_price(kept(probability), price, serial_ms)
    target = result["break_even_tokens"]
    threshold = None
    if offered and target <= kept(1):
        low, high = 0.0, 1.0
        for _ in range(55):
            mid = (low + high) / 2
            if kept(mid) < target:
                low = mid
            else:
                high = mid
        threshold = high if target > 1 else 0.0
    result.update(offered_per_round=offered, break_even_conditional_p=threshold,
                  can_beat_serial=target < kept(1))
    return result


def analyze(directory, draft_ms=0.0, probability=1.0):
    number(draft_ms)
    require(number(probability) <= 1, "conditional acceptance exceeds one")
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    completed = json.loads((directory / "completed.json").read_text(encoding="utf-8"))
    require(count(plan["version"]) == 1, "unsupported plan")
    identity = parity = bodies = None
    rows = {}
    for filename, item in zip_longest(schedule(plan), completed):
        require(item and filename and item["file"] == filename, "missing or out-of-order capture")
        path = directory / filename
        require(checksum(path) == digest(item["sha256"]), f"changed raw file {filename}")
        repetition, arm, width = path.stem.split("-")
        with path.open(encoding="utf-8") as source:
            cfg = read_record(source, "run")
            check_header(cfg, plan, arm, int(width))
            # The grouped F11 kernels may be the difference under test. check_header covers them.
            common = {k: v for k, v in cfg.items() if k not in ("forward", "f11_columns")}
            require(identity is None or common == identity, "incompatible device, model or configuration")
            identity = common
            for p in range(1, cfg["passes"] + 1):
                row, bits, shape = read_pass(source, cfg, p, digest(plan["ids_sha256"]))
                require(parity is None or (parity == bits and bodies == shape),
                        f"serial prediction, logit digest or layer mismatch in {filename}, pass {p}")
                parity, bodies = bits, shape
                row.update(round=int(repetition), build=arm, forward=int(width))
                rows[int(repetition), arm, int(width), p] = row
            require(not source.read(), "trailing profile records")
    result = dict(version=1, config=identity, builds=plan["builds"], ids_sha256=plan["ids_sha256"],
                  parity_sha256=parity, layers=bodies, performance_valid=not plan["mock"], runs=list(rows.values()))
    if plan["mock"]:
        return result

    result.update(draft_ms_per_proposal=draft_ms, conditional_acceptance=probability, comparisons=[])
    ratios = defaultdict(list)
    for (rep, arm, width, p), row in rows.items():
        serial = rows[rep, arm, 0, p]["ms_per_token"]
        if width:
            row["fixed_input_speedup"] = serial / row["ms_per_token"]
            row["draft_scenario"] = draft_price(row, width, serial, draft_ms, probability)
        if arm == "b":
            ratios[width, p].append(rows[rep, "a", width, p]["total_us"] / row["total_us"])
    for (width, p), values in sorted(ratios.items()):
        result["comparisons"].append(dict(forward=width, pass_number=p, a_over_b=values, median=median(values)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--draft-ms", type=float, default=0.0, help="assumed milliseconds per proposed position")
    parser.add_argument("--acceptance", type=float, default=1.0, help="constant conditional probability at each depth")
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.directory, args.draft_ms, args.acceptance), indent=2, allow_nan=False))
    except (KeyError, ValueError, OSError, TypeError, OverflowError) as exc:
        sys.exit(f"forward profile: {exc}")


if __name__ == "__main__":
    main()
