"""Replay a complete CPU fixture trace without opening a model or loading the probe."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

from draft_experiment_analysis import count, digest as check_digest
from prefill_arms import arm_settings
from run_suite_session import digest


SCHEMA = "qwen4-mtp-cache-1"
WINDOWS = ("first", "steady")
HISTORY = dict(backend="cpu-fixture", start="cold", prefix=0, resets=0, preload=0, prefetch=0,
               policy="lru", draft="fixed", decode="greedy")
MODEL = dict(num_hidden_layers=4, mtp_num_hidden_layers=1, num_experts=32, num_experts_per_tok=4,
             vocab_size=128, hidden_size=2048, moe_intermediate_size=512, hc_count=4)
SETTINGS = dict(STBL_DSPARK="1", STBL_MTP_DRAFTS="7", STBL_METAL_PREFETCH_FILL="0",
                STBL_METAL_ANY_SHAPE="1", MOCK_KERNEL_SHA="1")
LAYERS, EXPERTS = MODEL["num_hidden_layers"], MODEL["num_experts"]
K, VOCAB = MODEL["num_experts_per_tok"], MODEL["vocab_size"]
BUDGET = 64 << 20
END = object()


def settings(mode):
    return arm_settings(mode, BUDGET if mode == "layer" else 0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(where, actual, expected):
    # Keep the first mismatching ordinal or field, including type changes
    # such as a JSON boolean in place of a hit count.
    require(type(actual) is type(expected), f"{where}: unexpected type")
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"{where}: missing or unexpected fields")
        for key in expected:
            same(f"{where}.{key}", actual[key], expected[key])
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"{where}: wrong length")
        for i, value in enumerate(expected):
            same(f"{where}[{i}]", actual[i], value)
    else:
        require(actual == expected, f"{where}: mismatch")


def tokens(values, n, limit=VOCAB):
    require(type(values) is list and len(values) == n, f"expected {n} IDs")
    return [count(v, 0, limit - 1) for v in values]


def calls(plan):
    pieces = plan["schedule"].split(",")
    require(len(pieces) <= 40, "too many calls")
    for piece in pieces:
        require(re.fullmatch(r"(chunked|layer):[1-9][0-9]?", piece), "invalid prefill schedule")
        mode, n = piece.split(":")
        yield mode, count(int(n), 9 if mode == "layer" else 1, 40)


def validate_plan(plan):
    raw = plan["fixture"].encode("ascii")
    require(0 < len(raw) <= 4096 and all(w.isdigit() for w in raw.split()), "invalid fixture IDs")
    ids = [int(w) for w in raw.split()]
    n = sum(width for _, width in calls(plan))
    require(n <= len(ids) <= 40, "use a prefix of the four-layer fixture")
    tokens(ids, len(ids))
    # The stream reserves two maximum main unions plus a draft route. A
    # catalog-sized open would load all experts before the first ABI sample.
    capacity = count(plan["capacity"], 2 * min(EXPERTS, 8 * K) + K, (LAYERS + 1) * EXPERTS - 1)
    first, steady = (count(plan[w], 1, 128) for w in WINDOWS)
    build = {k: check_digest(plan["build"][k]) for k in ("library", "config", "f11", "f11res")}
    same("plan", plan, dict(schema=SCHEMA, history=HISTORY, model=MODEL, settings=SETTINGS, build=build,
                            fixture=plan["fixture"], ids_sha256=hashlib.sha256(raw).hexdigest(),
                            schedule=plan["schedule"], capacity=capacity, context=n + first + steady,
                            first=first, steady=steady))
    return ids


class Lru:
    """One shared cache. Insertion order is oldest first, independent of physical slot order."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.resident = {}
        self.counts = [[0, 0], [0, 0]]
        self.victims = []
        self.rejected_only = [0, 0]

    def ready(self):
        return [(key // EXPERTS << 32) | (key % EXPERTS) for key in reversed(self.resident)]

    def acquire(self, ordinal, routes, layer_pass, keep):
        uses = Counter(ordinal * EXPERTS + expert for row in routes for expert in row)
        order = list(uses)
        if layer_pass:
            order.sort(key=lambda key: (key not in self.resident, -uses[key], key))
        group = int(ordinal == LAYERS)
        retained = {ordinal * EXPERTS + expert for row in routes[:keep] for expert in row}
        slots, pins, victims = [], [], []
        # Hits are protected even when their turn comes after the first miss.
        # New admissions stay reserved until the entire lease releases.
        for key in order:
            hit = key in self.resident
            if hit:
                slot, generation = self.resident.pop(key)
            elif len(self.resident) < self.capacity:
                slot, generation = len(self.resident), 1
            else:
                victim = next(v for v in self.resident if v not in uses)
                victims.append(victim)
                slot, generation = self.resident.pop(victim)
                generation += 1
            self.resident[key] = (slot, generation)
            self.counts[group][int(not hit)] += 1
            if key not in retained:
                self.rejected_only[int(not hit)] += 1
            slots.append([group, 0 if group else ordinal, key % EXPERTS, slot, generation, int(hit), 0])
            pins.append([slot, generation, key, 1])
        self.victims.extend(victims)
        return slots, sorted(pins), victims


class Replay:
    def __init__(self, trace):
        self.plan = trace["plan"]
        self.ids = validate_plan(self.plan)
        self.cache = Lru(self.plan["capacity"])
        require(set(trace) == {"plan", "records"} and type(trace["records"]) is list, "invalid trace")
        self.records = iter(trace["records"])
        self.sequence = self.pending = 0
        self.history = []
        self.cold = True

    def begin(self, op, phase, index):
        self.where = f"{phase}[{index}].{op}"
        self.record = next(self.records, None)
        require(type(self.record) is dict and type(self.record["events"]) is list, f"missing {self.where}")
        self.events = iter(self.record["events"])
        self.header = dict(op=op, phase=phase, index=index)

    def end(self, **fields):
        require(next(self.events, END) is END, f"{self.where}: extra events")
        c = self.cache
        after = dict(pos=len(self.history), main=c.counts[0], draft=c.counts[1], prefetch=[0] * 4,
                     ready_mru=c.ready(), free=c.capacity - len(c.resident))
        same(self.where + ".after", self.record["after"], after)
        actual = {k: v for k, v in self.record.items() if k not in ("events", "after")}
        same(self.where, actual, dict(self.header, **fields))

    def take(self, kind):
        self.sequence += 1
        row = next(self.events, None)
        require(type(row) is list, f"{self.where}: missing event {self.sequence} ({kind})")
        same(f"{self.where}.event[{self.sequence}] expected {kind}", row[:2], [self.sequence, kind])
        return row[2:]

    def expect(self, kind, *fields):
        data = self.take(kind)
        same(f"{self.where}.{kind}[{self.sequence}]", data, list(fields))

    def lease(self, ordinal, width, keep, layer_pass=False):
        routes = []
        for _ in range(width):
            row, = self.take("route")
            require(len(set(tokens(row, K, EXPERTS))) == K, "duplicate expert in a ranked row")
            routes.append(row)
        c = self.cache
        if self.cold:
            self.expect("cache", c.capacity, LAYERS, 1, EXPERTS, min(EXPERTS, 8 * K), 2, K, 0, 8, 1, 0)
            self.cold = False
        slots, pins, victims = c.acquire(ordinal, routes, layer_pass, keep)
        self.expect("acquire", slots, victims)
        self.expect("ready", len(slots), pins, c.ready())
        self.expect("release", 0, [], c.ready())
        return routes

    def flush(self):
        if self.pending:
            self.expect("flush", self.pending, self.history)
            self.pending = 0

    def forward(self, block, keep):
        if len(block) == 1:
            self.expect("step", len(self.history), block[0])
        else:
            self.expect("forward", len(self.history), block)
        self.flush()
        layers = [self.lease(layer, len(block), keep) for layer in range(LAYERS)]
        self.history.extend(block)
        self.pending = len(block)
        pos, choices, columns = self.take("next")
        same(self.where + ".next position", pos, len(self.history))
        same(self.where + ".columns", columns, [[e for row in rows for e in row] for rows in zip(*layers, strict=True)])
        return tokens(choices, len(block))

    def stats(self, n=0):
        # The fixture fits a single split-layout span. Its two small BF16
        # arrays (stream coefficients and four gate rows) align separately.
        hidden, inter, streams = MODEL["hidden_size"], MODEL["moe_intermediate_size"], MODEL["hc_count"]
        rank = 2 * (3 * inter + hidden)
        size = n * (2 * hidden * (streams + 3) + K * rank)
        size += sum((n * 2 * rows + 15) & ~15 for rows in (streams, 4))
        return dict(spans=int(bool(n)), span_capacity=n, span_bytes=size, slots=self.cache.capacity, parallel_crc=0)

    def prefill(self):
        for index, (mode, n) in enumerate(calls(self.plan)):
            self.begin("prefill", "prefill", index)
            block = self.ids[len(self.history):len(self.history) + n]
            # Layer prefill returns only the last prediction. Check it against
            # the ABI row even when a subsequent prompt call discards it.
            raw = self.record["logits"]
            require(re.fullmatch(r"[0-9a-f]+", raw) and len(raw) == 8 * VOCAB, "invalid prefill logits")
            logits = struct.unpack(f"<{VOCAB}f", bytes.fromhex(raw))
            require(all(map(math.isfinite, logits)), "non-finite prefill logits")
            token = max(range(VOCAB), key=logits.__getitem__)
            if mode == "layer":
                self.flush()
                for layer in range(LAYERS):
                    self.lease(layer, n, n, layer_pass=True)
                # Layer prefill commits each head tile inside the call.
                for j in range(0, n, 8):
                    tile = block[j:j + 8]
                    self.history.extend(tile)
                    self.pending = len(tile)
                    self.flush()
            else:
                for j in range(0, n, 8):
                    tile = block[j:j + 8]
                    choices = self.forward(tile, len(tile))
                same(self.where + ".prediction", choices[-1], token)
            self.end(inputs=block, token=token, logits=raw, settings=settings(mode),
                     stats=self.stats(n if mode == "layer" else 0))
        return token

    def round(self, phase, index, anchor, width):
        self.begin("draft", phase, index)
        self.flush()
        self.expect("draft", self.history, anchor, 0)
        for _ in range(7):
            self.lease(LAYERS, 1, 1)
        proposals, = self.take("proposals")
        self.end(anchor=anchor, proposals=tokens(proposals, 7))

        self.begin("verify", phase, index)
        block = [anchor, *proposals[:width - 1]]
        choices = tokens(self.record["choices"], width)
        keep = next((i for i in range(1, width) if block[i] != choices[i - 1]), width)
        self.end(inputs=block, choices=self.forward(block, keep))

        self.begin("rollback", phase, index)
        # Rollback shortens the pending history, never the cache. A full
        # keep is an ABI no-op, including a one-position verification.
        if keep < width:
            del self.history[keep - width:]
            self.pending = keep
            self.expect("rollback", keep, self.history)
        self.end(keep=keep)
        return choices[keep - 1], keep

    def run(self):
        self.begin("open", "open", 0)
        self.end(stats=self.stats())
        report = {}
        for phase in ("prefill", *WINDOWS):
            c = self.cache
            before = [pair.copy() for pair in c.counts]
            start = len(self.history)
            c.victims, c.rejected_only = [], [0, 0]
            rounds = []
            if phase == "prefill":
                token = self.prefill()
            else:
                left = self.plan[phase]
                while left:
                    width = min(8, left)
                    token, keep = self.round(phase, len(rounds), token, width)
                    rounds.append(dict(verified=width, retained=keep))
                    left -= keep
            main, draft = [[b - a for a, b in zip(old, new)] for old, new in zip(before, c.counts)]
            report[phase] = dict(start=start, retained=len(self.history) - start, rounds=rounds,
                                 main=main, draft=draft, rejected_only=c.rejected_only,
                                 victims=c.victims, resident_lru=list(c.resident))
        self.begin("save", "save", 0)
        self.flush()
        self.end()
        require(next(self.records, END) is END, "extra ABI calls")
        return dict(status="cache_agreement", backend="cpu-fixture", default_qualified=False,
                    schedule=self.plan["schedule"], capacity=self.cache.capacity, events=self.sequence, windows=report)


def replay(trace):
    return Replay(trace).run()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def check(path, expected=None):
    require(path.stat().st_size <= 64 << 20, "oversized fixture trace")
    bundle = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(type(bundle) is dict and set(bundle) == {"trace", "sha256"}, "invalid capture envelope")
    checksum = digest(bundle["trace"])
    same("trace SHA-256", bundle["sha256"], checksum)
    if expected is not None:
        same("pinned SHA-256", checksum, expected)
    return dict(replay(bundle["trace"]), sha256=checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--sha256", help="digest printed by the capture command")
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.capture, args.sha256)))
    except (ValueError, KeyError, TypeError, AttributeError, OSError, RecursionError) as exc:
        sys.exit(f"MTP cache replay refused: {exc}")
