"""Replay a completed Qwen4 Metal selection trace with no decoder, weights or third-party packages."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter_ns


LIMIT = 1 << 30  # qsa_layout
WIDTH = 8  # kForwardWidth
WINDOWS = (8192, 16384, 24576, 32768)
MAIN = {"main", "verify", "prefill", "layer_prefill"}
MTP = {"mtp", "mtp_extend", "mtp_hint"}
EXPERT_PHASES = {phase + "_experts": phase for phase in MAIN | MTP} | {"experts": "unattributed"}
LOW_BITS = ((1 << 128) - 1) // 15  # bit zero of each four-position group


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(value, maximum=(1 << 64) - 1):
    return type(value) is int and 0 <= value <= maximum


def selection(words, position, budget, extension):
    """Retain block IDs and masks, including an empty closing block and any skipped block zero."""
    require(isinstance(words, list) and words and len(words) % 5 == 0 and
            all(uint(word, 0xffffffff) for word in words), "invalid block words")
    last, tail = position // 128, (position + 1) % 4
    blocks = {}
    previous = -1
    complete = 0
    for i in range(0, len(words), 5):
        block, a, b, c, d = words[i:i + 5]
        mask = a | b << 32 | c << 64 | d << 96
        require(previous < block <= last, "invalid block order")
        require(mask or block == last or extension, "empty non-closing block")
        blocks[block] = mask
        previous = block
        if block == last:
            visible = position % 128 + 1
            partial = ((1 << tail) - 1) << (visible - tail)
            require(mask >> visible == 0 and mask & partial == partial, "noncausal mask or missing tail")
            mask ^= partial
        require((mask & LOW_BITS) * 15 == mask, "partial complete group")
        complete += mask.bit_count() // 4
    require(previous == last, "missing closing block")
    if not extension:
        require(complete == min((position + 1) // 4, budget), "wrong selected group count")
    return blocks


def group_ids(blocks):
    for block, mask in sorted(blocks.items()):
        bits = mask & LOW_BITS
        while bits:
            first = bits & -bits
            yield block * 32 + (first.bit_length() - 1) // 4
            bits ^= first


def tokens_before(blocks, end):
    return sum((mask & ((1 << min(128, max(0, end - 128 * block))) - 1)).bit_count()
               for block, mask in blocks.items())


def spans(groups):
    """Half-open runs can cross an attention block boundary, never a layer or a tile."""
    start = previous = None
    for group in groups:
        if previous is None or group != previous + 1:
            if previous is not None:
                yield start, previous + 1
            start = group
        previous = group
    if previous is not None:
        yield start, previous + 1


def percentile(histogram, percent):
    rank = (sum(histogram.values()) * percent + 99) // 100
    for value, frequency in sorted(histogram.items()):
        rank -= frequency
        if rank <= 0:
            return value
    return None


class IoProbe:
    """Serial, cacheable transfers against one bounded scratch file. No model data is needed."""

    def __init__(self, file, size, budget):
        self.file = file
        self.remaining = budget
        self.source = memoryview(os.urandom(size))
        self.stage = memoryview(bytearray(size))
        self.waits = defaultdict(Counter)
        self.bytes = Counter()
        require(file.write(self.source) == size, "short scratch initialization")

    def transfer(self, kind, ranges):
        # The same logical offsets wrap in the resident buffer and file. Split only at scratch boundaries.
        if kind not in ("resident_view", "memory_gather"):
            self.remaining -= sum(length for _, length in ranges)
            require(self.remaining >= 0, "trace exceeded validated transfer budget")
        capacity = len(self.source)
        start = perf_counter_ns()
        copied = 0
        for offset, length in ranges:
            while length:
                src, dst = offset % capacity, copied % capacity
                size = min(length, capacity - src, capacity - dst)
                if kind == "resident_view":
                    _ = self.source[src:src + size]
                elif kind == "memory_gather":
                    self.stage[dst:dst + size] = self.source[src:src + size]
                else:
                    self.file.seek(src)
                    if kind in ("kv_write", "restore_write"):
                        require(self.file.write(self.source[src:src + size]) == size, "short scratch write")
                    else:
                        require(self.file.readinto(self.stage[dst:dst + size]) == size, "short scratch read")
                copied += size
                offset += size
                length -= size
        self.waits[kind][(perf_counter_ns() - start) // 1000] += 1
        self.bytes[kind] += copied

    def report(self):
        require(self.remaining == 0, "trace changed during replay")
        return {"scratch_bytes": len(self.source),
                "transfers": {kind: {"samples": times.total(), "bytes": self.bytes[kind],
                                     "p95_us": percentile(times, 95), "p99_us": percentile(times, 99)}
                              for kind, times in self.waits.items()}}


class PrefillStage:
    """Replay KvGather in column order. Each tile pins its own physical slots."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.slots = []
        self.resident = set()
        self.victim = 0

    def read(self, order, limit):
        pinned, misses = set(), []
        for group in order:
            if group >= limit:
                continue
            if group not in self.resident:
                misses.append(group)
                if len(self.slots) < self.capacity:
                    self.slots.append(group)
                else:
                    require(len(pinned) < self.capacity, "tile exceeds staging capacity")
                    while self.slots[self.victim] in pinned:
                        self.victim = (self.victim + 1) % self.capacity
                    self.resident.remove(self.slots[self.victim])
                    self.slots[self.victim] = group
                    self.victim = (self.victim + 1) % self.capacity
                self.resident.add(group)
            pinned.add(group)
        return sorted(misses)


class Window:
    def __init__(self, hot, group_bytes, probe):
        self.hot = hot
        self.size = group_bytes
        self.probe = probe
        self.total = Counter(main_write_groups=0, mtp_write_groups=0, write_bytes=0, loaded_groups=0)
        self.phases = defaultdict(Counter)
        self.layers = defaultdict(Counter)
        self.last = defaultdict(dict)
        self.reuse = Counter()
        self.bursts = Counter()

    def cold(self, prefix):
        return max(0, prefix - self.hot) // 4

    def load(self, prefix, layers, has_mtp):
        self.last.clear()
        count = layers * self.cold(prefix) + has_mtp * self.cold(prefix - 1)
        self.total["loaded_groups"] += count
        self.total["write_bytes"] += count * self.size
        if count:
            self.phases["load"]["write_bytes"] += count * self.size
        if self.probe and count:
            self.probe.transfer("restore_write", [(0, count * self.size)])

    def advance(self, old, new, layers, source, phase):
        count = (self.cold(new) - self.cold(old)) * layers
        if self.probe and count:
            self.probe.transfer("kv_write", [(self.cold(old) * self.size, count * self.size)])
        for counter in self.total, self.phases[phase]:
            counter[source + "_write_groups"] += count
            counter["write_bytes"] += count * self.size

    def read(self, phase, layer, prefix, groups, counts, order=None):
        # An extension was checked against its anchor in observe(). The
        # only new row is speculative, so every cold group is still staged.
        needed = bisect_left(groups, self.cold(prefix))
        if order is not None:
            cold = self.stage.read(order, self.cold(prefix))
        else:
            cold = [] if phase == "mtp_extend" else groups[:needed]
        misses = len(cold)
        staged = needed - misses
        runs = list(spans(cold))
        size = misses * self.size
        self.bursts[size] += 1
        if self.probe and runs:
            ranges = [(first * self.size, (end - first) * self.size) for first, end in runs]
            for kind in ("resident_view", "memory_gather", "file_read"):
                self.probe.transfer(kind, ranges)
        # Stage each union once. Reuse is measured between requests in this same layer and generation.
        previous = self.last[layer]
        tile = self.layers[layer]["tiles"]
        for group in cold:
            if group in previous:
                self.reuse[tile - previous[group]] += 1
            previous[group] = tile
        for counter in self.total, self.phases[phase], self.layers[layer]:
            counter.update(counts)
            counter["hits"] += counts["history_groups"] - misses
            counter["staged_hits"] += staged
            counter["misses"] += misses
            counter["read_spans"] += len(runs)
            counter["read_bytes"] += size
            counter["peak_tile_bytes"] = max(counter["peak_tile_bytes"], size)
            counter["peak_tile_spans"] = max(counter["peak_tile_spans"], len(runs))

    def report(self, experts, layers, prefix, mtp):
        self.total["cold_groups"] = layers * self.cold(prefix) + self.cold(mtp)
        self.total["write_groups"] = self.total["write_bytes"] // self.size
        self.total["restore_write_bytes"] = self.total["loaded_groups"] * self.size
        self.total["eviction_write_bytes"] = self.total["write_bytes"] - self.total["restore_write_bytes"]
        self.total["expert_bytes"] = experts.total()
        for phase, count in experts.items():
            self.phases[phase]["expert_bytes"] = count
        for counter in (self.total, *self.phases.values()):
            counter["traffic_bytes"] = counter["read_bytes"] + counter["write_bytes"] + counter["expert_bytes"]
        return {"total": self.total, "by_phase": self.phases, "by_layer": self.layers,
                "repeat_reads": sum(self.reuse.values()),
                "reuse_distance_tiles": {p: percentile(self.reuse, p) for p in (50, 95, 99)},
                "tile_read_bytes": {p: percentile(self.bursts, p) for p in (50, 95, 99)}}


class Replay:
    def __init__(self, windows, probe):
        require(windows and len(set(windows)) == len(windows) and
                all(uint(w, LIMIT) and w and w % 4 == 0 for w in windows),
                "windows must be distinct positive multiples of four")
        self.windows = windows
        self.probe = probe
        self.events = Counter()
        self.experts = Counter()
        self.queries = self.prefix = self.mtp = self.loaded = 0
        self.columns = self.column_groups = 0
        self.blocks = {}
        self.order = {}
        self.partial_prefill = False
        self.frontiers = {}
        self.layer_ids = self.phase = self.retained = self.anchor = None
        self.ended = False

    def observe(self, phase, layer, base, width, blocks):
        draft = phase in MTP
        local = phase == "layer_prefill"
        reuse = local and self.reuse_prefill
        if reuse and (layer not in self.frontiers or layer != self.last_layer):
            # A bounded capture can omit the preceding tiles of this span.
            # Their cached groups and replacement order cannot be recovered.
            if layer not in self.frontiers and base > self.prefix:
                self.partial_prefill = True
            for window in self.ledgers:
                window.stage = PrefillStage(WIDTH * self.budget)
        self.last_layer = layer if local else None
        prefix = self.mtp if draft else self.prefix
        loaded = max(0, self.loaded - draft)
        require(base >= prefix, "query before committed prefix")
        if draft:
            require(self.has_mtp and layer == 0 and width == 1, "invalid MTP query")
            if phase == "mtp_extend":
                require(self.anchor and self.anchor[0] + 1 == base and base - prefix < WIDTH - 1,
                        "missing or exhausted MTP anchor")
                expected = self.anchor[1].copy()
                block = base // 128
                expected[block] = expected.get(block, 0) | (1 << (base % 128))
                require(blocks == expected, "changed MTP anchor")
            else:
                # A flush hints with its newest row while the main tile still waits for its commit.
                require(self.prefix and not self.frontiers or phase == "mtp_hint", "MTP anchor before its commit")
                require(base == prefix, "wrong MTP anchor position")
            self.anchor = None if phase == "mtp_hint" else (base, blocks)
        else:
            self.anchor = None
            require(self.retained is None and self.phase in (None, phase), "inconsistent forward phase")
            self.phase = phase
            if layer in self.frontiers:
                require(local and self.frontiers[layer] == base, "duplicate or missing tile")
            else:
                require(base == prefix or (local and prefix < self.begin <= base < self.begin + WIDTH),
                        "unexpected tile base")
            # Layer prefill folds each tile immediately, ahead of the span's global commit.
            if local:
                require((base - prefix) % WIDTH == 0, "misaligned layer prefill tile")
                if layer not in self.frontiers and prefix < base:
                    for window in self.ledgers:
                        window.advance(prefix, base, 1, "main", "uncaptured")
                prefix = base
            self.frontiers[layer] = base + width
        groups = list(group_ids(blocks))
        history = tokens_before(blocks, prefix)
        earlier = tokens_before(blocks, base)
        tokens = sum(mask.bit_count() for mask in blocks.values())
        # Classify a straddling group by its oldest token. The token counts retain the exact split.
        committed = bisect_left(groups, (prefix + 3) // 4)
        prior = bisect_left(groups, (base + 3) // 4)
        counts = {"tiles": 1, "queries": width, "column_groups": self.column_groups,
                  "groups": len(groups), "history_groups": committed,
                  "uncommitted_groups": prior - committed, "supplied_groups": len(groups) - prior,
                  "selected_tokens": tokens, "committed_tokens": history, "loaded_tokens": tokens_before(blocks, loaded),
                  "uncommitted_tokens": earlier - history, "supplied_tokens": tokens - earlier}
        key = "mtp" if draft else str(layer)
        for window in self.ledgers:
            window.read(phase, key, prefix, groups, counts, self.order if reuse else None)
            if local:
                window.advance(base, base + width, 1, "main", phase)

    def query(self, row):
        require(len(row) == 7, "invalid query record")
        _, phase, layer, pos, col, width, words = row
        require(isinstance(phase, str) and phase in MAIN | MTP and uint(layer, 0xffffffff) and
                uint(pos, LIMIT - 1) and uint(width, WIDTH) and uint(col, pos) and col < width, "invalid query fields")
        base = pos - col
        require(phase == "mtp_extend" or self.begin <= base < self.end, "query outside capture range")
        if not self.columns:
            self.tile = phase, layer, base, width
        require(col == self.columns and self.tile == (phase, layer, base, width), "incomplete or reordered tile")
        masks = selection(words, pos, self.budget, phase == "mtp_extend")
        if self.reuse_prefill and phase == "layer_prefill":
            # Sorting a tile's union would change which previous groups get evicted first.
            self.order.update(dict.fromkeys(group_ids(masks)))
        for block, mask in masks.items():
            self.blocks[block] = self.blocks.get(block, 0) | mask
            self.column_groups += (mask & LOW_BITS).bit_count()
        self.queries += 1
        self.columns += 1
        if self.columns == width:
            self.observe(phase, layer, base, width, self.blocks)
            self.blocks = {}
            self.order.clear()
            self.columns = self.column_groups = 0

    def check_layers(self):
        if self.frontiers:
            if self.layer_ids is None:
                self.layer_ids = set(self.frontiers)
            require(len(self.frontiers) == self.layers and self.layer_ids == self.frontiers.keys() and
                    len(set(self.frontiers.values())) == 1, "incomplete or changed QSA layer set")
            if self.retained is None:
                self.retained = next(iter(self.frontiers.values()))

    def event(self, name, pos, count):
        require(uint(pos, LIMIT), "position outside QSA context")
        if name in EXPERT_PHASES:
            self.experts[EXPERT_PHASES[name]] += count
            if self.probe and count:
                self.probe.transfer("expert_read", [(0, count)])
            return
        self.anchor = None
        if name == "mtp_commit":
            require(self.has_mtp and 0 < count <= WIDTH and self.mtp + count == pos, "invalid MTP commit")
            for window in self.ledgers:
                window.advance(self.mtp, pos, 1, "mtp", "mtp")
            self.mtp = pos
            return
        self.check_layers()
        if name == "rollback":
            require(self.phase in (None, "verify") and self.prefix <= pos and pos + count <= LIMIT and
                    (self.retained == pos + count or
                     (self.retained is None and not self.begin <= self.prefix < self.end)), "invalid rollback")
            # Dropping the whole forward leaves nothing for prepare_fold to commit.
            if pos == self.prefix:
                self.frontiers.clear()
                self.phase = self.retained = None
            else:
                self.retained = pos
            return
        if name == "commit":
            require(self.prefix + count == pos, "invalid commit count")
            if count and self.begin <= self.prefix < self.end:
                require(self.frontiers, "missing committed selections")
            if self.retained is not None:
                require(self.retained == pos or (self.phase == "layer_prefill" and pos >= self.retained >= self.end),
                        "commit does not match retained rows")
            require(not self.has_mtp or self.mtp == max(0, pos - 1), "main commit without its MTP flush")
            for window in self.ledgers:
                if self.phase == "layer_prefill":
                    if pos > self.retained:
                        window.advance(self.retained, pos, self.layers, "main", "uncaptured")
                else:
                    window.advance(self.prefix, pos, self.layers, "main", self.phase or "uncaptured")
        elif name in ("load", "reset"):
            require(count == 0 and (name == "load" or pos == 0), "invalid reset or load")
            self.loaded = pos
            for window in self.ledgers:
                window.load(pos, self.layers, self.has_mtp)
        else:
            raise ValueError("unknown trace event")
        self.prefix = pos
        self.mtp = max(0, pos - 1) if self.has_mtp else 0
        self.frontiers.clear()
        self.phase = self.retained = None

    def record(self, line, row):
        require(not self.ended and isinstance(row, list) and row and isinstance(row[0], str), "unexpected record")
        name = row[0]
        if line > 3 and name == "q":
            self.query(row)
            return
        require(not self.columns and len(row) == 3 and uint(row[1]) and uint(row[2]), "incomplete tile or invalid event")
        _, a, b = row
        if line == 1:
            require(name in ("kv1", "kv2") and a < b <= LIMIT, "invalid KV trace header")
            self.reuse_prefill = name == "kv2"
            self.last_layer = None
            self.begin, self.end = a, b
            return
        if line == 2:
            require(name == "shape" and 0 < a <= 4 * 1024 * 1024 and a % 4 == 0 and 0 < b <= LIMIT // 4,
                    "invalid KV shape")
            self.row_bytes, self.budget = a, b
            self.ledgers = [Window(w, a * 4, self.probe) for w in self.windows]
        elif line == 3:
            require(name == "layers" and 0 < a <= 0xffffffff and b <= 1, "invalid layer counts")
            self.layers, self.has_mtp = a, b
        elif name == "end":
            require(a == self.queries and a > 0 and b == self.events.total(), "empty or incomplete trace")
            self.check_layers()
            require(self.phase != "layer_prefill" and self.mtp <= max(0, self.prefix - 1), "unfinished span or flush")
            self.ended = True
            return
        else:
            self.event(name, a, b)
        self.events[name] += 1

    def report(self):
        require(self.ended, "missing KV trace trailer")
        return {"range": [self.begin, self.end], "partial_prefill_stage": self.partial_prefill,
                "row_bytes": self.row_bytes, "budget_groups": self.budget,
                "main_layers": self.layers, "has_mtp": bool(self.has_mtp), "queries": self.queries,
                "committed": self.prefix, "mtp_committed": self.mtp, "events": self.events,
                "observed_pending_rows": (self.retained or self.prefix) - self.prefix, "expert_bytes": self.experts,
                "windows": {str(w.hot): w.report(self.experts, self.layers, self.prefix, self.mtp)
                            for w in self.ledgers}}


def replay(lines, windows=WINDOWS, probe=None):
    state = Replay(windows, probe)
    for number, line in enumerate(lines, 1):
        try:
            require(line.endswith("\n"), "truncated record")
            state.record(number, json.loads(line))
        except (ValueError, RecursionError) as error:
            raise ValueError(f"line {number}: {error}") from error
    return state.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--windows", nargs="+", type=int, default=WINDOWS, help=f"hot tokens, default {WINDOWS}")
    parser.add_argument("--input", type=Path, help="fingerprint the token file used for capture")
    parser.add_argument("--build", type=Path, help="fingerprint the decoder binary used for capture")
    parser.add_argument("--io-dir", type=Path, help="also time serial, cacheable synthetic transfers in this directory")
    parser.add_argument("--scratch-mib", type=int, default=64, help="scratch file size, also used for each of two buffers")
    parser.add_argument("--max-io-mib", type=int, default=1024, help="limit on total replay traffic across all windows")
    args = parser.parse_args()
    try:
        with args.trace.open(encoding="ascii") as trace:
            report = replay(trace, args.windows)
            for name in ("input", "build"):
                path = getattr(args, name)
                if path:
                    with path.open("rb") as source:
                        report[name + "_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
            if args.io_dir:
                # Validate the whole trace and its transfer budget before creating any scratch data.
                traffic = sum(w["total"]["traffic_bytes"] for w in report["windows"].values())
                require(args.scratch_mib > 0 and traffic <= args.max_io_mib << 20, "invalid scratch size or --max-io-mib exceeded")
                for hot in args.windows:
                    trace.seek(0)
                    window = report["windows"][str(hot)]
                    with tempfile.TemporaryFile(dir=args.io_dir, buffering=0) as file:
                        probe = IoProbe(file, args.scratch_mib << 20, window["total"]["traffic_bytes"])
                        replay(trace, [hot], probe)
                        window["serial_probe"] = probe.report()
                        del probe
            print(json.dumps(report, indent=2, sort_keys=True))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
