"""Compare Qwen4 Metal's tiered KV cache with the same library in resident mode.

Use a converted decode fixture with STBL_METAL_ANY_SHAPE=1 for the matrix.
For a real checkpoint, --positions N selects one prompt and its continuation.
Only one model is open at a time. --resident-only checks the harness on an
older library and provides no evidence about eviction or cold attention.
"""
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from typing import NamedTuple
from unittest.mock import patch

from check_forward import bind
from test_layer_prefill import WIDTH, prefill_stats, validate_prefill


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(actual, expected, where):
    if actual == expected:
        return
    if isinstance(expected, bytes):
        first = next((i for i, (x, y) in enumerate(zip(actual, expected, strict=False)) if x != y),
                     min(len(actual), len(expected)))
        raise ValueError(f"{where} differs at byte {first} (sizes {len(actual)}, {len(expected)})")
    if isinstance(expected, (tuple, list)):
        same(len(actual), len(expected), f"{where} length")
        for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
            same(x, y, f"{where}[{i}]")
    raise ValueError(f"{where}: got {actual}, expected {expected}")


class Stats(NamedTuple):
    hot: int
    cold: int
    reads: int
    writes: int
    hot_bytes: int
    staging_bytes: int


class Model:
    def __init__(self, a, handle, hot, depth, spill):
        self.lib, self.m, self.hot, self.depth = a.lib, handle, hot, depth
        self.layers, self.budget = a.layers, a.index_budget
        self.spill = spill
        self.vocab = self.lib.stbl_vocab(handle)
        self.logits = ct.c_float * self.vocab
        self.slots = prefill_stats(self.lib, handle)["slots"]
        self.reads = 0
        self.previous = None
        self.initial = self.save()

    def ok(self, result):
        if result < 0:
            raise ValueError(self.lib.stbl_error(self.m).decode(errors="replace"))
        return result

    def refused(self, result, operation):
        require(result < 0 and self.lib.stbl_error(self.m), f"{operation} was not rejected with an error")

    def pos(self):
        return self.lib.stbl_pos(self.m)

    def stats(self):
        values = (ct.c_uint64 * 6)()
        if hasattr(self.lib, "stbl_metal_kv_stats"):
            same(self.lib.stbl_metal_kv_stats(self.m, values, len(values)), 0, "KV stats status")
        stats = Stats(*values)
        same(stats.hot, self.hot, "effective hot window")
        if not self.hot:
            same((stats.cold, stats.reads, stats.writes), (0, 0, 0), "resident spill counters")
        if self.previous:
            require(stats.reads >= self.previous.reads and stats.writes >= self.previous.writes,
                    f"cumulative KV counters regressed from {self.previous} to {stats}")
            same(stats.hot_bytes, self.previous.hot_bytes, "hot allocation during use")
        self.previous = stats
        return stats

    def infer(self, fn, *args):
        # A save or restore can itself transfer cold groups. Only measure the
        # reads between entry to a compute call and its return.
        before = self.stats()
        result = self.ok(fn(self.m, *args))
        self.reads += self.stats().reads - before.reads
        return result

    def save(self, view=False):
        size = self.lib.stbl_state_size(self.m)
        require(size >= 36, "missing session image")
        buf = ct.create_string_buffer(size)
        same(self.ok(self.lib.stbl_state_save(self.m, buf, size)), size, "saved length")
        data = memoryview(buf).cast("B") if view else buf.raw
        same(data[:8], b"STBLMTL1", "session magic")
        n = self.pos()
        same(struct.unpack_from("<Q", data, 24)[0], n, "saved position")
        stats = self.stats()
        if self.hot:
            # Only complete groups spill. The MTP cache trails the main prefix by one row.
            groups = self.layers * (max(0, n - self.hot) // 4)
            if self.depth:
                groups += max(0, n - 1 - self.hot) // 4
            same(stats.cold, groups, f"cold groups after committing {n} positions")
            require(stats.writes >= groups, "missing cold writes")
        return data

    def load(self, image):
        same(self.ok(self.lib.stbl_state_load(self.m, image, len(image))), 0, "load status")
        same(self.pos(), struct.unpack_from("<Q", image, 24)[0], "loaded position")
        self.refused(self.lib.stbl_rollback(self.m, 1), "rollback across load")

    def reset(self):
        self.lib.stbl_reset(self.m)
        same(self.pos(), 0, "reset position")
        same(self.save(), self.initial, "reset state")

    def step(self, token):
        logits = self.logits()
        choice = self.infer(self.lib.stbl_step, token, logits)
        return choice, bytes(logits)

    def forward(self, tokens):
        n = len(tokens)
        ids, choices, logits = (ct.c_int * n)(*tokens), (ct.c_int * n)(), (self.logits * n)()
        same(self.infer(self.lib.stbl_step_n, ids, n, logits, choices), 0, "verification status")
        return [(token, bytes(row)) for token, row in zip(choices, logits, strict=True)]

    def prefill(self, tokens, layer=False, budget=64 << 20):
        n = len(tokens)
        logits = self.logits()
        with patch.dict(os.environ, STBL_METAL_LAYER_PREFILL=str(int(layer)),
                        STBL_METAL_LAYER_PREFILL_BYTES=str(budget)):
            choice = self.infer(self.lib.stbl_prefill, (ct.c_int * n)(*tokens), n, logits)
        stats = prefill_stats(self.lib, self.m)
        validate_prefill(stats, n, self.slots, budget if layer else 0)
        self.refused(self.lib.stbl_rollback(self.m, n - 1), "rollback of committed prefill")
        return choice, bytes(logits)

    def draft(self, token):
        ids, confidence = (ct.c_int * 7)(), (ct.c_float * 7)()
        n = self.infer(self.lib.stbl_draft, token, ids, confidence)
        same(n, self.depth, "fixed draft depth")
        require(all(0 <= i < self.vocab for i in ids[:n]), "invalid draft ID")
        return ids[:n]

    def rollback(self, keep, start):
        same(self.ok(self.lib.stbl_rollback(self.m, keep)), 0, "rollback status")
        same(self.pos(), start + keep, f"position after keeping {keep}")


@contextmanager
def opened(a, hot, depth, context):
    # Each open gets its own directory, so a restored image cannot depend on
    # the previous model's descriptors or any files it left behind.
    with TemporaryDirectory(dir=os.getenv("STBL_METAL_KV_DIR") or None) as root:
        spill = Path(root) / "spill"
        spill.mkdir()
        marker = spill / "unrelated"
        marker.write_bytes(b"keep")
        with patch.dict(os.environ, STBL_METAL_KV_DIR=str(spill), STBL_DSPARK=str(int(bool(depth))),
                        STBL_MTP_DRAFTS=str(depth or 1), STBL_DUMP="", STBL_DUMP_ROUTES="",
                        STBL_METAL_LAYER_PREFILL="0", STBL_METAL_LAYER_PREFILL_BYTES="",
                        STBL_METAL_PREFILL_PIPELINE="0", STBL_METAL_PREFILL_BATCH_SWIGLU="0"):
            os.environ.pop("STBL_METAL_KV_POLICY", None)
            if hot is None:
                os.environ.pop("STBL_METAL_KV_HOT", None)
            else:
                os.environ["STBL_METAL_KV_HOT"] = str(hot)
            error = ct.create_string_buffer(2048)
            handle = a.lib.stbl_open(os.fsencode(a.ckpt), context, a.capacity, error, len(error))
            require(handle, error.value.decode(errors="replace"))
            try:
                model = Model(a, handle, hot or 0, depth, spill)
                yield model
            finally:
                a.lib.stbl_close(handle)
            require(list(spill.iterdir()) == [marker] and marker.read_bytes() == b"keep",
                    "private spill leaked files or changed an unrelated file")


def greedy(m, head, count):
    rows, states = [head], [m.save()]
    for _ in range(count):
        rows.append(m.step(rows[-1][0]))
        states.append(m.save())
    return rows, states


def check_cut(m, rows, states, width, keep):
    start = m.pos()
    tokens = [row[0] for row in rows[:width]]
    # Every rejected row differs from the retry, including the one that
    # would close a four-row pool or overwrite the front of the hot ring.
    tokens[keep:] = [(x + 1) % m.vocab for x in tokens[keep:]]
    where = f"width {width}, keep {keep}"
    result = m.forward(tokens)
    same(result[:keep], rows[1:keep + 1], f"{where} retained IDs/logits")
    m.refused(m.lib.stbl_rollback(m.m, width + 1), "excess rollback")
    if width == 1:
        m.refused(m.lib.stbl_rollback(m.m, 0), "dropping a single step")
    m.rollback(keep, start)
    # Saving folds a pending block and would invalidate the rollback above.
    same(m.save(), states[keep], f"{where} state")
    same(m.step(rows[keep][0]), rows[keep + 1], f"{where} retry")
    same(m.save(), states[keep + 1], f"{where} continued state")


def check_last_tile(m, rows, states):
    # Only the final two rows are reversible. Retry directly so a save
    # cannot hide an unfinished fold from the next forward.
    start = m.pos()
    tokens = [row[0] for row in rows[:WIDTH]]
    other = (rows[WIDTH][0] + 1) % m.vocab
    same(m.forward([*tokens, other, other])[:WIDTH], rows[1:WIDTH + 1], "first committed tile")
    m.refused(m.lib.stbl_rollback(m.m, 3), "rollback across a tile boundary")
    m.rollback(0, start + WIDTH)
    same(m.step(rows[WIDTH][0]), rows[WIDTH + 1], "retry after last tile rollback")
    same(m.save(), states[WIDTH + 1], "state after last tile rollback")


def check_drafts(m, rows, states, drafts, verified):
    anchor = rows[0][0]
    before = m.reads
    proposal = m.draft(anchor)
    # The prefix was saved already, so no main-model flush can supply this read.
    if 0 < m.hot < m.budget:
        require(m.reads > before, "no cold read during the MTP projection")
    reads = m.reads - before
    # Only the anchor reads from the store. Its extensions add hot rows.
    require(reads <= min(m.budget // 4, max(0, m.pos() - 1 - m.hot) // 4), "draft re-read cold groups")
    same(proposal, drafts[:m.depth], "draft tokens")
    same(m.save(), states[0], "speculative rows in session")
    before = m.reads
    same(m.draft(anchor), proposal, "repeated draft")
    same(m.reads - before, reads, "a new draft reused the previous anchor's staging")
    start = m.pos()
    actual = m.forward([anchor, *proposal])
    same(actual, verified[:len(actual)], "verification IDs/logits")
    keep = 1
    while keep < len(actual) and actual[keep - 1][0] == proposal[keep - 1]:
        keep += 1
    m.rollback(keep, start)
    same(m.save(), states[keep], "accepted draft state")
    same(m.step(actual[keep - 1][0]), rows[keep + 1], "draft continuation")
    same(m.save(), states[keep + 1], "continued draft state")


def check_rejection(m, rows, states):
    m.load(states[1])
    source = states[0]
    for name, offset in (("truncation", None), ("layout", 8), ("layout CRC", 12),
                         ("model", 16), ("payload", len(source) // 2), ("CRC", -1)):
        bad = bytearray(source)
        if offset is None:
            bad.pop()
        else:
            bad[offset] ^= 1
        m.refused(m.lib.stbl_state_load(m.m, bytes(bad), len(bad)), f"{name} load")
        if offset in (8, 12, 16):
            # Header mutations also invalidate the final checksum.
            reason = b"model" if offset == 16 else b"layout"
            require(reason in m.lib.stbl_error(m.m), f"missed {name} validation")
        same(m.save(), states[1], f"live sequence after {name} rejection")
    if m.hot:
        # Existing unlinked files stay readable. A valid restore must fail
        # while preparing the new generation, before replacing any live row.
        with missing_directory(m.spill):
            m.refused(m.lib.stbl_state_load(m.m, source, len(source)), "interrupted restore")
        same(m.save(), states[1], "live sequence after interrupted restore")
    same(m.step(rows[1][0]), rows[2], "continuation after rejection")
    same(m.save(), states[2], "state after rejection and continuation")


@contextmanager
def missing_directory(spill):
    hidden = spill.with_name("offline")
    spill.rename(hidden)
    try:
        yield
    finally:
        hidden.rename(spill)


def check_failed_commit(m, prompt, rows, states):
    n = m.hot + WIDTH + 1
    for restore in (False, True):
        m.reset()
        with missing_directory(m.spill):
            m.refused(m.lib.stbl_prefill(m.m, (ct.c_int * n)(*prompt[:n]), n, None), "first eviction")
        m.refused(m.lib.stbl_step(m.m, prompt[0], None), "step on a failed sequence")
        same(m.lib.stbl_state_size(m.m), 0, "failed sequence state size")
        if restore:
            m.load(states[0])
            same(m.step(rows[0][0]), rows[1], "continuation after recovery")
            same(m.save(), states[1], "recovered state")
        else:
            m.reset()
            m.step(prompt[0])


def check_reopen(a, hot, depth, image, rows, states, drafts):
    with opened(a, hot, depth, len(a.prompt) + 1) as m:
        m.load(image)
        same(m.save(), image, "reopened image")
        m.refused(m.lib.stbl_state_load(m.m, states[2], len(states[2])), "oversized session")
        same(m.save(), image, "state after oversized load")
        if depth:
            same(m.draft(rows[0][0]), drafts[:depth], "fixed draft with one free position")
        same(m.step(rows[0][0]), rows[1], "reopened continuation")
        m.refused(m.lib.stbl_step(m.m, rows[1][0], None), "context overflow")
        same(m.save(), states[1], "full context state")


def check_cold(m, resident_bytes, where):
    stats = m.stats()
    if m.hot:
        require(stats.cold and stats.writes and m.reads, f"{where}: no cold attention readback: {stats}")
        require(0 < stats.hot_bytes < resident_bytes and 0 < stats.staging_bytes <= (64 << 20),
                f"{where}: invalid allocations: {stats}, resident K/V bytes={resident_bytes}")
        print(f"{where}: {stats}, compute reads={m.reads}", flush=True)


def boundaries(m, a):
    points = {3, 4, 5, a.hot - 1, a.hot, a.hot + 1, a.hot + 3, a.hot + 4, a.hot + 5}
    if a.extended:
        points.update((127, 128, 129, 255, 256, 257))
    result = []
    start = 0
    for end in sorted(points):
        ids = a.prompt[start:end]
        row = m.step(ids[0]) if len(ids) == 1 else m.prefill(ids)
        same(m.pos(), end, "boundary position")
        result.append((row, m.save()))
        if end <= a.hot:
            stats = m.stats()
            same((stats.reads, stats.writes), (0, 0), "short prefix I/O")
        start = end
    return result


def matrix(a, depths):
    depth = max(depths)
    n = len(a.prompt)
    # Fixed drafts never update the measured cost prior. Replay one empty
    # image on every open so the complete rule and final CRC compare exactly.
    with opened(a, None, depth, n + 16) as ref:
        seed = ref.initial
        resident_bytes = ref.stats().hot_bytes
        if not depth:
            points = boundaries(ref, a)
            ref.reset()
        head = ref.prefill(a.prompt)
        rows, states = greedy(ref, head, WIDTH + 1)
        drafts, verified = [], []
        if depth:
            ref.load(states[0])
            drafts = ref.draft(head[0])
            verified = ref.forward([head[0], *drafts])

    hot = 0 if a.resident_only else a.hot
    for d in depths:
        label = f"hot={hot}, drafts={d}, prompt={n}"
        with opened(a, hot, d, n + 16) as m:
            if not d:
                same(boundaries(m, a), points, "group and window boundaries")
                m.reset()
                m.reads = 0
            if d == depth:
                m.load(seed)
                same(m.prefill(a.prompt), head, "chunked prefill IDs/logits")
            else:
                # A fixed depth changes the number of speculative rows only.
                m.load(states[0])
            image = m.save()
            same(image, states[0], "prompt state")
            if d:
                check_drafts(m, rows, states, drafts, verified)
            else:
                same(m.step(head[0]), rows[1], "next token and logits")
                same(m.save(), states[1], "next state")
            check_cold(m, resident_bytes, label)
            if d == depth:
                check_rejection(m, rows, states)
                m.load(states[0])
                check_last_tile(m, rows, states)
                m.load(seed)
                before = m.reads
                same(m.prefill(a.prompt, layer=True), head, "layer prefill IDs/logits")
                same(m.save(), states[0], "layer prefill state")
                if 0 < m.hot < m.budget:
                    require(m.reads > before, "no cold read during layer prefill")
                if a.extended:
                    budget = prefill_stats(m.lib, m.m)["span_bytes"] // 2
                    m.load(seed)
                    m.forward(a.prompt[:5])
                    m.rollback(3, 0)
                    with patch.dict(os.environ, STBL_METAL_PREFILL_PIPELINE="1",
                                    STBL_METAL_PREFILL_BATCH_SWIGLU="1"):
                        m.prefill(a.prompt[3:-11], True, budget)
                        require(prefill_stats(m.lib, m.m)["spans"] > 1, "expected a split layer prefill")
                        same(m.prefill(a.prompt[-11:], True, budget), head, "repeated pipelined prefill")
                    same(m.save(), states[0], "split layer prefill state")
                    if hot:
                        check_failed_commit(m, a.prompt, rows, states)
            if a.extended and d == depth:
                cuts = [(w, k) for w in range(1, WIDTH + 1) for k in range(int(w == 1), w + 1)]
            elif d:
                cuts = [(d + 1, d)]
            elif a.quick:
                cuts = [(1, 1), (8, 0), (8, 3)]
            else:
                cuts = [(1, 1)] + [(w, w - 2) for w in range(2, 8)] + [(8, k) for k in range(9)]
            for width, keep in cuts:
                m.load(states[0])
                if d and width == d + 1:
                    # Leave actual MTP rows in the ring before forcing a cut
                    # that the fixture's greedy verifier may never choose.
                    same(m.draft(head[0]), drafts[:d], "draft before forced rollback")
                check_cut(m, rows, states, width, keep)
            print(f"PASS {label}, {len(cuts)} rollback cases", flush=True)
    check_reopen(a, 0, depth, image, rows, states, drafts)
    if hot:
        check_reopen(a, 8 if hot == 4 else 4, depth, image, rows, states, drafts)


def focused(a, depth):
    """Compare long sessions against temporary files, one in-memory image at a time."""
    def continuation(m, prediction):
        if depth:
            proposal = m.draft(prediction[0])
            block = m.forward([prediction[0], *proposal])
            keep = next((i + 1 for i, token in enumerate(proposal) if block[i][0] != token), len(block))
            m.rollback(keep, len(a.prompt))
            prediction = block[keep - 1]
        else:
            proposal, block = [], []
        first = m.step(prediction[0])
        return proposal, block, first, m.step(first[0])

    def compare_image(m, file, where):
        image = m.save(view=True)
        same(len(image), file.seek(0, os.SEEK_END), f"{where} size")
        file.seek(0)
        chunk = 1 << 20
        for offset in range(0, len(image), chunk):
            same(image[offset:offset + chunk].tobytes(), file.read(chunk), f"{where} at offset {offset}")

    context = len(a.prompt) + 24
    hot = 0 if a.resident_only else a.hot
    with TemporaryFile() as prefix, TemporaryFile() as after:
        with opened(a, None, depth, context) as ref:
            seed = ref.initial
            resident_bytes = ref.stats().hot_bytes
            head = ref.prefill(a.prompt)
            prefix.write(ref.save(view=True))
            expected = continuation(ref, head)
            after.write(ref.save(view=True))
        with opened(a, hot, depth, context) as m:
            m.load(seed)
            same(m.prefill(a.prompt, a.layer), head, "prompt IDs/logits")
            compare_image(m, prefix, "prompt state")
            same(continuation(m, head), expected, "verification and continuation")
            compare_image(m, after, "continued state")
            check_cold(m, resident_bytes, "focused comparison")
            prefix.seek(0)
            m.load(prefix.read())
            same(continuation(m, head), expected, "continuation after resident reload")
            compare_image(m, after, "state after resident reload")
    print(f"PASS hot={hot}, drafts={depth}, prompt={len(a.prompt)}, layer={a.layer}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True, help="whitespace-separated IDs, repeated as needed")
    parser.add_argument("--hot", type=int, default=4)
    parser.add_argument("--capacity", type=int, default=0, help="expert slots, 0 for the engine default")
    parser.add_argument("--drafts", type=int, nargs="+", choices=range(8), help="fixed depths, 0 disables MTP")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="short smoke test, depths 0 and 7")
    mode.add_argument("--extended", action="store_true", help="all legal cuts, long boundaries and split spans")
    mode.add_argument("--positions", type=int, help="one explicit prompt length, defaults to no drafts")
    parser.add_argument("--layer", action="store_true", help="use layer prefill for the --positions candidate")
    parser.add_argument("--resident-only", action="store_true", help="control run without tiering or KV stats")
    a = parser.parse_args()
    if a.hot <= 0 or a.hot % 4 or not 0 <= a.capacity < 2**31:
        parser.error("need a positive multiple of four for --hot and nonnegative expert capacity")
    if a.layer and a.positions is None:
        parser.error("--layer requires --positions")
    n = a.positions
    if n is None:
        # KvCache keeps twelve reversible/partial rows beyond the window.
        # Start the verification block one row before a physical wrap.
        ring = a.hot + 12
        n = ring - 1 if a.quick else 2 * ring - 1
        if a.extended:
            n = max(n, (257 // ring + 1) * ring - 1)
    if not a.hot + 4 <= n <= (1 << 30) - 24 or (a.layer and n <= WIDTH):
        parser.error("need room for at least one cold group and the requested prefill")
    ids = [int(word) for word in a.ids.read_text().split()]
    config = json.loads((a.ckpt / "config.json").read_text())
    text = config.get("text_config", config)
    a.layers = text["layer_types"][:text["num_hidden_layers"]].count("full_attention")
    a.index_budget = text["indexer_budget"]
    if not ids or not all(0 <= token < text["vocab_size"] for token in ids) or not a.layers:
        parser.error("need valid token IDs and a checkpoint with QSA layers")
    a.prompt = [ids[i % len(ids)] for i in range(n)]
    a.lib = bind(a.lib)
    if not hasattr(a.lib, "stbl_metal_prefill_stats"):
        parser.error("missing stbl_metal_prefill_stats, cannot identify the prefill path")
    stats = getattr(a.lib, "stbl_metal_kv_stats", None)
    if stats:
        stats.argtypes, stats.restype = [ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t], ct.c_int
    elif not a.resident_only:
        parser.error("missing stbl_metal_kv_stats, cannot prove tiered execution")
    if a.resident_only:
        print("RESIDENT CONTROL ONLY: no tiered KV coverage", flush=True)
    if a.positions is not None:
        for depth in a.drafts or [0]:
            focused(a, depth)
    else:
        depths = a.drafts or ([0, 7] if a.quick else range(8))
        if 0 in depths:
            matrix(a, [0])
        if any(depths):
            matrix(a, sorted(set(depths) - {0}))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(f"test_tiered_kv: {error}")
