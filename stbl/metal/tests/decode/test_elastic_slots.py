"""Compare an expert cache whose slots come and go with one that keeps the slots it opened with.

Predictions, logits, drafts and saved sessions must be the same to the last bit, whatever the cache does between
two forwards or between two layers of a prompt. Runs on the small decode fixture with a library built with
STBL_DECODE_FIXTURE, where STBL_METAL_TEST_ELASTIC stands in for the memory of a Mac. Every case opens one model
with fixed slots and one for each script, one after the other.
"""
import argparse
import ctypes as ct
import os
from pathlib import Path
from unittest.mock import patch

from check_forward import bind

FAST = {"STBL_METAL_LAYER_PREFILL": "1", "STBL_METAL_PREFILL_PIPELINE": "1", "STBL_METAL_PREFILL_RETAIN": "1",
        "STBL_METAL_PREFETCH_DECODE": "1", "STBL_METAL_EARLY_EXPERTS": "1", "STBL_METAL_KEEP_WARM": "1"}
DRAFTS = {"STBL_DSPARK": "1", "STBL_MTP_DRAFTS": "3"}
CASES = {
    "chunks": {"STBL_METAL_LAYER_PREFILL": "0"},
    "layers": FAST,
    "drafts": {**FAST, **DRAFTS, "STBL_METAL_DRAFT_Q4": "0"},  # the draft layer's experts share the cache
    "q4": {**FAST, **DRAFTS, "STBL_METAL_DRAFT_Q4": "1"},
    "fill": {**DRAFTS, "STBL_METAL_PREFETCH_FILL": "1", "STBL_METAL_DRAFT_Q4": "0"},
    "tiered": {**FAST, **DRAFTS, "STBL_METAL_KV_POLICY": "tiered", "STBL_METAL_KV_HOT": "8", "STBL_METAL_DRAFT_Q4": "0"},
    "list": {**FAST, **DRAFTS, "STBL_METAL_SLOT_EXCEPTIONS": "0", "STBL_METAL_DRAFT_Q4": "0"},
    "beside": {**FAST, **DRAFTS, "STBL_METAL_SLOT_EXCEPTIONS": "1", "STBL_METAL_DRAFT_Q4": "0"},
}
# One way up, one way down, turns in a row, a failed allocation, two random orders and the helper thread on
# made-up samples.
SCRIPTS = ("+", "++++--", "+-", "x+x-", "1", "2", "memory:3")
FIELDS = ("opened", "now", "most", "added", "removed", "dropped", "refused", "settle_ns")


class Model:
    def __init__(self, a, environment):
        self.lib, self.environment = a.lib, environment
        error = ct.create_string_buffer(1024)
        with patch.dict(os.environ, environment):
            self.m = self.lib.stbl_open(os.fsencode(a.ckpt), a.context, a.capacity, error, len(error))
        if not self.m:
            raise ValueError(error.value.decode(errors="replace"))
        self.vocab = self.lib.stbl_vocab(self.m)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.stbl_close(self.m)

    def ok(self, result):
        if result < 0:
            raise ValueError(self.lib.stbl_error(self.m).decode(errors="replace"))
        return result

    def prefill(self, tokens):
        logits = (ct.c_float * self.vocab)()
        with patch.dict(os.environ, self.environment):  # its switches are read at every prompt
            choice = self.ok(self.lib.stbl_prefill(self.m, (ct.c_int * len(tokens))(*tokens), len(tokens), logits))
        return choice, bytes(logits)

    def step(self, token):
        logits = (ct.c_float * self.vocab)()
        return self.ok(self.lib.stbl_step(self.m, token, logits)), bytes(logits)

    def round(self, token):
        """Draft, verify all in one forward and keep what was right."""
        drafts = (ct.c_int * 7)()
        n = self.ok(self.lib.stbl_draft(self.m, token, drafts, (ct.c_float * 7)()))
        block = [token, *drafts[:n]]
        logits, following = (ct.c_float * (self.vocab * len(block)))(), (ct.c_int * len(block))()
        self.ok(self.lib.stbl_step_n(self.m, (ct.c_int * len(block))(*block), len(block), logits, following))
        keep = 1
        while keep < len(block) and block[keep] == following[keep - 1]:
            keep += 1
        self.ok(self.lib.stbl_rollback(self.m, keep))
        return following[keep - 1], tuple(block), bytes(logits)

    def save(self):
        size = self.lib.stbl_state_size(self.m)
        image = ct.create_string_buffer(size)
        if not size or self.ok(self.lib.stbl_state_save(self.m, image, size)) != size:
            raise ValueError("incomplete session")
        return image.raw

    def load(self, image):
        self.ok(self.lib.stbl_state_load(self.m, image, len(image)))

    def slots(self):
        query = self.lib.stbl_metal_elastic_slots
        query.argtypes, query.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
        values = (ct.c_uint64 * len(FIELDS))()
        n = query(self.m, values, len(FIELDS))
        return dict(zip(FIELDS, values)) if n else None


def play(model, a, drafts):
    """A prompt, some tokens, the same session again with more text, and another prompt."""
    seen = []

    def decode(name, token, count):
        for i in range(count):
            result = model.round(token) if drafts else model.step(token)
            token = result[0]
            seen.append((f"{name} {i}", result))

    def prompt(name, tokens):
        result = model.prefill(tokens)
        seen.append((name, result))
        return result[0]

    ids = a.tokens
    decode("token", prompt("prompt", ids[:a.positions]), a.steps)
    image = model.save()
    seen.append(("session", image))
    decode("after saving", ids[0], 2)
    model.load(image)
    decode("more text, token", prompt("more text", ids[3:3 + a.positions // 2]), a.steps)
    seen.append(("second session", model.save()))
    model.lib.stbl_reset(model.m)
    decode("other prompt, token", prompt("other prompt", ids[5:5 + a.positions]), 3)
    seen.append(("third session", model.save()))
    return seen


def compare(expected, actual, script):
    if [name for name, _ in expected] != [name for name, _ in actual]:
        raise ValueError(f"script {script}: another course")
    for (name, want), (_, got) in zip(expected, actual):
        if want != got:
            raise ValueError(f"script {script}: {name} differs")


def check(a, case):
    environment = {**CASES[case], "STBL_METAL_ELASTIC_SLOTS": "0", "STBL_METAL_TEST_ELASTIC": ""}
    drafts = environment.get("STBL_DSPARK") == "1"
    with Model(a, environment) as model:
        if model.slots() is not None:
            raise ValueError("the option is off, yet the slots are elastic")
        expected = play(model, a, drafts)
    for script in a.scripts:
        with Model(a, {**environment, "STBL_METAL_ELASTIC_SLOTS": "1", "STBL_METAL_TEST_ELASTIC": script}) as model:
            compare(expected, play(model, a, drafts), script)
            slots = model.slots()
        up, down = "+" in script or script.isdecimal(), "-" in script or script.isdecimal()
        if slots is None or slots["opened"] != a.capacity or slots["now"] < a.capacity or slots["most"] < slots["now"]:
            raise ValueError(f"script {script}: wrong slots {slots}")
        if (up and not slots["added"] or down and not (slots["removed"] and slots["dropped"])
                or "x" in script and not slots["refused"]):
            raise ValueError(f"script {script}: the slots did not follow it, {slots}")
        print(f"PASS {case}, script {script}: {slots['opened']} slots, at most {slots['most']}, {slots['added']} segments added, "
              f"{slots['removed']} returned with {slots['dropped']} experts, {slots['refused']} refused, {slots['settle_ns'] / 1e6:.1f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--ids", required=True, type=Path)
    parser.add_argument("--case", action="append", choices=CASES, help="default: all of them")
    parser.add_argument("--script", action="append", dest="scripts", help="default: all of them")
    parser.add_argument("--positions", type=int, default=24)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--capacity", type=int, default=78)
    a = parser.parse_args()
    ids = [int(word) for word in a.ids.read_text().split()]
    if not ids:
        parser.error("need token IDs")
    a.tokens = [ids[i % len(ids)] for i in range(2 * a.positions)]
    a.context = 3 * a.positions + 16 * a.steps
    a.scripts = a.scripts or SCRIPTS
    a.lib = bind(a.lib)
    for case in a.case or CASES:
        check(a, case)


if __name__ == "__main__":
    main()
