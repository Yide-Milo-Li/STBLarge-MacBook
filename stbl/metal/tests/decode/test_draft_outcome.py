"""Check what a rollback teaches the draft rule and that a candidate dump is refused, through the C API
of a Metal or host library.

A verify can confirm more drafts than the caller keeps: a token cap, an end or stop token and the
thinking budget all cut the block. The labels must follow the drafts confirmed, the rate the tokens kept.

STBL_DRAFT_RETRY may change the rounds of an answer and nothing else.
"""
import argparse
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import struct
import tempfile
from unittest.mock import patch

import numpy as np

from check_forward import bind

BINS = 32  # DraftCal::kBins
# DraftRule::Saved ends a session, ahead of its CRC32C: five costs, then DraftCal's right, total
# and margin sums by bin, the fitted intercept and slope, and the number of labels.
RULE = struct.Struct(f"<{5 + 3 * BINS + 3}d")
FULL_BLOCK = (1e6, 0, 0)  # a verify price at which every draft pays
CONTEXT = 64
# At a chance of 5% no draft is worth 110 s more on a round of 1,010 s. 50 * 110 / 1010 rounds pay for a retry.
SHUT, WAIT = (900, 110, 0), 6
SHUT_ENV = dict(STBL_QW_CAL_PRIOR="-3,0", STBL_DRAFT_CAL="0")
ANSWER = 26  # rounds for two retries, the second after twice the wait


class Model:
    def __init__(self, lib, ckpt, context=CONTEXT, **env):
        i, p, d = ct.c_int, ct.c_void_p, ct.c_double
        lib.stbl_draft_auto.argtypes, lib.stbl_draft_auto.restype = [p, i, p, p, d, d, d], i
        lib.stbl_rollback_path.argtypes, lib.stbl_rollback_path.restype = [p, i, i, i, i], i
        err = ct.create_string_buffer(1024)
        with patch.dict(os.environ, env):
            self.m = lib.stbl_open(os.fsencode(ckpt), context, 0, err, len(err))
        assert self.m, err.value
        self.lib = lib

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lib.stbl_close(self.m)

    def ok(self, value):
        assert value >= 0, self.lib.stbl_error(self.m)
        return value

    def prefill(self, ids):
        self.lib.stbl_reset(self.m)
        return self.ok(self.lib.stbl_prefill(self.m, (ct.c_int * len(ids))(*ids), len(ids), None))

    def save(self):
        size = self.lib.stbl_state_size(self.m)
        data = ct.create_string_buffer(size)
        assert size and self.ok(self.lib.stbl_state_save(self.m, data, size)) == size
        return data.raw

    def load(self, state):
        self.ok(self.lib.stbl_state_load(self.m, state, len(state)))

    def rule(self):
        """The rule's costs and its calibration. Saving commits the positions kept."""
        state = self.save()
        words = RULE.unpack_from(state, len(state) - 4 - RULE.size)
        return words[:5], words[5:]

    def verify(self, anchor, priced=True):
        """Verifies a full block after the anchor. Returns the drafts and the first of them rejected."""
        ids, conf = (ct.c_int * 8)(), (ct.c_float * 8)()
        n = self.ok(self.lib.stbl_draft_auto(self.m, anchor, ids, conf, *FULL_BLOCK) if priced else
                    self.lib.stbl_draft(self.m, anchor, ids, conf))
        choices = (ct.c_int * (n + 1))()
        self.ok(self.lib.stbl_step_n(self.m, (ct.c_int * (n + 1))(anchor, *ids[:n]), n + 1, None, choices))
        return ids[:n], next((k for k in range(n) if choices[k] != ids[k]), n)


def counts(cal):
    right, total = sum(cal[:BINS]), sum(cal[BINS:2 * BINS])
    assert total == cal[-1]
    return right, total


def check_cuts(lib, ckpt, prompt):
    with Model(lib, ckpt) as model:
        anchor = model.prefill(prompt)
        start = model.save()
        costs, untrained = model.rule()
        assert counts(untrained) == (0, 0)

        def verify(**options):
            model.load(start)
            return model.verify(anchor, **options)[0]

        def rollback(keep, matched, miss=-1, leaf=0):
            return lib.stbl_rollback_path(model.m, keep, leaf, matched, miss)

        n = len(verify())
        assert n == 7
        # The library takes the outcome from its caller, so any can be reported for the same block. The host
        # reference's test_rule covers every depth and cut. Here none, one, some and all drafts match, and the
        # round keeps the anchor alone or everything it can.
        for matched in (0, 1, 3, n):
            verify()
            model.ok(lib.stbl_rollback(model.m, matched + 1))
            whole = model.rule()[1]
            assert counts(whole) == (matched, min(matched + 1, n))
            for keep in sorted({1, matched + 1}):
                drafts = verify()
                model.ok(rollback(keep, matched, (drafts[matched] + 1) % lib.stbl_vocab(model.m) if matched < n else -1))
                assert lib.stbl_pos(model.m) == len(prompt) + keep
                after, cal = model.rule()
                assert cal == whole, f"{matched} drafts right, {keep} positions kept: {counts(cal)} is not {counts(whole)}"
                assert after[3] == 0.97 * costs[3] + keep

        # A refused call changes nothing, so the block still takes the right outcome, and only once.
        verify()
        for keep, matched, leaf in ((3, 1, 0), (1, n + 1, 0), (1, -1, 0), (1, 0, 1)):
            assert rollback(keep, matched, leaf=leaf) < 0 and lib.stbl_error(model.m)
            assert lib.stbl_pos(model.m) == len(prompt) + n + 1
        model.ok(rollback(2, 3))
        model.ok(rollback(2, 0))
        assert counts(model.rule()[1]) == (3, 4)

        # A block of a fixed length has no priced round to label. The outcome goes unread.
        verify(priced=False)
        model.ok(rollback(3, 0))
        assert model.rule()[1] == untrained


def check_capped_reply(lib, ckpt):
    """A reply that ends on its cap one token after the anchor, though the verify confirmed the draft."""
    with Model(lib, ckpt, STBL_MTP_DRAFTS="1") as model:
        for token in range(lib.stbl_vocab(model.m)):
            anchor = model.prefill([token])
            drafts, matched = model.verify(anchor)
            if matched:
                break
        else:
            raise AssertionError("no one-token prompt has its first draft confirmed")
        model.ok(lib.stbl_rollback_path(model.m, 1, 0, matched, -1))
        got = counts(model.rule()[1])
        assert got == (1, 1), f"prompt [{token}], anchor {anchor}, confirmed draft {drafts[0]}: labels {got}"


def check_refused_dump(lib, ckpt):
    """No Metal library writes STBL_DRAFT_TOPK's file, so asking for one stops the open."""
    err = ct.create_string_buffer(1024)
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "topk.bin"
        for value in (str(dump), "0"):  # a file name either way
            for drafts in "01":
                with patch.dict(os.environ, STBL_DRAFT_TOPK=value, STBL_DSPARK=drafts):
                    assert not lib.stbl_open(os.fsencode(ckpt), CONTEXT, 0, err, len(err))
                assert b"STBL_DRAFT_TOPK is unavailable on Metal" in err.value, err.value
        assert not dump.exists()
    lib.stbl_draft_lazy.argtypes, lib.stbl_draft_lazy.restype = [ct.c_void_p], ct.c_int
    with Model(lib, ckpt, STBL_DRAFT_TOPK="") as model:
        assert lib.stbl_draft_lazy(model.m) == 1


def offer(model, anchor):
    """The drafts of one round at the price that keeps the rule's gate shut."""
    ids, conf = (ct.c_int * 8)(), (ct.c_float * 8)()
    n = model.ok(model.lib.stbl_draft_auto(model.m, anchor, ids, conf, *SHUT))
    return ids[:n]


def answer(lib, ckpt, prompt, pick, **env):
    """Fills a short context after the prompt. Returns the tokens, the hash of their logits, the (offered, right) of
    each round, with None for right where the end of the context cut the offer, and the state."""
    drafts, context = env.get("STBL_DSPARK") != "0", len(prompt) + ANSWER
    with Model(lib, ckpt, context, **SHUT_ENV, **env) as model:
        logits, choices = np.empty((8, lib.stbl_vocab(model.m)), np.float32), (ct.c_int * 8)()
        anchor, pos = model.prefill(prompt), len(prompt)
        tokens, bits, rounds = [anchor], sha256(), []
        while pos < context:
            proposed = offer(model, anchor) if drafts else []
            block = [anchor, *proposed][:context - pos]
            model.ok(lib.stbl_step_n(model.m, (ct.c_int * len(block))(*block), len(block), logits.ctypes.data, choices))
            k = 0
            while pick(logits[k], pos + k) == dict(enumerate(block)).get(k + 1):
                k += 1
            model.ok(lib.stbl_rollback_path(model.m, k + 1, 0, k, -1))
            for row in range(k + 1):
                tokens.append(pick(logits[row], pos + row))
                bits.update(logits[row])
            rounds.append((len(proposed), k if len(block) == len(proposed) + 1 else None))
            anchor, pos = tokens[-1], pos + k + 1
            assert lib.stbl_pos(model.m) == pos
        return tokens, bits.hexdigest(), rounds, model.save()


def check_retry(lib, ckpt, prompt):
    def sampled(row, position):  # any choice that depends on the logits and the position alone
        top = np.argsort(-row, kind="stable")[:4]
        return int(top[position * 7 % 4])

    for pick, values in ((lambda row, position: int(row.argmax()), "01"), (sampled, "1")):
        plain = answer(lib, ckpt, prompt, pick, STBL_DSPARK="0")
        runs = [answer(lib, ckpt, prompt, pick, STBL_DRAFT_RETRY=value) for value in values]
        for value, run in zip(values, runs):
            assert run[:2] == plain[:2], f"STBL_DRAFT_RETRY={value} changed the answer"
            # The main sequence follows the header. The MTP rows and carry come next, the rule last.
            assert run[3][32:].startswith(plain[3][32:-4]), f"STBL_DRAFT_RETRY={value} changed the main state"
            assert run[3][:-4 - RULE.size] == runs[0][3][:-4 - RULE.size], "a retry changed the MTP state"
            assert any(n for n, _ in run[2]) == (value == "1"), run[2]
        played = runs[-1][2]
        idle = failed = retries = 0
        paid = False
        for offered, right in played:
            assert offered == (paid or idle >= WAIT << failed), played
            paid = bool(offered and right)
            idle, failed = (0, 0 if paid else min(failed + 1, 2)) if offered else (idle + 1, failed)
            retries += offered
        assert retries >= 2, played

    with Model(lib, ckpt, **SHUT_ENV, STBL_DRAFT_RETRY="1") as model:
        def rounds(count, anchor):
            """The drafts offered in each of `count` rounds that keep their anchor."""
            result = []
            for _ in range(count):
                result.append(len(offer(model, anchor)))
                model.ok(lib.stbl_step_n(model.m, (ct.c_int * 1)(anchor), 1, None, (ct.c_int * 1)()))
                model.ok(lib.stbl_rollback(model.m, 1))
            return result

        full = [0] * WAIT + [1]
        anchor = model.prefill(prompt)
        assert rounds(WAIT - 1, anchor) == full[1:-1]
        model.load(model.save())
        assert rounds(WAIT + 1, anchor) == full, "a loaded session kept the streak"
        anchor = model.prefill(prompt)
        assert rounds(WAIT + 1, anchor) == full, "a new sequence kept the back-off"

    err = ct.create_string_buffer(1024)
    for value in ("2", "-1", "on", "01"):
        with patch.dict(os.environ, STBL_DRAFT_RETRY=value):
            assert not lib.stbl_open(os.fsencode(ckpt), CONTEXT, 0, err, len(err))
        assert err.value == b"invalid STBL_DRAFT_RETRY", err.value


def check(lib, ckpt, prompt):
    check_cuts(lib, ckpt, prompt)
    check_capped_reply(lib, ckpt)
    print("PASS draft labels follow the verify and the rate follows the tokens kept")
    check_retry(lib, ckpt, prompt)
    print("PASS retries leave tokens, logits and state alone and start over with a sequence")
    check_refused_dump(lib, ckpt)
    print("PASS STBL_DRAFT_TOPK is refused at open")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    args = parser.parse_args()
    with patch.dict(os.environ):
        for key in list(os.environ):
            if key.startswith(("STBL_DRAFT_", "STBL_CONF_", "STBL_VPRIOR_", "STBL_QW_", "STBL_MTP_")):
                del os.environ[key]
        os.environ.update(STBL_DSPARK="1", STBL_METAL_ANY_SHAPE="1")
        check(bind(args.lib), args.ckpt, list(range(10, 23)))


if __name__ == "__main__":
    main()
