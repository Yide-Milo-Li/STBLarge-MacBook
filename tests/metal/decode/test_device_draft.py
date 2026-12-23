"""Exercise fixed and lazy rounds through the Metal ABI on a converted decode fixture."""
import argparse
import ctypes as ct
import math
import os
from pathlib import Path
import struct
import tempfile
from unittest.mock import patch

from check_forward import bind
import test_draft_outcome


def check(lib, ckpt, ids, all_keeps):
    p, i, d = ct.c_void_p, ct.c_int, ct.c_double
    for name, ret, args in [
        ("draft_lazy", i, [p]), ("draft_auto", i, [p, i, p, p, d, d, d]),
        ("draft_stats", None, [p, p, p]), ("draft_alt", None, [p, p]),
        ("state_load", i, [p, p, ct.c_size_t]), ("rollback_path", i, [p, i, i, i, i]),
    ]:
        fn = getattr(lib, "stbl_" + name)
        fn.argtypes, fn.restype = args, ret
    getenv = ct.CDLL(None).getenv
    getenv.argtypes, getenv.restype = [ct.c_char_p], ct.c_char_p
    prior = b"STBL_VPRIOR_AS"
    err = ct.create_string_buffer(1024)

    def opened(capacity=0):
        m = lib.stbl_open(os.fsencode(ckpt), len(ids) + 16, capacity, err, len(err))
        assert m, err.value
        return m

    def ok(value):
        assert value >= 0, lib.stbl_error(model)
        return value

    def save():
        n = lib.stbl_state_size(model)
        data = ct.create_string_buffer(n)
        assert n and ok(lib.stbl_state_save(model, data, n)) == n
        return data.raw

    def reload(data):
        ok(lib.stbl_state_load(model, data, len(data)))

    def stats():
        hits, misses = ct.c_uint64(), ct.c_uint64()
        lib.stbl_draft_stats(model, ct.byref(hits), ct.byref(misses))
        return hits.value, misses.value

    # run.py gives the C calls seven output slots. Catch a write of the anchor.
    proposed = (i * 8)(*([-9] * 8))
    confidence = (ct.c_float * 8)(*([-9] * 8))

    def predict(*cost):
        fn = lib.stbl_draft_auto if cost else lib.stbl_draft
        n = ok(fn(model, anchor, proposed, confidence, *cost))
        assert proposed[7] == confidence[7] == -9
        assert 0 <= n <= 7 and all(x == 0 for x in confidence[:n])
        assert all(x == -1 for x in proposed[n:7])
        assert all(math.isnan(x) for x in confidence[n + 1:7])
        return list(proposed[:n])

    def verify(block, keep):
        n = len(block)
        choices = (i * n)()
        ok(lib.stbl_step_n(model, (i * n)(*block), n, None, choices))
        assert lib.stbl_rollback_path(model, keep, 1, 0, -1) < 0
        ok(lib.stbl_rollback_path(model, keep, 0, keep - 1, -1))
        assert lib.stbl_pos(model) == len(ids) + keep
        return save()

    model = opened()
    try:
        assert lib.stbl_draft_lazy(model) == 1
        a, s = map(float, getenv(prior).split(b","))
        assert 0 < a < math.inf and 0 < s < math.inf
        for key in (b"STBL_VPRIOR_SCALE", b"STBL_VCOST_CARRY", b"STBL_DRAFT_CAL"):
            assert getenv(key) == b"1"
        anchor = ok(lib.stbl_prefill(model, (i * len(ids))(*ids), len(ids), None))
        initial = save()
        if all_keeps:
            # Compare canonical images after every possible cut. In particular,
            # a rejected row that closes a pool must not survive in a snapshot.
            vocab = lib.stbl_vocab(model)
            inputs = [(anchor + i) % vocab for i in range(8)]
            expected = [initial]
            for token in inputs:
                ok(lib.stbl_step(model, token, None))
                expected.append(save())
            for width in range(1, 9):
                # A block of one runs as a single step, which always stays.
                for keep in range(int(width == 1), width + 1):
                    reload(initial)
                    block = inputs[:keep] + [(x + 1) % vocab for x in inputs[keep:width]]
                    assert verify(block, keep) == expected[keep], (width, keep)
            reload(initial)
            print("PASS all 43 forward widths and retained prefixes with MTP state")
        before = stats()
        fixed = predict()
        assert len(fixed) == 7 and sum(stats()) > sum(before)
        alternate = (i * 7)()
        lib.stbl_draft_alt(model, alternate)
        assert all(0 <= alt < lib.stbl_vocab(model) and alt != token for alt, token in zip(alternate, fixed))
        assert save() == initial

        # A high marginal verification cost must skip even the first expert read.
        before = stats()
        assert predict(0, 1, 0) == [] and stats() == before
        verify([anchor], 1)
        reload(initial)
        assert lib.stbl_draft_auto(model, anchor, proposed, confidence, math.nan, 0, 0) < 0
        # A large fixed cost makes it worthwhile to verify the full block.
        auto = predict(1e6, 0, 0)
        assert auto == fixed
        trained = verify([anchor, *auto], 3)
        # The rule ends with intercept, slope and number of conditional labels, then CRC32C.
        assert struct.unpack_from("<d", trained, len(trained) - 12)[0] == 3
        assert trained[-28:-12] != initial[-28:-12]
        reload(initial)
        baseline = verify([anchor, *fixed[:2]], 3)
        # Five timing words and DraftCal's three arrays of 32 bins plus its fit.
        suffix = 4 + (5 + 3 * 32 + 3) * 8
        assert baseline[:-suffix] == trained[:-suffix]
        reload(trained)
        assert save() == trained
        reload(initial)
        assert predict(1e6, 0, 0) == fixed
        # A different verification block must not teach the fit.
        changed = [anchor, *fixed]
        changed[1] = (changed[1] + 1) % lib.stbl_vocab(model)
        other = verify(changed, 1)
        assert struct.unpack_from("<d", other, len(other) - 12)[0] == 0
    finally:
        lib.stbl_close(model)
    assert getenv(prior) is None

    # Loading every expert at open is not a draft's miss.
    model = opened(1 << 20)
    try:
        assert stats() == (0, 0)
        anchor = ok(lib.stbl_prefill(model, (i * len(ids))(*ids), len(ids), None))
        assert predict() == fixed and stats()[0] > 0 and stats()[1] == 0
    finally:
        lib.stbl_close(model)

    # A fully preloaded fixture has no free slots and never issues hints.
    # Leave space for both groups and exercise a skipped round between them.
    with patch.dict(os.environ, STBL_METAL_PREFETCH_FILL="1"):
        model = opened(144)
        try:
            for token in ids[:3]:
                ok(lib.stbl_step(model, token, None))
            anchor = ok(lib.stbl_prefill(model, (i * 5)(*ids[3:8]), 5, None))
            assert predict(0, 1, 0) == []
            anchor = ok(lib.stbl_step(model, anchor, None))
            assert len(predict()) == 7
            ok(lib.stbl_step(model, anchor, None))
        finally:
            lib.stbl_close(model)
        print("PASS interleaved main and MTP prefetch with a skipped draft")

    with patch.dict(os.environ, STBL_DRAFT_LAZY="0", STBL_VPRIOR_AS="11,22"):
        model = opened()
        try:
            assert not lib.stbl_draft_lazy(model) and getenv(prior) == b"11,22"
            reload(trained)
            assert save() == trained
        finally:
            lib.stbl_close(model)
        assert getenv(prior) == b"11,22"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--cli", action="store_true", help="also compare run.py with the fixture tokenizer stub")
    parser.add_argument("--all-keeps", action="store_true", help="check every cut of widths 1..8 against serial state")
    args = parser.parse_args()
    ids = list(map(int, (args.ckpt / "ids.txt").read_text().split()))[:13]
    with patch.dict(os.environ):
        for key in list(os.environ):
            if key.startswith(("STBL_DRAFT_", "STBL_CONF_", "STBL_VPRIOR_", "STBL_QW_", "STBL_MTP_")):
                del os.environ[key]
        os.environ.update(STBL_DSPARK="1", STBL_METAL_ANY_SHAPE="1")
        check(bind(args.lib), args.ckpt, ids, args.all_keeps)
        test_draft_outcome.check(bind(args.lib), args.ckpt, ids)
        if args.cli:
            from test_draft_entry import PRICES, Tok, check_bounds, cli, run_cli, run_module

            # The synthetic checkpoint has no tokenizer. Only its ID codec and
            # chat format are replaced. All reads and predictions use the library.
            missing = run_module.model_registry.missing_files(args.ckpt)
            assert set(missing) <= {"tokenizer-compat/tokenizer.json"}
            with tempfile.TemporaryDirectory() as tmp, patch.object(run_module, "Tok", Tok), \
                    patch.object(run_module.model_registry, "missing_files", return_value=[]):
                def run(flags, env):
                    return run_cli(Path(tmp), str(args.lib.resolve()), flags, env,
                                   checkpoint=args.ckpt.resolve(), vocab=128)

                baseline = run([], {"STBL_DSPARK": "0"})
                for flags in (["--spec"], ["--spec", "--conf", "0"]):
                    result = run(flags, PRICES)
                    assert all(a.tobytes() == b.tobytes() for a, b in zip(baseline, result))
                check_bounds(lambda flags, env, tokens, ctx: cli(
                    Path(tmp), str(args.lib.resolve()), flags, env if flags else {"STBL_DSPARK": "0"},
                    checkpoint=args.ckpt.resolve(), vocab=128, tokens=tokens, ctx=ctx), contexts=(3, 8, 14))
            print("PASS run.py IDs and logit bits with fixed and lazy drafts, up to the end of the context")
    print("PASS Metal draft ABI, lazy prices, conditional fit and session restore")


if __name__ == "__main__":
    main()
