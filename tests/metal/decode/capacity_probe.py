"""Run one Metal ABI capacity probe in a fresh process owned by capacity_scan."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

from prefill_arms import LIMITS, arm_settings, observed_settings
import prefill_bf16 as bf16

WIDTH = 8
SAMPLE_SECONDS = 1.0  # between the supervisor's memory samples
FILL_POLLS = 600  # a tenth of a second each, for reads in flight


def bind(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    p, i = ct.c_void_p, ct.c_int
    for name, result, args in [
        ("open", p, [ct.c_char_p, i, i, p, i]), ("close", None, [p]), ("error", ct.c_char_p, [p]),
        ("vocab", i, [p]), ("pos", i, [p]), ("prefill", i, [p, p, i, p]), ("step", i, [p, i, p]),
        ("step_n", i, [p, p, i, p, p]), ("rollback", i, [p, i]), ("draft", i, [p, i, p, p]),
        ("stats", None, [p, p, p]), ("draft_stats", None, [p, p, p]), ("prefetch", None, [p, p]),
        ("cache_free_slots", i, [p]), ("cache_keys", i, [p, p, i]), ("cache_warm", i, [p, p, i]),
    ]:
        fn = getattr(lib, "stbl_" + name)
        fn.argtypes, fn.restype = args, result
    return lib


def prefill_stats(lib, model):
    """Read the last completed prefill, including which cache policy actually ran."""
    get = getattr(lib, "stbl_metal_prefill_stats", None)
    if get is None:
        return None
    get.argtypes, get.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
    fields = ("spans", "span_capacity", "span_bytes", "slots", "parallel_crc")
    values = (ct.c_uint64 * len(fields))()
    if get(model, values, len(fields)) != len(fields):
        raise ValueError("incomplete Metal prefill statistics")
    return dict(zip(fields, values))


def validate_prefill(stats, positions, slots, budget, settings=None):
    """Do not count a chunked fallback as a successful layer-wise measurement."""
    if stats is None:
        if budget:
            raise ValueError("missing Metal prefill statistics for a layer-wise pass")
        return  # Older libraries can still run the original capacity scan.
    if (any(type(stats[k]) is not int or stats[k] < 0 for k in
            ("spans", "span_capacity", "span_bytes", "slots", "parallel_crc")) or
            stats["parallel_crc"] > 1 or stats["slots"] != slots):
        raise ValueError("invalid effective cache settings")
    n = stats["span_capacity"]
    if not budget:
        if n or stats["spans"] or stats["span_bytes"]:
            raise ValueError("unexpected layer-wise prefill")
    elif (not WIDTH < n <= positions or (n < positions and n % WIDTH) or
          stats["spans"] != (positions + n - 1) // n or not 0 < stats["span_bytes"] <= budget):
        raise ValueError("missing or inconsistent layer-wise spans")
    elif settings is not None:
        cap = int(settings.get(LIMITS["span-cap"], "0"))
        target = int(settings.get(LIMITS["short-tail"], "0"))
        if cap and n > cap:
            raise ValueError("reported capacity exceeds the requested span cap")
        passes = stats["spans"]
        if target and positions - (passes - 1) * n > target:
            # The planner can miss an impossible target. Reject a long tail
            # if one extra pass with a smaller, aligned span could meet it.
            candidate = (positions - 1) // passes // WIDTH * WIDTH
            if candidate > WIDTH and positions - passes * candidate <= target:
                raise ValueError("reported spans missed a reachable short tail")


def backend(lib):
    """A CPU stand-in for the dispatcher exports the same ABI but does not link the Metal framework."""
    # dlsym on a library's handle also searches the libraries it links.
    return "metal" if sys.platform == "darwin" and hasattr(lib, "MTLCreateSystemDefaultDevice") else "simulated"


def follow(supervisor):
    """End this process when its supervisor dies: nothing else stops a loaded model under memory pressure."""
    while os.getppid() == supervisor:
        time.sleep(SAMPLE_SECONDS)
    os._exit(1)


def exercise(lib, model, ids, case):
    def checked(result):
        if result < 0:
            raise ValueError(lib.stbl_error(model).decode(errors="replace"))
        return result

    def stats(fn, before=None):
        hits, misses = ct.c_uint64(), ct.c_uint64()
        fn(model, ct.byref(hits), ct.byref(misses))
        counts = {"hits": hits.value, "misses": misses.value}
        if before:
            counts = {k: v - before[k] for k, v in counts.items()}
            if min(counts.values()) < 0:
                raise ValueError("expert counters decreased")
        return counts

    vocab = lib.stbl_vocab(model)
    if vocab != case["vocab"] or not ids or not all(0 <= x < vocab for x in ids):
        raise ValueError("invalid vocabulary or prompt IDs")
    mtp, slots = case["mtp"], case["capacity"]
    resident = slots == case["total_slots"]
    free = lib.stbl_cache_free_slots(model)
    ready = lib.stbl_cache_keys(model, None, 0)
    if free != (0 if resident else slots) or ready != slots - free:
        raise ValueError("unexpected cache size or missing automatic preload at open: "
                         f"{free} free and {ready} ready, expected {slots} slots")
    # Subtract the counts at open below, so that loading every expert can
    # never pass for decode activity.
    initial = dict(ready_slots=ready, free_slots=free, main=stats(lib.stbl_stats), mtp=stats(lib.stbl_draft_stats))

    # Both runs traverse the same prefix at width eight. Leave one block for
    # real greedy decode, including rejected proposals near the context limit.
    pos = case["positions"] - WIDTH
    prompt = (ct.c_int * pos)(*(ids[j % len(ids)] for j in range(pos)))
    anchor = checked(lib.stbl_prefill(model, prompt, pos, None))
    if lib.stbl_pos(model) != pos:
        raise ValueError("prefill position differs")
    spans = prefill_stats(lib, model)
    validate_prefill(spans, pos, slots, case.get("layer_prefill_bytes", 0), os.environ)

    # A repeated prompt may use very few distinct experts. Touch the rest
    # before measuring the continuation so unused slots cannot hide pressure.
    # A cancelled prefetch read holds its slot until it lands, which can be
    # after a warm call has returned. Repeat until every slot is ready.
    warmed = idle = 0
    keys = (ct.c_uint64 * case["total_slots"])(*(
        (layer << 32) | expert for expert in range(case["experts"]) for layer in range(case["layers"] + mtp)))
    while lib.stbl_cache_keys(model, None, 0) != slots:
        loaded = checked(lib.stbl_cache_warm(model, keys, len(keys)))
        warmed += loaded
        if not loaded:
            idle += 1
            if idle > FILL_POLLS:
                raise ValueError("cache did not fill with ready experts")
            time.sleep(0.1)

    proposals, conf = (ct.c_int * (WIDTH - 1))(), (ct.c_float * (WIDTH - 1))()
    if not mtp:
        # A library ignoring STBL_DSPARK=0 must fail the control run even if
        # it happens to return zero draft counters.
        if lib.stbl_draft(model, anchor, proposals, conf) >= 0 or b"no draft head" not in lib.stbl_error(model):
            raise ValueError("MTP was not confirmed disabled")
    continuation = []
    rounds = verified = 0
    while pos < case["positions"]:
        if not 0 <= anchor < vocab:
            raise ValueError("invalid greedy prediction")
        if mtp:
            n = checked(lib.stbl_draft(model, anchor, proposals, conf))
            if n != WIDTH - 1 or not all(0 <= x < vocab for x in proposals):
                raise ValueError("expected seven valid fixed MTP proposals")
            count = min(WIDTH, case["positions"] - pos)
            block = (ct.c_int * count)(anchor, *proposals[:count - 1])
            choices = (ct.c_int * count)()
            checked(lib.stbl_step_n(model, block, count, None, choices))
            keep = 1
            while keep < count and choices[keep - 1] == block[keep]:
                keep += 1
            checked(lib.stbl_rollback(model, keep))
            continuation.extend(block[:keep])
            anchor = choices[keep - 1]
            rounds += 1
            verified += count - 1
        else:
            continuation.append(anchor)
            anchor = checked(lib.stbl_step(model, anchor, None))
        pos = case["positions"] - WIDTH + len(continuation)
        if lib.stbl_pos(model) != pos:
            raise ValueError("wrong retained position")

    main = stats(lib.stbl_stats, initial["main"])
    draft = stats(lib.stbl_draft_stats, initial["mtp"])
    if not 0 <= anchor < vocab:
        raise ValueError("invalid final greedy prediction")
    if not sum(main.values()) or bool(sum(draft.values())) != mtp:
        raise ValueError("missing main lookups or unexpected MTP activity")
    if resident and (main["misses"] or draft["misses"]):
        raise ValueError("demand miss after full preload")
    prefetch = (ct.c_uint64 * 4)()
    lib.stbl_prefetch(model, prefetch)
    keys = (ct.c_uint64 * slots)()
    ready, free = lib.stbl_cache_keys(model, keys, slots), lib.stbl_cache_free_slots(model)
    if ready != slots or free:
        raise ValueError("cache did not fill with ready experts")
    if len(set(keys)) != slots or any((key >> 32) >= case["layers"] + mtp or
                                      (key & 0xffffffff) >= case["experts"] for key in keys):
        raise ValueError("duplicate or out-of-range ready expert")
    draft_keys = sum(key >> 32 == case["layers"] for key in keys)
    if (not mtp and draft_keys) or (resident and mtp and draft_keys != case["experts"]):
        raise ValueError("unexpected MTP cache inventory")
    # The pressure level is not cumulative. Keep the full cache and context
    # allocated until the supervisor has sampled them at least once.
    time.sleep(2.5 * SAMPLE_SECONDS)
    digest = hashlib.sha256(bytes((ct.c_int * (WIDTH + 1))(*continuation, anchor))).hexdigest()
    return dict(positions=pos, at_open=initial, at_end=dict(ready_slots=ready, free_slots=free),
                prefill=spans, main=main, mtp=draft, draft_rounds=rounds, verified_proposals=verified,
                prefetch=dict(zip(("reads", "early_hits", "late_hits", "cancelled"), prefetch)),
                warmed_slots=warmed, ready_main=ready - draft_keys, ready_mtp=draft_keys, continuation_sha256=digest)


def probe(path, ckpt, ids, case):
    budget = case.get("layer_prefill_bytes", 0)
    os.environ.update(STBL_METAL_LAYER_PREFILL=str(int(bool(budget))), STBL_METAL_LAYER_PREFILL_BYTES=str(budget))
    os.environ.update(STBL_DSPARK=str(int(case["mtp"])), STBL_MTP_DRAFTS=str(WIDTH - 1),
                      STBL_METAL_PREFETCH_FILL=str(int(case["prefetch_fill"])))
    # A default scan inherits the shell, including experiments outside the arm matrix.
    for key in tuple(os.environ):
        if key.startswith("STBL_METAL_PREFILL_") or key in ("STBL_DUMP", "STBL_DUMP_ROUTES", "STBL_DRAFT_TOPK"):
            del os.environ[key]
    if "arm" in case:
        os.environ.update(arm_settings(case["arm"], budget))
    if not os.environ.get("STBL_METAL_ROOT"):
        os.environ["STBL_METAL_ROOT"] = str(Path(__file__).resolve().parents[3] / "stbl")
    lib = bind(path)
    error = ct.create_string_buffer(2048)
    # exercise() checks free + ready slots at open against the requested
    # capacity, including when the production policy picks that number.
    slots = 0 if case.get("expect_default") else case["capacity"]
    request = bf16.observe(case) if bf16.FIELD in case else {}
    model = lib.stbl_open(os.fsencode(ckpt), case["context"], slots, error, len(error))
    if not model:
        raise ValueError("stbl_open failed: " + error.value.decode(errors="replace"))
    try:
        # The parent needs the argument itself: an explicit request for the
        # default size leaves the same cache as the automatic policy.
        result = dict(exercise(lib, model, ids, case), slots_argument=slots, backend=backend(lib), **request)
        if "arm" in case:
            result["prefill_settings"] = observed_settings(os.environ)
        if sys.platform == "darwin":
            import resource
            result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return result
    finally:
        lib.stbl_close(model)


if __name__ == "__main__":
    try:
        library, checkpoint, source, settings = sys.argv[1:]
        case = json.loads(settings)
        threading.Thread(target=follow, args=(case["supervisor"],), daemon=True).start()
        contents = Path(source).read_bytes()
        if hashlib.sha256(contents).hexdigest() != case["ids_sha256"]:
            raise ValueError("prompt IDs changed during scan")
        tokens = [int(x) for x in contents.split()]
        print(json.dumps(probe(library, checkpoint, tokens, case)))
    except (OSError, AttributeError, ValueError) as exc:
        sys.exit(str(exc))
