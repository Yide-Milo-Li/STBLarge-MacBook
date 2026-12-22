# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""NemoChonk-Nano's vision tower (models/mistral_large5/vision.h) against the official fork's own modules, and its bookkeeping.

  test_mistral_vision.py need MODEL_DIR
      GPU-free (the library loads, no device memory is taken): stbl_mv_need_bytes' arithmetic against this file's own count of
      the tower's weights (the checkpoint's vision tensors' bytes, from the safetensors headers) and workspace plan; the image
      set's one-entry-a-row registration (stbl_qv_mm_add with positions only, rot 2, lh = lw = 0): every slot keeps its own
      position (1-D), [IMG_BREAK] slots are not in any entry, an entry before the last one's end is refused.
  test_mistral_vision.py attn
      the head-dim-128 attention against an fp32 reference on random q, k, v (a few lengths, partial tiles included).
  test_mistral_vision.py compare MODEL_DIR REF.npz [OTHER.npz ...] [--images 28x28,...]
      each image of REF.npz (ref/run_ref_nemochonk_vision.py's dump: the fork's modules, the serving settings) through
      stbl_mv_encode with its dump: per stage max / mean |difference|, the relative L2 difference and the share of bit-equal
      values; the same numbers for each OTHER.npz (the fork's own runs under another attention backend or packing) against
      REF.npz, its own run-to-run variation. Also: the encode's workspace equals stbl_mv_need_bytes, the ledger is empty after
      the close, the encode time and the device memory per image.
  test_mistral_vision.py bench MODEL_DIR [--sizes 448x448,896x896,1540x1540,...]
      encode time (median of 3 after a warm-up) and workspace per size.
Exit status 0 when every check passes (compare: the numbers are printed, the checks are the bookkeeping ones)."""
import ctypes
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def lib():
    L = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    V, I, P = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
    sig = {"stbl_mv_open": ([P, P, I], V), "stbl_mv_close": ([V], None),
           "stbl_mv_encode": ([V, V, I, I, V, V, P, I], I), "stbl_mv_need_bytes": ([P, ctypes.c_long, V, P, I], I),
           "stbl_mv_last_ws": ([V], ctypes.c_longlong), "stbl_mv_live": ([V], None),
           "stbl_mv_attn_check": ([I, I, ctypes.c_uint32, V, P, I], I),
           "stbl_qv_mm_add": ([V, I, I, I, I, I, I, I, I, I, V, P, I], I), "stbl_qv_mm_pos": ([V, I, V], I),
           "stbl_qv_mm_count": ([V], I), "stbl_qv_mm_forget": ([V], None)}
    for k, (a, r) in sig.items():
        f = getattr(L, k)
        f.argtypes, f.restype = a, r
    return L


def need(L, d, tokens):
    out = (ctypes.c_longlong * 4)()
    err = ctypes.create_string_buffer(512)
    if L.stbl_mv_need_bytes(d.encode(), tokens, out, err, 512):
        raise SystemExit("stbl_mv_need_bytes: " + err.value.decode())
    return list(out)


def vision_bytes(d):
    """the checkpoint's vision tensors' bytes and shapes from the safetensors headers"""
    idx = json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"]
    pre = ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.")
    tot, shapes = 0, {}
    for shard in sorted({v for k, v in idx.items() if k.startswith(pre)}):
        with open(os.path.join(d, shard), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k.startswith(pre):
                assert v["dtype"] == "BF16", k
                tot += v["data_offsets"][1] - v["data_offsets"][0]
                shapes[k] = v["shape"]
    return tot, shapes


def cmd_need(d):
    L = lib()
    p = json.load(open(os.path.join(d, "params.json")))
    v, dim = p["vision_encoder"], p["dim"]
    D, I, ps, depth = v["hidden_size"], v["intermediate_size"], v["patch_size"], v["num_hidden_layers"]
    tot, shapes = vision_bytes(d)
    kc = (3 * ps * ps + 7) // 8 * 8
    side, half = v["image_size"] // ps, D // v["num_attention_heads"] // 2
    want_w = tot + D * (kc - 3 * ps * ps) * 2 + side * half * 2 * 4  # + patch_conv's zero columns, + the RoPE table (fp32)
    r = 256
    up = lambda b: (b + r - 1) // r * r
    for tokens in (1, 6, 25, 3025):
        P, T = 4 * tokens, tokens
        o = need(L, d, tokens)
        pack = max(3 * P * D, P * I, T * 4 * D)
        ws = sum(up(b) for b in (3 * P * ps * ps * 2, P * kc * 2, P * D * 2, P * D * 2, pack * 2, T * D * 2, T * dim * 2,
                                 T * dim * 2, P * 8))
        dumpv = P * D * (3 + depth) + T * (D + 2 * dim)
        check(o == [want_w, ws, P * 8, dumpv], f"need_bytes({tokens} tokens) = {o} (want {[want_w, ws, P * 8, dumpv]})")
    print(f"weights {want_w / 2**30:.3f} GiB; vision tensors in the checkpoint {tot / 2**30:.3f} GiB ({len(shapes)} tensors)")
    # the image set: one entry a row of [IMG] tokens, [IMG_BREAK] between (no GPU: positions only)
    m = ctypes.c_void_p(0x5151)
    err = ctypes.create_string_buffer(512)
    h_tok, w_tok, s0 = 3, 4, 7
    for r in range(h_tok):
        rc = L.stbl_qv_mm_add(m, dim, 3, 2, 0, 0, s0 + r * (w_tok + 1), 1, 1, w_tok, None, err, 512)
        check(rc == 0, f"row {r} registered at slot {s0 + r * (w_tok + 1)} {err.value.decode() if rc else ''}")
    check(L.stbl_qv_mm_count(m) == h_tok, "one entry a row")
    pos = (ctypes.c_int * 3)()
    ok = True
    for s in range(0, s0 + h_tok * (w_tok + 1) + 5):
        L.stbl_qv_mm_pos(m, s, pos)
        img = s >= s0 and (s - s0) % (w_tok + 1) < w_tok and s < s0 + h_tok * (w_tok + 1)
        # text slots (before, [IMG_BREAK], after) at their own position: delta 0; inside a row the set's last axis runs with the
        # slot (NemoChonk's RoPE is 1-D: its forwards never ask the set for positions)
        ok &= (pos[2] == s) and (img or list(pos) == [s, s, s])
    check(ok, "the text slots keep their own positions (rot 2, lh = lw = 0, one row an entry: delta 0)")
    rc = L.stbl_qv_mm_add(m, dim, 3, 2, 0, 0, s0 + 1, 1, 1, w_tok, None, err, 512)
    check(rc != 0, f"an entry before the last one's end refused ({err.value.decode()})")
    L.stbl_qv_mm_forget(m)
    check(L.stbl_qv_mm_count(m) == 0, "forget empties the set")


def cmd_attn():
    L = lib()
    err = ctypes.create_string_buffer(512)
    for n, heads in ((1, 2), (4, 16), (63, 4), (200, 3), (1000, 2), (3025, 1)):
        out = (ctypes.c_longlong * 2)()
        rc = L.stbl_mv_attn_check(n, heads, 7 + n, out, err, 512)
        check(rc == 0 and out[0] <= 20000, f"attention n {n} heads {heads}: max |diff| {out[0] / 1e6:.6f} (BF16 output), "
                                           f"{out[1]} us {err.value.decode() if rc else ''}")


def f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def stats(a, b):
    """a against b (BF16 bits arrays of one shape)"""
    x, y = f32(a).astype(np.float64), f32(b).astype(np.float64)
    d = np.abs(x - y)
    return d.max(), d.mean(), np.sqrt((d ** 2).sum() / max((y ** 2).sum(), 1e-30)), (a == b).mean()


STAGES = None


def stage_names(depth):
    return ["patch", "ln_pre"] + [f"layer.{i}" for i in range(depth)] + ["prenorm", "merger", "gelu", "out"]


def split_dump(dump, P, T, D, O, depth):
    out, at = {}, 0
    for st in stage_names(depth):
        n = (T * D if st == "merger" else T * O) if st in ("merger", "gelu", "out") else P * D
        out[st] = dump[at:at + n]
        at += n
    assert at == dump.size
    return out


def table(title, rows):
    print(title)
    print(f"  {'stage':10s} {'max|d|':>10s} {'mean|d|':>11s} {'rel L2':>10s} {'equal':>7s}")
    for st, (mx, mn, rl, eq) in rows:
        print(f"  {st:10s} {mx:10.4g} {mn:11.4g} {rl:10.4g} {eq:7.3f}")


def cmd_compare(d, ref, others, only):
    import subprocess
    L = lib()
    p = json.load(open(os.path.join(d, "params.json")))
    v, O = p["vision_encoder"], p["dim"]
    D, depth = v["hidden_size"], v["num_hidden_layers"]
    R = np.load(ref)
    Os = [(o, np.load(o)) for o in others]
    err = ctypes.create_string_buffer(1024)
    t0 = time.time()
    tw = L.stbl_mv_open(d.encode(), err, 1024)
    if not tw:
        raise SystemExit("stbl_mv_open: " + err.value.decode())
    print(f"open {time.time() - t0:.1f} s")
    live = (ctypes.c_longlong * 4)()
    L.stbl_mv_live(live)
    print(f"ledger after open: {list(live)}")
    imgs = [s for s in R["images"] if not only or s in only]
    for name in imgs:
        w, h = (int(x) for x in name.split("x"))
        px = np.ascontiguousarray(R[f"{name}.pixels"])
        P, T = (h // 14) * (w // 14), (h // 28) * (w // 28)
        tokens = T
        nb = need(L, d, tokens)
        dump = np.zeros(nb[3], np.uint16)
        out = np.zeros(T * O, np.uint16)
        rc = L.stbl_mv_encode(tw, px.ctypes.data, h, w, out.ctypes.data, dump.ctypes.data, err, 1024)
        check(rc == 0, f"{name}: encode {err.value.decode() if rc else ''}")
        if rc:
            continue
        check(L.stbl_mv_last_ws(tw) == nb[1], f"{name}: workspace {L.stbl_mv_last_ws(tw)} = need_bytes {nb[1]}")
        t1 = time.time()
        L.stbl_mv_encode(tw, px.ctypes.data, h, w, out.ctypes.data, None, err, 1024)
        dt = time.time() - t1
        S = split_dump(dump, P, T, D, O, depth)
        check(np.array_equal(S["out"], out), f"{name}: out = the dump's last stage")
        print(f"\n== {name}: {P} patches, {T} tokens; encode {dt * 1000:.1f} ms, workspace {nb[1] / 2**20:.1f} MiB")
        names = stage_names(depth)
        table("  engine vs fork (" + os.path.basename(ref) + ")",
              [(st, stats(S[st].reshape(-1), R[f"{name}.{st}"].reshape(-1))) for st in names])
        for on, o in Os:
            if f"{name}.out" in o:
                table(f"  fork {os.path.basename(on)} vs fork {os.path.basename(ref)}",
                      [(st, stats(o[f"{name}.{st}"].reshape(-1), R[f"{name}.{st}"].reshape(-1))) for st in names])
    L.stbl_mv_close(tw)
    L.stbl_mv_live(live)
    check(list(live) == [0, 0, 0, 0], f"ledger after close {list(live)}")


def cmd_bench(d, sizes):
    L = lib()
    p = json.load(open(os.path.join(d, "params.json")))
    O = p["dim"]
    err = ctypes.create_string_buffer(1024)
    tw = L.stbl_mv_open(d.encode(), err, 1024)
    if not tw:
        raise SystemExit("stbl_mv_open: " + err.value.decode())
    nb0 = need(L, d, 1)
    print(f"weights {nb0[0] / 2**30:.3f} GiB")
    rng = np.random.default_rng(0)
    for s in sizes:
        w, h = (int(x) for x in s.split("x"))
        T = (h // 28) * (w // 28)
        px = (rng.standard_normal((3, h, w)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        out = np.zeros(T * O, np.uint16)
        ts = []
        for i in range(4):
            t0 = time.time()
            rc = L.stbl_mv_encode(tw, px.ctypes.data, h, w, out.ctypes.data, None, err, 1024)
            ts.append(time.time() - t0)
            check(rc == 0, f"{s} encode {err.value.decode() if rc else ''}")
        print(f"{s:>10s}: {4 * T:6d} patches {T:5d} tokens  encode {np.median(ts[1:]) * 1000:8.1f} ms (first {ts[0] * 1000:.1f}) "
              f"workspace {L.stbl_mv_last_ws(tw) / 2**20:8.1f} MiB", flush=True)
    L.stbl_mv_close(tw)


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "need":
        cmd_need(a[1])
    elif a[0] == "attn":
        cmd_attn()
    elif a[0] == "compare":
        only = None
        if "--images" in a:
            i = a.index("--images")
            only = a[i + 1].split(",")
            a = a[:i] + a[i + 2:]
        cmd_compare(a[1], a[2], a[3:], only)
    elif a[0] == "bench":
        sizes = "28x28,224x224,448x448,896x896,1120x840,1540x1540"
        if "--sizes" in a:
            sizes = a[a.index("--sizes") + 1]
        cmd_bench(a[1], sizes.split(","))
    else:
        raise SystemExit(__doc__)
    print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
