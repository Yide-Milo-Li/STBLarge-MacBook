"""Hy4-flash's image requests through serve.py on a stand-in library (no GPU, no weights): the real serve.py, models/hy_v4_flash/
chat.py, vision_serve.py and vision_pre.py's checks, sizes and token layout, on test_vision_serve.py's stand-ins (its decoder and
patches stand-ins, FakeLibV's image set and prefill), with the Hy4 tower's entries (stbl_hv_open / stbl_hv_encode: features a hash
of each image's patches) and the Hy4 template's image tokens (one id each).
usage: test_vision_serve_hy4.py [CHECKPOINT_DIR]   (config.json, chat_template.jinja, processor_config.json; default STBL_HY4 or
       ~/models/Hy4-flash)
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT; each turns one rule off and must make a check fail):
  load env     serve.image_load_env: nothing by default (no load-time reservation: the tower opens on the first image), nothing with
               --parallel 2
  memory       (stbl/vision_mem.py) a decode the free memory cannot hold: a 400 saying what it needs and what is free; the tower
               opened on the first image when the free memory holds it and the largest encode (stbl_hv_need_bytes), else a 400
               naming --reserve and STBL_VISION=1; with the user's STBL_VISION=1 or its earlier name no check (the load kept it)
  text-only    no vision call, no "images" key
  one image    placeholders expanded to (h / 2)(w / 2 + 1), registered as (1, h / 2, w / 2 + 1) at their slot, fed with features,
               the features freed after the prefill; same request -> same output, another picture of the same size -> another
  two images   template order, one encode an image, the same picture twice encoded once
  reuse        a follow-up resumes by tokens and answers as a fresh run of the whole prompt
  slots        a conversation with an image saved to files and restored into another server goes on as the first one would
  switch       sessions with and without images taking turns: the engine's set always the sequence's (Images.sync at each switch,
               as after a restore), the answers as each conversation alone
  refusals     a video part, an image_url part without its url (naming the message and part): 400s (an image with --parallel 2
               is serve.py's common 400, test_vision_serve.py)
  input bound  the Pillow backend: exactly PIL's bound (178,956,970 pixels) taken, one more a 400; torchvision: no bound; 4092 x 4096
               taken and resized to 2048 x 2016 (the official grid 128 x 126); counter-example: the processor's longest_edge as the
               input bound refuses it
  close        Images.close(): the image set dropped, the tower closed (stbl_hv_close, its handle empty); the next image opens it again
  terminal     chat_cli.Pictures: an image path in a typed message goes as an image part (vision_serve.image_config reads
               processor_config.json)
Exit status 0 only when every check passes and every counter-example is caught."""
import argparse
import ctypes
import io
import json
import os
import shutil
import sys
import tempfile
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_serve as TS  # noqa: E402
import test_vision_serve as TV  # noqa: E402
import serve  # noqa: E402
import model_registry  # noqa: E402
import switches  # noqa: E402

RES = {"fail": 0, "uncaught": 0}


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {str(detail)[:300]}", flush=True)
    RES["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {str(detail)[:300]}", flush=True)
    RES["uncaught"] += not ok


class FakeLibH(TV.FakeLibV):
    """FakeLibV with the Hy4 tower: one image an encode, (h / 2)(w / 2 + 1) feature rows; every registration's sizes kept"""

    def __init__(self, model):
        super().__init__(model)
        self.adds, self.hv_images = [], []

    def stbl_hv_open(self, d, err, n):
        self.vcalls += 1
        return 9

    def stbl_hv_close(self, t):
        self.vcalls += 1
        self.closes = getattr(self, "closes", 0) + 1

    def stbl_hv_need_bytes(self, d, patches, out, err, n):
        o = (ctypes.c_longlong * 2).from_address(ctypes.cast(out, ctypes.c_void_p).value)
        o[0], o[1] = 933258720, 1389838600  # the tower and one encode of 16,384 patches (8af61fe's on the machine)
        return 0

    def stbl_hv_encode(self, t, patches, grid, images, out, dump, err, n):
        self.vcalls += 1
        self.encodes += images
        self.hv_images.append(images)
        a, b, c = np.ctypeslib.as_array((ctypes.c_int * 3).from_address(grid))
        npatch, ntok = int(a * b * c), int(a * (b // 2) * (c // 2 + 1))
        p = np.ctypeslib.as_array((ctypes.c_uint16 * (npatch * self.PK)).from_address(patches))
        o = np.ctypeslib.as_array((ctypes.c_uint16 * (ntok * TV.DIM)).from_address(out)).reshape(ntok, TV.DIM)
        h = zlib.crc32(p.tobytes())
        o[:] = ((h + np.arange(ntok)[:, None] * 131 + np.arange(TV.DIM)[None, :]) % 65521).astype(np.uint16)
        return 0

    def stbl_qv_mm_add(self, m, dim, hc, rot, lh, lw, slot, t, h, w, emb, err, n):
        self.adds.append((slot, t, h, w, rot, lh, lw))
        return super().stbl_qv_mm_add(m, dim, hc, rot, lh, lw, slot, t, h, w, emb, err, n)


def setup(ck):
    """test_vision_serve's stand-ins for a Hy4 checkpoint: its decoder and patches stand-ins, the Hy4 template's image strings one
    id each; the checkpoint's model.json mark is not needed here (images_refused None for ck)"""
    cfg = json.load(open(os.path.join(ck, "config.json")))
    TV.CFG, TV.IMG_ID, TV.DIM = cfg, cfg["image_token_id"], cfg["text_config"]["hidden_size"]
    vm = model_registry.vision_module(ck)
    import importlib.util
    s = importlib.util.spec_from_file_location("hy4_chat_strings", os.path.join(HERE, "models", "hy_v4_flash", "chat.py"))
    HC = importlib.util.module_from_spec(s)
    s.loader.exec_module(HC)
    TV.VSPECIAL = {HC.IMAGE_START: cfg["image_start_token_id"], HC.IMAGE_PAD: cfg["image_token_id"], HC.IMAGE_END: cfg["image_end_token_id"]}
    TV.VMOD = vm
    vm.VP.load, vm.VP.patches, vm.VP.libs = TV.load_standin, TV.patches_standin, lambda: None
    TV.FakeLibV.PK = 3 * 1 * 16 * 16  # Hy4: temporal patch 1
    TV.FakeLibV = FakeLibH
    keep = model_registry.images_refused
    model_registry.images_refused = lambda c: None if os.path.abspath(c) == ck else keep(c)
    return vm, HC


def turns_one(e, sid, img, A, C):
    """one conversation of the switch check alone in a server: the same two turns"""
    out = []
    qq = ([{"role": "user", "content": [img(A), {"type": "text", "text": "one"}]}] if sid == "sa" else [{"role": "user", "content": "text only"}])
    for k in range(2):
        o, _ = e.chat({"messages": qq, "max_tokens": 6}, sid, None, True)
        out.append(o)
        qq.extend([{"role": "assistant", "content": TS.FakeTok().decode([t for t in o if TS.BASE <= t < 2_000_000])},
                   {"role": "user", "content": [img(C), {"type": "text", "text": f"more {k}"}] if sid == "sa" else f"more {k}"}])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.expanduser(os.environ.get("STBL_HY4", "~/models/Hy4-flash")))
    CK = os.path.abspath(ap.parse_args().ckpt)
    VM, HC = setup(CK)
    make_ = lambda: TV.make(CK)  # noqa: E731
    A, B, C = TV.png(64, 48, 1), TV.png(64, 48, 2), TV.png(40, 90, 3)  # A and B the same size
    img = lambda d: {"type": "image_url", "image_url": {"url": TV.url(d)}}  # noqa: E731

    def chat(e, msgs, sid=None, given=False, n=8):
        return e.chat({"messages": msgs, "max_tokens": n}, sid or f"t-{os.urandom(4).hex()}", None, given)

    def run(f):
        try:
            return f()
        except Exception as x:  # noqa: BLE001
            return x

    # ---- load env
    say("load env: nothing by default (the tower opens on the first image)", serve.image_load_env(CK, 1) == {}, serve.image_load_env(CK, 1))
    say("load env: nothing with --parallel 2", serve.image_load_env(CK, 2) == {}, serve.image_load_env(CK, 2))

    # ---- text-only
    e = make_()
    _, st = chat(e, [{"role": "user", "content": "plain text"}])
    say("text-only: no vision call, no images key", e.fake.vcalls == 0 and e.vis is None and "images" not in st, f"{e.fake.vcalls} calls")

    # ---- one image
    q = [{"role": "user", "content": [img(A), {"type": "text", "text": "describe"}]}]
    k0 = len(e.fake.prefills)
    o_a, st = chat(e, q)
    grid = e.vis.prepare([TV.url(A)])[0].grid
    n_pad = sum(1 for pre in e.fake.prefills[k0:] for t in pre if t >= 2_000_000)
    want_n = grid[0] * (grid[1] // 2) * (grid[2] // 2 + 1)
    say("one image: (h / 2)(w / 2 + 1) placeholders fed with features", n_pad == want_n and st["images"] == 1, f"{n_pad} rows for grid {grid}")
    tc = TV.CFG["text_config"]
    sec = next(iter(tc["rope_parameters"].values()))["mrope_section"]
    want_add = (1, grid[1] // 2, grid[2] // 2 + 1, tc["qk_rope_head_dim"], 3 * sec[1], 3 * sec[2])
    say("one image: registered as (1, h / 2, w / 2 + 1), rot and lh / lw from the config", e.fake.adds and e.fake.adds[0][1:] == want_add,
        f"{e.fake.adds[:1]} want {want_add}")
    say("one image: features freed after the prefill, set kept", len(e.fake.mm) == 1 and e.fake.mm[0][2] is None and not e.fake.bad,
        f"{[(s, k, f is None) for s, k, f in e.fake.mm]}")
    o_a2, _ = chat(make_(), q)
    o_b, _ = chat(make_(), [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}])
    say("one image: same request -> same output; another picture of the size -> another", o_a == o_a2 and o_a != o_b)
    keep_m = VM.Images.merged
    VM.Images.merged = lambda self, g: (g[0], g[1] // 2, g[2] // 2)  # counter-example: the row-end column left out
    try:
        r = run(lambda: chat(make_(), q))
    finally:
        VM.Images.merged = keep_m
    caught("one image counter-example: registered without the row-end column", isinstance(r, Exception) or r[0] != o_a,
           repr(r)[:120] if isinstance(r, Exception) else f"answer equal {r[0] == o_a}")

    # ---- two images, the same picture twice
    e = make_()
    q2 = [{"role": "user", "content": [img(A), {"type": "text", "text": "and"}, img(C), img(A)]}]
    _, st = chat(e, q2)
    slots = [a[0] for a in e.fake.adds]
    say("two images: in template order, one encode an image, the same picture encoded once",
        st["images"] == 3 and slots == sorted(slots) and e.fake.hv_images == [1, 1] and not e.fake.bad,
        f"images {st['images']}, encodes {e.fake.hv_images}, slots {slots}")

    # ---- reuse by tokens
    e = make_()
    oa, _ = chat(e, q, sid="s1")
    follow = q + [{"role": "assistant", "content": TS.FakeTok().decode([t for t in oa if t >= TS.BASE and t < 2_000_000])},
                  {"role": "user", "content": "more"}]
    of, st = chat(e, follow)
    ref, _ = chat(make_(), follow)
    say("reuse: same picture resumes by tokens, answers as a fresh run", st["how"].startswith("resumed") and of == ref and not e.fake.bad,
        f"{st['how']}, equal {of == ref}")

    # ---- slots: saved to files, restored into another server
    import session_files
    sd = tempfile.mkdtemp(prefix="stbl-test-vision-hy4-")
    e1 = make_()
    a1, _ = e1.chat({"messages": q, "max_tokens": 8}, "c1", None, True)
    qn = q + [{"role": "assistant", "content": TS.FakeTok().decode([t for t in a1 if TS.BASE <= t < 2_000_000])},
              {"role": "user", "content": [img(C), {"type": "text", "text": "and this one"}]}]
    base_s = session_files.path_of(sd, "img1")
    session_files.save(e1, e1.store.get("c1"), base_s, {"messages": e1.store.get("c1").msgs})
    want2, _ = e1.chat({"messages": qn, "max_tokens": 8}, "c1", None, True)
    e2 = make_()
    _, s_r, why = session_files.load(e2, base_s, serve.Session, "c1")
    got2, st_r = e2.chat({"messages": qn, "max_tokens": 8}, "c1", None, True)
    say("slots: restored into another server, the conversation goes on as in the first (the image set its sequence's)",
        why is None and s_r is not None and s_r.imgs and got2 == want2 and not e2.fake.bad, f"{st_r['how']}, equal {got2 == want2}")
    shutil.rmtree(sd, ignore_errors=True)

    # ---- switch: sessions with and without images taking turns (serve.switch_to: Images.sync to the session's images)
    def turns(e):
        out = []
        qa = [{"role": "user", "content": [img(A), {"type": "text", "text": "one"}]}]
        qb = [{"role": "user", "content": "text only"}]
        for k in range(2):
            for sid, qq in (("sa", qa), ("sb", qb)):
                o, _ = e.chat({"messages": qq, "max_tokens": 6}, sid, None, True)
                out.append(o)
                qq.extend([{"role": "assistant", "content": TS.FakeTok().decode([t for t in o if TS.BASE <= t < 2_000_000])},
                           {"role": "user", "content": [img(C), {"type": "text", "text": f"more {k}"}] if sid == "sa" else f"more {k}"}])
        return out
    e = make_()
    got = turns(e)
    alone = []
    for sid in ("sa", "sb"):
        e1 = make_()
        alone.append(turns_one(e1, sid, img, A, C))
    say("switch: the image set always the sequence's, answers as each conversation alone",
        not e.fake.bad and got[0::2] == alone[0] and got[1::2] == alone[1], f"bad {e.fake.bad[:1]}")
    keep_sync = VM.Images.sync
    VM.Images.sync = lambda self, spans: None  # counter-example: the set left as the other session made it
    try:
        e = make_()
        r = run(lambda: turns(e))
    finally:
        VM.Images.sync = keep_sync
    caught("switch counter-example: Images.sync does nothing", isinstance(r, Exception) or bool(e.fake.bad) or r[0::2] != alone[0],
           repr(r)[:120] if isinstance(r, Exception) else f"bad {e.fake.bad[:1]}")

    # ---- refusals
    r = run(lambda: chat(make_(), [{"role": "user", "content": [{"type": "video", "video": "x"}]}]))
    say("refusals: a video part", isinstance(r, (ValueError, NotImplementedError)), repr(r)[:160])
    r = run(lambda: chat(make_(), [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                   {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image_url"}]}]))
    say("refusals: an image_url part without its url names message 2, part 1", isinstance(r, ValueError) and "message 2, part 1" in str(r), repr(r)[:200])
    say(f"Hy4 chat strings: {HC.IMAGE_PAD!r} is the config's image token", TV.VSPECIAL[HC.IMAGE_PAD] == TV.CFG["image_token_id"])

    # ---- the input bound: the official processor resizes a larger image down to longest_edge, its loader stops at 178,956,970
    VP = VM.VP

    def png_header(w, h):
        """a PNG's signature and IHDR (8-bit RGB) with its IEND: enough for the checks before decoding (they read the header only)"""
        def chunk(t, d):
            return len(d).to_bytes(4, "big") + t + d + zlib.crc32(t + d).to_bytes(4, "big")
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", w.to_bytes(4, "big") + h.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])) + chunk(b"IEND", b"")
    cap = VP._VD.PIL_MAX_PX
    w_at = next(d for d in range(2, 1000) if cap % d == 0)
    keep_be = os.environ.get("STBL_IMAGE_BACKEND")
    os.environ["STBL_IMAGE_BACKEND"] = "pil"
    r_at = run(lambda: VP.check(png_header(cap // w_at, w_at)))
    say(f"input bound (pil): an image of exactly {cap:,} pixels is taken", r_at == (cap // w_at, w_at), repr(r_at)[:120])
    r_over = run(lambda: VP.check(png_header(cap + 1, 1)))
    say(f"input bound (pil): {cap + 1:,} pixels is a 400", isinstance(r_over, ValueError) and str(cap) in str(r_over), repr(r_over)[:160])
    os.environ["STBL_IMAGE_BACKEND"] = "torchvision"
    r_tv = run(lambda: VP.check(png_header(cap + 1, 1)))
    say(f"input bound (torchvision): {cap + 1:,} pixels taken (its loader has no bound; the memory is judged later)", r_tv == (cap + 1, 1), repr(r_tv)[:120])
    from PIL import Image as PImage
    keep_max = PImage.MAX_IMAGE_PIXELS
    r_open = run(lambda: VP._VD._open_unbounded(png_header(cap + 1, 1)).size)
    say(f"Pillow opens {cap + 1:,} pixels for the torchvision backend, Image.MAX_IMAGE_PIXELS left as it was",
        r_open == (cap + 1, 1) and PImage.MAX_IMAGE_PIXELS == keep_max, repr(r_open)[:120])
    r_lib = run(lambda: PImage.open(io.BytesIO(png_header(cap + 1, 1))))
    say("counter-example: Image.open refuses the same header", type(r_lib).__name__ == "DecompressionBombError", repr(r_lib)[:120])
    if keep_be is None:
        os.environ.pop("STBL_IMAGE_BACKEND", None)
    else:
        os.environ["STBL_IMAGE_BACKEND"] = keep_be
    big = run(lambda: VP.check(png_header(4092, 4096)))
    rs = VP.smart_resize(4096, 4092, VM.image_config(CK).patch * VM.image_config(CK).merge, VM.image_config(CK).min_px, VM.image_config(CK).max_px)
    say("input bound: 4092 x 4096 is taken and resized to 2048 x 2016 (the official processor's grid 128 x 126)",
        big == (4092, 4096) and rs == (2048, 2016), f"{big!r} {rs}")
    r_old = run(lambda: VM.VP._VD.check(png_header(4092, 4096), VM.image_config(CK).max_px))
    caught("input bound counter-example: the processor's longest_edge as the input bound refuses 4092 x 4096", isinstance(r_old, ValueError), repr(r_old)[:120])

    # ---- memory (stbl/vision_mem.py): the decode and the tower judged against the free memory
    MEM = VM.VM
    keep_av = MEM.AVAILABLE
    try:
        MEM.AVAILABLE = lambda: 1 << 30  # less than the margin alone
        r = run(lambda: chat(make_(), q))
        say("memory: a decode the free memory cannot hold is a 400 saying what it needs and what is free", isinstance(r, ValueError)
            and "decoding and resizing this 64 x 48 image takes about" in str(r) and "--reserve" in str(r), repr(r)[:200])
        e = make_()
        MEM.AVAILABLE = lambda: 1 << 40
        chat(e, [{"role": "user", "content": "text first"}])
        pics_free = {"v": 1 << 40}
        MEM.AVAILABLE = lambda: pics_free["v"]
        e.vis = None
        q_t = [{"role": "user", "content": [img(C), {"type": "text", "text": "tower"}]}]
        orig_open = VM.Images.open_tower

        def low_then_open(self):
            pics_free["v"] = int(1.5 * (1 << 30)) + 2 * (1 << 30) + 8192 * 4096  # the margin, and 2 GiB: under the tower's 2.15 GiB
            return orig_open(self)
        VM.Images.open_tower = low_then_open
        try:
            r = run(lambda: chat(e, q_t))
        finally:
            VM.Images.open_tower = orig_open
        say("memory: the tower opened on the first image only when the free memory holds it: else a 400 naming --reserve and STBL_VISION=1",
            isinstance(r, ValueError) and "opening the vision tower takes about 2.16 GiB" in str(r) and "STBL_VISION=1" in str(r)
            and e.vis is not None and e.vis.tower is None, repr(r)[:240])
        VM.Images.open_tower, r = low_then_open, []
        try:
            for name in ("STBL_VISION", "STBL_HY_IMAGES"):
                os.environ[name] = "1"
                switches.apply()
                try:
                    r.append(run(lambda: chat(make_(), q_t)))
                finally:
                    for k in ("STBL_VISION", *switches.VISION_1):
                        os.environ.pop(k, None)
        finally:
            VM.Images.open_tower = orig_open
        say("memory: with the user's STBL_VISION=1 (or STBL_HY_IMAGES=1) the tower opens without the check (the load kept its memory)", not any(isinstance(x, Exception) for x in r), repr(r)[:160])
    finally:
        MEM.AVAILABLE = keep_av

    # ---- close: before the model's stbl_close the set dropped and the tower closed; a later image opens it again
    e = make_()
    chat(e, q)
    opened = e.vis.tower
    e.vis.close()
    closed = e.vis.tower is None and getattr(e.fake, "closes", 0) == 1 and e.fake.mm == []
    chat(e, [{"role": "user", "content": [img(B), {"type": "text", "text": "again"}]}])
    say("close: the set dropped and the tower closed (its handle empty); the next image opens it again", opened is not None and closed
        and e.vis.tower is not None, (opened, getattr(e.fake, "closes", 0), e.vis.tower))
    e2 = make_()
    chat(e2, q)
    serve.close_images(e2)  # serve.py's exit and the terminal's end call it before stbl_close
    say("close: serve.close_images (the exit path, no explicit close) closes the tower through Images.close", getattr(e2.fake, "closes", 0) == 1
        and e2.vis.tower is None and e2.fake.mm == [], (getattr(e2.fake, "closes", 0), e2.vis.tower))

    # ---- the image libraries' install command: this model's group
    hint = VM.VP._VD.install_hint(["Pillow"], VM.VP.PIP_GROUP)
    say("libraries: a missing Pillow's refusal gives pip install -e '.[hy4-images]'", VM.VP.PIP_GROUP == "hy4-images" and "-m pip install -e '.[hy4-images]'" in hint, hint)

    # ---- the terminal (stblarge run / chat): an image path in the prompt goes as an image (processor_config.json read)
    import chat_cli
    pdir = tempfile.mkdtemp(prefix="stbl-test-vision-hy4-cli-")
    pa = os.path.join(pdir, "a.png")
    open(pa, "wb").write(A)
    pics = chat_cli.Pictures(CK)
    r = run(lambda: pics.message(f"what is {pa}?"))
    say("terminal: an image path goes as an image part, the path out of the text", pics.why is None and isinstance(r, list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in r) and not any(isinstance(p, dict) and pa in str(p.get("text", "")) for p in r),
        (pics.why, repr(r)[:160]))
    keep_ic = VM.image_config
    VM.image_config = lambda ck: VM.VP.Config(json.load(open(os.path.join(ck, "preprocessor_config.json"))), TV.IMG_ID)  # counter-example: Qwen's file name
    try:
        p2 = chat_cli.Pictures(CK)
    finally:
        VM.image_config = keep_ic
    caught("terminal counter-example: settings read from preprocessor_config.json (the path goes as text)", p2.why is not None, p2.why)
    shutil.rmtree(pdir, ignore_errors=True)
    print(f"failed {RES['fail']}, not caught {RES['uncaught']}")
    return 1 if RES["fail"] or RES["uncaught"] else 0


if __name__ == "__main__":
    sys.exit(main())
