"""DeepSeek-V4.1-Flash's image requests through serve.py on a stand-in library (no GPU, no weights): the real serve.py,
models/deepseek_v41/chat.py, vision_serve.py and vision_pre.py, on test_serve.py / test_vision_serve.py's stand-ins
(FakeLibD with stbl_dsv_has_vision / stbl_dsv_encode / stbl_dsv_prefill; FakeTokV with DeepSeek's special tokens and
<｜deepseek_image｜>).

usage: test_vision_serve_ds.py [CHECKPOINT_DIR]   (config.json, encoding/encoding.py, optional tokenizer.json; default
       STBL_DS or ~/models/DeepSeek-V4.1-Flash-1214)

Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT; each turns one rule off and must make a check fail):
  render     chat.py renders image conversations (user, system, assistant, out-of-order tool responses, bare
             {"type": "image", "image": ...}, Anthropic base64 source) in both chat and thinking modes; video and
             audio parts are refused (400); native tokenize_prompt (when tokenizer.json is present) produces one
             image_token_id per image and expand/spans align with it
  order      vision_serve.sources matches official encoding.encode_messages(..., return_multi_modal_data=True)
             including unknown tool_call_id first and a user image between two tool results
  one image  placeholders expanded to n_llm_h * (n_llm_w + 1) + 2 and fed through stbl_dsv_encode / stbl_dsv_prefill;
             same request twice -> same output; another picture of the same size -> another; same picture twice in one
             turn -> one encode; text-only requests never call any vision entry
  endpoints  /v1/chat/completions (image_url and bare image), /v1/messages (Anthropic base64), /v1/responses
             (input_image) all answer via HTTP; http(s) URL, video, and animated GIF are HTTP 400
  chunked    fixed-size chunked prefill splits across an image span (stbl_dsv_prefill called >= 2 times, pure-text
             chunks stay on stbl_prefill) and matches an unchunked prefill; stopped prefill mid-image resumes cleanly
  reuse      a follow-up resumes by tokens with the same picture and answers as a fresh run; another picture does not
  close      serve.close_images clears host image caches and staged spans; a later image request still answers cleanly
  gate       without images_checked an image request is a 400 naming it; load_env {} through serve.image_load_env;
             stbl_dsv_has_vision == 0 returns 400 for images while text works
  tower      on the first image, free memory short of tower_need_bytes -> 400 naming --reserve (not "start the server"),
             checked even when STBL_VISION=1
  size       no hard pixel ceiling before decoding on torchvision backend (9460 x 9460 PNG header passes check); an
             image whose decode exceeds free memory is a 400 saying what it takes (vision_mem.NoRoom)
  libs       Pillow hidden: an image request is a 400 naming Pillow and -m pip install -e '.[ds-images]'; text answers
  real       vision_pre's real load and patches match prepare_image() bit-for-bit on both backends, including EXIF-
             rotated JPEG/PNG and transparent palette PNG/GIF
  terminal   chat_cli.Pictures on the checkpoint (settings from vision_serve.image_config + vision_pre.picture): prints
             resized dimensions and image token count; an image path typed goes as an image part; stblarge run with an
             image reserves 2.5 GiB (matching run.py --image)
Exit status 0 only when every check passes and every counter-example is caught. Work files go to a new temporary dir.
"""
import argparse
import base64
import ctypes
import io
import json
import os
import shutil
import struct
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

DS_SPECIALS = [
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜think｜>",
    "<｜/think｜>",
    "<｜DSML｜",
]


def _animated_gif():
    """Minimal syntactically valid 2-frame GIF89a (refused before pixel decode)."""
    hdr = b"GIF89a" + struct.pack("<HHBBB", 2, 2, 0x80, 0, 0) + b"\x00\x00\x00\xff\xff\xff"
    frame = b"\x2c" + struct.pack("<HHHHB", 0, 0, 2, 2, 0) + b"\x02\x02\x4c\x01\x00"
    return hdr + frame + frame + b"\x3b"


def _asymmetric_rgb(w=48, h=32):
    """Non-square RGB image with distinct colored quadrants so EXIF transposition changes both shape and pixels."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[: h // 2, : w // 2] = (220, 30, 30)
    arr[: h // 2, w // 2 :] = (30, 200, 40)
    arr[h // 2 :, : w // 2] = (30, 50, 220)
    arr[h // 2 :, w // 2 :] = (230, 200, 20)
    return arr


def _make_exif_jpeg(Image):
    im = Image.fromarray(_asymmetric_rgb(48, 32), mode="RGB")
    exif = im.getexif()
    exif[0x0112] = 6  # Rotate 90 CW
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    return buf.getvalue(), "image/jpeg"


def _make_exif_png(Image):
    """PNG carrying an eXIf chunk before IDAT with orientation=6 (triggers vision_decode.tv_orientation)."""
    im = Image.fromarray(_asymmetric_rgb(48, 32), mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw = buf.getvalue()
    # Minimal little-endian TIFF header + 1 IFD entry: tag 0x0112 (Orientation), type SHORT (3), count 1, value 6
    tiff = b"II" + struct.pack("<HIH", 42, 8, 1) + struct.pack("<HHIHH", 0x0112, 3, 1, 6, 0) + struct.pack("<I", 0)
    exif_chunk = struct.pack(">I", len(tiff)) + b"eXIf" + tiff + struct.pack(">I", zlib.crc32(b"eXIf" + tiff) & 0xFFFFFFFF)
    # Insert eXIf right after signature (8 bytes) + IHDR chunk (25 bytes = 4 len + 4 type + 13 data + 4 crc)
    ihdr_end = 8 + 4 + 4 + 13 + 4
    return raw[:ihdr_end] + exif_chunk + raw[ihdr_end:], "image/png"


def _make_transparent_palette(Image, fmt):
    """Palette ('P') image with a colored transparent index (alpha-onto-white compositing would differ from convert('RGB'))."""
    im = Image.new("P", (40, 30))
    # Index 0 = bright red (marked transparent), index 1 = dark blue (opaque)
    pal = [240, 10, 10, 15, 25, 180] + [0, 0, 0] * 254
    im.putpalette(pal)
    px = np.zeros((30, 40), dtype=np.uint8)
    px[:, 20:] = 1
    im = Image.fromarray(px, mode="P")
    im.putpalette(pal)
    buf = io.BytesIO()
    im.save(buf, format=fmt, transparency=0)
    mime = "image/png" if fmt == "PNG" else "image/gif"
    return buf.getvalue(), mime


class FakeLibD(TS.FakeLib):
    """Stand-in engine library implementing DeepSeek-V4.1's vision C API (stbl_dsv_*)."""

    def __init__(self, model, has_vision=True):
        super().__init__(model)
        self.has_vision = has_vision
        self.vcalls = 0
        self.encodes = 0
        self.vl_prefills = 0
        self.plain_prefills = 0
        self.bad = []

    def stbl_dim(self, m):
        return TV.DIM

    def stbl_dsv_has_vision(self, m):
        self.vcalls += 1
        return 1 if self.has_vision else 0

    def stbl_dsv_encode(self, m, patches_ptr, n_vit_h, n_vit_w, types_ptr, n_span, out_ptr):
        self.vcalls += 1
        self.encodes += 1
        if not self.has_vision:
            self.err = b"deepseek_v41 vision: disabled"
            return -1
        p_in = 3 * 14 * 14
        n_vit = int(n_vit_h) * int(n_vit_w)
        patches = np.ctypeslib.as_array((ctypes.c_float * (n_vit * p_in)).from_address(patches_ptr))
        types = np.ctypeslib.as_array((ctypes.c_int * int(n_span)).from_address(types_ptr))
        out = np.ctypeslib.as_array((ctypes.c_uint16 * (int(n_span) * TV.DIM)).from_address(out_ptr)).reshape(
            int(n_span), TV.DIM
        )
        h = zlib.crc32(patches.tobytes() + types.tobytes())
        rows = np.arange(int(n_span))[:, None]
        cols = np.arange(TV.DIM)[None, :]
        out[:] = ((h + rows * 131 + cols) % 65521).astype(np.uint16)
        return 0

    def stbl_prefill(self, m, arr, n, logits):
        self.plain_prefills += 1
        ids = [arr[k] for k in range(n)]
        if any(t == TV.IMG_ID for t in ids):
            self.bad.append(("plain_prefill_saw_image_placeholder", len(self.seq), n))
        return super().stbl_prefill(m, arr, n, logits)

    def stbl_dsv_prefill(self, m, arr, n, img_embeds, img_pos, n_img, logits):
        self.vcalls += 1
        self.vl_prefills += 1
        if not self.has_vision and n_img > 0:
            self.err = b"deepseek_v41 vision: off"
            return -1
        ids = [arr[k] for k in range(n)]
        if n_img > 0:
            pos = np.ctypeslib.as_array((ctypes.c_int * int(n_img)).from_address(img_pos))
            emb = np.ctypeslib.as_array((ctypes.c_uint16 * (int(n_img) * TV.DIM)).from_address(img_embeds)).reshape(
                int(n_img), TV.DIM
            )
            for idx, p in enumerate(pos):
                pi = int(p)
                if pi < 0 or pi >= n or ids[pi] != TV.IMG_ID:
                    self.bad.append(("bad_img_pos", pi, ids[pi] if 0 <= pi < n else None))
                    continue
                ids[pi] = 2_000_000 + zlib.crc32(emb[idx].tobytes()) % 100_000
        if any(t == TV.IMG_ID for t in ids):
            self.bad.append(("uninjected_image_placeholder", len(self.seq), n))
        a = (ctypes.c_int * n)(*ids)
        return super().stbl_prefill(m, a, n, logits)


def setup(ck):
    cfg = json.load(open(os.path.join(ck, "config.json"), encoding="utf-8"))
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    TV.CFG = cfg
    TV.IMG_ID = int(cfg["image_token_id"])
    TV.DIM = int(tc["hidden_size"])
    TV.VSPECIAL = {"<｜deepseek_image｜>": TV.IMG_ID}
    mod = TV.VMOD = model_registry.vision_module(ck)
    real = {"load": mod.VP.load, "patches": mod.VP.patches, "libs": mod.VP.libs}
    mod.VP.load, mod.VP.patches, mod.VP.libs = load_standin, patches_standin, lambda: None
    return mod, real


def load_standin(src, max_px=None):
    from PIL import Image

    b = TV.VMOD.VP.backend()
    raw = TV.VMOD.VP.raw_of(src, max_px)
    TV.VMOD.VP.check_input(raw, b)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).transpose(2, 0, 1)


def patches_standin(img_chw, cfg):
    h, w = img_chw.shape[-2:]
    n_llm_h, n_llm_w, bh, bw = TV.VMOD.VP.plan_image_grid(w, h, cfg)
    n_vit_h, n_vit_w = bh // cfg.patch_size, bw // cfg.patch_size
    seed = zlib.crc32(np.ascontiguousarray(img_chw).tobytes())
    arr = np.random.default_rng(seed).standard_normal((n_vit_h * n_vit_w, 3 * cfg.patch_size * cfg.patch_size)).astype(
        np.float32
    )
    types = TV.VMOD.VP.image_token_types(n_llm_h, n_llm_w)
    key = zlib.crc32(arr.tobytes() + types.tobytes())
    return TV.VMOD.VP.PreparedImage(
        sha256=f"{key:08x}-{n_vit_h}x{n_vit_w}",
        patches=arr,
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        n_llm_h=n_llm_h,
        n_llm_w=n_llm_w,
        types=types,
    )


def make(ck, ctx=8192, has_vision=True):
    real_lib = TS.FakeLib
    real_tok = serve.Tok
    TS.FakeLib = lambda model: FakeLibD(model, has_vision=has_vision)
    serve.Tok = lambda c: TV.tok()
    try:
        e = TS.make_engine(ck, ctx=ctx)
    finally:
        TS.FakeLib = real_lib
        serve.Tok = real_tok
    e.tok = TV.tok()
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "ckpt",
        nargs="?",
        default=os.path.expanduser(os.environ.get("STBL_DS", "~/models/DeepSeek-V4.1-Flash-1214")),
    )
    src = os.path.abspath(ap.parse_args().ckpt)
    OUT = tempfile.mkdtemp(prefix="stbl-test-vision-ds-")
    print(f"work: {OUT}", flush=True)
    CK = os.path.join(OUT, "DeepSeek-V4.1-Flash-1214")
    os.makedirs(os.path.join(CK, "encoding"))
    shutil.copy(os.path.join(src, "config.json"), CK)
    shutil.copy(os.path.join(src, "encoding", "encoding.py"), os.path.join(CK, "encoding", "encoding.py"))

    real_entry = model_registry.entry
    model_registry.entry = lambda t, ck=None, repo=None: dict(real_entry(t, ck, repo), images_checked=True)
    VMOD, REAL = setup(CK)
    VP = VMOD.VP
    say, caught, run = TV.say, TV.caught, TV.run
    A, B, C = TV.png(64, 48, 1), TV.png(64, 48, 2), TV.png(40, 90, 3)  # A and B have the same size
    img = lambda d: {"type": "image_url", "image_url": {"url": TV.url(d)}}  # noqa: E731

    def chat(e, msgs, sid=None, n=8, **extra):
        req = {"messages": msgs, "max_tokens": n, **extra}
        return e.chat(req, sid or f"t-{os.urandom(4).hex()}", None, False)

    with TS.special_tokens(DS_SPECIALS, (1, 1, 1)):
        # ---- render & order
        calls = [
            {"id": "c1", "function": {"name": "f", "arguments": "{}"}},
            {"id": "c2", "function": {"name": "g", "arguments": "{}"}},
        ]
        conv_unknown_first = [
            {"role": "user", "content": "call them"},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "unknown", "content": [img(B), {"type": "text", "text": "u"}]},
            {"role": "tool", "tool_call_id": "c1", "content": [img(C), {"type": "text", "text": "f's"}]},
        ]
        conv_user_between = [
            {"role": "user", "content": "call them"},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "c2", "content": [img(B), {"type": "text", "text": "g's"}]},
            {"role": "user", "content": [img(A), {"type": "text", "text": "mid"}]},
            {"role": "tool", "tool_call_id": "c1", "content": [img(C), {"type": "text", "text": "f's"}]},
        ]
        convs = [
            [{"role": "user", "content": [img(A), {"type": "text", "text": "what is this?"}]}],
            [{"role": "user", "content": [{"type": "image", "image": TV.url(A)}, {"type": "text", "text": "bare"}]}],
            [
                {"role": "system", "content": [{"type": "text", "text": "see"}, img(C)]},
                {"role": "user", "content": [{"type": "text", "text": "a"}, img(A), {"type": "image", "image": TV.url(B)}]},
                {"role": "assistant", "content": [{"type": "text", "text": "two"}, img(C)]},
                {"role": "user", "content": "and?"},
            ],
            [
                {"role": "user", "content": "call them"},
                {"role": "assistant", "content": "", "tool_calls": calls},
                {"role": "tool", "tool_call_id": "c2", "content": [img(B), {"type": "text", "text": "g's"}]},
                {"role": "tool", "tool_call_id": "c1", "content": [img(C), {"type": "text", "text": "f's"}]},
            ],
            conv_unknown_first,
            conv_user_between,
        ]
        e0 = make(CK)
        bad_render = []
        for i, cv in enumerate(convs):
            want_n = len(VMOD.sources(cv))
            for mode in ("chat", "thinking"):
                txt = e0.enc(cv, mode)
                got_n = txt.count("<｜deepseek_image｜>")
                if got_n != want_n:
                    bad_render.append((i, mode, got_n, want_n))
        say(f"render: {len(convs)} image conversations x 2 modes produce matching placeholders", not bad_render, bad_render)

        for media_type in ("video", "video_url", "audio", "audio_url"):
            r_enc = run(lambda mt=media_type: e0.enc([{"role": "user", "content": [{"type": mt, mt: "x"}]}], "chat"))
            r_src = run(lambda mt=media_type: VMOD.sources([{"role": "user", "content": [{"type": mt, mt: "x"}]}]))
            if not (isinstance(r_enc, ValueError) and isinstance(r_src, ValueError)):
                say(f"render: {media_type} refused (400)", False, (r_enc, r_src))
                break
        else:
            say("render: video/audio parts refused with ValueError in both chat.py and vision_serve.py", True, "4 types")

        got = VMOD.sources(convs[3])
        say("order: tool responses' images in their calls' order", got == [TV.url(C), TV.url(B)], [s[-12:] for s in got])
        flat = [
            VMOD.source_of(it)
            for m in convs[3]
            if isinstance(m.get("content"), list)
            for it in m["content"]
            if VMOD.is_image(it)
        ]
        caught("order counter-example: raw message order differs", flat != got, [s[-12:] for s in flat])

        got_unk = VMOD.sources(conv_unknown_first)
        say(
            "order: unknown tool_call_id first matches official encoder ([B, C])",
            got_unk == [TV.url(B), TV.url(C)],
            [s[-12:] for s in got_unk],
        )
        got_mid = VMOD.sources(conv_user_between)
        say(
            "order: user image between two tool results matches official encoder ([C, A, B])",
            got_mid == [TV.url(C), TV.url(A), TV.url(B)],
            [s[-12:] for s in got_mid],
        )

        # native tokenize_prompt check when checkpoint includes tokenizer.json
        tok_path = os.path.join(src, "tokenizer.json")
        if os.path.isfile(tok_path):
            CKN = os.path.join(OUT, "DeepSeek-V4.1-Flash-1214-native")
            os.makedirs(os.path.join(CKN, "encoding"))
            shutil.copy(os.path.join(src, "config.json"), CKN)
            shutil.copy(os.path.join(src, "encoding", "encoding.py"), os.path.join(CKN, "encoding", "encoding.py"))
            shutil.copy(tok_path, CKN)
            fmt_n = model_registry.Format(CKN)
            ids_raw = fmt_n.encode_ids(convs[3], "chat")
            vis_n = VMOD.Images(CKN, FakeLibD(TS.Model()), 1)
            imgs_n = vis_n.prepare(VMOD.sources(convs[3]))
            ids_exp = vis_n.expand(ids_raw, imgs_n)
            sp_n = vis_n.spans(ids_exp, imgs_n)
            say(
                "render: native tokenize_prompt produces exact image_token_id runs and spans",
                fmt_n.native_ids
                and ids_raw.count(TV.IMG_ID) == 2
                and len(sp_n) == 2
                and sp_n[0][1] == vis_n.tokens(imgs_n[0])
                and sp_n[1][1] == vis_n.tokens(imgs_n[1]),
                f"native={fmt_n.native_ids}, raw_pads={ids_raw.count(TV.IMG_ID)}, spans={[(s, n) for s, n, _, _ in sp_n]}",
            )

        # ---- one image + dedup + text-only
        e = make(CK)
        _, st_txt = chat(e, [{"role": "user", "content": "plain text"}])
        say(
            "text-only: no vision call and no images stat",
            e.fake.vcalls == 0 and e.vis is None and "images" not in st_txt,
            f"vcalls={e.fake.vcalls}, vis={e.vis}",
        )
        q = [{"role": "user", "content": [img(A), {"type": "text", "text": "describe"}]}]
        o_a, st = chat(e, q)
        prep_a = e.vis.prepare([TV.url(A)])[0]
        want_tok = VP.num_image_tokens(*prep_a.grid)
        say(
            "one image: placeholders expanded, encoded once, and injected via stbl_dsv_prefill",
            st["images"] == 1
            and e.fake.encodes == 1
            and e.fake.vl_prefills == 1
            and not e.fake.bad
            and want_tok == len(prep_a.prep.types),
            f"tokens={want_tok}, encodes={e.fake.encodes}, vl_prefills={e.fake.vl_prefills}, bad={e.fake.bad}",
        )
        o_a2, _ = chat(make(CK), q)
        o_b, _ = chat(make(CK), [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}])
        say(
            "one image: same request -> same output; another picture of the same size -> another",
            o_a == o_a2 and o_a != o_b,
            f"{o_a[:4]} vs {o_b[:4]}",
        )
        e_dup = make(CK)
        _, st_dup = chat(e_dup, [{"role": "user", "content": [img(A), img(A), {"type": "text", "text": "both"}]}])
        say(
            "one image: same picture twice in one request -> 2 images, 1 encode",
            st_dup["images"] == 2 and e_dup.fake.encodes == 1 and not e_dup.fake.bad,
            f"images={st_dup.get('images')}, encodes={e_dup.fake.encodes}",
        )

        # ---- HTTP endpoints: /v1/chat/completions, /v1/messages, /v1/responses + 400 checks
        e_http = make(CK)
        h = TS.Http(e_http)
        try:
            c1, b1 = h.post("/v1/chat/completions", {"messages": q, "max_tokens": 6})
            c2, b2 = h.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": [{"type": "image", "image": TV.url(A)}, {"type": "text", "text": "describe"}]}], "max_tokens": 6},
            )
            c3, b3 = h.post(
                "/v1/messages",
                {
                    "max_tokens": 6,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TV.url(A).split(",", 1)[1]}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                },
            )
            c4, b4 = h.post(
                "/v1/responses",
                {
                    "max_output_tokens": 6,
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": TV.url(A)},
                                {"type": "input_text", "text": "describe"},
                            ],
                        }
                    ],
                },
            )
            c_url, b_url = h.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}], "max_tokens": 4},
            )
            c_vid, _ = h.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": [{"type": "video", "video": "x"}]}], "max_tokens": 4},
            )
            c_gif, _ = h.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": [img(_animated_gif())]}], "max_tokens": 4},
            )
        finally:
            h.close()
        say(
            "endpoints: chat/completions (image_url & bare image), /v1/messages, /v1/responses return 200",
            (c1, c2, c3, c4) == (200, 200, 200, 200) and not e_http.fake.bad,
            f"codes={(c1, c2, c3, c4)}, bad={e_http.fake.bad}",
        )
        say(
            "endpoints: https URL, video, and animated GIF return 400",
            (c_url, c_vid, c_gif) == (400, 400, 400),
            f"codes={(c_url, c_vid, c_gif)}, url_msg={str(b_url)[:120]}",
        )

        # ---- chunked prefill & mid-image stop/resume (fixed 64-token pieces so the image always splits regardless of speed)
        long_prefix = "hello " * 120
        q_chunk = [{"role": "user", "content": [{"type": "text", "text": long_prefix}, img(A), {"type": "text", "text": "tail " * 120}]}]
        e_ref = make(CK)
        o_ref, _ = chat(e_ref, q_chunk, n=6)
        e_ch = make(CK)
        e_ch.chunk_s = 1.0
        e_ch.chunk_streams_only = False
        e_ch.pf_piece = lambda: 64
        o_ch, _ = e_ch.chat({"messages": q_chunk, "max_tokens": 6}, "chunked", None, False, alive=lambda: True)
        say(
            "chunked: fixed-size chunked prefill splitting across image span matches unchunked output",
            o_ch == o_ref and e_ch.fake.vl_prefills >= 3 and e_ch.fake.plain_prefills >= 2 and not e_ch.fake.bad,
            f"equal={o_ch == o_ref}, vl={e_ch.fake.vl_prefills}, plain={e_ch.fake.plain_prefills}, bad={e_ch.fake.bad}",
        )
        # stopped prefill mid-image, then resumed cleanly
        e_stop = make(CK)
        e_stop.chunk_s = 1.0
        e_stop.chunk_streams_only = False
        e_stop.pf_piece = lambda: 64
        ticks = [0]

        def alive_cut():
            ticks[0] += 1
            return ticks[0] <= 12  # ~768 tokens: stops squarely inside the 194-token image span (starts around 725)

        _, st_cut = e_stop.chat({"messages": q_chunk, "max_tokens": 6}, "stop-conv", None, False, alive=alive_cut)
        o_res, st_res = e_stop.chat({"messages": q_chunk, "max_tokens": 6}, "stop-conv", None, False, alive=lambda: True)
        say(
            "chunked: prefill stopped mid-image resumes cleanly on the next turn",
            st_cut.get("stopped") == "client left" and o_res == o_ref and not e_stop.fake.bad,
            f"cut={st_cut.get('prefill_stopped')}, how={st_res.get('how')}, equal={o_res == o_ref}, bad={e_stop.fake.bad}",
        )

        # ---- reuse
        e = make(CK)
        e.model.script = TS.FakeTok().encode("A grey square.") + [1]
        chat(e, q, sid="conv-1", n=30)
        e.model.script = None
        follow = q + [{"role": "assistant", "content": "A grey square."}, {"role": "user", "content": "more"}]
        enc0 = e.fake.encodes
        of, st_f = chat(e, follow, sid="conv-1")
        ref_f, _ = chat(make(CK), follow)
        say(
            "reuse: same picture resumes by tokens, answers as a fresh run without re-encoding",
            st_f["how"].startswith("resumed") and of == ref_f and e.fake.encodes == enc0 and not e.fake.bad,
            f"how={st_f['how']}, encodes_delta={e.fake.encodes - enc0}, equal={of == ref_f}",
        )
        ob, st_b = chat(e, [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}] + follow[1:], sid="conv-1")
        ref_b, _ = chat(make(CK), [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}] + follow[1:])
        say(
            "reuse: another picture of the same size does not reuse the first one's state",
            ob == ref_b and not e.fake.bad,
            f"how={st_b['how']}, equal={ob == ref_b}",
        )

        # ---- close
        e = make(CK)
        chat(e, q)
        serve.close_images(e)
        cleared = (len(e.vis.cache) == 0, len(e.vis.prepared) == 0, len(e.vis._pending) == 0)
        qb = [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}]
        o_after, _ = chat(e, qb)
        o_fresh, _ = chat(make(CK), qb)
        say(
            "close: serve.close_images clears caches/pending and later image requests answer as fresh",
            cleared == (True, True, True) and o_after == o_fresh and not e.fake.bad,
            f"cleared={cleared}, equal={o_after == o_fresh}",
        )

        # ---- gate & STBL_VISION=0
        env = serve.image_load_env(CK), serve.image_load_env(CK, 2)
        say("gate: load_env through serve.image_load_env is empty (no load-time reservation)", env == ({}, {}), env)
        model_registry.entry = lambda t, ck=None, repo=None: {
            k: v for k, v in real_entry(t, ck, repo).items() if k != "images_checked"
        }
        try:
            r_un = run(lambda: chat(make(CK), q))
        finally:
            model_registry.entry = lambda t, ck=None, repo=None: dict(real_entry(t, ck, repo), images_checked=True)
        say(
            "gate: without images_checked an image request is a 400 naming it",
            isinstance(r_un, ValueError) and "images_checked" in str(r_un),
            repr(r_un)[:160],
        )
        e_novis = make(CK, has_vision=False)
        r_novis = run(lambda: chat(e_novis, q))
        t_novis = run(lambda: chat(e_novis, [{"role": "user", "content": "plain text"}]))
        say(
            "gate: stbl_dsv_has_vision == 0 returns 400 for images while text answers",
            isinstance(r_novis, ValueError) and "STBL_VISION=0" in str(r_novis) and isinstance(t_novis, tuple),
            repr(r_novis)[:160],
        )

        # ---- tower memory gate (always enforced on first open, even with STBL_VISION=1; message fits serve & terminal)
        e = make(CK)
        chat(e, [{"role": "user", "content": "hello"}])
        opened0 = e.fake.vcalls
        keep_av = VMOD.VM.AVAILABLE
        w_b, enc_b = VMOD.tower_need_bytes(CK)
        need_tot = w_b + enc_b
        VMOD.VM.AVAILABLE = lambda: int(VMOD.VM.GUARD + 8192 * 4096 + need_tot - (128 << 20))
        try:
            r_short = run(lambda: chat(e, q))
            os.environ["STBL_VISION"] = "1"
            try:
                r_short_v1 = run(lambda: chat(make(CK), q))
            finally:
                del os.environ["STBL_VISION"]
        finally:
            VMOD.VM.AVAILABLE = keep_av
        say(
            "tower: not opened for text; short of tower_need_bytes -> 400 naming --reserve (not 'start the server')",
            opened0 == 0
            and isinstance(r_short, ValueError)
            and "opening the vision tower takes about" in str(r_short)
            and "--reserve" in str(r_short)
            and "start the server" not in str(r_short)
            and "STBL_VISION=1" not in str(r_short),
            repr(r_short)[:200],
        )
        say(
            "tower: STBL_VISION=1 still enforces the free-memory check",
            isinstance(r_short_v1, ValueError) and "--reserve" in str(r_short_v1),
            repr(r_short_v1)[:200],
        )
        keep_need = VMOD.tower_need_bytes
        VMOD.tower_need_bytes = lambda ck: (0, 0)  # counter-example: tower memory uncounted
        VMOD.VM.AVAILABLE = lambda: int(VMOD.VM.GUARD + 8192 * 4096 + (256 << 20))
        try:
            r_ce = run(lambda: chat(make(CK), q))
        finally:
            VMOD.tower_need_bytes, VMOD.VM.AVAILABLE = keep_need, keep_av
        caught("tower counter-example: tower bytes uncounted lets request pass", not isinstance(r_ce, Exception), repr(r_ce)[:100])

        # ---- size (vision_mem.NoRoom)
        chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
        big = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 9460, 9460, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b""))
            + chunk(b"IEND", b"")
        )
        r_chk = run(lambda: VP.check(big))
        say("size: no pixel bound before decoding (9460 x 9460 passes check)", r_chk == (9460, 9460), repr(r_chk)[:80])
        VMOD.VM.AVAILABLE = lambda: int(VMOD.VM.GUARD + 8192 * 4096 + (64 << 20))
        try:
            r_big = run(lambda: chat(make(CK), [{"role": "user", "content": [img(big)]}]))
        finally:
            VMOD.VM.AVAILABLE = keep_av
        say(
            "size: decode exceeding free memory returns 400 naming size and --reserve (vision_mem)",
            isinstance(r_big, ValueError)
            and "decoding and resizing this 9460 x 9460 image takes about" in str(r_big)
            and "--reserve" in str(r_big),
            repr(r_big)[:200],
        )

    # ---- real load & patches (bit-identical to prepare_image across EXIF & transparent palette on both backends)
    VP.load, VP.patches, VP.libs = REAL["load"], REAL["patches"], REAL["libs"]
    with TS.special_tokens(DS_SPECIALS, (1, 1, 1)):
        TV.VMOD = VMOD
        pic = TV.png(20, 20, 9)
        back = TV.blocked(("PIL", "PIL.Image", "PIL.ImageOps"))
        try:
            r_nopil = run(lambda: chat(make(CK), [{"role": "user", "content": [img(pic), {"type": "text", "text": "x"}]}]))
            t_nopil = run(lambda: chat(make(CK), [{"role": "user", "content": "plain text"}]))
        finally:
            back()
    say(
        "libs: Pillow missing -> 400 naming Pillow and ds-images install command; text answers",
        isinstance(r_nopil, ValueError)
        and str(r_nopil).startswith("images need Pillow")
        and "-m pip install -e '.[ds-images]'" in str(r_nopil)
        and isinstance(t_nopil, tuple),
        repr(r_nopil)[:200],
    )
    try:
        PILImage, _, _ = VP.libs()
        have_pil = True
    except Exception as x:  # noqa: BLE001
        have_pil, why_pil = False, x
    if have_pil:
        cfg = VMOD.image_config(CK)
        rows = []
        for d in (A, C, TV.png(1000, 30, 4), TV.png(5, 5, 5)):
            im = VP.load(TV.url(d))
            prep = VP.patches(im, cfg)
            want_n = VP.num_image_tokens(prep.n_llm_h, prep.n_llm_w)
            rows.append(
                prep.patches.shape == (prep.n_vit_h * prep.n_vit_w, 3 * cfg.patch_size * cfg.patch_size)
                and prep.patches.dtype == np.float32
                and prep.types.dtype == np.int32
                and len(prep.types) == want_n
                and want_n <= cfg.max_n_token
            )
        say("real: patches shape/dtype and token layout of 4 images", all(rows), rows)

        # EXIF-rotated JPEG/PNG and transparent palette PNG/GIF must match prepare_image() bit-for-bit on both backends
        special_imgs = [
            ("exif_jpeg", *_make_exif_jpeg(PILImage)),
            ("exif_png", *_make_exif_png(PILImage)),
            ("palette_png", *_make_transparent_palette(PILImage, "PNG")),
            ("palette_gif", *_make_transparent_palette(PILImage, "GIF")),
        ]
        mismatches = []
        old_backend = os.environ.get("STBL_IMAGE_BACKEND")
        try:
            for bname in ("torchvision", "pil"):
                os.environ["STBL_IMAGE_BACKEND"] = bname
                VP._LIBS = None
                for label, raw_bytes, mime in special_imgs:
                    url = f"data:{mime};base64," + base64.b64encode(raw_bytes).decode("ascii")
                    ref = VP.prepare_image({"url": url}, cfg)
                    got_p = VP.patches(VP.load(url), cfg)
                    if not (np.array_equal(ref.patches, got_p.patches) and np.array_equal(ref.types, got_p.types)):
                        mismatches.append((bname, label, ref.patches.shape, got_p.patches.shape))
        finally:
            if old_backend is None:
                os.environ.pop("STBL_IMAGE_BACKEND", None)
            else:
                os.environ["STBL_IMAGE_BACKEND"] = old_backend
            VP._LIBS = None
        say(
            "real: EXIF-rotated JPEG/PNG and transparent palette PNG/GIF match prepare_image() bit-for-bit on both backends",
            not mismatches,
            mismatches,
        )
        # Counter-example: vision_decode.load_rgb transposes EXIF JPEG and differs from prepare_image()
        ex_raw, ex_mime = special_imgs[0][1], special_imgs[0][2]
        ex_url = f"data:{ex_mime};base64," + base64.b64encode(ex_raw).decode("ascii")
        ex_ref = VP.prepare_image({"url": ex_url}, cfg)
        ex_vd = VP.patches(VP._VD.load_rgb(ex_raw, VP.libs), cfg)
        caught(
            "real counter-example: vision_decode.load_rgb differs from prepare_image() on EXIF JPEG",
            not np.array_equal(ex_ref.patches, ex_vd.patches),
            f"ref {ex_ref.patches.shape} vs vd {ex_vd.patches.shape}",
        )
    else:
        print(f"skip real: {type(why_pil).__name__}: {why_pil}", flush=True)

    # ---- terminal (chat_cli.Pictures + cli.py 2.5 GiB reserve on image runs)
    import chat_cli
    import cli

    pics = chat_cli.Pictures(CK)
    path = os.path.join(OUT, "c.png")
    with open(path, "wb") as f:
        f.write(C)
    part, line = pics.take(path)
    w, h, rw, rh, n = VP.picture(C, pics.cfg)
    say(
        "terminal: Pictures takes image with vision_pre.picture's resized dimensions and token count",
        pics.why is None
        and f"resized to {rw} x {rh}: {n} image tokens" in line
        and part["image_url"]["url"] == TV.url(C),
        line,
    )
    r_msg = run(lambda: pics.message(f"look {path}"))
    say(
        "terminal: image path typed goes as an image_url part, not plain text",
        isinstance(r_msg, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in r_msg),
        repr(r_msg)[:160],
    )
    r_dec = run(lambda: pics.decode([part], [path]))
    say("terminal: --image decode validates via vision_pre.load(url, cfg.max_px)", r_dec is None, repr(r_dec)[:120])

    # Verify stblarge run -p "IMAGE PROMPT" sets STBL_CACHE_RESERVE_GIB=2.5 (same as run.py --image)
    seen_reserves = {}
    cur_reserve = [None]
    orig_engine = serve.Engine
    orig_resolve = cli.resolve
    orig_ensure_copies = cli.ensure_copies
    import image_deps as _ID
    orig_id_ensure = _ID.ensure
    import run as _RUN
    orig_run_check_lib = _RUN.check_lib
    orig_use_model = _RUN.use_model

    orig_prompt_of = chat_cli.prompt_of

    class _StopAfterReserve(Exception):
        pass

    def _capture_engine(a):
        cur_reserve[0] = os.environ.get("STBL_CACHE_RESERVE_GIB")
        raise _StopAfterReserve()

    try:
        cli.resolve = lambda model, rev=None: (CK, None)
        cli.ensure_copies = lambda *a, **kw: None
        _ID.ensure = lambda ck, say_fn: True
        _RUN.check_lib = lambda lib=None: None
        _RUN.use_model = lambda p: p
        serve.Engine = _capture_engine
        for tag, argv, forced_prompt in (
            ("one_shot_img", [CK, "-p", f"{path} describe"], None),
            ("one_shot_txt", [CK, "-p", "plain text"], None),
            ("flag_img", [CK, "--image", path], "interactive"),
            ("chat_txt", [CK], "interactive"),
        ):
            saved = os.environ.pop("STBL_CACHE_RESERVE_GIB", None)
            cur_reserve[0] = None
            chat_cli.prompt_of = (lambda a: None) if forced_prompt == "interactive" else orig_prompt_of
            try:
                cli.chat(argv)
            except _StopAfterReserve:
                pass
            finally:
                chat_cli.prompt_of = orig_prompt_of
                if saved is not None:
                    os.environ["STBL_CACHE_RESERVE_GIB"] = saved
                else:
                    os.environ.pop("STBL_CACHE_RESERVE_GIB", None)
            seen_reserves[tag] = cur_reserve[0]
    finally:
        chat_cli.prompt_of = orig_prompt_of
        serve.Engine = orig_engine
        cli.resolve = orig_resolve
        cli.ensure_copies = orig_ensure_copies
        _ID.ensure = orig_id_ensure
        _RUN.check_lib = orig_run_check_lib
        _RUN.use_model = orig_use_model
    say(
        "terminal: stblarge run sets STBL_CACHE_RESERVE_GIB=2.5 when images are given (-p or --image), 2 for text chat, unset for text -p",
        seen_reserves.get("one_shot_img") == "2.5"
        and seen_reserves.get("flag_img") == "2.5"
        and seen_reserves.get("chat_txt") == "2"
        and seen_reserves.get("one_shot_txt") is None,
        seen_reserves,
    )

    keep_ic = VMOD.image_config
    del VMOD.image_config  # counter-example: vision module without image_config
    try:
        r_noic = run(lambda: chat_cli.Pictures(CK).message(f"look {path}"))
    finally:
        VMOD.image_config = keep_ic
    caught("terminal counter-example: no image_config sends path as text", isinstance(r_noic, str), repr(r_noic)[:120])

    model_registry.entry = real_entry
    print(f"{TV.RES['fail']} failed, {TV.RES['uncaught']} not caught", flush=True)
    return 1 if TV.RES["fail"] or TV.RES["uncaught"] else 0


if __name__ == "__main__":
    sys.exit(main())
