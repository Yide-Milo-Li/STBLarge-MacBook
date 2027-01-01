"""Qwen4-35B-A3B's images in serve.py: Qwen4Exp's (models/qwen4_exp/vision_serve.py: the same vision tower, processor settings,
placeholder runs and engine calls; the model runs the qwen4_exp recipe), with the image parts and their order as this model's
official encoder renders them (encoding_qwen4.py beside this file, _render_content and normalize_messages): one image per part of
type "image" or "image_url" in any message's content list (a system message's too), the messages in normalize_messages' order (a
run of tool results put in the order of the assistant's tool calls). Video and audio parts, which the encoder renders as
placeholders without features, are refused."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stbl_models_qwen4_moe_vision_base", os.path.join(HERE, "..", "qwen4_exp", "vision_serve.py"))
_BASE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_BASE)
VP, Image, missing, source_of, image_config = _BASE.VP, _BASE.Image, _BASE.missing, _BASE.source_of, _BASE.image_config
load_env = _BASE.load_env
SYSTEM_IMAGES = True  # the encoder renders an image in a system message (serve.anthropic_images)
IMAGE_TYPES, OTHER_MEDIA = ("image", "image_url"), ("video", "video_url", "audio", "audio_url")


class Images(_BASE.Images):
    def __init__(self, ckpt, lib, m, *args, **kwargs):
        if not hasattr(lib, "stbl_qv_open"):
            raise ValueError("images: this engine library has no stbl_qv_open and takes text only")
        super().__init__(ckpt, lib, m, *args, **kwargs)


def _encoder():
    """encoding_qwen4.Qwen4ChatEncoder without a tokenizer (normalize_messages needs none); the module chat.py loads"""
    name = "stbl_models_qwen4_moe_encoding"
    if name not in sys.modules:
        s = importlib.util.spec_from_file_location(name, os.path.join(HERE, "encoding_qwen4.py"))
        m = importlib.util.module_from_spec(s)
        sys.modules[name] = m  # its dataclass reads its own module's namespace (postponed annotations)
        s.loader.exec_module(m)
    return sys.modules[name].Qwen4ChatEncoder(None)


def is_image(item):
    """the encoder's test (_render_content): a part of type image or image_url"""
    return isinstance(item, dict) and item.get("type") in IMAGE_TYPES


def sources(msgs):
    """the request's image sources in the encoder's order: msgs as chat.py hands them to it (serve.py's tools carrier left out,
    the tools key dropped), then normalize_messages; a video or audio part is a ValueError (a 400)"""
    ms = [{k: v for k, v in m.items() if k != "tools"} for m in msgs
          if isinstance(m, dict) and not (m.get("role") == "system" and m.get("tools_only"))]
    try:
        ms = _encoder().normalize_messages(ms)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"messages: a value the chat format cannot read ({type(e).__name__}: {e})") from None
    out = []
    for m in ms:
        c = m.get("content")
        for it in c if isinstance(c, (list, tuple)) else ():
            t = it.get("type") if isinstance(it, dict) else None
            if t in OTHER_MEDIA:
                raise ValueError(f"{t} parts: the server takes text and images on this model")
            if t in IMAGE_TYPES:
                out.append(source_of(it))
    return out
