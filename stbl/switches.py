"""The environment switches by the names users set. The engine library reads some of them under an earlier name (a program that
calls stbl_open itself sets that one); the commands call apply() at their start, so that either name works:
  STBL_DRAFT   the draft head: 0 off, 1 on (the library: STBL_DSPARK)
  STBL_VISION  images: 1 keeps the vision tower's memory aside at the load, 0 takes no images (model_registry.images_refused).
               DeepSeek-V4.1 reads it as it is; Hy4-flash and GLM-5.3-Flash read VISION_1; on the other models that take images
               the load leaves the tower's room itself (vision_mem.load_env); nothing on a model without a vision tower
  STBL_CONVERT the converted copies beside the checkpoint: 0, the engine reads the checkpoint's own weights and none are made;
               1, as without it: those that are there are read, and run and serve make the missing ones. The library has a switch
               for each format (COPIES), which 0 turns off; each still works on its own (0, or the directory of a copy elsewhere)
Both names set and not the same: the one above counts, with a line."""
import os
import sys

NAMES = {"STBL_DRAFT": "STBL_DSPARK"}
USERS = (*NAMES, "STBL_CONVERT")  # what the library does not read
COPIES = ("STBL_ENT", "STBL_F12", "STBL_F11", "STBL_F12_RES", "STBL_F11_RES")
VISION_1 = ("STBL_HY_IMAGES", "STBL_GLM_IMAGES")


def _set(env, name, old, value):
    if env.get(old) and env[old] != value:
        print(f"stbl: {name}={env[name]} is set: {old}={env[old]} does not count", file=sys.stderr, flush=True)
    env[old] = value


def apply(env=None):
    """The library's names set from the users' (those set and not empty); the same again changes nothing."""
    env = os.environ if env is None else env
    for name, old in NAMES.items():
        if env.get(name):
            _set(env, name, old, env[name])
    if env.get("STBL_VISION") in ("0", "1"):  # (another value: DeepSeek-V4.1's own, "auto")
        for old in VISION_1:
            _set(env, "STBL_VISION", old, env["STBL_VISION"])
    if env.get("STBL_CONVERT"):
        for old in COPIES:
            if env["STBL_CONVERT"] == "0":
                _set(env, "STBL_CONVERT", old, "0")
            elif env.get(old) == "0":
                _set(env, "STBL_CONVERT", old, "")


def told(text):
    """An error of the engine library, its switches by the names users set."""
    for name, old in NAMES.items():
        text = text.replace(old, name)
    for old in VISION_1:
        text = text.replace(old, "STBL_VISION")
    return text + (": set STBL_DRAFT=0 to run it without one" if text.endswith("has no draft head") else "")
