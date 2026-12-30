"""The environment switches by the names users set. The engine library reads some of them under an earlier name (a program that
calls stbl_open itself sets that one); the commands call apply() at their start, so that either name works:
  STBL_DRAFT   the draft head: 0 off, 1 on (the library: STBL_DSPARK)
Both names set and not the same: the one above counts, with a line."""
import os
import sys

NAMES = {"STBL_DRAFT": "STBL_DSPARK"}
USERS = tuple(NAMES)  # what the library does not read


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


def told(text):
    """An error of the engine library, its switches by the names users set."""
    for name, old in NAMES.items():
        text = text.replace(old, name)
    return text + (": set STBL_DRAFT=0 to run it without one" if text.endswith("has no draft head") else "")
