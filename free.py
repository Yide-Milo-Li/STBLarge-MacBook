"""Drops cached pages of the checkpoint and its stores, then prints the free memory in GiB. Runs in the suite folder, CKPT is set."""
import os
import sys
import types

sys.path.insert(0, os.getcwd())
sys.modules["matrix5"] = types.SimpleNamespace(CKPT=os.environ["CKPT"])  # the real one checks a lock file that macOS has removed
import native10 as n  # noqa: E402

n.evict()
print("FREE GiB", round(n.free_gib(), 2), flush=True)
