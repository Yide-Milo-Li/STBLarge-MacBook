#!/usr/bin/env python3
"""Fail when a shader is not the source that the code measured on it names by hash.

Some paths run only when the dispatcher reports the SHA-256 of the shader they were measured
on. F11Policy::selected() binds the selected F11 kernels that way, and the decoder, the QSA
layers and the dense projections choose faster forms. For any other source they fall back and
report nothing, so an edit to a shader without a new pin costs them silently. So does a new pin
in one file while another still names the old source. This check makes both a test failure.
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
COMPUTE = ROOT / "stbl/metal/compute"
MODEL = ROOT / "stbl/models/qwen4_moe/metal"
PIN = re.compile(r'"([0-9a-f]{64})"')


def lf_sha256(path):
    # A Windows checkout may hold CRLF. The dispatcher only ever reads the committed LF bytes.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()

    shaders = {
        args.policy.resolve(): args.kernels,
        MODEL / "decoder.cpp": args.kernels,
        MODEL / "qsa.cpp": MODEL / "kernels_qwen4.metal",
        COMPUTE / "dense.h": COMPUTE / "kernels_dense.metal",
    }
    failures = []
    for source, shader in shaders.items():
        pins = PIN.findall(source.read_text(encoding="utf-8"))
        if len(pins) != 1:
            failures.append(f"{source.name} holds {len(pins)} pinned hashes, expected 1")
        elif pins[0] != lf_sha256(shader):
            failures.append(f"{source.name} pins {pins[0]}\n    but {shader.name} hashes to {lf_sha256(shader)}")

    # A pin this list does not know would go unchecked. The hashes in the tests and benchmarks choose no kernel.
    for path in sorted(p for d in (ROOT / "stbl/metal", MODEL) for p in d.rglob("*")):
        if path.is_relative_to(ROOT / "stbl/metal/tests") or path.is_relative_to(ROOT / "stbl/metal/bench"):
            continue
        if path.suffix in (".h", ".cpp", ".mm") and path not in shaders and PIN.search(path.read_text(encoding="utf-8")):
            failures.append(f"{path.name} pins a hash that this check does not know: add it to the list in {Path(__file__).name}")

    if failures:
        sys.exit(
            "kernel pin: FAIL\n  " + "\n  ".join(failures) + "\n"
            "  Code behind a stale pin falls back without a message. Either restore the shader, or repeat\n"
            "  the measurement behind every pin of it and name the new hash in each file."
        )
    print(f"kernel pin: PASS ({lf_sha256(args.kernels)}, {len(shaders)} pins)")


if __name__ == "__main__":
    main()
