#!/usr/bin/env python3
"""Fail when kernels.metal is not the kernel source that F11Policy qualifies.

F11Policy::selected() binds the selected F11 kernels only when the dispatcher reports the
SHA-256 of the kernel source the selection was measured on. For any other source it binds
scalar and reports nothing, so an edit to kernels.metal without a new pin costs the
selection silently. This check makes that state a test failure.
"""

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()

    pins = re.findall(r'kernel_sha256\s*==\s*"([0-9a-f]{64})"', args.policy.read_text())
    if len(pins) != 1:
        sys.exit(f"kernel pin: FAIL ({args.policy} holds {len(pins)} pinned kernel hashes, expected 1)")

    source = args.kernels.read_bytes()
    if os.name == "nt":
        # A Windows checkout may hold CRLF. The dispatcher only ever reads the committed LF bytes.
        source = source.replace(b"\r\n", b"\n")
    actual = hashlib.sha256(source).hexdigest()
    if actual != pins[0]:
        sys.exit(
            f"kernel pin: FAIL\n"
            f"  {args.kernels} hashes to {actual}\n"
            f"  {args.policy} qualifies  {pins[0]}\n"
            "  F11Policy::selected() binds scalar for this kernel source. Either restore the file,\n"
            "  or rerun the kernel selection on it and pin the new hash where the old one is named."
        )
    print(f"kernel pin: PASS ({actual})")


if __name__ == "__main__":
    main()
