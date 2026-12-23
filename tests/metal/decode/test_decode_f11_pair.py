"""Check which kernels the decode tool runs for repeated experts, with and without --pair scalar.

  test_decode_f11_pair.py DECODE KERNELS DENSE QWEN4 --ckpt DIR --ids FILE [decode options]

IDS needs at least eight token IDs whose routes repeat an expert within one layer.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from forward_profile import F11_OPTION


def require(ok, message):
    if not ok:
        raise SystemExit(f"FAIL {message}")


def decode(command, raw, option, *pair):
    """Profile one forward of eight positions with the option set, or unset when it is None."""
    env = {k: v for k, v in os.environ.items() if k != F11_OPTION}
    if option is not None:
        env[F11_OPTION] = option
    return subprocess.run([*command, "--mode", "time", "--forward", "8", "--tokens", "8", "--forward-profile", raw, *pair],
                          env=env, text=True, capture_output=True)


def profile(command, raw, option, *pair):
    result = decode(command, raw, option, *pair)
    require(result.returncode == 0, f"{raw.name}: decode exited {result.returncode}: {result.stderr[-800:]}")
    header, block, _ = map(json.loads, raw.read_text(encoding="utf-8").splitlines())
    return header, block


def main():
    command = sys.argv[1:]
    require(len(command) >= 4, __doc__)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        header, scalar = profile(command, tmp / "scalar.jsonl", None, "--pair", "scalar")
        require(header["pair"] == "scalar" and header["f11_columns"] == "", "--pair scalar loaded the grouped kernels")

        refused = decode(command, tmp / "refused.jsonl", "1", "--pair", "scalar")
        require(refused.returncode == 1 and F11_OPTION in refused.stderr and not (tmp / "refused.jsonl").exists(),
                f"{F11_OPTION}=1 with --pair scalar exited {refused.returncode}: {refused.stderr[-800:]}")

        # Without an explicit pair, the option still groups on any device and the default may.
        header, grouped = profile(command, tmp / "grouped.jsonl", "1")
        library = header["f11_columns"]
        require(library, f"{F11_OPTION}=1 did not load the grouped kernels")
        header, _ = profile(command, tmp / "default.jsonl", None)
        require(header["f11_columns"] in ("", library), "the default loaded another library")
        default = "grouped" if header["f11_columns"] else "ungrouped"

        # The labels alone would not show a shared dispatch. Each further use of an expert costs
        # the control one gate/up and one down projection that the grouped run saves.
        def routed(block):
            return sum(layer["routed"]["dispatches"] for layer in block["layers"])

        repeats = sum(layer["pairs"] - layer["unique"] for layer in scalar["layers"])
        require(repeats > 0, "no expert repeated in these IDs, cannot tell the two apart")
        require(routed(scalar) - routed(grouped) == 2 * repeats,
                f"{repeats} repeated uses, {routed(scalar)} scalar and {routed(grouped)} grouped dispatches")
        require(scalar["rows"] == grouped["rows"], "predictions or logits differ")
        print(f"PASS decode --pair scalar: {routed(scalar)} routed dispatches, {routed(grouped)} grouped, "
              f"{repeats} repeated uses, {default} by default on {header['device']}")


if __name__ == "__main__":
    main()
