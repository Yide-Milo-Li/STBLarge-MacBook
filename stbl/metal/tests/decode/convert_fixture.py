"""Converts a small checkpoint that `decode --write-fixture` wrote into its F11 stores beside it
(DIR.f11 and DIR.f11res), with the repository's converters as the weight tests run them.

Usage: convert_fixture.py TOOLS_DIR CKPT_DIR   (TOOLS_DIR holds f12conv and f12resconv)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weights"))
import fixture  # noqa: E402


def main():
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    tools, ckpt = map(Path, sys.argv[1:])
    for result in fixture.run_converters(tools, ckpt, threads=4):
        if result.returncode:
            print(f"{Path(result.args[0]).name} failed: {(result.stderr or result.stdout).strip()[-2000:]}", file=sys.stderr)
            return 1
    print(f"converted {ckpt.name} into {ckpt.name}.f11 and {ckpt.name}.f11res")
    return 0


if __name__ == "__main__":
    sys.exit(main())
