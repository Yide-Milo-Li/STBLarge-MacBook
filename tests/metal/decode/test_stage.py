"""Exercise both staging paths against the small, converted WeightStore fixture."""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weights"))
import fixture


def main():
    binary, kernels, probe, tools = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as temp:
        ckpt = Path(temp) / "ckpt"
        fixture.build_fixture(ckpt, suite="small")
        # A single NaN in the last odd word catches both incomplete scans and infinity-only checks.
        headers = fixture.parse_safetensors_headers(ckpt)
        for name in ("mtp.fc.weight", "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
                     "model.language_model.embed_tokens.weight"):
            shard, _, _, offset, size = headers[name]
            with (ckpt / shard).open("r+b") as f:
                f.seek(offset)
                f.write(b"\x80\x3f" * (size // 2))
                if name.endswith("embed_tokens.weight"):
                    f.seek(offset + size - 2)
                    f.write(b"\xc1\x7f")
        for result in fixture.run_converters(tools, ckpt):
            if result.returncode:
                raise RuntimeError(result.stderr)
        subprocess.run([binary, kernels, probe, "--fixture", ckpt], check=True)


if __name__ == "__main__":
    main()
