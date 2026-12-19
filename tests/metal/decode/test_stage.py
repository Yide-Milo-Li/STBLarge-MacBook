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
        # The codec fixture deliberately contains NaNs. Keep those in the
        # embedding for a refusal test and give the raw control finite values.
        headers = fixture.parse_safetensors_headers(ckpt)
        for name in ("mtp.fc.weight", "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"):
            shard, _, _, offset, size = headers[name]
            with (ckpt / shard).open("r+b") as f:
                f.seek(offset)
                f.write(b"\x80\x3f" * (size // 2))
        for result in fixture.run_converters(tools, ckpt):
            if result.returncode:
                raise RuntimeError(result.stderr)
        subprocess.run([binary, kernels, probe, "--fixture", ckpt], check=True)


if __name__ == "__main__":
    main()
