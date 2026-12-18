"""Force a second-layer routing error without changing the checked-in shader."""

import subprocess
import sys
import tempfile
from pathlib import Path


def main(binary, shader):
    source = shader.read_text()
    assignment = "out->weights[lane] = precise::divide(my_s, rsum + 1e-20f);"
    if source.count(assignment) != 1:
        raise ValueError("could not identify the route weight store")
    # Nine activation vectors, two scratch regions and one prior route result.
    offset = 9 * 4096 + 2 * 69136 + 112
    fault = f"if (p.out_offset_bytes == {offset}ul && lane == 0u) out->weights[lane] = 0.0f;"
    with tempfile.TemporaryDirectory() as directory:
        mutated = Path(directory) / "route_fault.metal"
        mutated.write_text(
            source.replace(assignment, assignment + "\n            " + fault)
        )
        result = subprocess.run(
            [str(binary.resolve()), "--kernels", str(mutated), "--seed", "1"],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
    # Each speculative group ends at a different layer. The C++ test checks
    # every output against BF16, including the unaffected prefix.
    observed = {s for s in result.stdout.splitlines() if s.startswith("chain replay:")}
    expected = {
        f"chain replay: step={step} layers={max(1, step - 1)}" for step in range(1, 5)
    }
    if observed != expected:
        raise ValueError(f"unexpected replay coverage: {observed}")
    print("PASS: injected route mismatch repaired for all four submission sizes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
