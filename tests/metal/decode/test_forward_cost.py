"""Synthetic checks of the draft inventory and round prices. No checkpoint required."""
import math
from pathlib import Path
import sys

from check_headers import check_inventory
from forward_cost import estimate

inventory = Path(sys.argv[1])
headers = {name: dict(dtype=dtype, shape=list(map(int, dims)))
           for name, dtype, *dims in (line.split() for line in inventory.read_text().splitlines())}
check_inventory(inventory, headers, mtp=True)
assert sum(2 * math.prod(h["shape"]) for name, h in headers.items() if ".experts." not in name) == 106636800
assert headers["mtp.layers.0.mlp.experts.gate_up_proj"]["shape"] == [256, 1024, 2048]
headers["mtp.fc_hidden.weight"]["shape"][0] -= 1
try:
    check_inventory(inventory, headers, mtp=True)
except ValueError as exc:
    assert "fc_hidden" in str(exc)
else:
    raise AssertionError("a different hidden projection passed")

run = dict(width=3, windows=2, pairs=12, misses=4)
prices = dict(step=10, fixed=1, dense=[1, 2, 3], head=[2] * 3, pair=0.5, miss=2, draft=1)
assert estimate(run, prices, [0.5, 0.25]) == dict(forward_ms=13, round_ms=15, tokens=1.625,
                                                ms_per_token=15 / 1.625, break_even_tokens=1.5)
assert estimate(run, prices, [0, 1])["tokens"] == 1
assert estimate(run, prices, [1, 1])["tokens"] == 3
short = estimate(run, prices, [1, 1], tail=1)
assert short["tokens"] == 2 and short["forward_ms"] == 12 and short["round_ms"] == 13
assert estimate(dict(run, width=1), prices, [])["round_ms"] == 11
print("PASS MTP inventory and forward prices")
