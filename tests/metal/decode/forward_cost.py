"""Price a decode round from cache_sim forwards and measured or assumed times in ms."""
import argparse
import json
import math
from pathlib import Path


def expected_tokens(width, acceptance, windows=1, tail=0):
    """One guaranteed token plus the probability of reaching each accepted depth."""
    if not 1 <= width <= 8 or not windows or not 0 <= tail < width or len(acceptance) < width - 1:
        raise ValueError("bad window count, width or acceptance curve")
    saved = reach = 1.0
    for depth, p in enumerate(acceptance[:width - 1], 1):
        if not 0 <= p <= 1:
            raise ValueError("acceptance must be in [0,1]")
        reach *= p
        saved += reach * (1 - int(0 < tail <= depth) / windows)
    return saved


def estimate(run, prices, acceptance, tail=0):
    # A rejected suffix still reads its experts.
    width, windows = run["width"], run["windows"]
    saved = expected_tokens(width, acceptance, windows, tail)

    def average(times):
        full = times[width - 1]
        return full if not tail else (full * (windows - 1) + times[tail - 1]) / windows

    parts = [prices["fixed"], average(prices["dense"]), average(prices["head"]),
             prices["pair"] * run["pairs"] / windows, prices["miss"] * run["misses"] / windows]
    draft = average(range(8)) * prices["draft"]
    if not all(math.isfinite(x) and x >= 0 for x in [*parts, draft, prices["step"]]) or not prices["step"]:
        raise ValueError("expected nonnegative finite times and a positive step time")
    total = sum(parts) + draft
    return dict(forward_ms=sum(parts), round_ms=total, tokens=saved, ms_per_token=total / saved,
                break_even_tokens=total / prices["step"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulation", type=Path)
    parser.add_argument("prices", type=Path, help="JSON times in ms, dense and head indexed by width minus one")
    args = parser.parse_args()
    sim = json.loads(args.simulation.read_text())
    prices = json.loads(args.prices.read_text())
    rows = []
    for run in sim["runs"]:
        tail = sim["decode"] % run["width"]
        layers = run["windows"] * sim["layers"]
        for p in (0.3, 0.6, 0.9):
            rows.append(dict(capacity=run["capacity"], width=run["width"], acceptance=p,
                             unique_per_layer=run["unique"] / layers, pairs_per_layer=run["pairs"] / layers,
                             **estimate(run, prices, [p] * 7, tail)))
    print(json.dumps(dict(synthetic=sim["synthetic"], prices=prices, scenarios=rows), indent=2))


if __name__ == "__main__":
    main()
