"""Compare the decode inventory with local safetensors headers, without reading tensor data."""
import argparse
import json
from pathlib import Path


def check_config(expected, actual, prefix=""):
    for key, value in expected.items():
        if isinstance(value, dict):
            check_config(value, actual[key], prefix + key + ".")
        elif actual[key] != value:
            raise ValueError(f"unexpected config value for {prefix}{key}")


def check_inventory(inventory, headers):
    rows = [line.split() for line in inventory.read_text().splitlines()]
    wanted = {name: (dtype, list(map(int, shape))) for name, dtype, *shape in rows}
    actual = {name: (h["dtype"], h["shape"]) for name, h in headers.items()
              if name.startswith("model.language_model.") or name == "lm_head.weight"}
    if len(wanted) != len(rows) or len(rows) != 1102:
        raise ValueError("incomplete or duplicate decode inventory")
    for name in sorted(wanted.keys() | actual.keys()):
        if wanted.get(name) != actual.get(name):
            raise ValueError(f"{name}: expected {wanted.get(name)}, got {actual.get(name)}")
    print(f"PASS {len(wanted)} decode tensors among {len(headers)} indexed tensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inventory", type=Path)
    args = parser.parse_args()
    root = args.checkpoint
    fixture = Path(__file__).parent / "fixture" / "config.json"
    check_config(json.loads(fixture.read_text()), json.loads((root / "config.json").read_text()))
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}
    for name in sorted(set(index.values())):
        with (root / name).open("rb") as shard:
            size = int.from_bytes(shard.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError(f"invalid header length in {name}")
            header = json.loads(shard.read(size))
        header.pop("__metadata__", None)
        if set(header) != {key for key, file in index.items() if file == name}:
            raise ValueError(f"shard index mismatch in {name}")
        headers.update(header)
    check_inventory(args.inventory, headers)


if __name__ == "__main__":
    main()
