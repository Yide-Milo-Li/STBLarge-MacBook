"""What an elastic expert cache does when memory runs out. These runs put the Mac under memory pressure on purpose. The user approved on
2027-01-02: growth without a floor until macOS compresses, and a second program that takes 8 GiB. Nothing larger than that.

elastic_pressure.py SRC OUT [ARM...]   default: B E0 BH EH EC EF, about 15 minutes, all with 4,096 tokens of code
  B, E0    the default slots, and elastic without the floor and with a ceiling of 7,000 slots: grows until macOS compresses, then gives half back
  BH, EH   the default slots, and elastic up to 5,120, while hog.py takes 8 GiB within 4 s, 15 s into the decode, and holds them for 20 s
  EC, EF   elastic with a file cache that fills the free memory, and the same with STBL_METAL_ELASTIC_FILES=1. Before the run the
           checkpoint is read into the file cache until the default slots would leave 1.2 GiB. The need of the slots comes from the run of B.
Only for a Mac that nobody uses. Runs in the suite folder with CKPT set, right after elastic_try.py and on its build.

It protects the Mac: hog.py ends by itself and with its parent, every run ends after 300 s, and the whole series stops, all processes
killed, at the first page swapped out, at critical memory pressure, and if one run gets more than 2 GiB compressed.
SEC is a line for every second: seconds since the start of the decode, slots, GiB free, in cached files and in the compressor, and pages
compressed, paged out and swapped out since the run began. GAVE BACK says how long it took until slots went.
"""
import os
import subprocess as sp
import sys
import time
from pathlib import Path

import elastic_try as t

E = {"STBL_METAL_ELASTIC_SLOTS": "1"}
ARMS = {  # environment, tokens
    "B": ({}, 2048), "E0": ({**E, "STBL_METAL_ELASTIC_FREE_GIB": "0", "STBL_METAL_ELASTIC_MAX": "7000"}, 2048),
    "BH": ({}, 3072), "EH": (E, 3072), "EC": (E, 1024), "EF": ({**E, "STBL_METAL_ELASTIC_FILES": "1"}, 1024)}
HOG, HOG_AFTER = ("8", "4", "20"), float(os.environ.get("HOG_AFTER", 15))
MOST_COMPRESSED, NOISE = 2 * t.GIB, 64  # bytes, pages a second that the engine's policy ignores as well
LEAST_FREE = float(os.environ.get("LEAST_FREE", 26))  # GiB before a run. The default slots alone need about 22


class Watch:
    """Prints the samples of a run, starts the second program and stops everything if the Mac suffers."""

    def __init__(self, name, hog):
        self.name, self.hog, self.decode, self.process, self.level = name, hog, None, None, 0

    def __call__(self, row, before):
        if row["phase"] == "decode" and self.decode is None:
            self.decode = row["time"]
        since = row["time"] - self.decode if self.decode else None
        if self.hog and not self.process and since is not None and since >= HOG_AFTER:
            self.process = sp.Popen([sys.executable, "-B", str(t.HERE / "hog.py"), *HOG], stdout=open(self.hog, "w"), start_new_session=True)
        grown = {k: row[k] - before[k] for k in ("compressions", "pageouts", "swapouts")}
        level = sp.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True).stdout.strip()
        print("SEC", self.name, row["phase"], "-" if since is None else f"{since:.0f}", "slots", row["slots"], f"free {row['free']:.2f} files {row['file']:.2f}",
              f"compressor {row['compressor']:.2f}", *(f"{k} {v}" for k, v in grown.items()), "level", level,
              "hog" if self.process and self.process.poll() is None else "", flush=True)
        if grown["swapouts"] > 0:
            return "pages were swapped out"
        if grown["compressions"] * row["page"] > MOST_COMPRESSED:
            return "more than 2 GiB were compressed"
        return "critical memory pressure" if level == "4" else ""

    def close(self):
        if self.process:
            t.end(self.process)


def states(path):
    """Time and slots, four times a second."""
    return [(float(w[0]), int(w[2])) for w in map(str.split, path.read_text().splitlines()) if len(w) == 6]


def gave_back(name, begin, what):
    """How long after `begin` the first slots and the last ones before a new step up were gone."""
    seen = states(Path(f"{name}.state"))
    at = max((i for i, (when, _) in enumerate(seen) if when <= begin), default=None)
    if at is None:
        return
    slots, first, last = seen[at][1], None, None
    for when, now in seen[at + 1:]:
        if now < slots:
            first, last = first or when, when
        elif now > slots and first:
            break
        slots = now
    print("  GAVE BACK after", what, f"{seen[at][1]} slots then,", "none went" if first is None else
          f"the first {first - begin:.1f} s and the last {last - begin:.1f} s later, {slots} left", flush=True)


def fill(need):
    """Reads the checkpoint through the file cache until `need` and 1.2 GiB more are free. Stops early if it does not get there."""
    store = Path(os.environ["CKPT"] + ".f11")
    files = sorted((p for p in (store if store.is_dir() else Path(os.environ["CKPT"])).rglob("*") if p.is_file()), key=lambda p: -p.stat().st_size)
    want = t.vm()["free"] - need - 1.2
    left = int(max(0.0, want) * t.GIB)
    for path in files:
        with path.open("rb", buffering=0) as f:
            while left > 0 and (got := len(f.read(min(left, 16 << 20)))):
                left -= got
    now = t.vm()
    print("  FILLED the file cache with", round(want, 1), "GiB of the checkpoint:", round(now["free"], 2), "free,", round(now["file"], 2), "in files",
          sp.run(["sysctl", "vm.vm_page_filecache_min"], capture_output=True, text=True).stdout.strip(), flush=True)


def main(src, out, *arms):
    native, src, out = t.load(), Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    need, want = None, None
    for i, arm in enumerate(arms or ("B", "E0", "BH", "EH", "EC", "EF")):
        env, tokens = ARMS[arm]
        name, cached = f"pressure{i}-{arm}", arm in ("EC", "EF")
        if cached and need is None:
            print("SKIP", arm, "needs a run of B or BH before it", flush=True)
            continue

        def prepare():
            t.free()
            there = t.vm()["free"]
            if there < LEAST_FREE:
                raise SystemExit(f"STOP only {there:.1f} GiB are free before {name}")
            if cached:
                fill(need)

        watch = Watch(name, str(out / f"{name}.hog") if arm.endswith("H") else None)
        try:
            row, rows, why = t.run(native, src, out, name, "code", env, int(os.environ.get("TOKENS", tokens)), 300, watch, prepare)
        finally:
            watch.close()
        if watch.hog and Path(watch.hog).exists():
            lines = Path(watch.hog).read_text().splitlines()
            print("  HOG", *(f"{float(line.split()[0]) - watch.decode:.1f} {line.split(maxsplit=1)[1]}" for line in lines), flush=True)
            if arm == "EH" and lines:
                gave_back(out / name, float(lines[0].split()[0]), "the second program began")
        elif arm == "E0":
            pairs = zip(rows, rows[1:])
            squeezed = next((b["time"] for a, b in pairs if b["compressions"] - a["compressions"] > NOISE), None)
            if squeezed is None:
                print("  macOS compressed nothing", flush=True)
            else:
                gave_back(out / name, squeezed - 1, "the last sample without compression")
        if why:
            raise SystemExit(f"STOP the series: {why} in {name}")
        if not row:
            continue
        if arm in ("B", "BH") and need is None:
            steady = [r["free"] for r in rows if r["phase"] == "decode" and not r.get("hog")][:10]
            need = row["free_before"] - min(steady)
        want = want or {}
        if row["output"] != want.setdefault(tokens, row["output"]):
            print("OTHER OUTPUT", row["output"], "not", want[tokens], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
