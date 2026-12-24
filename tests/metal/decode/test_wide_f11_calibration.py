"""Offline calibration tests. The timing fixture exists only in this test process."""

from argparse import Namespace
from copy import deepcopy
from fractions import Fraction
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import wide_f11_calibration as cal
from wide_f11_replay import read_costs


def host(_):
    return dict(chip="Apple Synthetic Test", revision="a" * 40, machine="test", os="fixture", memory_bytes=1 << 30,
                power="AC", thermal_warning=False, processes_listed=True, local_changes=False, load_average=[])


def health():
    vm = dict(swap_used_mb=0, swapouts=0, swapins=0, compressions=0, pageouts=1)
    return dict(exit=0, busy=[], memory=[vm.copy(), vm.copy()], memory_growth=cal.suite.growth(vm, vm),
                most_swap_used_mb=0, power="AC", power_at_end="AC", thermal_warning=False, thermal_warning_at_end=False,
                vm_preflight=dict(requested_seconds=60, stable_seconds=60, waited_seconds=62, samples=13,
                                  end=dict(vm, pressure_level=1)))


def synthetic(manifest):
    """Use different prices in every row and make a masked tile more expensive than the full one."""
    tag = cal.suite.digest(manifest)
    raw = io.StringIO()
    print("wide-f11-v1", "metal", tag, "a" * 40, "Apple Synthetic Test", "MTLLanguageVersion3_2", "MTLMathModeSafe",
          "MTLMathFloatingPointFunctionsPrecise", *manifest["build"]["shaders"], "offline fixture", sep="\t", file=raw)
    for projection, rows, k, exceptions, offset in (("gate_up", 1024, 2048, 54385, 0), ("down", 2048, 512, 27226, 200)):
        for mode, delta in (("global_list", 0), ("bounded_window", 100)):
            base = offset + delta
            for n in range(1, 65):
                for r in range(3):
                    for slot, arm in enumerate("ABBA"):
                        tile = 0 if arm == "A" or n <= 8 else 16 if n <= 16 else 32 if n <= 32 else 64
                        dispatches = 1 if tile else (n + 7) // 8
                        gpu = (1000 + base) * dispatches + 10 * n
                        if tile:
                            gpu = {16: 1800, 32: 3400, 64: 6000}[tile] + base + (50 if n == tile - 1 else 0)
                        for rep in range(8):
                            print(tag, projection, mode, rows, k, exceptions, n, r, slot, arm, rep, dispatches, tile,
                                  30, gpu, gpu + 100, sep="\t", file=raw)
    print("complete", tag, sep="\t", file=raw)
    return raw.getvalue().encode()


class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        cls.runner = [root / "runner", *cal.SHADERS]
        cls.runner[0].write_text("synthetic runner")
        with patch.object(cal.suite, "host", host):
            cls.manifest = cal.identity(Namespace(runner=cls.runner, flags="fixture"), "f" * 32)
        cls.raw = synthetic(cls.manifest)
        cls.costs, cls.report = cal.analyze(cls.raw, cls.manifest)

    def test_matrix(self):
        self.assertEqual(len(self.raw.splitlines()), 24576 + 2)
        self.assertEqual(len(self.report["results"]), 4)
        for item, base in zip(self.report["results"], (0, 100, 200, 300), strict=True):
            self.assertEqual(item["withheld"], {})
            self.assertEqual([c["jobs"] for c in item["cells"]], list(range(1, 65)))
            self.assertEqual(self.costs[item["projection"]][item["binding"]],
                             {"control": [1000 + base + 10 * n for n in range(1, 9)],
                              "16": 1850 + base, "32": 3450 + base, "64": 6050 + base})

    def test_header_and_completion(self):
        for field, value in (("backend", "simulation"), ("schema", "old"), ("repeats", 1),
                             ("output", "fp32"), ("order", "AABB"), ("rounds", 2), ("expert", 1)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "native capture protocol"):
                cal.analyze(self.raw, dict(self.manifest, **{field: value}))
        header, body = self.raw.split(b"\n", 1)
        for i in range(12):
            fields = header.split(b"\t")
            fields[i] = b"" if i == 11 else b"stale"
            with self.subTest(field=i), self.assertRaisesRegex(ValueError, "matching native"):
                cal.analyze(b"\t".join(fields) + b"\n" + body, self.manifest)
        for raw in (b"", self.raw[:-1], self.raw.rsplit(b"complete", 1)[0], self.raw + self.raw,
                    b"a" * 1025 + b"\n", b"a" * (8 << 20) + b"\n", b"wide-f11-v1\tsimulation\tno-timing\n"):
            with self.assertRaises(ValueError):
                cal.analyze(raw, self.manifest)
        with self.assertRaises(ValueError):
            cal.verify_simulation(self.raw)

    def test_sample_mutations(self):
        # First masked 16, slot B. All thirteen non-timing fields matter,
        # including the session tag and the width read back from the device.
        lines = self.raw.splitlines(keepends=True)
        i = 1 + 8 * 96 + 8
        row = lines[i].strip().split(b"\t")
        self.assertEqual(row[11:13], [b"1", b"16"])
        prefix = b"".join(lines[:i])
        mutations = [(j, b"x") for j in range(13)] + [(11, b"2"), (12, b"0"), (12, b"32"), (5, b"398459")]
        mutations += [(j, x) for j in (13, 14, 15)
                      for x in (b"0", b"-1", b"+1", b"01", b"1.0", b"nan", b"inf", b"2147483648")]
        mutations += [(15, b"1800"), (13, b"1900")]
        for j, replacement in mutations:
            changed = list(row)
            changed[j] = replacement
            with self.subTest(field=j, value=replacement), self.assertRaisesRegex(ValueError, "dispatch|range|timing|nanoseconds"):
                cal.analyze(prefix + b"\t".join(changed) + b"\n" + b"".join(lines[i+1:]), self.manifest)
        for extra in (b"", lines[i] * 2, lines[i] + b"\n", lines[i-1]):
            with self.assertRaisesRegex(ValueError, "dispatch"):
                cal.analyze(prefix + extra + b"".join(lines[i+1:]), self.manifest)

    def test_pairs_noise_and_rounding(self):
        cmp = cal.compare(list(map(Fraction, (100, 90, 91, 101) * 3)), False)
        self.assertEqual(cmp["gains"], [0.1, 10 / 101] * 3)
        self.assertTrue(cmp["clears_noise"])
        # Exactly equal median gain and spread does not qualify, even if
        # both pairs are faster. A single losing pair also vetoes a win.
        tie = cal.compare(list(map(Fraction, (200, 171, 189, 200) * 3)), False)
        self.assertEqual(tie["median_gain"], tie["noise"])
        self.assertGreater(min(tie["gains"]), 0)
        self.assertFalse(tie["clears_noise"])
        loss = cal.compare(list(map(Fraction, [94, 95, 90, 100] + [100, 90, 90, 100] * 2)), False)
        self.assertGreater(loss["median_gain"], loss["noise"])
        self.assertFalse(loss["clears_noise"])
        self.assertFalse(cal.compare(list(map(Fraction, (100, 100, 100, 110) * 3)), True)["noisy"])
        self.assertTrue(cal.compare(list(map(Fraction, (100, 100, 100, 111) * 3)), True)["noisy"])
        # Either arm alone can make a wide cell noisy.
        for noisy in ((100, 90, 90, 111), (111, 90, 100, 111)):
            self.assertTrue(cal.compare(list(map(Fraction, noisy * 3)), False)["noisy"])
        samples = [[80, 803, 900]] * 12
        self.assertEqual(cal.summarize(samples, 1)["gpu_ns"], 100)
        self.assertEqual(cal.summarize(samples, 9)["gpu_ns"], 101)
        samples = [[80, 640, 900], *samples[1:]]  # the price is the median, not the best slot
        self.assertEqual(cal.summarize(samples, 1)["gpu_ns"], 100)
        self.assertEqual(cal.summarize([samples[1], samples[0], *samples[2:]], 9)["gpu_ns"], 101)

    def test_withholding(self):
        original = self.report["results"][0]["cells"]
        for metric in ("gpu", "wall"):
            for i in range(8):
                cells = deepcopy(original)
                cells[i][metric]["noisy"] = True
                self.assertIsNone(cal.price(cells)[0])
            for flag, value in (("noisy", True), ("clears_noise", False)):
                cells = deepcopy(original)
                cells[10][metric][flag] = value
                row, withheld = cal.price(cells)
                self.assertEqual(set(row), {"control", "32", "64"})
                self.assertIn("11 jobs", withheld["16"])

    def test_price_boundaries(self):
        # The full tile can be the slowest. One nanosecond under the split at
        # 9 jobs needs a clear gain there. An exact tie stays with the control.
        for scalar, widths in ((820, {"control", "32", "64"}), (819, {"control", "16", "32", "64"})):
            cells = deepcopy(self.report["results"][0]["cells"])
            cells[0]["gpu_ns"], cells[15]["gpu_ns"] = scalar, 1080 + 819
            cells[8]["gpu"]["clears_noise"] = False
            row, _ = cal.price(cells)
            self.assertEqual(set(row), widths)
            self.assertEqual(row.get("16", 1899), 1899)

    def test_full_tile_ahead_of_a_tail(self):
        # Seven columns can cost more than eight. A 16 then beats the split at
        # 15 jobs and ties it at 16, yet the planner puts a full 16 before a tail.
        cells = deepcopy(self.report["results"][0]["cells"])
        cells[6]["gpu_ns"] = 1200
        for cell in cells[8:16]:
            cell["gpu_ns"] = 2 * cells[7]["gpu_ns"]
        cells[15]["gpu"]["clears_noise"] = False
        row, withheld = cal.price(cells)
        self.assertEqual(set(row), {"control", "32", "64"})
        self.assertIn("16 jobs", withheld["16"])

    def test_noisy_capture(self):
        # Corrupt one slot of a scalar control and one masked 32. Other
        # projections and bindings must retain their independent prices.
        lines = self.raw.splitlines()
        for i in (1, 1 + (64 + 16) * 96 + 8):
            fields = lines[i].split(b"\t")
            fields[-2:] = [b"20000", b"21000"]
            lines[i] = b"\t".join(fields)
        prices, _ = cal.analyze(b"\n".join(lines) + b"\n", self.manifest)
        expected = deepcopy(self.costs)
        del expected["gate_up"]["global"]
        del expected["gate_up"]["window"]["32"]
        self.assertEqual(prices, expected)

    def test_host_failures(self):
        for change in (dict(exit=75), dict(exit=False), dict(busy=["other"]), dict(power="battery"),
                       dict(power_at_end="unknown"), dict(thermal_warning_at_end=True), dict(flags=["pressure"]),
                       dict(memory=[]), dict(most_swap_used_mb=20)):
            with self.assertRaises((ValueError, cal.suite.Refused)):
                cal.validate_health(dict(health(), **change))
        for key in ("pageouts", "swapins", "compressions", "pressure_level"):
            record = health()
            record["memory"][1][key] = 7
            with self.assertRaises(ValueError):
                cal.validate_health(record)
        for key in ("requested_seconds", "stable_seconds", "samples"):
            record = health()
            record["vm_preflight"][key] = 1
            with self.assertRaises(ValueError):
                cal.validate_health(record)
        record = health()
        del record["vm_preflight"]["end"]["pressure_level"]  # an unread level is not a quiet one
        with self.assertRaises(KeyError):
            cal.validate_health(record)

    @patch.object(cal.suite, "host", host)
    def test_capture_and_read_only_check(self):
        args = Namespace(runner=self.runner, flags="fixture", out=Path(self.tmp.name) / "synthetic")

        def fake_measurement(a, command, env, log):
            manifest = cal.load(a.out / "manifest.json")
            self.assertEqual(command, [*self.runner, "--calibrate", cal.suite.digest(manifest)])
            self.assertIn("PATH", env)
            self.assertNotIn("MTL_SHADER_VALIDATION", env)
            log.write_bytes(synthetic(manifest))
            return health(), ""

        with patch.object(cal.suite, "measured", fake_measurement), \
                patch.dict(os.environ, {"MTL_SHADER_VALIDATION": "1"}):
            self.assertEqual(cal.measure(args), self.costs)
            self.assertEqual(cal.check(args), self.costs)
            with self.assertRaises(FileExistsError):
                cal.measure(args)
        with self.assertRaisesRegex(ValueError, "stale"):
            cal.check(Namespace(runner=self.runner, flags="changed", out=args.out))
        with self.assertRaisesRegex(ValueError, "shaders in order"):
            cal.check(Namespace(runner=[self.runner[0], *reversed(cal.SHADERS)], flags=args.flags, out=args.out))
        other = Path(self.tmp.name) / "other"
        other.write_text("stale runner")
        with self.assertRaisesRegex(ValueError, "stale"):
            cal.check(Namespace(runner=[other, *cal.SHADERS], flags=args.flags, out=args.out))
        for name in ("costs.json", "summary.json", "manifest.json", "attempt.json", "raw.tsv"):
            p = args.out / name
            saved = p.read_bytes()
            p.write_bytes(b"{}" if name != "raw.tsv" else self.raw)
            with self.assertRaises((ValueError, KeyError)):
                cal.check(args)
            self.assertNotEqual(p.read_bytes(), saved)
            p.write_bytes(saved)
        # A slower repeat in the same session keeps every price. Only the digest shows the edit.
        p, saved = args.out / "raw.tsv", (args.out / "raw.tsv").read_bytes()
        p.write_bytes(saved.replace(b"\t30\t1010\t1110\n", b"\t31\t1010\t1110\n", 1))
        with self.assertRaisesRegex(ValueError, "changed raw capture"):
            cal.check(args)
        p.write_bytes(saved)
        self.assertEqual(cal.check(args), self.costs)
        (args.out / "costs.json").write_bytes(b'{"down":{},"down":{}}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cal.check(args)

    def test_refused_host_leaves_no_directory(self):
        # A refusal before launch has no evidence to keep. The same path must
        # work once the cause is gone.
        args = Namespace(runner=self.runner, flags="fixture", out=Path(self.tmp.name) / "refused")
        for change in (dict(power="unknown"), dict(thermal_warning=None), dict(thermal_warning=True),
                       dict(processes_listed=False), dict(local_changes=None), dict(revision=None), dict(chip="Intel")):
            with self.subTest(change=change), patch.object(cal.suite, "host", lambda _: dict(host(_), **change)):
                with self.assertRaises((ValueError, TypeError, AttributeError)):
                    cal.measure(args)
                self.assertFalse(args.out.exists())

    @patch.object(cal.suite, "host", host)
    def test_changes_during_measurement(self):
        # A valid capture issues no prices once its runner or manifest changes.
        for name in ("runner", "manifest"):
            runner = Path(self.tmp.name) / f"runner-{name}"
            runner.write_text("synthetic runner")
            args = Namespace(runner=[runner, *cal.SHADERS], flags="fixture", out=Path(self.tmp.name) / f"changed-{name}")

            def changed(a, command, env, log):
                manifest = cal.load(a.out / "manifest.json")
                log.write_bytes(synthetic(manifest))
                if name == "runner":
                    runner.write_text("rebuilt")
                else:
                    cal.suite.write(a.out / "manifest.json", dict(manifest, session="e" * 32))
                return health(), ""

            with patch.object(cal.suite, "measured", changed), self.assertRaisesRegex(ValueError, "attempt changed"):
                cal.measure(args)
            self.assertFalse((args.out / "costs.json").exists())

    @patch.object(cal.suite, "host", host)
    def test_failures_keep_raw_without_prices(self):
        for i, record in enumerate((health(), dict(health(), exit=75), dict(health(), busy=["other"]))):
            args = Namespace(runner=self.runner, flags="fixture", out=Path(self.tmp.name) / f"failed-{i}")

            def simulated(a, command, env, log):
                log.write_bytes(b"wide-f11-v1\tsimulation\tno-timing\n")
                return record, ""

            with patch.object(cal.suite, "measured", simulated), self.assertRaises(ValueError):
                cal.measure(args)
            self.assertTrue((args.out / "raw.tsv").is_file())
            self.assertIn("health", cal.load(args.out / "attempt.json"))
            self.assertFalse((args.out / "costs.json").exists())

    @unittest.skipUnless(len(sys.argv) == 5, "pass the simulator and three shader paths")
    def test_simulator(self):
        runner = sys.argv[1:]
        failed = subprocess.run([*runner, "--calibrate", "a" * 64], text=True, capture_output=True)
        self.assertEqual(failed.returncode, 1)
        self.assertIn("requires native Metal", failed.stderr)
        raw = subprocess.check_output([*runner, "--calibrate", "simulation"])
        self.assertEqual(cal.verify_simulation(raw), 256)
        with self.assertRaisesRegex(ValueError, "matching native"):
            cal.analyze(raw, self.manifest)

        # Feed derived costs to the unchanged reader and planner. Make one
        # exact tie, one masked suffix, one scalar suffix and one unpriced row.
        costs = deepcopy(self.costs)
        costs["gate_up"]["global"]["16"] = 2090
        del costs["gate_up"]["window"]["32"]
        del costs["down"]["window"]
        root = Path(self.tmp.name)
        prices, spool = root / "synthetic-costs.json", root / "spool"
        cal.suite.write(prices, costs)
        with spool.open("w") as output:
            read_costs(prices, output)
            print("9 1 9\n25 1 25\n33 1 33\n0 3 3 67", file=output)
        sections = subprocess.check_output([*runner, "--replay", spool], text=True).split("projection=")
        self.assertEqual(len(sections), 5)
        self.assertIn("jobs=9 runs=1 plan=9/control cost=2090", sections[1])
        self.assertIn("jobs=25 runs=1 plan=16/16+9/16", sections[2])
        self.assertIn("jobs=33 runs=1 plan=32/32+1/control", sections[3])
        self.assertIn("jobs=33 runs=1 plan=33/control cost=unpriced", sections[4])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
