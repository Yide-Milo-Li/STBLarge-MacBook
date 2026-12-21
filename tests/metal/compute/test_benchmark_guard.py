"""Regression tests for the process lock and the throughput VM evidence."""

import copy
import select
import subprocess
import tempfile
import unittest
from pathlib import Path

from check_throughput import check_memory

ROOT = Path(__file__).resolve().parents[3]


class BenchmarkLockTest(unittest.TestCase):
    def test_contention_and_killed_owner(self):
        # A pipe keeps the owner alive without a timer or a device submission.
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "guard"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-I",
                    str(ROOT / "stbl"),
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    str(exe),
                ],
                input="""
#include "metal/compute/benchmark_lock.h"
int main(int argc, char **) {
    using Lock = stbl::metal::BenchmarkLock;
    Lock guard;
    if (!guard.acquire(argc > 1 ? Lock::Use::Checkpoint : Lock::Use::Measurement)) return 75;
    puts("ready");
    fflush(stdout);
    getchar();
}
""",
                text=True,
                check=True,
            )
            for args in ([], ["checkpoint"]):
                with subprocess.Popen(
                    [exe, *args],
                    cwd=tmp,
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                ) as owner:
                    try:
                        if not select.select([owner.stdout], [], [], 5)[0]:
                            self.fail("lock owner did not respond")
                        ready = owner.stdout.readline()
                        if not ready and "benchmark busy" in owner.stderr.read():
                            self.skipTest(
                                "another process is using the benchmark device"
                            )
                        self.assertEqual(ready, "ready\n")
                        other = subprocess.run(
                            [exe],
                            cwd=ROOT,
                            check=False,
                            input="",
                            text=True,
                            capture_output=True,
                            timeout=5,
                        )
                        self.assertEqual(other.returncode, 75)
                        self.assertIn("benchmark busy", other.stderr)
                    finally:
                        owner.kill()
                subprocess.run(
                    [exe],
                    input="",
                    text=True,
                    capture_output=True,
                    timeout=5,
                    check=True,
                )


class PhaseMemoryTest(unittest.TestCase):
    def setUp(self):
        names = [
            "start",
            "setup",
            "preload",
            "verification",
            "buffers",
            "warmup",
            "fixed_timing",
            "release_pool",
        ]
        for layer in (0, 19, 39):
            for stage in (
                "preload",
                "bf16_timing",
                "paired_timing",
                "fused_timing",
                "grouped_warmup",
                "grouped_timing",
                "release",
            ):
                names.append(f"{stage}_L{layer}")
        names.append("finalize")
        self.mem = {
            "swapins_delta": 0,
            "swapouts_delta": 0,
            "pressure_end": 1,
            "phases": [
                {
                    "phase": name,
                    "elapsed_ms": i,
                    "swapins": 10,
                    "swapouts": 50,
                    "swapins_delta": 0,
                    "swapouts_delta": 0,
                    "pageins": 500 * i,
                    "pageouts": 2 * i,
                    "pressure": 1,
                    "footprint_bytes": 100,
                    "peak_rss_bytes": 100 + i,
                    "device_bytes": 99,
                    "recommended_bytes": 100,
                }
                for i, name in enumerate(names)
            ],
        }

    def test_file_reads_and_legacy_reports(self):
        check_memory(self.mem, require_phases=True)
        self.mem.pop("phases")
        check_memory(self.mem)
        with self.assertRaises(ValueError):
            check_memory(self.mem, require_phases=True)

    def test_hidden_mid_run_failures(self):
        for change in (
            {"swapins": 11},
            {"swapouts_delta": 1},
            {"pressure": 2},
            {"device_bytes": 101},
            {"phase": "warmup"},
            {"peak_rss_bytes": 10},
        ):
            with self.subTest(change=change):
                bad = copy.deepcopy(self.mem)
                bad["phases"][10].update(change)
                with self.assertRaises(ValueError):
                    check_memory(bad)
        self.mem["phases"].pop()
        with self.assertRaises(ValueError):
            check_memory(self.mem)


if __name__ == "__main__":
    unittest.main()
