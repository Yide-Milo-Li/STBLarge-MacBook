"""Negative controls for the archived measurements. Run in a checkout with the measured history."""
import json
import unittest

import check_groundwork as check


class GroundworkTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(check.ARCHIVE.read_text(encoding="utf-8"))

    def test_source_identity(self):
        self.data["warmed"]["matching_commit"] = self.data["base_commit"]
        with self.assertRaisesRegex(ValueError, "measured tree"):
            check.check_sources(self.data)

    def test_missing_source(self):
        self.data["warmed_changed_source_sha256_lf"].pop("stbl/metal/compute/validate.cpp")
        with self.assertRaisesRegex(ValueError, "source list"):
            check.check_sources(self.data)

    def test_bad_sample(self):
        for key, count in [("pilot", 40), ("warmed", 200)]:
            session = self.data[key]
            row = session["samples"]["sublayer_gpu_us"][0]
            row[0] += 0.001
            with self.assertRaisesRegex(ValueError, "checksum"):
                check.check_samples(session, count)
            row[0] = float("nan")
            with self.assertRaisesRegex(ValueError, "invalid timing"):
                check.check_samples(session, count)
            row.pop()
            with self.assertRaisesRegex(ValueError, "sample count"):
                check.check_samples(session, count)

    def test_order(self):
        session = self.data["warmed"]
        session["samples"]["sublayer_loaded"] = [0, 1, 0, 1]
        with self.assertRaisesRegex(ValueError, "order"):
            check.check_samples(session, 200)

    def test_reference(self):
        ref = self.data["cpu_reference"]
        ref["shapes"]["routes"][0] += 1
        with self.assertRaisesRegex(ValueError, "geometry"):
            check.check_reference(ref, None)

    def test_report(self):
        tables = check.timing_report(self.data["warmed"]["samples"])
        self.assertIn(tables, check.REPORT.read_text(encoding="utf-8"))

    def test_recheck_events(self):
        data = json.loads(check.RECHECK.read_bytes())
        data["runs"]["run2"]["0"]["gpuEvents"].pop()
        with self.assertRaisesRegex(ValueError, "GPU events"):
            check.check_recheck(self.data, data)

    def test_recheck_prompt(self):
        data = json.loads(check.RECHECK.read_bytes())
        data["cpu"]["serial"]["hashes"]["prompt_ids"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            check.check_recheck(self.data, data)


if __name__ == "__main__":
    unittest.main()
