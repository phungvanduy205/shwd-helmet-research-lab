import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.benchmark_fixed_tile_candidate import ROOT, load_cases, run
from scripts.test_tiled_head_candidate import PixelDetector


class EmptyDetector(PixelDetector):
    names = {0: "hat", 1: "person"}

    def predict(self, *args, **kwargs):
        from types import SimpleNamespace
        return [SimpleNamespace(boxes=None)]


class FixedTileBenchmarkTests(unittest.TestCase):
    def test_original_and_expanded_cases_remain_in_cohort(self):
        cases, _ = load_cases()
        self.assertEqual(len(cases), 45)
        self.assertEqual(sum(len(c.get("objects", [])) for c in cases.values()), 591)
        self.assertTrue(all((ROOT / case["image"]).is_file() for case in cases.values()))

    def test_real_case_path_separators_do_not_abort_report(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
            destination = Path(directory) / "probe"
            with patch("ultralytics.YOLO", return_value=EmptyDetector()):
                report = run(destination, model_keys=("yolo11",), known_only=True)
            self.assertEqual(report["status"], "completed")
            self.assertFalse(report["activeChanged"])
            self.assertFalse(report["accepted"])
            rows = report["models"]["yolo11"]["variants"]["full960"]["rows"]
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(len(row["inputSha256"]) == 64 for row in rows))
            self.assertEqual(json.loads((destination / "report.json").read_text())["status"], "completed")
            with self.assertRaises(ValueError):
                run(destination)


if __name__ == "__main__":
    unittest.main()
