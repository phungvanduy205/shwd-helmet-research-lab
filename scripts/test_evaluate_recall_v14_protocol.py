"""Exercise the evaluation state machine with a fake detector, not GPU inference."""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import evaluate_recall_v14_candidate as evaluator
from scripts.test_summarize_v11_cached_predictions import create_synthetic_fixture


class FakeDetector:
    names = {0: "hat", 1: "person"}

    def __init__(self, root, failure=None):
        self.root, self.failure = root, failure
        self.callbacks = {}
        self.observed_statuses = []

    def add_callback(self, event, callback):
        self.callbacks[event] = callback

    def val(self, **kwargs):
        split = kwargs["split"]
        self.observed_statuses.append(json.loads(
            (self.root / "docs/reports/check.json").read_text(encoding="utf-8"))["status"])
        if self.failure == "test" and split == "test":
            raise RuntimeError("synthetic test failure")
        assert kwargs["save_json"] is True and kwargs["batch"] == 1
        assert kwargs["conf"] == .001 and kwargs["iou"] == .7 and kwargs["max_det"] == 400
        save_dir = self.root / "runs" / split
        save_dir.mkdir(parents=True)
        box = types.SimpleNamespace(
            image_metrics={f"{split}.jpg": {}}, ap_class_index=[0, 1],
            class_result=lambda pos: (.9, .9, .9, .8), map50=.9, map=.8,
        )
        metrics = types.SimpleNamespace(save_dir=save_dir, box=box, speed={"inference": 1.0})
        validator = types.SimpleNamespace(
            seen=2 if self.failure == "coverage" else 1, save_dir=save_dir, metrics=metrics,
            jdict=[{"file_name": f"{split}.jpg", "category_id": 1,
                    "bbox": [40, 40, 20, 20], "score": .9}],
        )
        self.callbacks["on_val_batch_start"](validator)
        self.callbacks["on_val_batch_end"](validator)
        self.callbacks["on_val_end"](validator)
        return metrics


class EvaluationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fixture = create_synthetic_fixture(self.root, [
            {"file_name": "val.jpg", "split": "val", "labels": [(0, .5, .5, .2, .2)]},
            {"file_name": "test.jpg", "split": "test", "labels": [(0, .5, .5, .2, .2)]},
        ], [])
        self.weights = Path(fixture["weights"])
        self.dataset = Path(fixture["dataset_dir"])
        Path(fixture["dataset"]).rename(self.dataset / "manifest.json")
        (self.dataset / "data.yaml").write_text("names: [hat, person]\n", encoding="utf-8")
        (self.root / "docs/reports").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def run_fake(self, fake):
        args = ["evaluator", "--weights", str(self.weights), "--dataset-root", str(self.dataset),
                "--name", "check", "--device", "cpu", "--imgsz", "960"]
        module = types.SimpleNamespace(YOLO=lambda path: fake)
        with patch.object(evaluator, "ROOT", self.root), patch.object(sys, "argv", args), \
                patch.dict(sys.modules, {"ultralytics": module}), contextlib.redirect_stdout(io.StringIO()):
            evaluator.main()

    def report(self):
        return json.loads((self.root / "docs/reports/check.json").read_text(encoding="utf-8"))

    def test_both_splits_required_and_fixed_score_saved(self):
        fake = FakeDetector(self.root)
        self.run_fake(fake)
        report = self.report()
        self.assertEqual(fake.observed_statuses, ["running", "running"])
        self.assertEqual(report["status"], "completed")
        self.assertEqual(set(report["splits"]), {"val", "test"})
        for split, result in report["splits"].items():
            self.assertEqual(result["fixedOperatingPoint"]["split"], split)
            self.assertEqual(result["fixedOperatingPoint"]["metrics"]["per_class"]["hat"]["tp"], 1)
            self.assertEqual(result["validationBatchWallMs"]["count"], 1)
        self.assertTrue(report["acceptance"].startswith("NOT_ACCEPTED"))

    def test_test_failure_never_claims_completion(self):
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            self.run_fake(FakeDetector(self.root, "test"))
        report = self.report()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(set(report["splits"]), {"val"})

    def test_incomplete_image_coverage_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "exact frozen split"):
            self.run_fake(FakeDetector(self.root, "coverage"))
        self.assertEqual(self.report()["status"], "failed")

    def test_percentile_is_interpolated_and_missing_stays_unknown(self):
        self.assertIsNone(evaluator.percentile([], .5))
        self.assertEqual(evaluator.percentile([40, 10, 20, 30], .5), 25)
        self.assertAlmostEqual(evaluator.percentile([40, 10, 20, 30], .95), 38.5)


if __name__ == "__main__":
    unittest.main()
