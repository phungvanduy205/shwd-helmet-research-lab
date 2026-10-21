"""Check COCO area semantics, label validation and validation-only calibration."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

from scripts.detection_details import analyze, compute_class_agnostic_confusion, run_pycocotools_eval


class DetectionDetailsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for split in ("val", "test"):
            (self.root / "data/images" / split).mkdir(parents=True)
            (self.root / "data/labels" / split).mkdir(parents=True)
            for i in range(2):
                Image.new("RGB", (100, 100), "white").save(self.root / f"data/images/{split}/head{i}.png")
                (self.root / f"data/labels/{split}/head{i}.txt").write_text(f"{i} 0.5 0.5 0.2 0.2\n")
        self.pred = self.root / "predictions.json"
        self.pred.write_text(json.dumps([{"file_name": f"head{i}.png", "category_id": i + 1, "bbox": [40, 40, 20, 20], "score": .9} for i in range(2)]))

    def test_perfect_small_objects_and_frozen_validation_threshold(self):
        val = analyze(self.root / "data", self.pred, "val", self.root / "val", "a" * 64)
        self.assertAlmostEqual(val["smallObjects"]["ap"], 1)
        self.assertEqual(val["smallObjects"]["support"], 2)
        test = analyze(self.root / "data", self.pred, "test", self.root / "test", "a" * 64, self.root / "val/calibration.json")
        self.assertEqual(test["operatingPoint"]["confidence"], val["operatingPoint"]["confidence"])
        self.assertEqual(test["confusion"]["counts"], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        self.assertFalse((self.root / "test/calibration.json").exists())

    def test_empty_predictions_fail_targets_instead_of_missing_true_heads(self):
        self.pred.write_text("[]")
        data = analyze(self.root / "data", self.pred, "val", self.root / "out", "a" * 64)
        self.assertEqual(data["smallObjects"]["ap"], 0)
        self.assertFalse(data["operatingPoint"]["targetsMet"])
        self.assertEqual(data["fixedMetrics"]["perClass"]["person"]["recall"], 0)
        self.assertEqual(data["confusion"]["counts"][2], [1, 1, 0])

    def test_cross_class_is_not_background_and_unknown_images_rejected(self):
        counts = compute_class_agnostic_confusion(
            [{"image_id": 1, "category_id": 1, "score": .9, "bbox": [0, 0, 10, 10]}],
            [{"image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10]}], .35)
        self.assertEqual(counts, [[0, 1, 0], [0, 0, 0], [0, 0, 0]])
        self.pred.write_text('[{"file_name":"unknown.png"}]')
        with self.assertRaises(ValueError):
            analyze(self.root / "data", self.pred, "val", self.root / "out", "a" * 64)

    def test_coco_failure_is_never_silently_empty_predictions(self):
        with patch("pycocotools.coco.COCO.loadRes", side_effect=RuntimeError("fixture failure")):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                run_pycocotools_eval([(1, "a.png", 100, 100)],
                    [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0}],
                    [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": .9}])

    def test_invalid_ground_truth_edges_rejected(self):
        (self.root / "data/labels/val/head0.txt").write_text("0 0.9 0.5 0.4 0.2\n")
        with self.assertRaises(ValueError):
            analyze(self.root / "data", self.pred, "val", self.root / "out", "a" * 64)


if __name__ == "__main__":
    unittest.main()
