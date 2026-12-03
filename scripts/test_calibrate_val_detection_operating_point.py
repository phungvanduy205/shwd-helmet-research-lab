#!/usr/bin/env python3
"""Unit tests for validation detection operating point calibration."""

from __future__ import annotations

import unittest
import csv
import json
import tempfile
from pathlib import Path
from PIL import Image
from scripts.calibrate_val_detection_operating_point import (
    aggregate_at_threshold,
    compute_iou,
    match_scored_predictions,
    select_operating_point,
    load_and_validate_predictions,
    load_manifest_and_ground_truth,
)


class TestOperatingPointCalibration(unittest.TestCase):
    """Test suite verifying pure operating point calibration helpers."""

    def test_ultralytics_one_based_categories_and_leading_zero_names(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.json"
            path.write_text(json.dumps([
                {"file_name": "0001.jpg", "category_id": 1, "score": .9, "bbox": [0, 0, 5, 5]},
                {"file_name": "0001.jpg", "category_id": 2, "score": .8, "bbox": [5, 5, 5, 5]},
            ]))
            rows = load_and_validate_predictions(str(path), {"0001.jpg": (20, 20)})
            self.assertEqual([row["classId"] for row in rows], [0, 1])
            self.assertEqual(rows[0]["file_name"], "0001.jpg")
            with self.assertRaises(ValueError):
                load_and_validate_predictions(str(path), {"0001.jpg": (20, 20)}, 0)
            with self.assertRaises(ValueError):
                load_and_validate_predictions(str(path), {"1.jpg": (20, 20)})

    def test_missing_label_fails_and_non_val_files_are_not_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "reports").mkdir()
            (root / "images/val").mkdir(parents=True)
            (root / "labels/val").mkdir(parents=True)
            Image.new("RGB", (20, 20)).save(root / "images/val/0001.jpg")
            with (root / "reports/split_manifest.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["split", "output_image", "output_label"])
                writer.writeheader()
                for split in ("val", "train", "test"):
                    writer.writerow({"split": split, "output_image": f"images/{split}/0001.jpg",
                                     "output_label": f"labels/{split}/0001.txt"})
            with self.assertRaises(FileNotFoundError):
                load_manifest_and_ground_truth(str(root))
            (root / "labels/val/0001.txt").write_text("0 0.5 0.5 0.5 0.5\n")
            dims, gt, count = load_manifest_and_ground_truth(str(root))
            self.assertEqual(count, 1)
            self.assertEqual(len(gt), 1)
            self.assertEqual(dims, {"0001.jpg": (20, 20)})

    def test_exported_zero_area_prediction_still_counts_as_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.json"
            path.write_text(json.dumps([
                {"file_name": "0001.jpg", "category_id": 1, "score": .9, "bbox": [20, 0, 0, 10]},
            ]))
            rows = load_and_validate_predictions(str(path), {"0001.jpg": (20, 20)})
            matched = match_scored_predictions(rows, [])
            metric = aggregate_at_threshold(matched, {0: 0, 1: 0}, .5)
            self.assertEqual(metric["classes"]["0"]["fp"], 1)

    def test_empty_manifest_cannot_succeed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "reports").mkdir()
            (root / "reports/split_manifest.csv").write_text("split,output_image,output_label\n")
            with self.assertRaises(ValueError):
                load_manifest_and_ground_truth(str(root))

    def test_compute_iou(self) -> None:
        """Verify IoU calculation for identical, partial, disjoint, and degenerate boxes."""
        box_a = [0.0, 0.0, 10.0, 10.0]
        box_b = [0.0, 0.0, 10.0, 10.0]
        self.assertAlmostEqual(compute_iou(box_a, box_b), 1.0)

        box_disjoint = [20.0, 20.0, 30.0, 30.0]
        self.assertAlmostEqual(compute_iou(box_a, box_disjoint), 0.0)

        box_half = [0.0, 0.0, 10.0, 5.0]
        # inter = 50, union = 100 + 50 - 50 = 100 -> iou = 0.5
        self.assertAlmostEqual(compute_iou(box_a, box_half), 0.5)

        box_degen = [5.0, 5.0, 5.0, 5.0]
        self.assertAlmostEqual(compute_iou(box_a, box_degen), 0.0)

    def test_duplicates_dont_double_match(self) -> None:
        """Verify duplicate detections cannot match the same ground truth box twice."""
        gt = [{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0}]
        preds = [
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.90},
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.80},
        ]
        match_rows = match_scored_predictions(preds, gt, iou_threshold=0.5)
        self.assertEqual(len(match_rows[0]), 2)
        self.assertTrue(match_rows[0][0]["matched"])
        self.assertFalse(match_rows[0][1]["matched"])

        metrics = aggregate_at_threshold(match_rows, {0: 1, 1: 0}, 0.50)
        c0 = metrics["classes"]["0"]
        self.assertEqual(c0["tp"], 1)
        self.assertEqual(c0["fp"], 1)
        self.assertEqual(c0["fn"], 0)
        self.assertEqual(c0["gt"], 1)
        self.assertAlmostEqual(c0["precision"], 0.5)
        self.assertAlmostEqual(c0["recall"], 1.0)

    def test_classes_cannot_steal_gt(self) -> None:
        """Verify detections of one class cannot match ground truth of a different class."""
        gt = [{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0}]
        preds = [{"box": [10.0, 10.0, 50.0, 50.0], "classId": 1, "confidence": 0.95}]

        match_rows = match_scored_predictions(preds, gt, iou_threshold=0.5)
        self.assertEqual(len(match_rows[0]), 0)
        self.assertEqual(len(match_rows[1]), 1)
        self.assertFalse(match_rows[1][0]["matched"])

        metrics = aggregate_at_threshold(match_rows, {0: 1, 1: 0}, 0.50)
        c0 = metrics["classes"]["0"]
        c1 = metrics["classes"]["1"]

        self.assertEqual(c0["tp"], 0)
        self.assertEqual(c0["fp"], 0)
        self.assertEqual(c0["fn"], 1)
        self.assertIsNone(c0["precision"])
        self.assertEqual(c0["recall"], 0.0)

        self.assertEqual(c1["tp"], 0)
        self.assertEqual(c1["fp"], 1)
        self.assertEqual(c1["fn"], 0)
        self.assertEqual(c1["precision"], 0.0)
        self.assertIsNone(c1["recall"])

    def test_overlapping_gt_unique(self) -> None:
        """Verify a detection matches at most one ground truth box when multiple overlap."""
        gt = [
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0},
            {"box": [15.0, 15.0, 55.0, 55.0], "classId": 0},
        ]
        preds = [{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.90}]

        match_rows = match_scored_predictions(preds, gt, iou_threshold=0.5)
        self.assertEqual(len(match_rows[0]), 1)
        self.assertTrue(match_rows[0][0]["matched"])

        metrics = aggregate_at_threshold(match_rows, {0: 2, 1: 0}, 0.50)
        c0 = metrics["classes"]["0"]
        self.assertEqual(c0["tp"], 1)
        self.assertEqual(c0["fp"], 0)
        self.assertEqual(c0["fn"], 1)
        self.assertAlmostEqual(c0["precision"], 1.0)
        self.assertAlmostEqual(c0["recall"], 0.5)

    def test_threshold_prefix_correctness(self) -> None:
        """Verify prefix thresholding produces identical counts to per-threshold filtering."""
        gt = [
            {"box": [0.0, 0.0, 10.0, 10.0], "classId": 0},
            {"box": [20.0, 20.0, 30.0, 30.0], "classId": 0},
        ]
        preds = [
            {"box": [0.0, 0.0, 10.0, 10.0], "classId": 0, "confidence": 0.90},
            {"box": [20.0, 20.0, 30.0, 30.0], "classId": 0, "confidence": 0.70},
            {"box": [50.0, 50.0, 60.0, 60.0], "classId": 0, "confidence": 0.40},
        ]

        match_rows = match_scored_predictions(preds, gt, iou_threshold=0.5)

        m_high = aggregate_at_threshold(match_rows, {0: 2, 1: 0}, 0.80)["classes"]["0"]
        self.assertEqual(m_high["tp"], 1)
        self.assertEqual(m_high["fp"], 0)
        self.assertEqual(m_high["fn"], 1)

        m_mid = aggregate_at_threshold(match_rows, {0: 2, 1: 0}, 0.60)["classes"]["0"]
        self.assertEqual(m_mid["tp"], 2)
        self.assertEqual(m_mid["fp"], 0)
        self.assertEqual(m_mid["fn"], 0)

        m_low = aggregate_at_threshold(match_rows, {0: 2, 1: 0}, 0.30)["classes"]["0"]
        self.assertEqual(m_low["tp"], 2)
        self.assertEqual(m_low["fp"], 1)
        self.assertEqual(m_low["fn"], 0)

    def test_missing_predictions_still_fn(self) -> None:
        """Verify ground truths with missing predictions are correctly counted as FN."""
        gt = [
            {"box": [0.0, 0.0, 10.0, 10.0], "classId": 0},
            {"box": [20.0, 20.0, 30.0, 30.0], "classId": 0},
            {"box": [40.0, 40.0, 50.0, 50.0], "classId": 0},
        ]
        preds = [{"box": [0.0, 0.0, 10.0, 10.0], "classId": 0, "confidence": 0.90}]

        match_rows = match_scored_predictions(preds, gt, iou_threshold=0.5)
        metrics = aggregate_at_threshold(match_rows, {0: 3, 1: 0}, 0.50)["classes"]["0"]
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 2)
        self.assertAlmostEqual(metrics["recall"], 1.0 / 3.0)

        empty_rows = match_scored_predictions([], gt, iou_threshold=0.5)
        empty_metrics = aggregate_at_threshold(empty_rows, {0: 3, 1: 0}, 0.50)["classes"]["0"]
        self.assertEqual(empty_metrics["tp"], 0)
        self.assertEqual(empty_metrics["fp"], 0)
        self.assertEqual(empty_metrics["fn"], 3)
        self.assertEqual(empty_metrics["recall"], 0.0)
        self.assertIsNone(empty_metrics["precision"])

    def test_denominator_unknown(self) -> None:
        """Verify zero denominators yield None rather than fabricated zeros."""
        match_rows: dict[int, list[dict]] = {0: [], 1: []}
        metrics = aggregate_at_threshold(match_rows, {0: 0, 1: 2}, 0.50)

        c0 = metrics["classes"]["0"]
        self.assertIsNone(c0["precision"])
        self.assertIsNone(c0["recall"])
        self.assertIsNone(c0["f1"])

        c1 = metrics["classes"]["1"]
        self.assertIsNone(c1["precision"])
        self.assertEqual(c1["recall"], 0.0)
        self.assertEqual(c1["f1"], 0.0)

        self.assertTrue(metrics["has_unknown"])
        self.assertIsNone(metrics["min_rate"])
        self.assertFalse(metrics["all_four_ge_93"])

    def test_exact_goal_cannot_pass_if_one_class_recall_fails(self) -> None:
        """Verify all_four_ge_93 fails if even a single class recall falls below 0.93."""
        # Class 0: 95 TP, 5 FP, 100 GT -> P = 0.95, R = 0.95
        c0_rows = [{"score": 0.9, "matched": True, "classId": 0}] * 95 + [
            {"score": 0.9, "matched": False, "classId": 0}
        ] * 5
        # Class 1: 95 TP, 5 FP, 105 GT -> P = 0.95, R = 95/105 ≈ 0.9048 (< 0.93)
        c1_rows = [{"score": 0.9, "matched": True, "classId": 1}] * 95 + [
            {"score": 0.9, "matched": False, "classId": 1}
        ] * 5

        match_rows = {0: c0_rows, 1: c1_rows}
        metrics = aggregate_at_threshold(match_rows, {0: 100, 1: 105}, 0.50)

        self.assertFalse(metrics["has_unknown"])
        self.assertGreaterEqual(metrics["classes"]["0"]["precision"], 0.93)
        self.assertGreaterEqual(metrics["classes"]["0"]["recall"], 0.93)
        self.assertGreaterEqual(metrics["classes"]["1"]["precision"], 0.93)
        self.assertLess(metrics["classes"]["1"]["recall"], 0.93)
        self.assertFalse(metrics["all_four_ge_93"])

    def test_selection_hierarchy_and_unknown_rejection(self) -> None:
        """Verify selection prefers all four>=0.93, then min rate, then macro F1, and rejects unknown."""
        candidate_unknown = {
            "threshold": 0.10,
            "has_unknown": True,
            "all_four_ge_93": False,
            "min_rate": None,
            "macro_f1": 0.99,
        }
        candidate_sub93_high_f1 = {
            "threshold": 0.20,
            "has_unknown": False,
            "all_four_ge_93": False,
            "min_rate": 0.91,
            "macro_f1": 0.98,
        }
        candidate_goal_met = {
            "threshold": 0.35,
            "has_unknown": False,
            "all_four_ge_93": True,
            "min_rate": 0.935,
            "macro_f1": 0.94,
        }
        candidate_goal_met_higher_min = {
            "threshold": 0.40,
            "has_unknown": False,
            "all_four_ge_93": True,
            "min_rate": 0.940,
            "macro_f1": 0.94,
        }

        curve = [
            candidate_unknown,
            candidate_sub93_high_f1,
            candidate_goal_met,
            candidate_goal_met_higher_min,
        ]

        selected = select_operating_point(curve)
        self.assertIsNotNone(selected)
        self.assertEqual(selected["threshold"], 0.40)

        # When only unknown candidates exist, selection must return None
        self.assertIsNone(select_operating_point([candidate_unknown]))


if __name__ == "__main__":
    unittest.main()
