"""Unit tests for train detector error mining and provenance verification."""
from __future__ import annotations

import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.mine_train_detector_errors import (
    compute_iou,
    compute_size_bin,
    error_sort_key,
    expand_box_xyxy,
    export_review_crops,
    generate_contact_sheets,
    load_and_filter_manifest,
    match_predictions_to_gt,
    parse_yolo_label,
    rank_error_records,
    sha256_file,
    validate_model_ontology,
    validate_output_directory,
    EXPECTED_CLASSES,
)


class TestManifestAndSplitSafety(unittest.TestCase):
    """Verify split filtering strictly bounds to train and never opens val/test files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()

        # Create train directories only
        (self.dataset / "images" / "train").mkdir(parents=True)
        (self.dataset / "labels" / "train").mkdir(parents=True)

        # Create 3 valid train samples
        self.train_rows = []
        for i in range(3):
            row_id = f"train_{i:02d}"
            img_rel = f"images/train/{row_id}.jpg"
            lbl_rel = f"labels/train/{row_id}.txt"

            img_path = self.dataset / img_rel
            lbl_path = self.dataset / lbl_rel

            # Create a simple 100x100 RGB image
            im = Image.new("RGB", (100, 100), color=(100 + i * 20, 100, 100))
            im.save(img_path, "JPEG")

            lbl_content = f"0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.15 0.15\n"
            lbl_path.write_text(lbl_content, encoding="utf-8")

            self.train_rows.append({
                "id": row_id,
                "split": "train",
                "image": img_rel,
                "label": lbl_rel,
                "sha256": sha256_file(img_path),
                "label_sha256": sha256_file(lbl_path),
                "width": 100,
                "height": 100,
                "class_counts": {"0": 1, "1": 1},
            })

        # Manifest includes train, val, and test entries
        # Val and test files DO NOT exist on disk!
        self.all_manifest_rows = list(self.train_rows)
        self.all_manifest_rows.append({
            "id": "val_01",
            "split": "val",
            "image": "images/val/val_01.jpg",
            "label": "labels/val/val_01.txt",
            "sha256": "0" * 64,
            "label_sha256": "0" * 64,
            "width": 100,
            "height": 100,
            "class_counts": {"0": 1},
        })
        self.all_manifest_rows.append({
            "id": "test_01",
            "split": "test",
            "image": "images/test/test_01.jpg",
            "label": "labels/test/test_01.txt",
            "sha256": "1" * 64,
            "label_sha256": "1" * 64,
            "width": 100,
            "height": 100,
            "class_counts": {"1": 1},
        })

        self.manifest_file = self.dataset / "manifest.json"
        self.manifest_file.write_text(json.dumps(self.all_manifest_rows), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_val_and_test_files_never_opened_or_accessed(self):
        """Split filtering must discard non-train rows before touching filesystem for images/labels."""
        opened_paths: list[str] = []
        original_open = Path.open

        def spy_open(self_path, *args, **kwargs):
            opened_paths.append(str(self_path).replace("\\", "/"))
            return original_open(self_path, *args, **kwargs)

        with patch.object(Path, "open", autospec=True, side_effect=spy_open):
            manifest_sha, train_rows = load_and_filter_manifest(self.manifest_file, self.dataset)

        self.assertEqual(len(train_rows), 3)
        self.assertEqual([r["id"] for r in train_rows], ["train_00", "train_01", "train_02"])

        # Ensure train files were opened to verify spy active
        self.assertTrue(len(opened_paths) > 0, "Spy should have recorded opened files")
        self.assertTrue(any("/train/" in p for p in opened_paths), "Train files should be opened")

        # Ensure no val or test path was ever opened
        for path_str in opened_paths:
            self.assertNotIn("/val/", path_str, f"VAL file was improperly opened: {path_str}")
            self.assertNotIn("/test/", path_str, f"TEST file was improperly opened: {path_str}")

    def test_deterministic_sorting_by_id(self):
        """Train rows must be deterministically sorted by ID."""
        reversed_rows = list(reversed(self.all_manifest_rows))
        self.manifest_file.write_text(json.dumps(reversed_rows), encoding="utf-8")
        _, train_rows = load_and_filter_manifest(self.manifest_file, self.dataset)
        self.assertEqual([r["id"] for r in train_rows], ["train_00", "train_01", "train_02"])

    def test_limit_parameter(self):
        """Positive limit slices train rows; non-positive limit raises ValueError."""
        _, train_rows = load_and_filter_manifest(self.manifest_file, self.dataset, limit=2)
        self.assertEqual(len(train_rows), 2)
        self.assertEqual([r["id"] for r in train_rows], ["train_00", "train_01"])

        with self.assertRaisesRegex(ValueError, "limit must be a positive integer"):
            load_and_filter_manifest(self.manifest_file, self.dataset, limit=0)
        with self.assertRaisesRegex(ValueError, "limit must be a positive integer"):
            load_and_filter_manifest(self.manifest_file, self.dataset, limit=-1)

    def test_path_traversal_image_rejected(self):
        """Manifest image paths escaping images/train/ must raise ValueError."""
        bad_rows = list(self.train_rows)
        bad_rows[0]["image"] = "images/train/../../outside.jpg"
        self.manifest_file.write_text(json.dumps(bad_rows), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_and_filter_manifest(self.manifest_file, self.dataset)

    def test_path_traversal_label_rejected(self):
        """Manifest label paths escaping labels/train/ must raise ValueError."""
        bad_rows = list(self.train_rows)
        bad_rows[0]["label"] = "labels/train/../../labels/train_00.txt"
        self.manifest_file.write_text(json.dumps(bad_rows), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_and_filter_manifest(self.manifest_file, self.dataset)

    def test_image_hash_mismatch_rejected(self):
        """Corrupted or modified image bytes must be rejected by SHA256 verification."""
        bad_rows = list(self.train_rows)
        bad_rows[0]["sha256"] = "f" * 64
        self.manifest_file.write_text(json.dumps(bad_rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Image SHA256 mismatch"):
            load_and_filter_manifest(self.manifest_file, self.dataset)

    def test_label_hash_mismatch_rejected(self):
        """Corrupted or modified label bytes must be rejected by SHA256 verification."""
        bad_rows = list(self.train_rows)
        bad_rows[0]["label_sha256"] = "f" * 64
        self.manifest_file.write_text(json.dumps(bad_rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Label SHA256 mismatch"):
            load_and_filter_manifest(self.manifest_file, self.dataset)


class TestLabelGeometryAndParsing(unittest.TestCase):
    """Test YOLO label parsing, geometry bounds, and box clipping."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lbl_path = Path(self.tmp.name) / "sample.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_label_parsing_and_clipping(self):
        """Valid normalized coordinates convert to clipped positive pixel coordinates."""
        # 0: center (50, 50), w=20, h=20 -> [40, 40, 60, 60], min_side=20 -> '16-32'
        # 1: center (10, 10), w=10, h=10 -> [5, 5, 15, 15], min_side=10 -> '<16'
        self.lbl_path.write_text("0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.1 0.1\n", encoding="utf-8")
        objs = parse_yolo_label(self.lbl_path, 100, 100, expected_class_counts={"0": 1, "1": 1})
        self.assertEqual(len(objs), 2)

        self.assertEqual(objs[0]["class_id"], 0)
        self.assertEqual(objs[0]["class_name"], "hat")
        self.assertEqual(objs[0]["box_xyxy"], [40.0, 40.0, 60.0, 60.0])
        self.assertEqual(objs[0]["min_side"], 20.0)
        self.assertEqual(objs[0]["size_bin"], "16-32")

        self.assertEqual(objs[1]["class_id"], 1)
        self.assertEqual(objs[1]["class_name"], "person")
        self.assertEqual(objs[1]["box_xyxy"], [5.0, 5.0, 15.0, 15.0])
        self.assertEqual(objs[1]["min_side"], 10.0)
        self.assertEqual(objs[1]["size_bin"], "<16")

    def test_box_clipping_at_image_boundary(self):
        """Boxes extending slightly beyond normalized bounds are clipped to positive image area."""
        # center 0.05, w 0.20 -> x1 = -0.05 * 100 = -5.0 -> clipped to 0.0, x2 = 15.0
        self.lbl_path.write_text("0 0.05 0.5 0.2 0.2\n", encoding="utf-8")
        objs = parse_yolo_label(self.lbl_path, 100, 100)
        self.assertEqual(objs[0]["box_xyxy"], [0.0, 40.0, 15.0, 60.0])
        self.assertEqual(objs[0]["min_side"], 15.0)

    def test_nonfinite_coords_rejected(self):
        """NaN and inf coordinates must be rejected."""
        self.lbl_path.write_text("0 0.5 nan 0.2 0.2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(self.lbl_path, 100, 100)

        self.lbl_path.write_text("0 inf 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(self.lbl_path, 100, 100)

    def test_invalid_class_rejected(self):
        """Classes other than 0 or 1 must be rejected."""
        self.lbl_path.write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(self.lbl_path, 100, 100)

        self.lbl_path.write_text("-1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(self.lbl_path, 100, 100)

    def test_non_positive_dimensions_rejected(self):
        """Width or height <= 0 must be rejected."""
        self.lbl_path.write_text("0 0.5 0.5 0.0 0.2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(self.lbl_path, 100, 100)

        self.lbl_path.write_text("0 0.5 0.5 -0.1 0.2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(self.lbl_path, 100, 100)

    def test_center_coords_out_of_bounds_rejected(self):
        """Normalized center coordinates must be in [0, 1]."""
        self.lbl_path.write_text("0 1.2 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(self.lbl_path, 100, 100)

    def test_class_count_mismatch_rejected(self):
        """Disagreement with declared manifest class counts must raise ValueError."""
        self.lbl_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(self.lbl_path, 100, 100, expected_class_counts={"0": 2, "1": 0})


class TestSizeBinsAndIoU(unittest.TestCase):
    """Test size bin boundaries and IoU computation."""

    def test_size_bins_boundaries(self):
        self.assertEqual(compute_size_bin(0.0), "<16")
        self.assertEqual(compute_size_bin(15.9), "<16")
        self.assertEqual(compute_size_bin(16.0), "16-32")
        self.assertEqual(compute_size_bin(31.9), "16-32")
        self.assertEqual(compute_size_bin(32.0), ">=32")
        self.assertEqual(compute_size_bin(100.0), ">=32")

    def test_iou_cases(self):
        # Perfect overlap
        self.assertAlmostEqual(compute_iou([10, 10, 50, 50], [10, 10, 50, 50]), 1.0)
        # No overlap
        self.assertAlmostEqual(compute_iou([10, 10, 20, 20], [30, 30, 40, 40]), 0.0)
        # 50% overlap calculation
        # Box 1: [0, 0, 10, 10] (area 100)
        # Box 2: [5, 0, 15, 10] (area 100, inter 5*10=50, union 100+100-50=150 -> 50/150 = 1/3)
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1.0 / 3.0)

    def test_expand_box_xyxy_context_padding(self):
        # Box 100x100 in 1000x1000 image, 0.4 context expands by 40 on each side
        expanded = expand_box_xyxy([100, 100, 200, 200], 1000, 1000, context_fraction=0.4)
        self.assertEqual(expanded, [60, 60, 240, 240])

        # Clamping to boundary
        edge_box = expand_box_xyxy([10, 10, 50, 50], 100, 100, context_fraction=0.4)
        # pad = 40 * 0.4 = 16 -> x1 = max(0, 10-16) = 0, y1 = 0, x2 = 50+16 = 66, y2 = 66
        self.assertEqual(edge_box, [0, 0, 66, 66])


class TestOppositeClassAndMissMatching(unittest.TestCase):
    """Test matching GT heads with predictions, wrong_class vs missed_head, and unreviewed predictions."""

    def setUp(self):
        self.image_id = "train_test_01"
        self.image_sha = "a" * 64
        self.label_sha = "b" * 64

    def test_same_class_match_is_correct_not_error(self):
        """GT hat and Prediction hat with IoU >= 0.5 is correct detection."""
        gt_objects = [{
            "line_number": 1,
            "class_id": 0,
            "class_name": "hat",
            "box_xyxy": [100.0, 100.0, 200.0, 200.0],
            "box_xywh_norm": [0.15, 0.15, 0.1, 0.1],
            "min_side": 100.0,
            "size_bin": ">=32",
        }]
        predictions = [{
            "pred_id": 0,
            "class_id": 0,
            "class_name": "hat",
            "box_xyxy": [100.0, 100.0, 200.0, 200.0],
            "conf": 0.88,
        }]

        errors, unreviewed, correct_cnt = match_predictions_to_gt(
            gt_objects, predictions, self.image_id, self.image_sha, self.label_sha
        )
        self.assertEqual(correct_cnt, 1)
        self.assertEqual(len(errors), 0)
        self.assertEqual(len(unreviewed), 0)

    def test_opposite_class_match_is_wrong_class_error(self):
        """GT hat and Prediction person with IoU >= 0.5 is wrong_class error."""
        gt_objects = [{
            "line_number": 1,
            "class_id": 0,
            "class_name": "hat",
            "box_xyxy": [100.0, 100.0, 200.0, 200.0],
            "box_xywh_norm": [0.15, 0.15, 0.1, 0.1],
            "min_side": 100.0,
            "size_bin": ">=32",
        }]
        predictions = [{
            "pred_id": 0,
            "class_id": 1,
            "class_name": "person",
            "box_xyxy": [105.0, 105.0, 200.0, 200.0],
            "conf": 0.75,
        }]

        errors, unreviewed, correct_cnt = match_predictions_to_gt(
            gt_objects, predictions, self.image_id, self.image_sha, self.label_sha
        )
        self.assertEqual(correct_cnt, 0)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["reason"], "wrong_class")
        self.assertEqual(errors[0]["gt_class_id"], 0)
        self.assertEqual(errors[0]["pred_class_id"], 1)
        self.assertEqual(errors[0]["confidence"], 0.75)
        self.assertEqual(len(unreviewed), 0)

    def test_low_iou_is_missed_head(self):
        """Prediction with IoU < 0.5 does not match GT and GT is recorded as missed_head."""
        gt_objects = [{
            "line_number": 1,
            "class_id": 1,
            "class_name": "person",
            "box_xyxy": [10.0, 10.0, 30.0, 30.0],
            "box_xywh_norm": [0.02, 0.02, 0.02, 0.02],
            "min_side": 20.0,
            "size_bin": "16-32",
        }]
        # Shifted box with low IoU
        predictions = [{
            "pred_id": 0,
            "class_id": 1,
            "class_name": "person",
            "box_xyxy": [25.0, 25.0, 45.0, 45.0],
            "conf": 0.60,
        }]

        errors, unreviewed, correct_cnt = match_predictions_to_gt(
            gt_objects, predictions, self.image_id, self.image_sha, self.label_sha
        )
        self.assertEqual(correct_cnt, 0)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["reason"], "missed_head")
        self.assertEqual(errors[0]["gt_class_name"], "person")
        self.assertEqual(errors[0]["min_side"], 20.0)

    def test_unmatched_predictions_are_unreviewed_not_false_positives(self):
        """Unmatched predictions must be recorded as unreviewed_predictions, not False Positives."""
        gt_objects = [{
            "line_number": 1,
            "class_id": 0,
            "class_name": "hat",
            "box_xyxy": [10.0, 10.0, 50.0, 50.0],
            "box_xywh_norm": [0.03, 0.03, 0.04, 0.04],
            "min_side": 40.0,
            "size_bin": ">=32",
        }]
        predictions = [
            # Matches GT
            {"pred_id": 0, "class_id": 0, "class_name": "hat", "box_xyxy": [10.0, 10.0, 50.0, 50.0], "conf": 0.90},
            # Completely background / other object
            {"pred_id": 1, "class_id": 1, "class_name": "person", "box_xyxy": [500.0, 500.0, 600.0, 600.0], "conf": 0.70},
        ]

        errors, unreviewed, correct_cnt = match_predictions_to_gt(
            gt_objects, predictions, self.image_id, self.image_sha, self.label_sha
        )
        self.assertEqual(correct_cnt, 1)
        self.assertEqual(len(errors), 0)
        self.assertEqual(len(unreviewed), 1)
        self.assertEqual(unreviewed[0]["pred_index"], 1)
        self.assertEqual(unreviewed[0]["review_status"], "unreviewed")
        self.assertNotIn("FP", unreviewed[0])
        self.assertNotIn("false_positive", unreviewed[0])

    def test_two_overlapping_gt_vs_one_prediction_one_match_and_one_miss(self):
        """In a crowd, one prediction can only match one GT head; the second GT must be missed."""
        gt_objects = [
            {
                "line_number": 1,
                "class_id": 0,
                "class_name": "hat",
                "box_xyxy": [100.0, 100.0, 200.0, 200.0],
                "box_xywh_norm": [0.15, 0.15, 0.1, 0.1],
                "min_side": 100.0,
                "size_bin": ">=32",
            },
            {
                "line_number": 2,
                "class_id": 0,
                "class_name": "hat",
                "box_xyxy": [110.0, 100.0, 210.0, 200.0],
                "box_xywh_norm": [0.16, 0.15, 0.1, 0.1],
                "min_side": 100.0,
                "size_bin": ">=32",
            },
        ]
        # Only one prediction overlapping both GT1 (IoU 1.0) and GT2 (IoU ~0.82)
        predictions = [{
            "pred_id": 0,
            "class_id": 0,
            "class_name": "hat",
            "box_xyxy": [100.0, 100.0, 200.0, 200.0],
            "conf": 0.90,
        }]

        errors, unreviewed, correct_cnt = match_predictions_to_gt(
            gt_objects, predictions, self.image_id, self.image_sha, self.label_sha
        )
        self.assertEqual(correct_cnt, 1, "Exactly one GT should match the prediction")
        self.assertEqual(len(errors), 1, "Unmatched GT must be recorded as error")
        self.assertEqual(errors[0]["reason"], "missed_head")
        self.assertEqual(errors[0]["gt_id"], f"{self.image_id}:2")
        self.assertEqual(len(unreviewed), 0)

    def test_crossing_predictions_maximum_cardinality_two_matches(self):
        """Augmenting paths must achieve maximum cardinality matching (2 matches) when crossing."""
        # GT1 prefers PredA (IoU ~0.82) over PredB (IoU ~0.67)
        # GT2 only overlaps PredA (IoU 0.60 >= 0.5) and not PredB (IoU ~0.29 < 0.5)
        gt_objects = [
            {
                "line_number": 1,
                "class_id": 0,
                "class_name": "hat",
                "box_xyxy": [100.0, 0.0, 200.0, 100.0],
                "box_xywh_norm": [0.15, 0.05, 0.1, 0.1],
                "min_side": 100.0,
                "size_bin": ">=32",
            },
            {
                "line_number": 2,
                "class_id": 0,
                "class_name": "hat",
                "box_xyxy": [135.0, 0.0, 235.0, 100.0],
                "box_xywh_norm": [0.185, 0.05, 0.1, 0.1],
                "min_side": 100.0,
                "size_bin": ">=32",
            },
        ]
        predictions = [
            {"pred_id": 0, "class_id": 0, "class_name": "hat", "box_xyxy": [110.0, 0.0, 210.0, 100.0], "conf": 0.85},
            {"pred_id": 1, "class_id": 0, "class_name": "hat", "box_xyxy": [80.0, 0.0, 180.0, 100.0], "conf": 0.80},
        ]

        errors, unreviewed, correct_cnt = match_predictions_to_gt(
            gt_objects, predictions, self.image_id, self.image_sha, self.label_sha
        )
        self.assertEqual(correct_cnt, 2, "Maximum cardinality matching must match both GTs")
        self.assertEqual(len(errors), 0)
        self.assertEqual(len(unreviewed), 0)

    def test_wrong_class_remains_wrong_class(self):
        """Geometric matching is class-independent: opposite class pred must remain wrong_class."""
        gt_objects = [{
            "line_number": 1,
            "class_id": 0,
            "class_name": "hat",
            "box_xyxy": [50.0, 50.0, 150.0, 150.0],
            "box_xywh_norm": [0.1, 0.1, 0.1, 0.1],
            "min_side": 100.0,
            "size_bin": ">=32",
        }]
        predictions = [{
            "pred_id": 0,
            "class_id": 1,
            "class_name": "person",
            "box_xyxy": [50.0, 50.0, 150.0, 150.0],
            "conf": 0.82,
        }]

        errors, unreviewed, correct_cnt = match_predictions_to_gt(
            gt_objects, predictions, self.image_id, self.image_sha, self.label_sha
        )
        self.assertEqual(correct_cnt, 0)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["reason"], "wrong_class")
        self.assertEqual(errors[0]["gt_class_id"], 0)
        self.assertEqual(errors[0]["pred_class_id"], 1)

    def test_gt_reordering_invariance_under_stable_line_numbers(self):
        """Reordering the input GT list must yield identical match assignments."""
        gt_a = {
            "line_number": 1,
            "class_id": 0,
            "class_name": "hat",
            "box_xyxy": [100.0, 0.0, 200.0, 100.0],
            "box_xywh_norm": [0.15, 0.05, 0.1, 0.1],
            "min_side": 100.0,
            "size_bin": ">=32",
        }
        gt_b = {
            "line_number": 2,
            "class_id": 1,
            "class_name": "person",
            "box_xyxy": [300.0, 0.0, 400.0, 100.0],
            "box_xywh_norm": [0.35, 0.05, 0.1, 0.1],
            "min_side": 100.0,
            "size_bin": ">=32",
        }
        predictions = [
            {"pred_id": 0, "class_id": 0, "class_name": "hat", "box_xyxy": [105.0, 0.0, 205.0, 100.0], "conf": 0.85},
            {"pred_id": 1, "class_id": 0, "class_name": "hat", "box_xyxy": [300.0, 0.0, 400.0, 100.0], "conf": 0.75},
        ]

        errors_fwd, unrev_fwd, corr_fwd = match_predictions_to_gt(
            [gt_a, gt_b], predictions, self.image_id, self.image_sha, self.label_sha
        )
        errors_rev, unrev_rev, corr_rev = match_predictions_to_gt(
            [gt_b, gt_a], predictions, self.image_id, self.image_sha, self.label_sha
        )

        self.assertEqual(corr_fwd, corr_rev)
        self.assertEqual(len(errors_fwd), len(errors_rev))
        self.assertEqual([e["error_id"] for e in errors_fwd], [e["error_id"] for e in errors_rev])
        self.assertEqual([u["pred_index"] for u in unrev_fwd], [u["pred_index"] for u in unrev_rev])


class TestDeterministicRanking(unittest.TestCase):
    """Test deterministic ranking: wrong_class high-conf first, then tiny misses."""

    def test_ranking_order(self):
        errors = [
            {"gt_id": "c_miss_big", "reason": "missed_head", "min_side": 50.0},
            {"gt_id": "a_wrong_low", "reason": "wrong_class", "confidence": 0.45},
            {"gt_id": "b_wrong_high", "reason": "wrong_class", "confidence": 0.92},
            {"gt_id": "d_miss_tiny", "reason": "missed_head", "min_side": 8.0},
            {"gt_id": "e_miss_med", "reason": "missed_head", "min_side": 20.0},
        ]

        ranked = rank_error_records(errors)
        ranked_ids = [e["gt_id"] for e in ranked]

        # wrong_class first by conf desc: b_wrong_high (0.92), a_wrong_low (0.45)
        # missed_head next by min_side asc: d_miss_tiny (8.0), e_miss_med (20.0), c_miss_big (50.0)
        expected_ids = ["b_wrong_high", "a_wrong_low", "d_miss_tiny", "e_miss_med", "c_miss_big"]
        self.assertEqual(ranked_ids, expected_ids)

    def test_deterministic_shuffling_invariance(self):
        """Regardless of original list order, output order must be identical."""
        errors = [
            {"gt_id": f"err_{i:02d}", "reason": "wrong_class" if i % 2 == 0 else "missed_head",
             "confidence": 0.5 + (i % 10) * 0.04, "min_side": 10.0 + (i % 5) * 5.0}
            for i in range(20)
        ]

        base_ranking = rank_error_records(errors)
        for seed in (42, 1337, 9999):
            shuffled = list(errors)
            random.Random(seed).shuffle(shuffled)
            self.assertEqual(rank_error_records(shuffled), base_ranking)


class TestOutputDirectoryAndOntologyValidation(unittest.TestCase):
    """Test CLI output directory validation and model ontology checking."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_output_under_runs_accepted(self):
        out_target = self.runs / "my_mining_run"
        validated = validate_output_directory(out_target, cwd=self.root)
        self.assertEqual(validated, out_target.resolve())

    def test_existing_output_refused(self):
        existing = self.runs / "existing_run"
        existing.mkdir()
        with self.assertRaises(FileExistsError):
            validate_output_directory(existing, cwd=self.root)

    def test_output_outside_runs_refused(self):
        outside = self.root / "other_dir" / "my_run"
        with self.assertRaisesRegex(ValueError, "must be located under 'runs'"):
            validate_output_directory(outside, cwd=self.root)

    def test_external_path_containing_runs_component_refused(self):
        # tmp sibling: <tmp>/external/runs/escape
        external_runs = self.root.parent / "external_fixture" / "runs" / "escape"
        with self.assertRaisesRegex(ValueError, "must be located under 'runs'"):
            validate_output_directory(external_runs, cwd=self.root)

        # base/other/runs/escape
        sub_runs = self.root / "other" / "runs" / "escape"
        with self.assertRaisesRegex(ValueError, "must be located under 'runs'"):
            validate_output_directory(sub_runs, cwd=self.root)

    def test_dot_dot_escape_from_runs_refused(self):
        escape_dotdot = self.runs / ".." / "escaped_dir"
        with self.assertRaisesRegex(ValueError, "must be located under 'runs'"):
            validate_output_directory(escape_dotdot, cwd=self.root)

        # Relative string with dot-dot
        with self.assertRaisesRegex(ValueError, "must be located under 'runs'"):
            validate_output_directory("runs/../escape", cwd=self.root)

    def test_runs_itself_refused(self):
        with self.assertRaisesRegex(ValueError, "must be a subdirectory under runs"):
            validate_output_directory(self.runs, cwd=self.root)

    def test_validate_model_ontology(self):
        # Dict formats
        validate_model_ontology({0: "hat", 1: "person"})
        validate_model_ontology({"0": "hat", "1": "person"})
        # List format
        validate_model_ontology(["hat", "person"])

        # Invalid names
        with self.assertRaises(ValueError):
            validate_model_ontology({0: "helmet", 1: "person"})
        with self.assertRaises(ValueError):
            validate_model_ontology({0: "hat"})
        with self.assertRaises(ValueError):
            validate_model_ontology(["hat", "person", "head"])


class TestReviewCropsExportAndContactSheets(unittest.TestCase):
    """Test candidate review crops export, inherited pending labels, and contact sheets."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "images" / "train").mkdir(parents=True)

        # Create dummy source train image
        self.img_path = self.dataset / "images" / "train" / "train_01.jpg"
        im = Image.new("RGB", (300, 300), color=(150, 150, 150))
        im.save(self.img_path, "JPEG")

        self.crops_dir = self.root / "output" / "crops"
        self.crops_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_crops_have_inherited_label_and_pending_status_always(self):
        ranked_errors = [
            {
                "image_id": "train_01",
                "image_rel": "images/train/train_01.jpg",
                "gt_id": "train_01:1",
                "line_number": 1,
                "reason": "wrong_class",
                "gt_class_id": 0,
                "gt_class_name": "hat",
                "gt_box_xyxy": [50.0, 50.0, 100.0, 100.0],
                "min_side": 50.0,
                "size_bin": ">=32",
                "confidence": 0.85,
                "pred_class_name": "person",
                "iou": 0.8,
            }
        ]

        crops = export_review_crops(
            ranked_errors, self.dataset, self.crops_dir, top_k=10
        )
        self.assertEqual(len(crops), 1)
        crop = crops[0]

        # Labels must be inherited from ground-truth
        self.assertEqual(crop["inherited_class_id"], 0)
        self.assertEqual(crop["inherited_label"], "hat")
        # Review status MUST be pending ALWAYS
        self.assertEqual(crop["review_status"], "pending")
        self.assertFalse(crop["auto_approved"])

        # Check crop file written on disk
        crop_path = self.crops_dir / crop["crop_filename"]
        self.assertTrue(crop_path.is_file())
        with Image.open(crop_path) as crop_im:
            self.assertGreater(crop_im.width, 0)
            self.assertGreater(crop_im.height, 0)

        # Manifest check
        manifest_file = self.crops_dir / "crops_manifest.json"
        self.assertTrue(manifest_file.is_file())
        loaded_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        self.assertEqual(loaded_manifest[0]["review_status"], "pending")

    def test_contact_sheet_generation_6x5(self):
        # Create 32 dummy crops to test multiple sheets (30 per sheet -> 2 sheets)
        crop_records = []
        for i in range(32):
            fname = f"crop_{i:05d}_sample.jpg"
            crop_im = Image.new("RGB", (100, 100), color=(i * 7 % 255, 100, 100))
            crop_im.save(self.crops_dir / fname, "JPEG")
            crop_records.append({
                "crop_filename": fname,
                "source_gt_id": f"gt_{i}",
                "inherited_label": "hat" if i % 2 == 0 else "person",
                "reason": "wrong_class" if i % 2 == 0 else "missed_head",
                "size_bin": "16-32",
                "pred_confidence": 0.8,
                "min_side": 20.0,
            })

        sheets = generate_contact_sheets(crop_records, self.crops_dir, cols=6, rows=5)
        self.assertEqual(len(sheets), 2)
        for s in sheets:
            self.assertTrue(s.is_file())
            with Image.open(s) as sim:
                self.assertGreater(sim.width, 500)
                self.assertGreater(sim.height, 500)


if __name__ == "__main__":
    unittest.main()
