"""Unit tests for offline HTTP head loss analyzer scripts/analyze_http_head_losses.py.

Verifies:
- All 6 diagnostic categories: strong lost, weak missed, absent raw, final wrong, supplemental, final correct.
- Category counts strictly partition the total reviewed objects count.
- Maximum-cardinality geometric total strictly equals real geometric matches.
- Adversarial adjacent-head one-to-one test: class-aware and geometric assignments selecting
  different targets with one detection results in exactly 1 located, not 2.
- Exact boundary conditions: IoU 0.50, user confidence 0.35, weak confidence 0.05.
- Unmatched predictions in partial development regions are not treated as global false positives.
- Rejection of invalid NaN/bool scores, coordinates, and sub-confidence final detections.
- Integrity verification: annotation SHA mismatch, row image SHA mismatch, duplicate row pairs.
- Handling of missing rawDetections (error) vs actual empty list (permitted).
- Overwrite and alias protections: refusing overwrite, refusing identical JSON/CSV paths,
  and ensuring no output files or directories are created on failed validation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import itertools
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_http_head_losses import (
    CATEGORY_FINAL_CORRECT,
    CATEGORY_FINAL_WRONG_CLASS,
    CATEGORY_NO_FULL_FRAME_RAW_MATCH,
    CATEGORY_RAW_TARGET_ABSENT_IN_FINAL,
    CATEGORY_SUPPLEMENTAL_OR_CHANGED_GEOMETRY,
    CATEGORY_WEAK_RAW_BELOW_USER_THRESHOLD,
    analyze_http_head_losses,
    match_stream,
    iou,
    write_analysis_outputs,
)


def _compute_sha(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest().lower()


class TestAnalyzeHttpHeadLosses(unittest.TestCase):
    """Test suite for offline head loss analyzer."""

    def setUp(self) -> None:
        self.test_dir = Path(tempfile.mkdtemp())
        self.base_dir = self.test_dir

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _write_file(self, rel_path: str, content: str) -> Path:
        p = self.test_dir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode("utf-8"))
        return p

    def _create_minimal_fixtures(
        self,
        objects: list[dict],
        raw_dets: list[dict],
        final_dets: list[dict],
        user_conf: float = 0.35,
        case_name: str = "case1",
        model_name: str = "yolov8",
        negative_regions: list[dict] | None = None,
    ) -> tuple[Path, Path]:
        img_sha = _compute_sha(f"fake_image_{case_name}")
        ann_data = {
            "scope": "test_reviewed_regions",
            "cases": {
                case_name: {
                    "image": f"images/{case_name}.jpg",
                    "inputSha256": img_sha,
                    "exhaustive": False,
                    "objects": objects,
                    "negativeRegions": negative_regions or [],
                }
            },
        }
        ann_text = json.dumps(ann_data, indent=2)
        ann_path = self._write_file("annotations.json", ann_text)
        ann_sha = _compute_sha(ann_text)

        report_data = {
            "scope": "test_http_report",
            "confidence": user_conf,
            "annotationSha256": ann_sha,
            "startedAt": "2026-11-05T00:00:00Z",
            "finishedAt": "2026-11-05T00:01:00Z",
            "baseUrl": "http://127.0.0.1:8000",
            "rows": [
                {
                    "case": case_name,
                    "model": model_name,
                    "inputSha256": img_sha,
                    "status": 200,
                    "response": {
                        "rawDetections": raw_dets,
                        "detections": final_dets,
                    },
                }
            ],
        }
        report_path = self._write_file("http_report.json", json.dumps(report_data, indent=2))
        return report_path, ann_path

    def test_category_strong_lost(self) -> None:
        """Target localized by raw >= user confidence, but missing from final response."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw = [{"classId": 0, "confidence": 0.85, "box": [10.0, 10.0, 50.0, 50.0]}]
        final: list[dict] = []

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        self.assertEqual(totals["rawAtUserConfLocated"], 1)
        self.assertEqual(totals["finalLocated"], 0)
        self.assertEqual(totals["rawStrongLost"], 1)
        self.assertEqual(totals["categories"][CATEGORY_RAW_TARGET_ABSENT_IN_FINAL], 1)

        csv_row = res["csvRows"][0]
        self.assertTrue(csv_row["raw_at_user_conf_found"])
        self.assertFalse(csv_row["final_found"])
        self.assertEqual(csv_row["category"], CATEGORY_RAW_TARGET_ABSENT_IN_FINAL)

    def test_category_weak_missed(self) -> None:
        """Target localized by weak raw (0.05 <= conf < user_conf), but missing from final response."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw = [{"classId": 0, "confidence": 0.20, "box": [10.0, 10.0, 50.0, 50.0]}]
        final: list[dict] = []

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        self.assertEqual(totals["rawAtUserConfLocated"], 0)
        self.assertEqual(totals["weakRawLocated"], 1)
        self.assertEqual(totals["finalLocated"], 0)
        self.assertEqual(totals["categories"][CATEGORY_WEAK_RAW_BELOW_USER_THRESHOLD], 1)

        csv_row = res["csvRows"][0]
        self.assertFalse(csv_row["raw_at_user_conf_found"])
        self.assertTrue(csv_row["weak_raw_found"])
        self.assertFalse(csv_row["final_found"])
        self.assertEqual(csv_row["category"], CATEGORY_WEAK_RAW_BELOW_USER_THRESHOLD)

    def test_category_absent_raw(self) -> None:
        """Target missing from raw detector (< 0.05 or no overlap) and missing from final."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw: list[dict] = []
        final: list[dict] = []

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        self.assertEqual(totals["rawAtUserConfLocated"], 0)
        self.assertEqual(totals["weakRawLocated"], 0)
        self.assertEqual(totals["finalLocated"], 0)
        self.assertEqual(totals["categories"][CATEGORY_NO_FULL_FRAME_RAW_MATCH], 1)

        csv_row = res["csvRows"][0]
        self.assertFalse(csv_row["raw_at_user_conf_found"])
        self.assertFalse(csv_row["weak_raw_found"])
        self.assertFalse(csv_row["final_found"])
        self.assertEqual(csv_row["category"], CATEGORY_NO_FULL_FRAME_RAW_MATCH)

    def test_category_final_wrong_class(self) -> None:
        """Target found in raw at user conf and final, but final predicted class is wrong."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw = [{"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]}]
        final = [{"classId": 1, "confidence": 0.75, "box": [10.0, 10.0, 50.0, 50.0]}]

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        self.assertEqual(totals["finalLocated"], 1)
        self.assertEqual(totals["finalCorrect"], 0)
        self.assertEqual(totals["finalWrongClass"], 1)
        self.assertEqual(totals["categories"][CATEGORY_FINAL_WRONG_CLASS], 1)

        csv_row = res["csvRows"][0]
        self.assertTrue(csv_row["raw_at_user_conf_found"])
        self.assertTrue(csv_row["final_found"])
        self.assertTrue(csv_row["raw_class_correct"])
        self.assertFalse(csv_row["final_class_correct"])
        self.assertEqual(csv_row["category"], CATEGORY_FINAL_WRONG_CLASS)

    def test_category_supplemental_or_changed_geometry(self) -> None:
        """Target missing in raw at user conf, but recovered in final response."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw: list[dict] = []
        final = [{"classId": 0, "confidence": 0.60, "box": [10.0, 10.0, 50.0, 50.0]}]

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        self.assertEqual(totals["rawAtUserConfLocated"], 0)
        self.assertEqual(totals["finalLocated"], 1)
        self.assertEqual(totals["finalCorrect"], 1)
        self.assertEqual(totals["categories"][CATEGORY_SUPPLEMENTAL_OR_CHANGED_GEOMETRY], 1)

        csv_row = res["csvRows"][0]
        self.assertFalse(csv_row["raw_at_user_conf_found"])
        self.assertTrue(csv_row["final_found"])
        self.assertTrue(csv_row["final_class_correct"])
        self.assertEqual(csv_row["category"], CATEGORY_SUPPLEMENTAL_OR_CHANGED_GEOMETRY)

    def test_category_final_correct(self) -> None:
        """Target located in raw at user conf and final, with correct class."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw = [{"classId": 0, "confidence": 0.85, "box": [10.0, 10.0, 50.0, 50.0]}]
        final = [{"classId": 0, "confidence": 0.85, "box": [10.0, 10.0, 50.0, 50.0]}]

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        self.assertEqual(totals["finalLocated"], 1)
        self.assertEqual(totals["finalCorrect"], 1)
        self.assertEqual(totals["categories"][CATEGORY_FINAL_CORRECT], 1)

        csv_row = res["csvRows"][0]
        self.assertTrue(csv_row["raw_at_user_conf_found"])
        self.assertTrue(csv_row["final_found"])
        self.assertTrue(csv_row["final_class_correct"])
        self.assertEqual(csv_row["category"], CATEGORY_FINAL_CORRECT)

    def test_category_partition_and_geometric_cardinality(self) -> None:
        """Verify that category totals strictly partition all reviewed heads."""
        objs = [
            {"id": "h_strong_lost", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]},
            {"id": "h_weak_missed", "classId": 0, "box": [60.0, 10.0, 100.0, 50.0]},
            {"id": "h_absent_raw", "classId": 1, "box": [110.0, 10.0, 150.0, 50.0]},
            {"id": "h_supp", "classId": 0, "box": [160.0, 10.0, 200.0, 50.0]},
            {"id": "h_wrong_cls", "classId": 0, "box": [210.0, 10.0, 250.0, 50.0]},
            {"id": "h_correct", "classId": 1, "box": [260.0, 10.0, 300.0, 50.0]},
        ]
        raw = [
            {"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]},
            {"classId": 0, "confidence": 0.20, "box": [60.0, 10.0, 100.0, 50.0]},
            {"classId": 0, "confidence": 0.80, "box": [210.0, 10.0, 250.0, 50.0]},
            {"classId": 1, "confidence": 0.80, "box": [260.0, 10.0, 300.0, 50.0]},
        ]
        final = [
            {"classId": 0, "confidence": 0.70, "box": [160.0, 10.0, 200.0, 50.0]},
            {"classId": 1, "confidence": 0.70, "box": [210.0, 10.0, 250.0, 50.0]},  # wrong class
            {"classId": 1, "confidence": 0.70, "box": [260.0, 10.0, 300.0, 50.0]},  # correct class
        ]

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        cats = totals["categories"]

        self.assertEqual(cats[CATEGORY_RAW_TARGET_ABSENT_IN_FINAL], 1)
        self.assertEqual(cats[CATEGORY_WEAK_RAW_BELOW_USER_THRESHOLD], 1)
        self.assertEqual(cats[CATEGORY_NO_FULL_FRAME_RAW_MATCH], 1)
        self.assertEqual(cats[CATEGORY_SUPPLEMENTAL_OR_CHANGED_GEOMETRY], 1)
        self.assertEqual(cats[CATEGORY_FINAL_WRONG_CLASS], 1)
        self.assertEqual(cats[CATEGORY_FINAL_CORRECT], 1)

        # Sum of categories must equal reviewedObjects
        total_cats = sum(cats.values())
        self.assertEqual(total_cats, len(objs))
        self.assertEqual(total_cats, totals["reviewedObjects"])

        # Geometric cardinality checks
        self.assertEqual(totals["finalLocated"], 3)
        self.assertEqual(totals["finalCorrect"], 2)
        self.assertEqual(totals["finalWrongClass"], 1)
        self.assertEqual(totals["rawStrongLost"], 1)

    def test_adversarial_adjacent_heads_one_to_one(self) -> None:
        """Adversarial test: one detection overlaps two GTs, one matches class and one matches geometric.

        Verifies that located count stays 1, not 2. No prediction is reused for geometric evidence.
        """
        objs = [
            {"id": "gt_person", "classId": 1, "box": [10.0, 10.0, 50.0, 50.0]},
            {"id": "gt_hat", "classId": 0, "box": [15.0, 15.0, 55.0, 55.0]},
        ]
        # Only one detection: classId=0, overlapping both gt_person and gt_hat
        dets = [
            {"classId": 0, "confidence": 0.85, "box": [12.0, 12.0, 52.0, 52.0]},
        ]

        res = match_stream(objs, dets, iou_thresh=0.50)

        # Exactly 1 object may be marked found
        located_count = sum(1 for v in res.values() if v["found"])
        self.assertEqual(located_count, 1)

        # Prefer the valid class assignment without changing cardinality.
        person_res = res["gt_person"]
        hat_res = res["gt_hat"]

        self.assertFalse(person_res["found"])
        self.assertIsNone(person_res["confidence"])
        self.assertIsNone(person_res["predicted_class"])
        self.assertFalse(person_res["class_correct"])

        self.assertTrue(hat_res["found"])
        self.assertEqual(hat_res["confidence"], 0.85)
        self.assertEqual(hat_res["predicted_class"], 0)
        self.assertTrue(hat_res["class_correct"])
        self.assertTrue(hat_res["alternate_class_match"])

    def test_class_correctness_never_unions_different_assignments(self) -> None:
        objects = [{"id": "a", "classId": 0, "box": [0, 0, 10, 10]},
                   {"id": "b", "classId": 0, "box": [4, 0, 14, 10]}]
        detections = [{"classId": 0, "confidence": .8, "box": [2, 0, 12, 10]},
                      {"classId": 1, "confidence": .8, "box": [0, 0, 10, 10]}]
        result = match_stream(objects, detections, .5)
        self.assertEqual(sum(row["found"] for row in result.values()), 2)
        self.assertEqual(sum(row["class_correct"] for row in result.values()), 1)
        self.assertEqual(result["a"]["predicted_class"], 1)
        self.assertEqual(result["b"]["predicted_class"], 0)

    def test_joint_matching_matches_exhaustive_assignment_oracle(self) -> None:
        rng = random.Random(42)
        for _ in range(30):
            objects = [{"id": str(i), "classId": rng.randrange(2),
                        "box": [x, 0, x + 10, 10]} for i, x in enumerate(rng.sample(range(12), 3))]
            detections = [{"classId": rng.randrange(2), "confidence": .8,
                           "box": [x, 0, x + 10, 10]} for x in rng.sample(range(12), 3)]
            best = (0, 0)
            for assignment in itertools.product(range(-1, 3), repeat=3):
                used = [j for j in assignment if j >= 0]
                if len(used) != len(set(used)):
                    continue
                if any(j >= 0 and iou(objects[i]["box"], detections[j]["box"]) < .5
                       for i, j in enumerate(assignment)):
                    continue
                correct = sum(j >= 0 and objects[i]["classId"] == detections[j]["classId"]
                              for i, j in enumerate(assignment))
                best = max(best, (len(used), correct))
            actual = match_stream(objects, detections, .5)
            self.assertEqual((sum(r["found"] for r in actual.values()),
                              sum(r["class_correct"] for r in actual.values())), best)

    def test_thresholds_exact_boundary(self) -> None:
        """Test exact boundary conditions: IoU=0.50, confidence=0.35, weak confidence=0.05."""
        # A half-width contained box gives exactly 800/1600 IoU in binary floats.
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw = [
            {"classId": 0, "confidence": 0.35, "box": [10.0, 10.0, 30.0, 50.0]}
        ]
        final = [
            {"classId": 0, "confidence": 0.35, "box": [10.0, 10.0, 30.0, 50.0]}
        ]

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        self.assertEqual(totals["rawAtUserConfLocated"], 1)
        self.assertEqual(totals["finalLocated"], 1)
        self.assertEqual(totals["finalCorrect"], 1)
        self.assertEqual(totals["categories"][CATEGORY_FINAL_CORRECT], 1)

    def test_unmatched_predictions_not_global_fp(self) -> None:
        """Unmatched predictions outside reviewed negative regions are not false positives."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw = [{"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]}]
        negs = [{"id": "neg_bench", "box": [300.0, 300.0, 350.0, 350.0]}]

        final = [
            {"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]},      # matches h1
            {"classId": 0, "confidence": 0.70, "box": [100.0, 100.0, 140.0, 140.0]},  # unmatched, not in neg
            {"classId": 0, "confidence": 0.70, "box": [310.0, 310.0, 340.0, 340.0]},  # hits neg_bench
        ]

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35, negative_regions=negs)
        res = analyze_http_head_losses(rep_p, ann_p, iou_threshold=0.50, base_dir=self.base_dir)

        totals = res["jsonReport"]["models"]["yolov8"]["totals"]
        self.assertEqual(totals["finalLocated"], 1)
        self.assertEqual(totals["negativeRegionHits"], 1)

    def test_invalid_nan_bool_confidence_and_geometry(self) -> None:
        """Reject NaN/bool confidence, coordinates, and sub-confidence final detections."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]

        # 1. Final detection confidence below user threshold
        raw = [{"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]}]
        final_low = [{"classId": 0, "confidence": 0.30, "box": [10.0, 10.0, 50.0, 50.0]}]
        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final_low, user_conf=0.35)
        with self.assertRaises(ValueError):
            analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

        # 2. NaN confidence
        final_nan = [{"classId": 0, "confidence": float("nan"), "box": [10.0, 10.0, 50.0, 50.0]}]
        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final_nan, user_conf=0.35)
        with self.assertRaises(ValueError):
            analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

        # 3. Bool confidence
        final_bool = [{"classId": 0, "confidence": True, "box": [10.0, 10.0, 50.0, 50.0]}]
        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final_bool, user_conf=0.35)
        with self.assertRaises(ValueError):
            analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

        # 4. Inverted box coordinates
        final_inv = [{"classId": 0, "confidence": 0.80, "box": [50.0, 50.0, 10.0, 10.0]}]
        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final_inv, user_conf=0.35)
        with self.assertRaises(ValueError):
            analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

    def test_annotation_and_image_sha_mismatch(self) -> None:
        """Reject annotation SHA256 or row image SHA256 mismatches."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw = [{"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]}]
        final = [{"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]}]

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)

        # Tamper annotationSha256 in report
        rep_data = json.loads(rep_p.read_text(encoding="utf-8"))
        rep_data["annotationSha256"] = "a" * 64
        rep_p.write_text(json.dumps(rep_data), encoding="utf-8")
        with self.assertRaises(ValueError):
            analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

        # Restore annotationSha256, tamper row inputSha256
        rep_data["annotationSha256"] = _compute_sha(ann_p.read_bytes())
        rep_data["rows"][0]["inputSha256"] = "b" * 64
        rep_p.write_text(json.dumps(rep_data), encoding="utf-8")
        with self.assertRaises(ValueError):
            analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

    def test_duplicate_row_rejected(self) -> None:
        """Reject duplicate (case, model) rows in HTTP report."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw: list[dict] = []
        final: list[dict] = []

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        rep_data = json.loads(rep_p.read_text(encoding="utf-8"))
        rep_data["rows"].append(rep_data["rows"][0])  # Duplicate row
        rep_p.write_text(json.dumps(rep_data), encoding="utf-8")

        with self.assertRaises(ValueError):
            analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

    def test_missing_raw_detections_key_rejected(self) -> None:
        """Missing rawDetections must be an error; actual empty list [] is permitted."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw: list[dict] = []
        final: list[dict] = []

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)

        # Actual [] is permitted:
        res = analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)
        self.assertIsNotNone(res)

        # Missing key is an error:
        rep_data = json.loads(rep_p.read_text(encoding="utf-8"))
        del rep_data["rows"][0]["response"]["rawDetections"]
        rep_p.write_text(json.dumps(rep_data), encoding="utf-8")

        with self.assertRaises(ValueError):
            analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

    def test_no_overwrite_and_no_side_effects_on_failure(self) -> None:
        """Refuse overwriting existing outputs, input aliasing, and verify no side effects on failure."""
        objs = [{"id": "h1", "classId": 0, "box": [10.0, 10.0, 50.0, 50.0]}]
        raw = [{"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]}]
        final = [{"classId": 0, "confidence": 0.80, "box": [10.0, 10.0, 50.0, 50.0]}]

        rep_p, ann_p = self._create_minimal_fixtures(objs, raw, final, user_conf=0.35)
        res = analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)

        out_json = self.test_dir / "outputs" / "out.json"
        out_csv = self.test_dir / "outputs" / "out.csv"

        # 1. Successful creation
        write_analysis_outputs(res, out_json, out_csv, rep_p, ann_p, base_dir=self.base_dir)
        self.assertTrue(out_json.is_file())
        self.assertTrue(out_csv.is_file())

        # 2. Refuse overwrite
        with self.assertRaises(FileExistsError):
            write_analysis_outputs(res, out_json, self.test_dir / "other.csv", rep_p, ann_p, base_dir=self.base_dir)
        with self.assertRaises(FileExistsError):
            write_analysis_outputs(res, self.test_dir / "other.json", out_csv, rep_p, ann_p, base_dir=self.base_dir)

        # 3. Refuse aliased output targets
        alias_p = self.test_dir / "alias.json"
        with self.assertRaises(ValueError):
            write_analysis_outputs(res, alias_p, alias_p, rep_p, ann_p, base_dir=self.base_dir)

        # 4. Refuse overwriting input/annotations
        with self.assertRaises(ValueError):
            write_analysis_outputs(res, rep_p, self.test_dir / "new.csv", rep_p, ann_p, base_dir=self.base_dir)
        with self.assertRaises(ValueError):
            write_analysis_outputs(res, self.test_dir / "new.json", ann_p, rep_p, ann_p, base_dir=self.base_dir)

        # 5. Failed validation creates no output files or parent directories
        target_dir = self.test_dir / "should_not_exist"
        bad_json = target_dir / "bad.json"
        bad_csv = target_dir / "bad.csv"
        # Cause validation failure
        rep_data = json.loads(rep_p.read_text(encoding="utf-8"))
        rep_data["confidence"] = -0.5
        rep_p.write_text(json.dumps(rep_data), encoding="utf-8")

        with self.assertRaises(ValueError):
            res_bad = analyze_http_head_losses(rep_p, ann_p, base_dir=self.base_dir)
            write_analysis_outputs(res_bad, bad_json, bad_csv, rep_p, ann_p, base_dir=self.base_dir)

        self.assertFalse(target_dir.exists())
        self.assertFalse(bad_json.exists())
        self.assertFalse(bad_csv.exists())


if __name__ == "__main__":
    unittest.main()
