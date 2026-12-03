"""Contract and behavior test suite for backend/head_proposals.py.

Uses fake predictor fixtures and PIL images to verify:
1. Coordinate mapping and clipping to image boundaries.
2. Overlapping duplicates of different classes suppressed (class-agnostic merging).
3. Adjacent heads retained without accidental suppression.
4. Nested partial deduplication via IoS with center proximity check.
5. Invalid/NaN values, degenerate boxes, and out-of-range classes rejected.
6. Deterministic ordering across calls and candidate permutations.
7. Small image single region (<320px).
8. Confidence filtering and required predict arguments.
9. Output capping (max_det=300).
10. Wall timing, region count, and origin provenance retention.
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

from PIL import Image

CWD = Path(__file__).resolve().parents[1]
if str(CWD) not in sys.path:
    sys.path.insert(0, str(CWD))

from backend.head_proposals import (
    DEFAULT_IMGSZ,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_DET,
    DEFAULT_MIN_DIMENSION,
    DEFAULT_MIN_SCORE,
    DEFAULT_OVERLAP,
    compute_box_area,
    compute_ios,
    compute_iou,
    centers_sufficiently_close,
    infer_head_proposals,
    is_plausible_head_box,
    map_box_to_original,
    merge_head_proposals,
    normalize_head_box,
    plan_regions,
    propose_heads,
    should_run_supplemental_scans,
)


class FakePredictor:
    """Mock YOLO predictor tracking predict kwargs and returning configured boxes."""

    def __init__(self, region_responses=None, default_boxes=None):
        self.region_responses = region_responses or {}
        self.default_boxes = default_boxes or []
        self.calls = []

    def predict(self, image: Image.Image, **kwargs):
        self.calls.append({
            "image_size": image.size,
            "kwargs": copy.deepcopy(kwargs),
        })
        call_idx = len(self.calls) - 1
        dets = self.region_responses.get(call_idx, self.default_boxes)

        boxes = [d["box"] for d in dets]
        classes = [d["classId"] for d in dets]
        confs = [d["confidence"] for d in dets]

        result = MagicMock()
        result.boxes.xyxy.cpu.return_value.tolist.return_value = boxes
        result.boxes.cls.cpu.return_value.tolist.return_value = classes
        result.boxes.conf.cpu.return_value.tolist.return_value = confs
        return [result]


class HeadProposalsTests(unittest.TestCase):
    """Behavior and contract test cases for multi-head candidate proposal inference."""

    def setUp(self):
        # 600x800 standard fixture image (w=600, h=800)
        self.img_large = Image.new("RGB", (600, 800), color=(128, 128, 128))
        # Small fixture image below 320 threshold
        self.img_small = Image.new("RGB", (200, 200), color=(64, 64, 64))

    def test_coordinate_mapping_and_clipping(self):
        """Boxes detected on tile crops must map back to image space and clip to boundaries."""
        regions = plan_regions(self.img_large)
        self.assertEqual(len(regions), 5)

        # Region 4 is bottom-right tile:
        # width=600, overlap=0.20 -> x_start = int(round(600 * 0.8 / 2)) = 240
        # height=800, overlap=0.20 -> y_start = int(round(800 * 0.8 / 2)) = 320
        # region_4 = (240, 320, 600, 800)
        r4 = regions[4]
        self.assertEqual(r4, (240, 320, 600, 800))

        # Local tile box [10.0, 20.0, 50.0, 60.0] -> [250.0, 340.0, 290.0, 380.0]
        mapped = map_box_to_original([10.0, 20.0, 50.0, 60.0], r4, 600, 800)
        self.assertIsNotNone(mapped)
        self.assertEqual(mapped, [250.0, 340.0, 290.0, 380.0])

        # Tile box exceeding boundary: [300.0, 400.0, 400.0, 500.0]
        # x2=240+400=640 -> clipped to 600.0; y2=320+500=820 -> clipped to 800.0
        mapped_exceed = map_box_to_original([300.0, 400.0, 400.0, 500.0], r4, 600, 800)
        self.assertIsNotNone(mapped_exceed)
        self.assertEqual(mapped_exceed, [540.0, 720.0, 600.0, 800.0])

        # Negative tile box clipped to 0.0
        r0 = regions[0]  # (0, 0, 600, 800)
        mapped_neg = map_box_to_original([-20.0, -10.0, 50.0, 60.0], r0, 600, 800)
        self.assertIsNotNone(mapped_neg)
        self.assertEqual(mapped_neg, [0.0, 0.0, 50.0, 60.0])

        # Test full pipeline with fake predictor
        fake_model = FakePredictor(region_responses={
            4: [
                {"box": [10.0, 20.0, 50.0, 60.0], "classId": 0, "confidence": 0.80},
                {"box": [300.0, 400.0, 400.0, 500.0], "classId": 1, "confidence": 0.75},
            ]
        })
        res = propose_heads(fake_model, self.img_large)
        source_dets = res["source_candidates"]
        self.assertEqual(len(source_dets), 2)
        self.assertEqual(source_dets[0]["box"], [250.0, 340.0, 290.0, 380.0])
        self.assertEqual(source_dets[0]["origin"]["region_index"], 4)
        self.assertEqual(source_dets[0]["origin"]["region_box"], [240, 320, 600, 800])
        self.assertEqual(source_dets[0]["origin"]["tile_box"], [10.0, 20.0, 50.0, 60.0])
        self.assertEqual(source_dets[1]["box"], [540.0, 720.0, 600.0, 800.0])

    def test_overlapping_duplicates_different_class_suppressed(self):
        """Cross-tile duplicate boxes of DIFFERENT classes must be merged class-agnostically."""
        # Candidate A: class 0 (hat), confidence 0.85
        # Candidate B: class 1 (person), confidence 0.70, overlapping candidate A (IoU ~ 0.94)
        candidates = [
            {"box": [100.0, 100.0, 200.0, 200.0], "classId": 0, "confidence": 0.85},
            {"box": [102.0, 101.0, 198.0, 202.0], "classId": 1, "confidence": 0.70},
        ]
        merged = merge_head_proposals(candidates, iou_threshold=0.5)

        # If merge were class-aware, both would be retained.
        # In CLASS-AGNOSTIC merge, candidate B (class 1) is suppressed by candidate A (class 0).
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["classId"], 0)
        self.assertEqual(merged[0]["label"], "hat")
        self.assertEqual(merged[0]["confidence"], 0.85)
        self.assertEqual(merged[0]["box"], [100.0, 100.0, 200.0, 200.0])

    def test_adjacent_heads_retained(self):
        """Adjacent heads in close proximity must not be accidentally suppressed."""
        # Three heads side-by-side with slight overlap (5px, IoU ~0.04 < 0.5, IoS ~0.08 < 0.85):
        # Head 1: [100, 100, 160, 160] (w=60, h=60)
        # Head 2: [155, 100, 215, 160] (w=60, h=60)
        # Head 3: [210, 100, 270, 160] (w=60, h=60)
        candidates = [
            {"box": [100.0, 100.0, 160.0, 160.0], "classId": 0, "confidence": 0.82},
            {"box": [155.0, 100.0, 215.0, 160.0], "classId": 1, "confidence": 0.79},
            {"box": [210.0, 100.0, 270.0, 160.0], "classId": 0, "confidence": 0.75},
        ]
        merged = merge_head_proposals(candidates, iou_threshold=0.5)
        self.assertEqual(len(merged), 3)

    def test_nested_partial_dedup(self):
        """IoS deduplication suppresses nested partial tile cuts only when centers are close."""
        # Full head proposal from image: [100, 100, 200, 200], area 10000, center (150, 150)
        # Truncated partial proposal from tile edge: [100, 100, 150, 150], area 2500, center (125, 125)
        # IoU = 2500 / 10000 = 0.25 (< 0.5 threshold) -> IoU alone would NOT suppress it!
        # IoS = 2500 / 2500 = 1.0 (>= 0.85 threshold).
        # Center dist = hypot(25, 25) = 35.35 <= 0.5 * hypot(50, 50) = 35.355.
        candidates = [
            {"box": [100.0, 100.0, 200.0, 200.0], "classId": 0, "confidence": 0.88},
            {"box": [100.0, 100.0, 150.0, 150.0], "classId": 0, "confidence": 0.65},
        ]
        # With IoS enabled (default 0.85):
        merged = merge_head_proposals(candidates, iou_threshold=0.5, ios_threshold=0.85)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["confidence"], 0.88)

        # Counter-case: IoS >= 0.85 but centers are far apart (avoid suppressing neighboring heads)
        # Large candidate: [100, 100, 300, 300], area 40000, center (200, 200)
        # Small head candidate near corner: [230, 120, 290, 180], area 3600, center (260, 150)
        # IoS = 1.0, but center dist = hypot(60, -50) = 78.1 > 0.5 * hypot(60, 60) = 42.4
        corner_case_candidates = [
            {"box": [100.0, 100.0, 300.0, 300.0], "classId": 0, "confidence": 0.90},
            {"box": [230.0, 120.0, 290.0, 180.0], "classId": 1, "confidence": 0.75},
        ]
        merged_corner = merge_head_proposals(corner_case_candidates, iou_threshold=0.5, ios_threshold=0.85)
        self.assertEqual(len(merged_corner), 2)

        # When ios_threshold is None, the nested partial candidate with IoU=0.25 is retained
        merged_no_ios = merge_head_proposals(candidates, iou_threshold=0.5, ios_threshold=None)
        self.assertEqual(len(merged_no_ios), 2)

    def test_invalid_and_nan_rejected(self):
        """Non-finite numbers, degenerate boxes, and invalid class IDs must be rejected."""
        invalid_candidates = [
            {"box": [float("nan"), 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.8},
            {"box": [10.0, float("inf"), 50.0, 50.0], "classId": 0, "confidence": 0.8},
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": float("nan")},
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": float("inf")},
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": -0.5},
            {"box": [50.0, 10.0, 10.0, 50.0], "classId": 0, "confidence": 0.8},  # x2 <= x1
            {"box": [10.0, 50.0, 50.0, 50.0], "classId": 0, "confidence": 0.8},  # y2 <= y1
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 2, "confidence": 0.8},  # classId 2
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": -1, "confidence": 0.8},  # classId -1
            "not a dict",
            {"box": [10.0, 10.0, 50.0]},  # malformed box
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.85},  # VALID
        ]
        merged = merge_head_proposals(invalid_candidates, min_score=0.05)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["confidence"], 0.85)

        # map_box_to_original reject checks
        self.assertIsNone(map_box_to_original([float("nan"), 0, 10, 10], (0, 0, 100, 100), 100, 100))
        self.assertIsNone(map_box_to_original([10, 10, 5, 20], (0, 0, 100, 100), 100, 100))

    def test_deterministic_order(self):
        """Merging produces the exact same deterministic ordering across candidate permutations."""
        candidates = [
            {"box": [20.0, 20.0, 60.0, 60.0], "classId": 0, "confidence": 0.80},
            {"box": [100.0, 100.0, 140.0, 140.0], "classId": 1, "confidence": 0.80},
            {"box": [200.0, 200.0, 240.0, 240.0], "classId": 0, "confidence": 0.90},
            {"box": [300.0, 300.0, 340.0, 340.0], "classId": 1, "confidence": 0.70},
        ]
        res1 = merge_head_proposals(candidates)
        res2 = merge_head_proposals(list(reversed(candidates)))
        res3 = merge_head_proposals([candidates[1], candidates[3], candidates[0], candidates[2]])

        boxes1 = [d["box"] for d in res1]
        boxes2 = [d["box"] for d in res2]
        boxes3 = [d["box"] for d in res3]

        self.assertEqual(boxes1, boxes2)
        self.assertEqual(boxes1, boxes3)
        # Highest score candidate must be first
        self.assertEqual(res1[0]["confidence"], 0.90)

        # Repeated plan_regions is deterministic
        regions_a = plan_regions(self.img_large)
        regions_b = plan_regions(self.img_large)
        self.assertEqual(regions_a, regions_b)

    def test_small_image_single_region(self):
        """Images smaller than 320px in either dimension use a single full-image region."""
        # 200x200 image
        regions_small = plan_regions(self.img_small, min_dimension=320)
        self.assertEqual(len(regions_small), 1)
        self.assertEqual(regions_small[0], (0, 0, 200, 200))

        # Asymmetric image: width 250 (<320), height 400 (>=320)
        img_asym = Image.new("RGB", (250, 400))
        regions_asym = plan_regions(img_asym, min_dimension=320)
        self.assertEqual(len(regions_asym), 1)
        self.assertEqual(regions_asym[0], (0, 0, 250, 400))

        # propose_heads on small image calls predict exactly once
        fake_model = FakePredictor(default_boxes=[
            {"box": [10.0, 10.0, 40.0, 40.0], "classId": 0, "confidence": 0.77}
        ])
        res = propose_heads(fake_model, self.img_small)
        self.assertEqual(res["region_count"], 1)
        self.assertEqual(len(fake_model.calls), 1)
        self.assertEqual(len(res["merged_detections"]), 1)

    def test_confidence_filtering_and_required_predict_args(self):
        """Predict arguments must include conf>=.05, imgsz=960, iou=.7, max_det=300, rect=False, device."""
        fake_model = FakePredictor(default_boxes=[
            {"box": [10.0, 10.0, 40.0, 40.0], "classId": 0, "confidence": 0.10},  # below min_score 0.20
            {"box": [60.0, 60.0, 90.0, 90.0], "classId": 1, "confidence": 0.45},  # above min_score 0.20
        ])
        res = propose_heads(
            fake_model,
            self.img_large,
            imgsz=960,
            conf=0.08,
            min_score=0.20,
            device="cpu",
        )
        # Verify call kwargs on all 5 regions
        self.assertEqual(len(fake_model.calls), 5)
        for call in fake_model.calls:
            kwargs = call["kwargs"]
            self.assertEqual(kwargs["conf"], 0.08)
            self.assertEqual(kwargs["imgsz"], 960)
            self.assertEqual(kwargs["iou"], 0.7)
            self.assertEqual(kwargs["max_det"], 300)
            self.assertFalse(kwargs["rect"])
            self.assertEqual(kwargs["device"], "cpu")

        # Verify confidence filtering: 0.10 was discarded, only 0.45 retained
        for det in res["source_candidates"]:
            self.assertGreaterEqual(det["confidence"], 0.20)
        for det in res["merged_detections"]:
            self.assertGreaterEqual(det["confidence"], 0.20)

        # Clamping conf < 0.05
        fake_model_clamp = FakePredictor()
        propose_heads(fake_model_clamp, self.img_small, conf=0.01)
        self.assertEqual(fake_model_clamp.calls[0]["kwargs"]["conf"], 0.05)

    def test_output_cap_300(self):
        """Merged output must be capped at max_det=300."""
        # 400 distinct non-overlapping candidates
        many_candidates = [
            {
                "box": [float(i * 2), float(i * 2), float(i * 2 + 1), float(i * 2 + 1)],
                "classId": 0,
                "confidence": 0.50 + (i % 100) * 0.001,
            }
            for i in range(400)
        ]
        merged = merge_head_proposals(many_candidates, max_det=300)
        self.assertEqual(len(merged), 300)

    def test_custom_max_det_is_forwarded_to_each_region(self):
        fake_model = FakePredictor(default_boxes=[
            {"box": [10.0, 10.0, 40.0, 40.0], "classId": 1, "confidence": 0.80}
        ])
        propose_heads(fake_model, self.img_large, max_det=400, device="cpu")
        self.assertEqual(len(fake_model.calls), 5)
        self.assertTrue(all(call["kwargs"]["max_det"] == 400 for call in fake_model.calls))

    def test_timing_and_return_structure(self):
        """Result dict must contain source candidates, merged detections, wall timing, and region count."""
        fake_model = FakePredictor(default_boxes=[
            {"box": [10.0, 10.0, 40.0, 40.0], "classId": 0, "confidence": 0.88}
        ])
        res = propose_heads(fake_model, self.img_large)

        self.assertIn("source_candidates", res)
        self.assertIn("merged_detections", res)
        self.assertIn("detections", res)
        self.assertIn("inference_wall_timing_ms", res)
        self.assertIn("latency_ms", res)
        self.assertIn("region_count", res)
        self.assertIn("regions", res)

        self.assertEqual(res["region_count"], 5)
        self.assertGreaterEqual(res["inference_wall_timing_ms"], 0.0)
        self.assertEqual(res["merged_detections"], res["detections"])
        # Probability remains YOLO confidence, label is 'hat' or 'person'
        for det in res["merged_detections"]:
            self.assertEqual(det["confidence"], 0.88)
            self.assertEqual(det["label"], "hat")
            self.assertEqual(det["classId"], 0)

    def test_oversized_torso_box_normalized_or_rejected(self):
        """Oversized torso/vest and full-body boxes must be rejected; genuine heads preserved."""
        # Case 1: Taller torso/full-body box (w=60, h=160, aspect=0.375 < 0.45)
        # Conservative finite geometry: do NOT invent or shrink a torso box into a head; reject it.
        torso_box = [100.0, 100.0, 160.0, 260.0]
        self.assertIsNone(normalize_head_box(torso_box))

        # Case 2: Clearly broad clothing/background box (w/h = 200/80 = 2.5 > 1.55)
        broad_clothing = [50.0, 100.0, 250.0, 180.0]
        self.assertIsNone(normalize_head_box(broad_clothing))

        # Case 3: Genuine head rectangle (aspect in [0.45, 1.55]) is preserved (geometry invariant)
        valid_head = [240.0, 100.0, 340.0, 220.0]  # w=100, h=120, aspect=0.833
        norm_valid = normalize_head_box(valid_head, image_width=547, image_height=365)
        self.assertIsNotNone(norm_valid)
        self.assertEqual(norm_valid, valid_head)

        # Case 4: Full-body candidate spanning image context (>85% dimensions or >50% area) rejected
        full_body = [10.0, 10.0, 500.0, 340.0]  # in 547x365 image
        self.assertIsNone(normalize_head_box(full_body, image_width=547, image_height=365))

        # Case 5: Boundary clipping invariant: coordinates out of bounds clipped to image frame
        out_of_bounds = [-15.0, -10.0, 80.0, 90.0]
        clipped = normalize_head_box(out_of_bounds, image_width=547, image_height=365)
        self.assertIsNotNone(clipped)
        self.assertEqual(clipped, [0.0, 0.0, 80.0, 90.0])

    def test_nested_duplicate_suppressed_even_if_classes_differ(self):
        """Tiny proposals nested inside a stronger normalized head box must be suppressed even if classes differ."""
        # Stronger normalized head box (e.g. hat, conf=0.85, class 0)
        strong_head = {"box": [240.0, 95.0, 310.0, 165.0], "classId": 0, "confidence": 0.85}
        # Nested tiny person box (like coordinator probe [257.8, 102.1, 278.7, 126.9], conf=0.60, class 1)
        tiny_person = {"box": [257.8, 102.1, 278.7, 126.9], "classId": 1, "confidence": 0.60}

        merged = merge_head_proposals([strong_head, tiny_person], iou_threshold=0.5, ios_threshold=0.85)
        # Tiny person proposal must be suppressed; only strong head proposal survives
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["classId"], 0)
        self.assertEqual(merged[0]["label"], "hat")
        self.assertEqual(merged[0]["confidence"], 0.85)

    def test_small_distant_head_retained_in_proposal_output(self):
        """Small distant heads in image interior must be retained and not discarded as undersized."""
        small_distant_head = [200.0, 150.0, 214.0, 165.0]  # w=14, h=15
        self.assertTrue(is_plausible_head_box(small_distant_head))
        norm = normalize_head_box(small_distant_head)
        self.assertIsNotNone(norm)

        fake_model = FakePredictor(region_responses={0: [
            {"box": small_distant_head, "classId": 1, "confidence": 0.38}
        ]})
        res = propose_heads(fake_model, self.img_large, min_score=0.05)
        self.assertEqual(len(res["merged_detections"]), 1)
        self.assertEqual(res["merged_detections"][0]["confidence"], 0.38)
        self.assertEqual(res["merged_detections"][0]["rawConfidence"], 0.38)

    def test_finite_validation_and_box_normalization(self):
        """Non-finite coordinates, inverted boxes, and malformed structures are rejected."""
        # Non-finite values in normalize_head_box
        self.assertIsNone(normalize_head_box([float("nan"), 10.0, 50.0, 50.0]))
        self.assertIsNone(normalize_head_box([10.0, float("inf"), 50.0, 50.0]))
        self.assertIsNone(normalize_head_box([10.0, 10.0, float("-inf"), 50.0]))
        self.assertIsNone(normalize_head_box([10.0, 10.0, 50.0, float("nan")]))

        # Malformed length and non-numeric types
        self.assertIsNone(normalize_head_box([10.0, 10.0, 50.0]))
        self.assertIsNone(normalize_head_box([10.0, 10.0, 50.0, 50.0, 60.0]))
        self.assertIsNone(normalize_head_box("invalid_box"))  # type: ignore
        self.assertIsNone(normalize_head_box([10.0, "bad", 50.0, 50.0]))  # type: ignore

        # Inverted or degenerate bounds (x2 <= x1 or y2 <= y1)
        self.assertIsNone(normalize_head_box([50.0, 10.0, 10.0, 50.0]))
        self.assertIsNone(normalize_head_box([10.0, 50.0, 50.0, 10.0]))
        self.assertIsNone(normalize_head_box([50.0, 50.0, 50.0, 50.0]))

        # Finite valid box normalization returns float coordinates
        valid = normalize_head_box([10, 20, 70, 80])
        self.assertEqual(valid, [10.0, 20.0, 70.0, 80.0])
        self.assertTrue(all(isinstance(c, float) for c in valid))

    def test_confidence_and_provenance_preservation(self):
        """Raw YOLO confidence, classId binary 0/1, provenance and caller inputs are preserved without mutation."""
        exact_conf = 0.876543210987
        exact_raw_conf = 0.912345678901
        candidate_input = [
            {
                "box": [100.0, 100.0, 160.0, 160.0],
                "classId": 0,
                "confidence": exact_conf,
                "rawConfidence": exact_raw_conf,
                "rawClassId": 0,
                "origin": {"region_index": 2, "region_tag": "top_right"},
            },
            {
                "box": [300.0, 300.0, 360.0, 360.0],
                "classId": 1,
                "confidence": 0.7654321,
                "origin": {"region_index": 4, "region_tag": "bottom_right"},
            },
        ]
        caller_copy = copy.deepcopy(candidate_input)

        merged = merge_head_proposals(candidate_input)

        # Ensure caller input was NOT mutated in-place
        self.assertEqual(candidate_input, caller_copy)

        # Verify preserved confidences and binary class semantics
        self.assertEqual(len(merged), 2)
        det0 = merged[0]
        self.assertEqual(det0["classId"], 0)
        self.assertEqual(det0["rawClassId"], 0)
        self.assertEqual(det0["label"], "hat")
        self.assertAlmostEqual(det0["confidence"], exact_conf, places=9)
        self.assertAlmostEqual(det0["rawConfidence"], exact_raw_conf, places=9)
        self.assertEqual(det0["origin"]["region_tag"], "top_right")

        det1 = merged[1]
        self.assertEqual(det1["classId"], 1)
        self.assertEqual(det1["label"], "person")
        self.assertAlmostEqual(det1["confidence"], 0.7654321, places=7)
        self.assertAlmostEqual(det1["rawConfidence"], 0.7654321, places=7)

    def test_nested_same_head_fragment_removal(self):
        """Nested same-head fragments are removed when well-contained and substantially smaller."""
        # Larger candidate head (e.g. hat detected on head, 80x80, area 6400, center 140, 140)
        head_cand = {
            "box": [100.0, 100.0, 180.0, 180.0],
            "classId": 0,
            "confidence": 0.85,
        }
        # Nested fragment candidate (e.g. inner face feature, 25x25, area 625, center 135, 135)
        # Well-contained inside head_cand (IoS = 1.0 >= 0.85, center dist = hypot(5, 5) = 7.07 <= 0.60 * 35.35 = 21.2)
        nested_fragment = {
            "box": [122.5, 122.5, 147.5, 147.5],
            "classId": 1,
            "confidence": 0.62,
        }

        merged = merge_head_proposals([head_cand, nested_fragment], iou_threshold=0.5, ios_threshold=0.85)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["confidence"], 0.85)
        self.assertEqual(merged[0]["classId"], 0)

    def test_adjacent_small_heads_safeguard(self):
        """Close adjacent small heads must be preserved without accidental mutual suppression."""
        # Three small heads of workers standing side-by-side in distance
        # Each box ~18x20, centers spaced by 20-22px (nearly touching or tiny gap)
        worker_a = {"box": [200.0, 150.0, 218.0, 170.0], "classId": 0, "confidence": 0.72}
        worker_b = {"box": [220.0, 150.0, 238.0, 170.0], "classId": 1, "confidence": 0.70}
        worker_c = {"box": [240.0, 150.0, 258.0, 170.0], "classId": 0, "confidence": 0.68}

        merged = merge_head_proposals([worker_a, worker_b, worker_c], iou_threshold=0.5, ios_threshold=0.85)
        self.assertEqual(len(merged), 3)

        # Touching/slight overlap case (3px horizontal overlap, IoS ~0.12 << 0.85):
        head1 = {"box": [100.0, 100.0, 125.0, 125.0], "classId": 0, "confidence": 0.80}
        head2 = {"box": [122.0, 100.0, 147.0, 125.0], "classId": 1, "confidence": 0.75}
        merged_touching = merge_head_proposals([head1, head2], iou_threshold=0.5, ios_threshold=0.85)
        self.assertEqual(len(merged_touching), 2)

    def test_closeup_head_preservation(self):
        """Genuine closeup heads covering significant image frame are preserved and not rejected."""
        # Closeup head in 600x800 image: 300 wide, 350 high (aspect = 300/350 = 0.857)
        # Area = 105,000 <= 50% of 480,000; w <= 0.85*600 (510); h <= 0.85*800 (680)
        closeup_head = [150.0, 100.0, 450.0, 450.0]
        norm = normalize_head_box(closeup_head, image_width=600, image_height=800)
        self.assertIsNotNone(norm)
        self.assertEqual(norm, closeup_head)

        fake_model = FakePredictor(region_responses={0: [
            {"box": closeup_head, "classId": 0, "confidence": 0.92}
        ]})
        res = propose_heads(fake_model, self.img_large)
        self.assertEqual(len(res["merged_detections"]), 1)
        self.assertEqual(res["merged_detections"][0]["confidence"], 0.92)
        self.assertEqual(res["merged_detections"][0]["label"], "hat")
        self.assertEqual(res["merged_detections"][0]["box"], closeup_head)

    def test_tiny_distant_head_aspect_retention(self):
        """Tiny distant heads with aspect ratio down to 0.40 must be preserved, while larger torsos stay rejected."""
        # Tiny distant head (w=8, h=19, short_side=8 <= 40, aspect = 0.421 in [0.40, 1.60])
        tiny_head = [100.0, 100.0, 108.0, 119.0]
        norm = normalize_head_box(tiny_head)
        self.assertIsNotNone(norm)
        self.assertEqual(norm, tiny_head)

        # Merge retention for tiny head
        cand = {"box": tiny_head, "classId": 0, "confidence": 0.42}
        merged = merge_head_proposals([cand])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["box"], tiny_head)

        # Sub-0.40 elongated box (w=8, h=25, aspect = 0.32 < 0.40) must be rejected even when tiny
        overly_tall_tiny = [100.0, 100.0, 108.0, 125.0]
        self.assertIsNone(normalize_head_box(overly_tall_tiny))

    def test_frame_edge_clipped_head_preservation(self):
        """Genuine head truncated by the frame boundary is preserved at exact boundary rather than discarded."""
        # Unclipped box [992, 200, 1008, 220] in 1000x800 image: orig_w=16, orig_h=20, orig_aspect=0.80
        # Post-clipping box is [992.0, 200.0, 1000.0, 220.0]: w=8, h=20, aspect=0.40
        edge_head = [992.0, 200.0, 1008.0, 220.0]
        norm = normalize_head_box(edge_head, image_width=1000, image_height=800)
        self.assertIsNotNone(norm)
        self.assertEqual(norm, [992.0, 200.0, 1000.0, 220.0])

    def test_tile_rescue_provenance_preserved_in_merge(self):
        """When a tile candidate is merged into a higher-scoring overlapping box, tile provenance is preserved."""
        # Higher-scoring candidate from full frame
        full_cand = {
            "box": [100.0, 100.0, 125.0, 125.0],
            "classId": 0,
            "confidence": 0.55,
            "origin": {"region_index": 0, "region_tag": "full"},
        }
        # Slightly lower-scoring candidate from edge/interior tile with highres_corner provenance
        tile_cand = {
            "box": [101.0, 100.0, 126.0, 125.0],
            "classId": 0,
            "confidence": 0.50,
            "origin": {"region_index": 5, "region_tag": "edge_left", "method": "highres_corner"},
        }

        merged = merge_head_proposals([full_cand, tile_cand], iou_threshold=0.5)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["confidence"], 0.55)
        # Provenance must retain method 'highres_corner' from the tile confirmation
        self.assertEqual(merged[0]["origin"].get("method"), "highres_corner")

    def test_full_frame_geometry_wins_over_higher_score_tile_duplicate(self):
        """A clipped tile must not replace a complete overlapping full-frame head."""
        full = {
            "box": [100.0, 100.0, 150.0, 160.0],
            "classId": 1,
            "confidence": 0.40,
            "origin": {"region_index": 0, "region_tag": "full", "region_box": [0, 0, 600, 800]},
        }
        clipped = {
            "box": [100.0, 100.0, 148.0, 158.0],
            "classId": 0,
            "confidence": 0.95,
            "origin": {"region_index": 2, "region_tag": "top_right", "region_box": [240, 0, 600, 480]},
        }
        merged = merge_head_proposals([clipped, full], iou_threshold=0.5)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["box"], full["box"])
        self.assertEqual(merged[0]["classId"], 1)

    def test_non_overlapping_tile_head_is_not_lost_to_full_frame_priority(self):
        """Source priority only affects duplicates; a separate tile head remains visible."""
        full = {
            "box": [100.0, 100.0, 150.0, 160.0],
            "classId": 1,
            "confidence": 0.40,
            "origin": {"region_tag": "full"},
        }
        tile_head = {
            "box": [420.0, 100.0, 470.0, 160.0],
            "classId": 0,
            "confidence": 0.20,
            "origin": {"region_tag": "top_right", "region_box": [240, 0, 600, 480]},
        }
        merged = merge_head_proposals([full, tile_head], iou_threshold=0.5)
        self.assertEqual(len(merged), 2)

    def test_plan_regions_9_tiles_with_edge_regions(self):
        """plan_regions with include_edge_regions=True produces 9 tiles covering interior and edges."""
        regions = plan_regions(self.img_large, include_edge_regions=True)
        self.assertEqual(len(regions), 9)
        # 0: full, 1-4: quadrants, 5-8: edge/interior tiles
        self.assertEqual(regions[0], (0, 0, 600, 800))
        # Verify edge_left, edge_right, edge_top, edge_bottom are present
        edge_left = regions[5]
        edge_right = regions[6]
        edge_top = regions[7]
        edge_bottom = regions[8]
        # edge_top covers x in [150, 450], y in [0, 480]
        self.assertEqual(edge_top, (150, 0, 450, 480))
        # edge_bottom covers x in [150, 450], y in [320, 800]
        self.assertEqual(edge_bottom, (150, 320, 450, 800))

    def test_should_run_supplemental_scans_no_detections_enabled(self):
        """No baseline detections must enable supplemental scans."""
        enabled_none, reason_none = should_run_supplemental_scans((800, 600), None)
        self.assertTrue(enabled_none)
        self.assertIn("missing", reason_none.lower())

        enabled_empty, reason_empty = should_run_supplemental_scans((800, 600), [])
        self.assertTrue(enabled_empty)
        self.assertIn("missing", reason_empty.lower())

    def test_should_run_supplemental_scans_tiny_or_edge_candidate_enabled(self):
        """Tiny candidate (short side <= 40 px) or edge-touching candidate must enable supplemental scans."""
        cand_normal = {
            "box": [100.0, 100.0, 180.0, 180.0],
            "classId": 0,
            "confidence": 0.85,
        }
        # Tiny candidate box: short side <= 40 px (w=30, h=35 -> short_side=30)
        cand_tiny = {
            "box": [200.0, 200.0, 230.0, 235.0],
            "classId": 1,
            "confidence": 0.75,
        }
        enabled_tiny, reason_tiny = should_run_supplemental_scans((800, 600), [cand_normal, cand_tiny])
        self.assertTrue(enabled_tiny)
        self.assertIn("tiny", reason_tiny.lower())

        # Edge-touching candidate box: touches boundary x1=0.0
        cand_edge = {
            "box": [0.0, 150.0, 70.0, 220.0],
            "classId": 0,
            "confidence": 0.80,
        }
        enabled_edge, reason_edge = should_run_supplemental_scans((800, 600), [cand_normal, cand_edge])
        self.assertTrue(enabled_edge)
        self.assertIn("edge", reason_edge.lower())

    def test_should_run_supplemental_scans_two_ordinary_interior_boxes_disabled(self):
        """Two clearly confident ordinary interior boxes in a standard frame must disable supplemental scans."""
        cand1 = {
            "box": [100.0, 100.0, 180.0, 180.0],
            "classId": 0,
            "confidence": 0.85,
        }
        cand2 = {
            "box": [300.0, 250.0, 390.0, 340.0],
            "classId": 1,
            "confidence": 0.80,
        }
        enabled, reason = should_run_supplemental_scans((800, 600), [cand1, cand2])
        self.assertFalse(enabled)
        self.assertIn("confident", reason.lower())

    def test_should_run_supplemental_scans_small_image_enabled(self):
        """Small image frame must enable supplemental scans regardless of candidate boxes."""
        cand1 = {
            "box": [20.0, 20.0, 80.0, 80.0],
            "classId": 0,
            "confidence": 0.85,
        }
        cand2 = {
            "box": [100.0, 100.0, 160.0, 160.0],
            "classId": 1,
            "confidence": 0.80,
        }
        # Explicit (200, 200) tuple size
        enabled_tuple, reason_tuple = should_run_supplemental_scans((200, 200), [cand1, cand2])
        self.assertTrue(enabled_tuple)
        self.assertIn("small", reason_tuple.lower())

        # PIL Image fixture (200, 200)
        enabled_img, reason_img = should_run_supplemental_scans(self.img_small, [cand1, cand2])
        self.assertTrue(enabled_img)
        self.assertIn("small", reason_img.lower())

    def test_should_run_supplemental_scans_low_resolution_frame_enabled(self):
        """Low-resolution frames must scan tiles even with two ordinary boxes."""
        cand1 = {
            "box": [146.0, 173.0, 224.0, 270.0],
            "classId": 1,
            "confidence": 0.57,
        }
        cand2 = {
            "box": [296.0, 89.0, 362.0, 186.0],
            "classId": 1,
            "confidence": 0.49,
        }
        enabled, reason = should_run_supplemental_scans((408, 498), [cand1, cand2])
        self.assertTrue(enabled)
        self.assertEqual(reason, "small_resolution_frame")

    def test_plan_regions_full_frame_only_returns_one_region(self):
        """plan_regions with full_frame_only=True must return exactly [full_image]."""
        # Large image (600x800) which would normally yield 5 regions
        regions = plan_regions(self.img_large, full_frame_only=True)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0], (0, 0, 600, 800))

        # Size tuple (1280, 720)
        regions_tuple = plan_regions((1280, 720), full_frame_only=True)
        self.assertEqual(len(regions_tuple), 1)
        self.assertEqual(regions_tuple[0], (0, 0, 1280, 720))

        # Even with highres_corners=True and include_edge_regions=True, full_frame_only takes precedence
        regions_flags = plan_regions(
            self.img_large,
            highres_corners=True,
            include_edge_regions=True,
            full_frame_only=True,
        )
        self.assertEqual(len(regions_flags), 1)
        self.assertEqual(regions_flags[0], (0, 0, 600, 800))

        # Default full_frame_only=False preserves 5 regions for standard image
        regions_default = plan_regions(self.img_large)
        self.assertEqual(len(regions_default), 5)

    def test_propose_heads_full_frame_only_invokes_fake_predictor_once(self):
        """propose_heads with full_frame_only=True must run exactly one full-frame prediction."""
        fake_model = FakePredictor(default_boxes=[
            {"box": [100.0, 100.0, 150.0, 150.0], "classId": 0, "confidence": 0.88}
        ])
        res = propose_heads(
            fake_model,
            self.img_large,
            full_frame_only=True,
            highres_corners=True,  # should be bypassed when full_frame_only=True
        )
        # Predictor must be invoked exactly once
        self.assertEqual(len(fake_model.calls), 1)
        self.assertEqual(fake_model.calls[0]["image_size"], (600, 800))
        # Result metadata
        self.assertEqual(res["region_count"], 1)
        self.assertEqual(res["regions"], [(0, 0, 600, 800)])
        self.assertTrue(res.get("full_frame_only"))
        self.assertTrue(res.get("fullFrameOnly"))
        # Detection mapping
        self.assertEqual(len(res["merged_detections"]), 1)
        self.assertEqual(res["merged_detections"][0]["confidence"], 0.88)
        self.assertEqual(res["merged_detections"][0]["box"], [100.0, 100.0, 150.0, 150.0])

        # Default full_frame_only=False invokes predictor on all 5 regions
        fake_model_default = FakePredictor()
        res_default = propose_heads(fake_model_default, self.img_large)
        self.assertEqual(len(fake_model_default.calls), 5)
        self.assertEqual(res_default["region_count"], 5)
        self.assertFalse(res_default.get("full_frame_only", False))
        self.assertFalse(res_default.get("fullFrameOnly", False))

    def test_app_call_propose_heads_wiring(self):
        """_call_propose_heads passes full_frame_only=True when confident baseline detections are present."""
        from backend.app import _call_propose_heads

        cand1 = {"box": [100.0, 100.0, 180.0, 180.0], "classId": 0, "confidence": 0.85}
        cand2 = {"box": [300.0, 250.0, 390.0, 340.0], "classId": 1, "confidence": 0.80}

        fake_model = FakePredictor()
        # When confident baseline detections are present and supplemental scans say false:
        res = _call_propose_heads(fake_model, self.img_large, 0.05, "cpu", baseline_detections=[cand1, cand2])
        self.assertEqual(len(fake_model.calls), 1)
        self.assertEqual(res["region_count"], 1)
        self.assertTrue(res.get("fullFrameOnly"))
        self.assertIn("supplemental_scans", res)
        self.assertFalse(res["supplemental_scans"]["enabled"])
        self.assertTrue(res["supplemental_scans"]["fullFrameOnly"])
        self.assertIn("confident", res["supplemental_scans"]["reason"].lower())

        # When baseline detections contain a tiny candidate box, supplemental scans are enabled:
        cand_tiny = {"box": [200.0, 200.0, 230.0, 235.0], "classId": 1, "confidence": 0.75}
        fake_model_supp = FakePredictor()
        res_supp = _call_propose_heads(fake_model_supp, self.img_large, 0.05, "cpu", baseline_detections=[cand1, cand_tiny])
        self.assertFalse(res_supp.get("fullFrameOnly"))
        self.assertTrue(res_supp["supplemental_scans"]["enabled"])
        self.assertFalse(res_supp["supplemental_scans"]["fullFrameOnly"])
        self.assertIn("tiny", res_supp["supplemental_scans"]["reason"].lower())
        # Tiling should run (>= 5 regions)
        self.assertGreaterEqual(res_supp["region_count"], 5)
        self.assertGreaterEqual(len(fake_model_supp.calls), 5)

        # When baseline detections are None, supplemental scans are enabled and full_frame_only is False:
        fake_model_none = FakePredictor()
        res_none = _call_propose_heads(fake_model_none, self.img_large, 0.05, "cpu", baseline_detections=None)
        self.assertFalse(res_none.get("fullFrameOnly"))
        self.assertTrue(res_none["supplemental_scans"]["enabled"])
        self.assertFalse(res_none["supplemental_scans"]["fullFrameOnly"])
        self.assertGreaterEqual(res_none["region_count"], 5)

        # Wide/high-resolution frames keep the supplemental scan even when the
        # first pass already has two ordinary detections.
        wide_image = Image.new("RGB", (1600, 900), color=(128, 128, 128))
        fake_model_wide = FakePredictor()
        res_wide = _call_propose_heads(
            fake_model_wide,
            wide_image,
            0.05,
            "cpu",
            baseline_detections=[cand1, cand2],
        )
        self.assertFalse(res_wide.get("fullFrameOnly"))
        self.assertTrue(res_wide["supplemental_scans"]["enabled"])
        self.assertEqual(res_wide["supplemental_scans"]["reason"], "wide_frame_recall_scan")
        self.assertGreaterEqual(res_wide["region_count"], 5)



def run_all_checks() -> bool:
    """Run tests programmatically and return boolean success status."""
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HeadProposalsTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_checks()
    sys.exit(0 if success else 1)
