"""Tests verifying hard multi-person cohort scoring contracts.

Verifies:
1. Duplicate-overlap detections and GT maximum-cardinality one-to-one matching (no double counting).
2. Class mismatches count as localization hits but not correctly classified targets.
3. Partial unannotated extra predictions are not declared global false positives or used to claim global precision/mAP.
4. Tiny head geometric matching at IoU 0.50 (both above and below threshold).
5. Explicit negative-region hit detection and identification.
6. Strict requirement for finite positive bounding box geometry across objects, detections, and negative regions.
"""
import math
import unittest

from scripts.score_reviewed_regions import (
    iou,
    match_objects,
    score_case,
    validate_box,
    validate_class_id,
)


class HardCohortScoringTests(unittest.TestCase):
    """Test suite for contracts required when scoring difficult multi-person construction cohorts."""

    def test_duplicate_predictions_for_single_gt_cannot_double_count(self):
        """Multiple overlapping predictions for one ground-truth head can produce at most one match."""
        # 1 GT head
        case = {
            "objects": [{"id": "head-single", "classId": 0, "box": [10.0, 10.0, 30.0, 30.0]}],
            "negativeRegions": [],
            "exhaustive": False,
        }
        # 3 duplicate/overlapping predictions all overlapping the same head
        dets = [
            {"classId": 0, "box": [10.0, 10.0, 30.0, 30.0]},  # IoU 1.00
            {"classId": 0, "box": [12.0, 10.0, 30.0, 30.0]},  # IoU ~0.89
            {"classId": 0, "box": [10.0, 12.0, 30.0, 30.0]},  # IoU ~0.89
        ]
        res = score_case(case, dets, iou_threshold=0.50)
        self.assertEqual(res["reviewedObjects"], 1)
        self.assertEqual(res["locatedReviewedObjects"], 1, "Only 1 detection may match the GT head")
        self.assertEqual(res["correctlyClassifiedReviewedObjects"], 1)
        self.assertEqual(res["missedReviewedIds"], [])

        # Direct match_objects verification: mapping must have cardinality exactly 1
        matches = match_objects(case["objects"], dets, threshold=0.50)
        self.assertEqual(len(matches), 1)
        self.assertIn("head-single", matches)

    def test_single_prediction_overlapping_multiple_gts_cannot_double_count(self):
        """A single broad detection overlapping two adjacent heads matches at most one target."""
        # Two workers standing close together
        case = {
            "objects": [
                {"id": "worker-left", "classId": 0, "box": [10.0, 10.0, 25.0, 25.0]},
                {"id": "worker-right", "classId": 0, "box": [20.0, 10.0, 35.0, 25.0]},
            ],
            "negativeRegions": [],
            "exhaustive": False,
        }
        # One wide prediction covering both heads
        dets = [
            {"classId": 0, "box": [10.0, 10.0, 35.0, 25.0]}
        ]
        res = score_case(case, dets, iou_threshold=0.30)
        self.assertEqual(res["reviewedObjects"], 2)
        self.assertEqual(res["locatedReviewedObjects"], 1, "A single prediction cannot match two GT heads")
        self.assertEqual(len(res["missedReviewedIds"]), 1, "The unmatched neighbor head must be marked missed")
        self.assertEqual(res["correctlyClassifiedReviewedObjects"], 1)

    def test_dense_crowd_maximum_cardinality_bipartite_matching(self):
        """Augmenting path matching must resolve adjacency conflicts to achieve maximum cardinality."""
        # 3 adjacent heads in a crowded row
        objects = [
            {"id": "h1", "classId": 0, "box": [0.0, 0.0, 10.0, 10.0]},
            {"id": "h2", "classId": 0, "box": [6.0, 0.0, 16.0, 10.0]},
            {"id": "h3", "classId": 0, "box": [12.0, 0.0, 22.0, 10.0]},
        ]
        case = {"objects": objects, "negativeRegions": [], "exhaustive": False}

        # 3 predictions where greedy assignment of p1 to h1 could conflict with p2, but augmenting path finds 3 matches
        dets = [
            {"classId": 0, "box": [1.0, 0.0, 11.0, 10.0]},   # overlaps h1 high (IoU 0.82), h2 moderate (IoU 0.33)
            {"classId": 0, "box": [-2.0, 0.0, 8.0, 10.0]},   # overlaps h1 (IoU 0.67)
            {"classId": 0, "box": [13.0, 0.0, 23.0, 10.0]},  # overlaps h3 (IoU 0.82)
        ]
        res = score_case(case, dets, iou_threshold=0.30)
        self.assertEqual(res["reviewedObjects"], 3)
        self.assertEqual(res["locatedReviewedObjects"], 3, "Maximum cardinality must find all 3 matching pairs")
        self.assertEqual(res["correctlyClassifiedReviewedObjects"], 3)
        self.assertEqual(res["missedReviewedIds"], [])

        # Ensure no two objects share the same prediction candidate
        matched = match_objects(objects, dets, threshold=0.30)
        assigned_candidates = list(matched.values())
        self.assertEqual(len(assigned_candidates), len(set(assigned_candidates)), "No candidate assigned twice")

    def test_class_mismatch_counted_as_located_not_correctly_classified(self):
        """A detection with correct location but wrong gear class is a localization hit but class miss."""
        # Case A: Hardhat ground truth (class 0), predicted as bare head (class 1)
        case_a = {
            "objects": [{"id": "worker-hat", "classId": 0, "box": [10.0, 10.0, 30.0, 30.0]}],
            "negativeRegions": [],
            "exhaustive": False,
        }
        dets_a = [{"classId": 1, "box": [10.0, 10.0, 30.0, 30.0]}]  # IoU 1.0, wrong class
        res_a = score_case(case_a, dets_a, iou_threshold=0.50)
        self.assertEqual(res_a["locatedReviewedObjects"], 1, "Must count as located hit")
        self.assertEqual(res_a["correctlyClassifiedReviewedObjects"], 0, "Cannot count as correct class hit")
        self.assertEqual(res_a["missedReviewedIds"], [], "Not a localization miss")
        self.assertEqual(res_a["notCorrectlyClassifiedIds"], ["worker-hat"], "Must be listed as class miss")

        # Case B: Bare head ground truth (class 1), predicted as hardhat (class 0)
        case_b = {
            "objects": [{"id": "worker-bare", "classId": 1, "box": [40.0, 40.0, 60.0, 60.0]}],
            "negativeRegions": [],
            "exhaustive": False,
        }
        dets_b = [{"classId": 0, "box": [40.0, 40.0, 60.0, 60.0]}]  # IoU 1.0, wrong class
        res_b = score_case(case_b, dets_b, iou_threshold=0.50)
        self.assertEqual(res_b["locatedReviewedObjects"], 1, "Must count as located hit")
        self.assertEqual(res_b["correctlyClassifiedReviewedObjects"], 0, "Cannot count as correct class hit")
        self.assertEqual(res_b["missedReviewedIds"], [])
        self.assertEqual(res_b["notCorrectlyClassifiedIds"], ["worker-bare"])

    def test_partial_unannotated_extra_predictions_not_declared_global_false_positives(self):
        """Extra detections in unannotated regions must NOT be penalized as false positives or precision."""
        # Partially reviewed image: only 2 heads audited out of a crowded scene
        case = {
            "objects": [
                {"id": "audited-1", "classId": 0, "box": [10.0, 10.0, 30.0, 30.0]},
                {"id": "audited-2", "classId": 1, "box": [50.0, 50.0, 70.0, 70.0]},
            ],
            "negativeRegions": [],
            "exhaustive": False,
        }
        # 10 detections total: 2 match reviewed targets, 8 are on unannotated workers/background
        dets = [
            {"classId": 0, "box": [10.0, 10.0, 30.0, 30.0]},  # matches audited-1
            {"classId": 1, "box": [50.0, 50.0, 70.0, 70.0]},  # matches audited-2
            # 8 unannotated detections:
            {"classId": 0, "box": [100.0, 100.0, 120.0, 120.0]},
            {"classId": 0, "box": [130.0, 100.0, 150.0, 120.0]},
            {"classId": 1, "box": [160.0, 100.0, 180.0, 120.0]},
            {"classId": 0, "box": [200.0, 200.0, 220.0, 220.0]},
            {"classId": 1, "box": [230.0, 200.0, 250.0, 220.0]},
            {"classId": 0, "box": [300.0, 300.0, 320.0, 320.0]},
            {"classId": 0, "box": [330.0, 300.0, 350.0, 320.0]},
            {"classId": 1, "box": [400.0, 400.0, 420.0, 420.0]},
        ]
        res = score_case(case, dets, iou_threshold=0.50)

        # Scorer must report only reviewed target metrics
        self.assertEqual(res["reviewedObjects"], 2)
        self.assertEqual(res["locatedReviewedObjects"], 2)
        self.assertEqual(res["correctlyClassifiedReviewedObjects"], 2)
        self.assertEqual(res["missedReviewedIds"], [])
        self.assertEqual(res["notCorrectlyClassifiedIds"], [])
        self.assertEqual(res["negativeRegionHits"], [])
        self.assertFalse(res["exhaustiveAnnotations"])

        # Strict contract: Must NEVER claim global false positives, precision, or mAP from partial labels
        self.assertNotIn("falsePositives", res)
        self.assertNotIn("precision", res)
        self.assertNotIn("mAP", res)
        self.assertNotIn("globalPrecision", res)

    def test_tiny_head_geometric_match_at_iou_50(self):
        """Tiny heads (<16px) must be correctly matched at IoU >= 0.50 and rejected when IoU < 0.50."""
        # Tiny ground-truth head: 12x12 px (area 144)
        case = {
            "objects": [{"id": "tiny-worker-1", "classId": 0, "box": [50.0, 50.0, 62.0, 62.0]}],
            "negativeRegions": [],
            "exhaustive": False,
        }

        # 1. Prediction with high overlap: 10x12 px inside the 12x12 box (IoU = 120 / 144 = 0.833 >= 0.50)
        good_det = [{"classId": 0, "box": [50.0, 50.0, 60.0, 62.0]}]
        res_good = score_case(case, good_det, iou_threshold=0.50)
        self.assertEqual(res_good["locatedReviewedObjects"], 1)
        self.assertEqual(res_good["correctlyClassifiedReviewedObjects"], 1)
        self.assertEqual(res_good["missedReviewedIds"], [])

        # 2. Prediction with marginal overlap: 7x7 px inside the 12x12 box (IoU = 49 / 144 = 0.340 < 0.50)
        marginal_det = [{"classId": 0, "box": [50.0, 50.0, 57.0, 57.0]}]
        res_marginal_50 = score_case(case, marginal_det, iou_threshold=0.50)
        self.assertEqual(res_marginal_50["locatedReviewedObjects"], 0, "IoU 0.34 < 0.50 must fail at IoU .50")
        self.assertEqual(res_marginal_50["missedReviewedIds"], ["tiny-worker-1"])

        # Same marginal prediction matches when threshold is 0.30
        res_marginal_30 = score_case(case, marginal_det, iou_threshold=0.30)
        self.assertEqual(res_marginal_30["locatedReviewedObjects"], 1, "IoU 0.34 >= 0.30 must succeed at IoU .30")
        self.assertEqual(res_marginal_30["missedReviewedIds"], [])

        # 3. Exact 0.50 IoU boundary:
        # GT: [0, 0, 10, 10] (area 100), Pred: [0, 0, 10, 20] (area 200, intersection 100, union 200 -> IoU 0.50)
        exact_case = {
            "objects": [{"id": "tiny-exact", "classId": 0, "box": [0.0, 0.0, 10.0, 10.0]}],
            "negativeRegions": [],
            "exhaustive": False,
        }
        exact_det = [{"classId": 0, "box": [0.0, 0.0, 10.0, 20.0]}]
        self.assertAlmostEqual(iou(exact_case["objects"][0]["box"], exact_det[0]["box"]), 0.50)
        res_exact = score_case(exact_case, exact_det, iou_threshold=0.50)
        self.assertEqual(res_exact["locatedReviewedObjects"], 1, "Exact IoU 0.50 meets threshold >= 0.50")

    def test_explicit_negative_region_hits(self):
        """Detections centered within negative distractor regions must be explicitly flagged."""
        case = {
            "objects": [{"id": "worker-head", "classId": 0, "box": [10.0, 10.0, 30.0, 30.0]}],
            "negativeRegions": [
                {"id": "unworn-helmet-table", "box": [100.0, 100.0, 140.0, 140.0]},
                {"id": "safety-cone", "box": [200.0, 100.0, 220.0, 140.0]},
            ],
            "exhaustive": False,
        }
        dets = [
            {"classId": 0, "box": [10.0, 10.0, 30.0, 30.0]},    # true worker head (center: 20, 20)
            {"classId": 0, "box": [110.0, 110.0, 130.0, 130.0]},  # center: 120, 120 -> inside unworn-helmet-table
            {"classId": 0, "box": [205.0, 110.0, 215.0, 130.0]},  # center: 210, 120 -> inside safety-cone
            {"classId": 1, "box": [300.0, 300.0, 320.0, 320.0]},  # center: 310, 310 -> outside all negative regions
        ]
        res = score_case(case, dets, iou_threshold=0.50)
        self.assertEqual(res["reviewedObjects"], 1)
        self.assertEqual(res["locatedReviewedObjects"], 1)
        self.assertEqual(res["correctlyClassifiedReviewedObjects"], 1)

        # Negative hits inspection
        hits = res["negativeRegionHits"]
        self.assertEqual(len(hits), 2, "Must flag exactly the two detections hitting negative regions")

        hit_regions = {h["region"]: h for h in hits}
        self.assertIn("unworn-helmet-table", hit_regions)
        self.assertEqual(hit_regions["unworn-helmet-table"]["prediction"], 1)
        self.assertEqual(hit_regions["unworn-helmet-table"]["classId"], 0)

        self.assertIn("safety-cone", hit_regions)
        self.assertEqual(hit_regions["safety-cone"]["prediction"], 2)
        self.assertEqual(hit_regions["safety-cone"]["classId"], 0)

    def test_finite_positive_boxes_strictly_required(self):
        """validate_box and score_case must reject non-finite, zero-area, or inverted box coordinates."""
        # 1. Direct validate_box testing
        valid_box = [0.0, 0.0, 10.0, 10.0]
        self.assertEqual(validate_box(valid_box), [0.0, 0.0, 10.0, 10.0])

        bad_boxes = [
            [0.0, 0.0, float("nan"), 10.0],
            [0.0, float("inf"), 10.0, 10.0],
            [float("-inf"), 0.0, 10.0, 10.0],
            [10.0, 0.0, 10.0, 10.0],   # zero width (x2 == x1)
            [0.0, 10.0, 10.0, 10.0],   # zero height (y2 == y1)
            [20.0, 0.0, 10.0, 10.0],   # inverted width (x2 < x1)
            [0.0, 20.0, 10.0, 10.0],   # inverted height (y2 < y1)
            [0.0, 0.0, 10.0],          # wrong length
            [0.0, 0.0, 10.0, 10.0, 5], # wrong length
            "0 0 10 10",               # wrong type
            [False, 0.0, 10.0, 10.0],  # bool rejected
            ["0", 0.0, 10.0, 10.0],    # str rejected
        ]
        for bb in bad_boxes:
            with self.assertRaises(ValueError, msg=f"Should reject box: {bb}"):
                validate_box(bb)

        # 2. score_case must reject non-finite/non-positive boxes in objects
        for bb in [[0.0, 0.0, 0.0, 10.0], [0.0, 0.0, float("nan"), 10.0]]:
            bad_case = {"objects": [{"id": "bad-obj", "classId": 0, "box": bb}], "negativeRegions": []}
            with self.assertRaises(ValueError):
                score_case(bad_case, [{"classId": 0, "box": [0, 0, 10, 10]}])

        # 3. score_case must reject non-finite/non-positive boxes in detections
        good_case = {"objects": [{"id": "good-obj", "classId": 0, "box": [0, 0, 10, 10]}], "negativeRegions": []}
        for bb in [[0.0, 0.0, 10.0, 0.0], [0.0, 0.0, 10.0, float("inf")]]:
            with self.assertRaises(ValueError):
                score_case(good_case, [{"classId": 0, "box": bb}])

        # 4. score_case must reject non-finite/non-positive boxes in negativeRegions
        for bb in [[5.0, 5.0, 5.0, 10.0], [5.0, 5.0, 10.0, -1.0]]:
            bad_neg_case = {
                "objects": [{"id": "good-obj", "classId": 0, "box": [0, 0, 10, 10]}],
                "negativeRegions": [{"id": "bad-neg", "box": bb}],
            }
            with self.assertRaises(ValueError):
                score_case(bad_neg_case, [{"classId": 0, "box": [0, 0, 10, 10]}])


if __name__ == "__main__":
    unittest.main()
