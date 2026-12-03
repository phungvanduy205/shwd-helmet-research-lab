"""Unit tests for head candidate association with baseline detections."""
from __future__ import annotations

import copy
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.head_cascade import associate_with_baseline


class TestHeadAssociation(unittest.TestCase):
    """Test associate_with_baseline with both legacy and prefer_candidates modes."""

    def associate(self, baseline, candidates, **kwargs):
        # Compact fixtures use 36-40 px heads; retain the production size filter.
        return associate_with_baseline(baseline, candidates, min_candidate_side=16, **kwargs)

    def test_overlapping_baseline_duplicates_collapse(self) -> None:
        """Overlapping baseline duplicates collapse in prefer_candidates mode."""
        b1 = {
            "box": [10.0, 10.0, 50.0, 50.0],
            "confidence": 0.85,
            "classId": 1,
            "label": "person",
        }
        b2 = {
            "box": [11.0, 10.0, 50.0, 51.0],
            "confidence": 0.80,
            "classId": 1,
            "label": "person",
        }
        c1 = {
            "box": [10.0, 10.0, 49.0, 49.0],
            "confidence": 0.90,
            "classId": 1,
            "label": "person",
            "classification": {"pHardhat": 0.05, "threshold": 0.53},
            "classProbability": 0.95,
        }

        # Case 1: Refined candidate collapses both overlapping baseline boxes (opt-out geometry)
        with patch.dict(os.environ, {"SHWD_ASSOC_BASELINE_GEOMETRY": "0"}):
            res1 = self.associate([b1, b2], [c1], prefer_candidates=True)
        self.assertEqual(len(res1), 1)
        self.assertEqual(res1[0]["box"], [10.0, 10.0, 49.0, 49.0])
        self.assertEqual(res1[0]["association"]["source"], "refined_candidate")

        # Case 2: Overlapping baseline boxes without candidate overlap collapse
        b_other1 = {
            "box": [200.0, 200.0, 250.0, 250.0],
            "confidence": 0.88,
            "classId": 1,
            "label": "person",
        }
        b_other2 = {
            "box": [201.0, 200.0, 250.0, 251.0],
            "confidence": 0.75,
            "classId": 1,
            "label": "person",
        }
        with patch.dict(os.environ, {"SHWD_ASSOC_BASELINE_GEOMETRY": "0"}):
            res2 = self.associate(
                [b1, b2, b_other1, b_other2], [c1], prefer_candidates=True
            )
        # c1 refines b1/b2 (1 box), b_other2 collapses into b_other1 (1 box) -> 2 total
        self.assertEqual(len(res2), 2)
        boxes = [d["box"] for d in res2]
        self.assertIn([10.0, 10.0, 49.0, 49.0], boxes)
        self.assertIn([200.0, 200.0, 250.0, 250.0], boxes)

    def test_candidate_geometry_wins_over_broad_baseline(self) -> None:
        """Candidate geometry wins over a broad baseline box in opt-out mode."""
        broad_baseline = {
            "box": [10.0, 10.0, 90.0, 90.0],
            "confidence": 0.70,
            "classId": 1,
            "label": "person",
        }
        tight_candidate = {
            "box": [20.0, 20.0, 60.0, 60.0],
            "confidence": 0.88,
            "classId": 1,
            "label": "person",
            "classification": {"pHardhat": 0.02, "threshold": 0.53},
            "classProbability": 0.98,
        }

        with patch.dict(os.environ, {"SHWD_ASSOC_BASELINE_GEOMETRY": "0"}):
            res = self.associate(
                [broad_baseline], [tight_candidate], prefer_candidates=True
            )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["box"], [20.0, 20.0, 60.0, 60.0])
        self.assertEqual(res[0]["association"]["source"], "refined_candidate")

    def test_two_adjacent_valid_heads_survive_even_if_broad_baseline_covers_both(
        self,
    ) -> None:
        """Two adjacent valid heads survive without broad baseline reinsertion."""
        broad_baseline = {
            "box": [10.0, 10.0, 115.0, 60.0],
            "confidence": 0.75,
            "classId": 1,
            "label": "person",
        }
        head1 = {
            "box": [12.0, 12.0, 52.0, 52.0],
            "confidence": 0.88,
            "classId": 1,
            "label": "person",
            "classification": {"pHardhat": 0.02, "threshold": 0.53},
            "classProbability": 0.98,
        }
        head2 = {
            "box": [70.0, 12.0, 110.0, 52.0],
            "confidence": 0.86,
            "classId": 1,
            "label": "person",
            "classification": {"pHardhat": 0.03, "threshold": 0.53},
            "classProbability": 0.97,
        }

        res = self.associate(
            [broad_baseline], [head1, head2], prefer_candidates=True
        )
        self.assertEqual(len(res), 2)
        res_boxes = [d["box"] for d in res]
        self.assertIn([12.0, 12.0, 52.0, 52.0], res_boxes)
        self.assertIn([70.0, 12.0, 110.0, 52.0], res_boxes)
        # Broad baseline was NOT reinserted
        self.assertNotIn([10.0, 10.0, 115.0, 60.0], res_boxes)

    def test_same_class_supported_hat_keeps_classification(self) -> None:
        """Same-class supported hat keeps classification metadata."""
        baseline_hat = {
            "box": [10.0, 10.0, 50.0, 50.0],
            "classId": 0,
            "confidence": 0.80,
            "label": "hat",
        }
        candidate_hat = {
            "box": [12.0, 12.0, 48.0, 48.0],
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.92,
            "label": "hat",
            "classification": {
                "pHardhat": 0.96,
                "threshold": 0.53,
                "method": "clip_classifier",
            },
            "classProbability": 0.96,
        }

        # Default mode (geometry stable, metadata attached)
        res_default = self.associate(
            [baseline_hat], [candidate_hat], prefer_candidates=False
        )
        self.assertEqual(len(res_default), 1)
        self.assertEqual(res_default[0]["box"], [10.0, 10.0, 50.0, 50.0])
        self.assertEqual(res_default[0]["classId"], 0)
        self.assertIn("classification", res_default[0])
        self.assertEqual(res_default[0]["classification"]["pHardhat"], 0.96)
        self.assertEqual(res_default[0]["classProbability"], 0.96)

        # prefer_candidates mode (candidate geometry wins, metadata kept)
        with patch.dict(os.environ, {"SHWD_ASSOC_BASELINE_GEOMETRY": "0"}):
            res_pref = self.associate(
                [baseline_hat], [candidate_hat], prefer_candidates=True
            )
        self.assertEqual(len(res_pref), 1)
        self.assertEqual(res_pref[0]["box"], [12.0, 12.0, 48.0, 48.0])
        self.assertEqual(res_pref[0]["classId"], 0)
        self.assertEqual(res_pref[0]["classification"]["pHardhat"], 0.96)
        self.assertEqual(res_pref[0]["classProbability"], 0.96)
        self.assertEqual(res_pref[0]["association"]["source"], "refined_candidate")

    def test_max_added_zero_admits_no_new_head(self) -> None:
        """max_added=0 admits no new head."""
        baseline_box = {
            "box": [10.0, 10.0, 50.0, 50.0],
            "classId": 1,
            "confidence": 0.80,
            "label": "person",
        }
        new_head = {
            "box": [200.0, 200.0, 250.0, 250.0],
            "classId": 1,
            "confidence": 0.88,
            "label": "person",
            "classification": {"pHardhat": 0.05, "threshold": 0.53},
            "classProbability": 0.95,
        }

        # In default mode
        res_default = self.associate(
            [baseline_box], [new_head], max_added=0, prefer_candidates=False
        )
        self.assertEqual(len(res_default), 1)
        self.assertEqual(res_default[0]["box"], [10.0, 10.0, 50.0, 50.0])

        # In prefer_candidates mode
        res_pref = self.associate(
            [baseline_box], [new_head], max_added=0, prefer_candidates=True
        )
        self.assertEqual(len(res_pref), 1)
        self.assertEqual(res_pref[0]["box"], [10.0, 10.0, 50.0, 50.0])

    def test_malformed_inputs_do_not_crash(self) -> None:
        """Malformed inputs do not raise unhandled exceptions."""
        malformed_baseline = [
            None,
            {},
            {"box": None},
            {"box": [1]},
            {"box": [10.0, 10.0, 5.0, 5.0]},  # inverted coords
            {"box": [float("nan"), 0.0, 10.0, 10.0]},
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": "bad"},
        ]
        malformed_candidates = [
            None,
            123,
            "string_item",
            {},
            {"box": "not_a_box"},
            {"box": [10.0, 10.0, 50.0, 50.0], "confidence": "high"},
            {"box": [10.0, 10.0, 50.0, 50.0], "confidence": 0.9, "classification": None},
            {"box": [10.0, 10.0, 50.0, 50.0], "confidence": 0.9, "classification": {"pHardhat": "nan"}},
        ]

        # Neither mode should crash
        res_default = self.associate(
            malformed_baseline, malformed_candidates, prefer_candidates=False
        )
        self.assertIsInstance(res_default, list)

        res_pref = self.associate(
            malformed_baseline, malformed_candidates, prefer_candidates=True
        )
        self.assertIsInstance(res_pref, list)

        # Non-boolean prefer_candidates argument must raise ValueError
        with self.assertRaises(ValueError):
            self.associate([], [], prefer_candidates="True")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.associate([], [], prefer_candidates=1)  # type: ignore[arg-type]

    def test_caller_data_remains_unchanged(self) -> None:
        """Caller baseline and candidate inputs are not mutated."""
        baseline = [
            {
                "box": [10.0, 10.0, 50.0, 50.0],
                "classId": 1,
                "confidence": 0.80,
                "label": "person",
            }
        ]
        candidates = [
            {
                "box": [10.0, 10.0, 50.0, 50.0],
                "classId": 0,
                "rawClassId": 0,
                "confidence": 0.90,
                "label": "hat",
                "classification": {"pHardhat": 0.95, "threshold": 0.53},
                "classProbability": 0.95,
            }
        ]
        baseline_copy = copy.deepcopy(baseline)
        candidates_copy = copy.deepcopy(candidates)

        self.associate(baseline, candidates, prefer_candidates=False)
        self.assertEqual(baseline, baseline_copy)
        self.assertEqual(candidates, candidates_copy)

        self.associate(baseline, candidates, prefer_candidates=True)
        self.assertEqual(baseline, baseline_copy)
        self.assertEqual(candidates, candidates_copy)

    def test_legacy_default_geometry_remains_stable(self) -> None:
        """Legacy default mode preserves baseline box geometry."""
        baseline = [
            {
                "box": [10.0, 10.0, 80.0, 80.0],
                "classId": 1,
                "confidence": 0.70,
                "label": "person",
            }
        ]
        candidate = [
            {
                "box": [15.0, 15.0, 75.0, 75.0],
                "classId": 1,
                "confidence": 0.88,
                "label": "person",
                "classification": {"pHardhat": 0.05, "threshold": 0.53},
                "classProbability": 0.95,
            }
        ]

        # Explicit prefer_candidates=False
        res_explicit = self.associate(
            baseline, candidate, prefer_candidates=False
        )
        self.assertEqual(len(res_explicit), 1)
        self.assertEqual(res_explicit[0]["box"], [10.0, 10.0, 80.0, 80.0])

        # Default argument
        res_default = self.associate(baseline, candidate)
        self.assertEqual(len(res_default), 1)
        self.assertEqual(res_default[0]["box"], [10.0, 10.0, 80.0, 80.0])

        # Preserves current behavior for empty candidates
        res_empty = self.associate(baseline, [], prefer_candidates=True)
        self.assertEqual(len(res_empty), 1)
        self.assertEqual(res_empty[0]["box"], [10.0, 10.0, 80.0, 80.0])

    def test_robust_deduplicates_nested_candidates_and_drops_weak_baseline(self) -> None:
        baseline = [
            {"box": [10.0, 10.0, 100.0, 100.0], "classId": 0, "label": "hat", "confidence": 0.92},
            {"box": [0.0, 0.0, 32.0, 120.0], "classId": 0, "label": "hat", "confidence": 0.20},
        ]
        candidates = [
            {
                "box": [10.0, 10.0, 100.0, 100.0], "classId": 1, "label": "person",
                "confidence": 0.82, "classification": {"pHardhat": 0.10}, "classProbability": 0.90,
            },
            {
                "box": [24.0, 12.0, 80.0, 110.0], "classId": 1, "label": "person",
                "confidence": 0.61, "classification": {"pHardhat": 0.12}, "classProbability": 0.88,
            },
        ]

        result = self.associate(
            baseline,
            candidates,
            candidate_confidence=0.35,
            semantic_threshold=0.75,
            prefer_candidates=True,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["box"], [10.0, 10.0, 100.0, 100.0])
        self.assertEqual(result[0]["confidence"], 0.82)

    def test_robust_keeps_adjacent_heads_with_lower_overlap(self) -> None:
        baseline = []
        candidates = [
            {
                "box": [10.0, 10.0, 60.0, 60.0], "classId": 1, "label": "person",
                "confidence": 0.90, "classification": {"pHardhat": 0.10}, "classProbability": 0.90,
            },
            {
                "box": [48.0, 20.0, 98.0, 70.0], "classId": 1, "label": "person",
                "confidence": 0.85, "classification": {"pHardhat": 0.11}, "classProbability": 0.89,
            },
        ]
        result = self.associate(
            baseline,
            candidates,
            candidate_confidence=0.35,
            semantic_threshold=0.75,
            prefer_candidates=True,
        )
        self.assertEqual(len(result), 2)

    def test_robust_drops_weak_unmatched_edge_baseline_when_dimensions_are_known(self) -> None:
        baseline = [
            {"box": [0.0, 4.0, 34.0, 48.0], "classId": 1, "label": "person", "confidence": 0.42},
            {"box": [50.0, 40.0, 90.0, 80.0], "classId": 1, "label": "person", "confidence": 0.42},
        ]
        result = self.associate(
            baseline,
            [],
            candidate_confidence=0.35,
            prefer_candidates=True,
            image_width=120,
            image_height=100,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["box"], [50.0, 40.0, 90.0, 80.0])

    def test_robust_keeps_high_confidence_edge_baseline(self) -> None:
        baseline = [{"box": [0.0, 4.0, 34.0, 48.0], "classId": 1, "label": "person", "confidence": 0.88}]
        result = self.associate(
            baseline,
            [],
            candidate_confidence=0.35,
            prefer_candidates=True,
            image_width=120,
            image_height=100,
        )
        self.assertEqual(len(result), 1)

    def test_robust_does_not_resurrect_semantically_rejected_baseline(self) -> None:
        baseline = [
            {"box": [20.0, 20.0, 100.0, 100.0], "classId": 1, "label": "person", "confidence": 0.86},
            {"box": [160.0, 20.0, 220.0, 80.0], "classId": 1, "label": "person", "confidence": 0.86},
        ]
        result = self.associate(
            baseline,
            [],
            candidate_confidence=0.35,
            prefer_candidates=True,
            suppressed_boxes=[[20.0, 20.0, 100.0, 100.0]],
        )
        self.assertEqual([item["box"] for item in result], [[160.0, 20.0, 220.0, 80.0]])

    def test_default_geometry_preserves_separate_boxes_under_broad_baseline(self) -> None:
        """Default geometry='1' preserves separate candidate boxes when broad baseline covers both."""
        broad_baseline = {
            "box": [10.0, 10.0, 115.0, 60.0],
            "confidence": 0.75,
            "classId": 1,
            "label": "person",
        }
        head1 = {
            "box": [12.0, 12.0, 52.0, 52.0],
            "confidence": 0.88,
            "classId": 1,
            "label": "person",
            "classification": {"pHardhat": 0.02, "threshold": 0.53},
            "classProbability": 0.98,
        }
        head2 = {
            "box": [70.0, 12.0, 110.0, 52.0],
            "confidence": 0.86,
            "classId": 1,
            "label": "person",
            "classification": {"pHardhat": 0.03, "threshold": 0.53},
            "classProbability": 0.97,
        }

        with patch.dict(os.environ, {"SHWD_ASSOC_BASELINE_GEOMETRY": "1"}):
            res = self.associate([broad_baseline], [head1, head2], prefer_candidates=True)
        self.assertEqual(len(res), 2)
        res_boxes = [d["box"] for d in res]
        self.assertIn([12.0, 12.0, 52.0, 52.0], res_boxes)
        self.assertIn([70.0, 12.0, 110.0, 52.0], res_boxes)
        self.assertNotIn([10.0, 10.0, 115.0, 60.0], res_boxes)
        for item in res:
            self.assertEqual(item.get("geometrySource"), "candidate")

    def test_default_geometry_single_match_stability(self) -> None:
        """Default geometry='1' uses baseline geometry for an ordinary one-to-one match."""
        baseline = {
            "box": [10.0, 10.0, 80.0, 80.0],
            "confidence": 0.70,
            "classId": 1,
            "label": "person",
        }
        candidate = {
            "box": [15.0, 15.0, 75.0, 75.0],
            "confidence": 0.88,
            "classId": 1,
            "label": "person",
            "classification": {"pHardhat": 0.05, "threshold": 0.53},
            "classProbability": 0.95,
        }

        with patch.dict(os.environ, {"SHWD_ASSOC_BASELINE_GEOMETRY": "1"}):
            res = self.associate([baseline], [candidate], prefer_candidates=True)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["box"], [10.0, 10.0, 80.0, 80.0])
        self.assertEqual(res[0]["geometrySource"], "full_frame_baseline")
        self.assertEqual(res[0]["association"]["source"], "refined_candidate")


if __name__ == "__main__":
    unittest.main()
