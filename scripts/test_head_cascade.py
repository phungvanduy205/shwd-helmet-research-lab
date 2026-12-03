"""Unit tests for supervised head cascade classification and unique matching."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.head_cascade import (
    _classification_box,
    _suppress_lower_body_artifacts,
    _with_head_presence,
    associate_with_baseline,
    classify_proposals,
    match_detections_to_ground_truth,
)
from backend.head_proposals import extract_head_box


class MockEncoder(torch.nn.Module):
    """Deterministic mock 512D CLIP encoder fixture."""

    def __init__(self, feature_rows: list[torch.Tensor] | None = None) -> None:
        super().__init__()
        self.call_batch_sizes: list[int] = []
        self.feature_rows = feature_rows
        self.cursor = 0

    def encode_image(self, batch_tensors: torch.Tensor) -> torch.Tensor:
        bs = batch_tensors.shape[0]
        self.call_batch_sizes.append(bs)
        if self.feature_rows is not None and self.cursor < len(self.feature_rows):
            res = self.feature_rows[self.cursor]
            self.cursor += 1
            return res
        return torch.ones((bs, 512), dtype=torch.float32)


def mock_preprocess(_: Image.Image) -> torch.Tensor:
    return torch.zeros((3, 224, 224), dtype=torch.float32)


class TestHeadCascade(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (300, 300), color=(128, 128, 128))
        # Logistic weights: first feature weighted +10.0, rest 0.0, bias -2.0
        # For unit feature with +1 in first pos: logit = 10 - 2 = 8 -> sigmoid(8) ~ 0.999
        # For unit feature with -1 in first pos: logit = -10 - 2 = -12 -> sigmoid(-12) ~ 0.000
        weights = [0.0] * 512
        weights[0] = 10.0
        self.params = {
            "coefficients": weights,
            "bias": -2.0,
            "threshold": 0.5,
            "crop_expansion": 0.12,
            "min_side": 16,
            "method": "supervised_head",
        }

    def test_large_upper_body_crop_focuses_semantic_region(self) -> None:
        focused = _classification_box(
            [244.0, 105.0, 381.0, 261.0], 547, 365,
            {"crop_large_upper_body": True},
        )
        self.assertLess(focused[3] - focused[1], 100.0)
        self.assertGreater(focused[2] - focused[0], 80.0)
        self.assertEqual(focused[1], 105.0)

    def test_lower_body_hat_artifact_is_suppressed_below_confirmed_head(self) -> None:
        candidates = [
            {
                "box": [252.0, 105.0, 374.0, 196.0],
                "classId": 0,
                "confidence": 0.91,
                "classification": {"cropStrategy": "large-upper-body-head-focus"},
            },
            {"box": [317.0, 207.0, 350.0, 244.0], "classId": 0, "confidence": 0.69},
        ]
        result = _suppress_lower_body_artifacts(candidates)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["box"], candidates[0]["box"])

    def test_binary_labels_and_provenance(self) -> None:
        # Two proposals: one gets positive feature (hat), one gets negative feature (person)
        props = [
            {"box": [20, 20, 80, 80], "confidence": 0.85, "classId": 0, "rawClassId": 0},
            {"box": [100, 100, 160, 160], "confidence": 0.75, "classId": 0, "rawClassId": 0},
        ]
        feat1 = torch.zeros((1, 512), dtype=torch.float32)
        feat1[0, 0] = 1.0  # -> p ~ 0.999 >= 0.5 -> classId 0 ("hat")
        feat2 = torch.zeros((1, 512), dtype=torch.float32)
        feat2[0, 0] = -1.0  # -> p ~ 0.000 < 0.5 -> classId 1 ("person")
        encoder = MockEncoder([torch.cat([feat1, feat2], dim=0)])

        results = classify_proposals(self.image, props, encoder, mock_preprocess, self.params)
        self.assertEqual(len(results), 2)

        # Output detections only class 0 hat or class 1 person
        self.assertEqual(results[0]["classId"], 0)
        self.assertEqual(results[0]["label"], "hat")
        self.assertEqual(results[1]["classId"], 1)
        self.assertEqual(results[1]["label"], "person")

        # Provenance: rawClassId and rawConfidence preserved unchanged
        self.assertEqual(results[0]["rawClassId"], 0)
        self.assertEqual(results[0]["rawConfidence"], 0.85)
        self.assertEqual(results[1]["rawClassId"], 0)
        self.assertEqual(results[1]["rawConfidence"], 0.75)

        # classification dict contains pHardhat, threshold, method
        for r in results:
            self.assertIn("pHardhat", r["classification"])
            self.assertEqual(r["classification"]["threshold"], 0.5)
            self.assertEqual(r["classification"]["method"], "supervised_head")

    def test_no_probability_score_conflation(self) -> None:
        # Detector objectness score is 0.65; classifier gives p ~ 0.999
        props = [{"box": [30, 30, 90, 90], "confidence": 0.65, "classId": 0}]
        feat = torch.zeros((1, 512), dtype=torch.float32)
        feat[0, 0] = 1.0
        encoder = MockEncoder([feat])

        results = classify_proposals(self.image, props, encoder, mock_preprocess, self.params)
        self.assertEqual(len(results), 1)
        det = results[0]

        # Confidence remains raw detector objectness; must NOT claim label confidence
        self.assertEqual(det["confidence"], 0.65)
        self.assertAlmostEqual(det["classProbability"], 0.999, places=2)
        self.assertNotEqual(det["confidence"], det["classProbability"])

    def test_empty_proposals(self) -> None:
        encoder = MockEncoder()
        # Empty list
        self.assertEqual(classify_proposals(self.image, [], encoder, mock_preprocess, self.params), [])
        # Zero-sized image
        zero_img = Image.new("RGB", (0, 0))
        props = [{"box": [10, 10, 50, 50], "confidence": 0.8}]
        self.assertEqual(classify_proposals(zero_img, props, encoder, mock_preprocess, self.params), [])

    def test_crop_mapping_and_min_side(self) -> None:
        props = [
            {"box": [10, 10, 20, 20], "confidence": 0.9},  # 10x10 < min_side 16 -> drop
            {"box": [50, 50, 30, 30], "confidence": 0.9},  # degenerate x2 < x1 -> drop
            {"box": [100, 100, 150, 150], "confidence": 0.9},  # 50x50 valid -> keep
        ]
        feat = torch.zeros((1, 512), dtype=torch.float32)
        feat[0, 0] = 1.0
        encoder = MockEncoder([feat])

        results = classify_proposals(self.image, props, encoder, mock_preprocess, self.params)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["box"], [100, 100, 150, 150])
        # Only valid binary classes (no unknown or uncertain)
        self.assertIn(results[0]["classId"], (0, 1))

    def test_batch_bounding(self) -> None:
        # 7 proposals with batch_size=3 -> batch sizes [3, 3, 1]
        props = [
            {"box": [i * 20, 10, i * 20 + 30, 50], "confidence": 0.8}
            for i in range(7)
        ]
        encoder = MockEncoder()
        results = classify_proposals(
            self.image, props, encoder, mock_preprocess, self.params, batch_size=3
        )
        self.assertEqual(len(results), 7)
        self.assertEqual(encoder.call_batch_sizes, [3, 3, 1])
        for bs in encoder.call_batch_sizes:
            self.assertLessEqual(bs, 3)

    def test_default_keeps_small_valid_head(self) -> None:
        params = dict(self.params)
        params.pop("min_side")
        result = classify_proposals(self.image, [{"box": [10, 10, 18, 18],
                                    "confidence": .8, "classId": 1}],
                                    MockEncoder(), mock_preprocess, params)
        self.assertEqual(len(result), 1)

    def test_no_mutation(self) -> None:
        props = [
            {"box": [20, 20, 80, 80], "confidence": 0.82, "classId": 0},
            {"box": [100, 100, 160, 160], "confidence": 0.64, "classId": 1},
        ]
        props_copy = copy.deepcopy(props)
        encoder = MockEncoder()

        _ = classify_proposals(self.image, props, encoder, mock_preprocess, self.params)
        self.assertEqual(props, props_copy)

    def test_matching_one_gt_cannot_be_counted_twice(self) -> None:
        gt = [{"box": [50, 50, 150, 150], "classId": 0}]
        # Two detections overlapping the same single GT box
        det_a = {"box": [52, 52, 148, 148], "confidence": 0.95, "classId": 0}
        det_b = {"box": [55, 55, 152, 152], "confidence": 0.70, "classId": 0}

        matching = match_detections_to_ground_truth([det_a, det_b], gt, iou_threshold=0.5)
        # GT matched exactly once
        self.assertEqual(matching["gt_count"], 1)
        self.assertEqual(matching["detection_count"], 2)
        self.assertEqual(matching["head_coverage"], 1.0)
        self.assertEqual(matching["matched_correct_labels"], 1)
        self.assertEqual(matching["matched_incorrect_labels"], 0)
        # Det B is an unmatched duplicate
        self.assertEqual(matching["unmatched_count"], 1)
        # Det B is an unmatched detection claiming hat -> counted as false hardhat
        self.assertEqual(matching["false_hardhat_count"], 1)
        self.assertEqual(len(matching["matches"]), 1)
        self.assertEqual(matching["matches"][0]["gt_index"], 0)

    def test_raw_class0_small_candidate_uses_maximum_context_at_confidence_10(self) -> None:
        """Prove raw class-0 small candidate (side<=40) uses maximum context rule even at confidence 0.10."""
        props = [
            {
                "box": [10.0, 10.0, 30.0, 30.0],  # 20x20 <= 40
                "confidence": 0.10,
                "classId": 0,
                "rawClassId": 0,
                "rawConfidence": 0.10,
            }
        ]
        params = dict(self.params)
        params["small_head_context_rule"] = "maximum"
        params["threshold"] = 0.50
        params["small_head_profile"] = {"sha256": "mock_sha"}
        expansions = [0.0, 0.12, 0.25, 0.4, 0.6]

        feats = []
        for i in range(5):
            f = torch.zeros((1, 512), dtype=torch.float32)
            f[0, 0] = 1.0 if i == 0 else -1.0
            feats.append(f)
        encoder = MockEncoder([torch.cat(feats, dim=0)])

        results = classify_proposals(
            self.image, props, encoder, mock_preprocess, params, context_expansions=expansions
        )
        self.assertEqual(len(results), 1)
        det = results[0]
        self.assertEqual(det["classId"], 0)
        self.assertEqual(det["label"], "hat")
        self.assertEqual(det["classification"]["contextRule"], "small-head-maximum-hardhat-probability")
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.999, places=2)
        # Detector confidence strictly unchanged
        self.assertEqual(det["confidence"], 0.10)
        self.assertEqual(det["rawConfidence"], 0.10)

    def test_native_small_head_reuses_features_and_preserves_score(self):
        params = dict(self.params)
        native = dict(self.params)
        native["coefficients"] = [-w for w in self.params["coefficients"]]
        native["threshold"] = .585
        params["small_head_profile"] = {"head": native, "sha256": "a" * 64}
        feature = torch.zeros((1, 512))
        feature[0, 0] = -1
        encoder = MockEncoder([feature.repeat(2, 1)])
        # Regression: a 56 px detector hat is still a small crowded-scene
        # candidate and must reach the native verifier instead of being
        # demoted by the old <=40 px gate.
        proposal = {"box": [30., 30., 86., 86.], "classId": 0, "rawClassId": 0, "confidence": .61}
        result = classify_proposals(self.image, [proposal], encoder, mock_preprocess, params, context_expansions=[0., .12])
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["confidence"], .61)
        self.assertEqual(result[0]["classification"]["threshold"], .585)
        self.assertEqual(encoder.call_batch_sizes, [2])

    def test_native_small_head_uses_its_own_calibrated_threshold(self):
        params = {**self.params, "threshold": .68}
        native = {**self.params, "threshold": .585}
        params["small_head_profile"] = {"head": native, "sha256": "a" * 64}
        proposal = {"box": [30., 30., 86., 86.], "classId": 0,
                    "rawClassId": 0, "confidence": .61}
        original = copy.deepcopy(proposal)
        with patch("backend.head_cascade.predict_prob", side_effect=[
            [.3, .4, .5], [.60, .62, .61],
        ]):
            result = classify_proposals(self.image, [proposal], MockEncoder(),
                                       mock_preprocess, params,
                                       context_expansions=[0., .12, .25])
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["classification"]["threshold"], .585)
        self.assertEqual(result[0]["confidence"], .61)
        self.assertEqual(proposal, original)

    def test_native_small_head_still_rejects_below_calibrated_threshold(self):
        params = {**self.params, "threshold": .68}
        native = {**self.params, "threshold": .585}
        params["small_head_profile"] = {"head": native, "sha256": "a" * 64}
        proposal = {"box": [30., 30., 86., 86.], "classId": 0,
                    "rawClassId": 0, "confidence": .61}
        with patch("backend.head_cascade.predict_prob", side_effect=[
            [.9, .9, .9], [.50, .58, .57],
        ]):
            result = classify_proposals(self.image, [proposal], MockEncoder(),
                                       mock_preprocess, params,
                                       context_expansions=[0., .12, .25])
        self.assertEqual(result[0]["classId"], 1)
        self.assertEqual(result[0]["classification"]["threshold"], .585)

    def test_native_small_head_admission_preserves_calibration(self):
        candidate = {
            "box": [30., 30., 86., 86.], "classId": 0, "label": "hat",
            "rawClassId": 0, "confidence": .61, "rawConfidence": .61,
            "classification": {"pHardhat": .62, "threshold": .585,
                               "smallHeadProfileSha256": "a" * 64,
                               "contextRule": "native-small-head-maximum-context"},
        }
        result = associate_with_baseline([candidate], [candidate],
                                         candidate_confidence=.35,
                                         semantic_threshold=.68,
                                         prefer_candidates=True)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["confidence"], .61)

    def test_elongated_crop_preserves_detector_box(self) -> None:
        """Crop excess torso context without changing measured detector geometry."""
        # 1. Direct extract_head_box test
        elongated = [50.0, 50.0, 150.0, 300.0]
        trunc = extract_head_box(elongated)
        self.assertEqual(trunc[0], 50.0)
        self.assertEqual(trunc[1], 50.0)
        self.assertEqual(trunc[2], 150.0)
        self.assertAlmostEqual(trunc[3], 50.0 + 100.0 * 1.15)
        # Valid close-up box is preserved unchanged
        close_up = [50.0, 50.0, 150.0, 150.0]
        self.assertEqual(extract_head_box(close_up), close_up)

        # Only the semantic crop is truncated; displayed geometry stays raw.
        props = [
            {
                "box": [20.0, 20.0, 120.0, 200.0],  # w=100, h=180 > 115
                "confidence": 0.88,
                "classId": 0,
                "rawClassId": 0,
            }
        ]
        feat = torch.zeros((1, 512), dtype=torch.float32)
        feat[0, 0] = 1.0
        encoder = MockEncoder([feat])
        crop_sizes = []
        def record_crop(crop):
            crop_sizes.append(crop.size)
            return mock_preprocess(crop)
        res = classify_proposals(self.image, props, encoder, record_crop, self.params)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["box"], props[0]["box"])
        self.assertEqual(crop_sizes, [(124, 143)])
        # Detector confidence strictly unchanged
        self.assertEqual(res[0]["confidence"], 0.88)
        self.assertEqual(res[0]["rawConfidence"], 0.88)

    def test_small_head_without_profile_forces_minimum_context(self) -> None:
        """When profile is missing, small heads (side<=40) must force multi-context minimum."""
        props = [
            {
                "box": [10.0, 10.0, 30.0, 30.0],  # 20x20 <= 40
                "confidence": 0.50,
                "classId": 0,
                "rawClassId": 0,
                "rawConfidence": 0.50,
            }
        ]
        params = dict(self.params)
        params["small_head_context_rule"] = "maximum"
        params.pop("small_head_profile", None)  # No profile
        expansions = [0.0, 0.12, 0.25, 0.4, 0.6]

        feats = []
        for i in range(5):
            f = torch.zeros((1, 512), dtype=torch.float32)
            f[0, 0] = 1.0 if i == 0 else -1.0
            feats.append(f)
        encoder = MockEncoder([torch.cat(feats, dim=0)])

        results = classify_proposals(
            self.image, props, encoder, mock_preprocess, params, context_expansions=expansions
        )
        self.assertEqual(len(results), 1)
        det = results[0]
        # Multi-context minimum forced -> p ~ 0.000 < 0.50 -> classId 1 (person)
        self.assertEqual(det["classification"]["contextRule"], "minimum-hardhat-probability")
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.000, places=2)
        self.assertEqual(det["classId"], 1)

    def test_small_head_below_confidence_10_forces_minimum_context(self) -> None:
        """When raw confidence is below 0.10, small heads must force multi-context minimum."""
        props = [
            {
                "box": [10.0, 10.0, 30.0, 30.0],
                "confidence": 0.08,
                "classId": 0,
                "rawClassId": 0,
                "rawConfidence": 0.08,
            }
        ]
        params = dict(self.params)
        params["small_head_context_rule"] = "maximum"
        params["small_head_profile"] = {"sha256": "mock_sha"}
        expansions = [0.0, 0.12, 0.25, 0.4, 0.6]

        feats = []
        for i in range(5):
            f = torch.zeros((1, 512), dtype=torch.float32)
            f[0, 0] = 1.0 if i == 0 else -1.0
            feats.append(f)
        encoder = MockEncoder([torch.cat(feats, dim=0)])

        results = classify_proposals(
            self.image, props, encoder, mock_preprocess, params, context_expansions=expansions
        )
        self.assertEqual(len(results), 1)
        det = results[0]
        self.assertEqual(det["classification"]["contextRule"], "minimum-hardhat-probability")
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.000, places=2)

    def test_calibrated_profile_uses_specialized_threshold_for_small_heads(self) -> None:
        """Native small-head crops use their validated threshold, not the generic floor."""
        params = dict(self.params)
        params["threshold"] = 0.68  # Generic semantic floor, not user confidence.
        native = dict(self.params)
        native["coefficients"] = self.params["coefficients"]
        native["threshold"] = 0.585
        params["small_head_profile"] = {"head": native, "sha256": "b" * 64}
        feature = torch.zeros((1, 512))
        feature[0, 0] = 1.0
        encoder = MockEncoder([feature.repeat(2, 1)])
        proposal = {
            "box": [30.0, 30.0, 50.0, 50.0],
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.70,
            "rawConfidence": 0.70,
        }
        res = classify_proposals(
            self.image, [proposal], encoder, mock_preprocess, params, context_expansions=[0.0, 0.12]
        )
        self.assertEqual(res[0]["classification"]["threshold"], 0.585)
        self.assertEqual(res[0]["confidence"], 0.70)

    def test_top_edge_small_worker_is_retained_with_semantic_confirmation(self) -> None:
        candidate = {
            "box": [480.0, 15.0, 505.0, 45.0],
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.45,
            "rawConfidence": 0.45,
            "classification": {"pHardhat": 0.78, "threshold": 0.68},
        }
        result = associate_with_baseline(
            baseline=[],
            candidates=[candidate],
            candidate_confidence=0.35,
            semantic_threshold=0.68,
            image_width=1000.0,
            image_height=800.0,
            prefer_candidates=True,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["box"], candidate["box"])

    def test_top_edge_small_candidate_without_semantic_confirmation_is_dropped(self) -> None:
        candidate = {
            "box": [480.0, 15.0, 505.0, 45.0],
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.45,
            "rawConfidence": 0.45,
            "classification": {"pHardhat": 0.25, "threshold": 0.68},
        }
        result = associate_with_baseline(
            baseline=[],
            candidates=[candidate],
            candidate_confidence=0.35,
            semantic_threshold=0.68,
            image_width=1000.0,
            image_height=800.0,
            prefer_candidates=True,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["classId"], 1)
        self.assertEqual(result[0]["label"], "person")

    def test_edge_partial_person_candidate_needs_semantic_hat_evidence(self) -> None:
        candidate = {
            "box": [960.0, 20.0, 995.0, 55.0],
            "classId": 1,
            "rawClassId": 0,
            "confidence": 0.88,
            "rawConfidence": 0.88,
            "classification": {"pHardhat": 0.30},
        }
        result = associate_with_baseline(
            baseline=[],
            candidates=[candidate],
            candidate_confidence=0.35,
            semantic_threshold=0.68,
            image_width=1000.0,
            image_height=800.0,
            prefer_candidates=True,
        )
        self.assertEqual(result, [])

    def test_small_head_rescue_is_retained_in_legacy_association(self) -> None:
        """The legacy association path must recognize the actual rescue provenance tag."""
        candidate = {
            "box": [180.0, 90.0, 200.0, 110.0],
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.10,
            "rawConfidence": 0.10,
            "origin": {"method": "small_head_rescue"},
            "classification": {"pHardhat": 0.80, "threshold": 0.68},
        }
        result = associate_with_baseline(
            baseline=[],
            candidates=[candidate],
            candidate_confidence=0.35,
            semantic_threshold=0.68,
            image_width=1000.0,
            image_height=800.0,
            prefer_candidates=False,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["origin"]["method"], "small_head_rescue")

    def test_rescue_cannot_promote_raw_person_to_hardhat(self) -> None:
        """A rescue score must not override the detector's raw person class."""
        candidate = {
            "box": [180.0, 90.0, 200.0, 110.0],
            "classId": 0,
            "rawClassId": 1,
            "confidence": 0.10,
            "rawConfidence": 0.10,
            "origin": {"method": "small_head_rescue"},
            "classification": {"pHardhat": 0.95, "threshold": 0.68},
        }
        for prefer in (False, True):
            with self.subTest(prefer_candidates=prefer):
                result = associate_with_baseline(
                    baseline=[], candidates=[candidate],
                    candidate_confidence=0.35, semantic_threshold=0.68,
                    prefer_candidates=prefer,
                )
                self.assertEqual(result, [])
                supported = copy.deepcopy(candidate)
                supported["rawClassId"] = 0
                result = associate_with_baseline(
                    baseline=[], candidates=[supported],
                    candidate_confidence=0.35, semantic_threshold=0.68,
                    prefer_candidates=prefer,
                )
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0]["classId"], 0)
                self.assertEqual(result[0]["confidence"], 0.10)

    def test_large_tile_hat_below_baseline_person_is_suppressed(self) -> None:
        """A torso-sized tile candidate must not be exposed as a hardhat."""
        baseline = [{
            "classId": 1,
            "label": "person",
            "confidence": 0.787,
            "box": [331.0, 285.0, 404.0, 357.0],
        }]
        candidate = {
            "classId": 0,
            "rawClassId": 0,
            "label": "hat",
            "confidence": 0.23,
            "rawConfidence": 0.23,
            "box": [256.0, 327.4, 482.4, 549.6],
            "classification": {"pHardhat": 0.616, "threshold": 0.53},
            "origin": {"region_tag": "bottom_right"},
        }
        result = associate_with_baseline(
            baseline=baseline,
            candidates=[candidate],
            candidate_confidence=0.05,
            min_candidate_side=8.0,
            semantic_threshold=0.53,
            prefer_candidates=True,
            image_width=640.0,
            image_height=640.0,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["classId"], 1)
        self.assertEqual(result[0]["label"], "person")

    def test_rejected_neighbor_does_not_drop_baseline_person(self) -> None:
        """A rejected tile candidate must not erase a valid detector person."""
        baseline = [{
            "classId": 1,
            "label": "person",
            "confidence": 0.82,
            "box": [100.0, 100.0, 160.0, 180.0],
        }]
        result = associate_with_baseline(
            baseline=baseline,
            candidates=[],
            candidate_confidence=0.35,
            min_candidate_side=8.0,
            semantic_threshold=0.68,
            prefer_candidates=True,
            image_width=640.0,
            image_height=480.0,
            suppressed_boxes=[[95.0, 95.0, 165.0, 185.0]],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["classId"], 1)
        self.assertEqual(result[0]["label"], "person")

    def test_high_confidence_large_hat_rejection_is_sent_to_verifier(self) -> None:
        """Large valid SHWD hat boxes are rescued only after the semantic verifier."""
        proposal = {
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.86,
            "rawConfidence": 0.86,
            "box": [80.0, 120.0, 240.0, 300.0],
        }
        rejected = copy.deepcopy(proposal)
        rejected["headPresence"] = {
            "margin": 0.01,
            "rejection": "large_body_artifact",
        }
        params = {"require_head_presence": True, "rejected_proposals": []}
        with patch(
            "backend.head_presence.filter_head_regions",
            return_value=([], [rejected]),
        ):
            result = _with_head_presence(
                Image.new("RGB", (640, 480)),
                [proposal],
                object(),
                mock_preprocess,
                params,
                "cpu",
            )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["headPresence"]["rescue"], "high-confidence-large-box-hat")
        self.assertEqual(params["rejected_proposals"], [])


if __name__ == "__main__":
    unittest.main()
