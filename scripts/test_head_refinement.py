"""Unit tests for context expansions and clipped proposal refinement.

Synthetic mocks only; no external weights, network, or datasets required.
"""
from __future__ import annotations

import math
import copy
import sys
import unittest
from pathlib import Path
from typing import Any

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.head_cascade import add_mirrored_proposals, classify_proposals, refine_clipped_proposals


class MockBoxes:
    """Mock Ultralytics Boxes container."""

    def __init__(self, xyxy: list[list[float]], cls: list[int], conf: list[float]) -> None:
        if xyxy:
            self._xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self._cls = torch.tensor(cls, dtype=torch.float32)
            self._conf = torch.tensor(conf, dtype=torch.float32)
        else:
            self._xyxy = torch.empty((0, 4), dtype=torch.float32)
            self._cls = torch.empty((0,), dtype=torch.float32)
            self._conf = torch.empty((0,), dtype=torch.float32)

    @property
    def xyxy(self) -> torch.Tensor:
        return self._xyxy

    @property
    def cls(self) -> torch.Tensor:
        return self._cls

    @property
    def conf(self) -> torch.Tensor:
        return self._conf

    def __len__(self) -> int:
        return len(self._xyxy)


class MockResult:
    """Mock Ultralytics Results object."""

    def __init__(self, xyxy: list[list[float]], cls: list[int], conf: list[float]) -> None:
        self.boxes = MockBoxes(xyxy, cls, conf)


class MockDetector:
    """Mock YOLO detector returning predetermined bounding boxes."""

    def __init__(
        self,
        boxes: list[list[float]] | None = None,
        classes: list[int] | None = None,
        confs: list[float] | None = None,
    ) -> None:
        self.boxes = boxes or []
        self.classes = classes or []
        self.confs = confs or []
        self.calls: list[dict[str, Any]] = []

    def predict(self, image: Image.Image, **kwargs: Any) -> list[MockResult]:
        self.calls.append({"image_size": (image.width, image.height), "kwargs": kwargs})
        return [MockResult(self.boxes, self.classes, self.confs)]


class MockCLIPEncoder:
    """Mock CLIP ViT encoder mapping crop tags to feature vectors."""

    def __init__(self, feature_map: dict[float, torch.Tensor] | None = None) -> None:
        self.feature_map = feature_map or {}
        self.calls: list[int] = []

    def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
        b = tensors.shape[0]
        self.calls.append(b)
        feats = []
        for i in range(b):
            tag = round(float(tensors[i, 0, 0, 0].item()), 4)
            if tag in self.feature_map:
                feats.append(self.feature_map[tag])
            else:
                f = torch.zeros(512, dtype=torch.float32)
                f[0] = 1.0
                feats.append(f)
        return torch.stack(feats)


def make_preprocess(tag_by_size: dict[tuple[int, int], float]):
    """Create preprocess callable that tags tensor by crop dimensions."""
    def _preprocess(crop_img: Image.Image) -> torch.Tensor:
        t = torch.zeros(3, 224, 224, dtype=torch.float32)
        tag = tag_by_size.get((crop_img.width, crop_img.height), float(crop_img.width))
        t[0, 0, 0] = float(tag)
        return t
    return _preprocess


class TestHeadCascadeRefinement(unittest.TestCase):
    def test_mirror_maps_boxes_and_keeps_actual_score(self) -> None:
        detector = MockDetector(boxes=[[10., 20., 40., 60.]], classes=[1], confs=[.2])
        image = Image.new('RGB', (100, 100))
        result = add_mirrored_proposals(detector, image, [], confidence=.15)
        self.assertEqual(result[0]['box'], [60., 20., 90., 60.])
        self.assertAlmostEqual(result[0]['confidence'], .2)
        self.assertEqual(result[0]['origin']['method'], 'horizontal_mirror')

    def test_empty_mirror_keeps_original_and_does_not_mutate(self) -> None:
        props = [{'box': [10., 20., 40., 60.], 'classId': 1, 'confidence': .2}]
        original = copy.deepcopy(props)
        result = add_mirrored_proposals(MockDetector(), Image.new('RGB', (100, 100)), props)
        self.assertEqual(len(result), 1)
        for key, value in original[0].items():
            self.assertEqual(result[0][key], value)
        self.assertEqual(props, original)

    def test_mirror_deduplicates_same_head_and_preserves_neighbor(self) -> None:
        props = [{'box': [60., 20., 90., 60.], 'classId': 1, 'confidence': .8}]
        detector = MockDetector(boxes=[[10., 20., 40., 60.], [60., 20., 90., 60.]],
                                classes=[0, 1], confs=[.7, .6])
        result = add_mirrored_proposals(detector, Image.new('RGB', (100, 100)), props)
        self.assertEqual(len(result), 2)
        scores = sorted(r['confidence'] for r in result)
        self.assertAlmostEqual(scores[0], .6)
        self.assertAlmostEqual(scores[1], .8)

    def test_mirror_rejects_invalid_predictions(self) -> None:
        detector = MockDetector(boxes=[[10., 20., 40., 60.]]*3,
                                classes=[.5, 1, 1], confs=[.5, float('nan'), 1.1])
        self.assertEqual(add_mirrored_proposals(detector, Image.new('RGB', (100, 100)), []), [])

    """Test suite for context-expanded classification and clipped proposal refinement."""

    def setUp(self) -> None:
        self.params = {
            "coefficients": [1.0] + [0.0] * 511,
            "bias": 0.0,
            "threshold": 0.5,
            "crop_expansion": 0.12,
            "min_side": 1,
            "method": "supervised_head",
        }

    def test_default_classifier_behavior_unchanged(self) -> None:
        """Requirement D: Default classifier behavior unchanged when context_expansions is None."""
        image = Image.new("RGB", (400, 400), color=(128, 128, 128))
        proposals = [{
            "box": [100.0, 100.0, 200.0, 200.0],
            "confidence": 0.88,
            "classId": 0,
            "rawConfidence": 0.88,
            "rawClassId": 0,
        }]

        # Normalization of [2.0, 0, ...] gives [1.0, 0, ...] -> sigmoid(1.0) = 0.731 >= 0.5 -> hat
        f_pos = torch.zeros(512, dtype=torch.float32)
        f_pos[0] = 2.0
        encoder = MockCLIPEncoder({124.0: f_pos})
        preprocess = lambda img: torch.full((3, 224, 224), float(img.width), dtype=torch.float32)

        result = classify_proposals(
            image, proposals, encoder, preprocess, self.params, context_expansions=None
        )

        self.assertEqual(len(result), 1)
        res = result[0]
        self.assertEqual(res["classId"], 0)
        self.assertEqual(res["label"], "hat")
        self.assertEqual(res["confidence"], 0.88)
        self.assertEqual(res["rawConfidence"], 0.88)
        self.assertAlmostEqual(res["classification"]["pHardhat"], 0.731058, places=4)
        self.assertEqual(res["classification"]["predictedLabel"], 0)
        self.assertEqual(res["classification"]["predictedName"], "hat")

        # Must NOT expose contextExpansions or contextRule under default behavior
        self.assertNotIn("contextExpansions", res["classification"])
        self.assertNotIn("pHardhatByContext", res["classification"])
        self.assertNotIn("contextRule", res["classification"])

    def test_context_min_prevents_spurious_positive(self) -> None:
        """Requirement D: Context MIN prevents one spurious positive with one negative context, exactly one detection."""
        image = Image.new("RGB", (400, 400), color=(128, 128, 128))
        proposals = [{
            "box": [100.0, 100.0, 150.0, 150.0],
            "confidence": 0.90,
            "classId": 0,
            "rawConfidence": 0.90,
            "rawClassId": 0,
        }]

        # At expansion 0.0: orig box 50x50 -> crop size (50, 50) -> yields p=0.731 (hat)
        # At expansion 0.25: exp=12.5 -> crop size (76, 76) -> yields p=0.269 (person)
        f_pos = torch.zeros(512, dtype=torch.float32)
        f_pos[0] = 2.0  # Normalized: [1.0, 0, ...] -> sigmoid(1.0) = 0.731
        f_neg = torch.zeros(512, dtype=torch.float32)
        f_neg[0] = -2.0  # Normalized: [-1.0, 0, ...] -> sigmoid(-1.0) = 0.269

        tag_by_size = {(50, 50): 10.0, (76, 76): 20.0}
        preprocess = make_preprocess(tag_by_size)
        encoder = MockCLIPEncoder({10.0: f_pos, 20.0: f_neg})

        result = classify_proposals(
            image, proposals, encoder, preprocess, self.params, context_expansions=[0.0, 0.25]
        )

        self.assertEqual(len(result), 1, "Must return exactly one detection")
        res = result[0]
        # MIN across contexts: min(0.731, 0.269) = 0.269 < 0.5 -> classId 1 (person)
        self.assertEqual(res["classId"], 1, "Spurious positive hat must be converted to person")
        self.assertEqual(res["label"], "person")
        self.assertEqual(res["confidence"], 0.90)  # Preserved detector confidence

        clf = res["classification"]
        self.assertAlmostEqual(clf["pHardhat"], 0.26894, places=4)
        self.assertEqual(clf["predictedLabel"], 1)
        self.assertEqual(clf["predictedName"], "person")
        self.assertEqual(clf["contextExpansions"], [0.0, 0.25])
        self.assertEqual(clf["contextRule"], "minimum-hardhat-probability")
        self.assertIn(0.0, clf["pHardhatByContext"])
        self.assertIn(0.25, clf["pHardhatByContext"])
        self.assertGreater(clf["pHardhatByContext"][0.0], 0.5)
        self.assertLess(clf["pHardhatByContext"][0.25], 0.5)

    def test_small_detector_head_uses_resolution_aware_context(self) -> None:
        """Small raw hardhat proposals use the strongest context, not a background-dominated minimum."""
        image = Image.new("RGB", (400, 400), color=(128, 128, 128))
        proposals = [{
            "box": [100.0, 100.0, 120.0, 120.0],
            "confidence": 0.70,
            "rawConfidence": 0.70,
            "classId": 0,
            "rawClassId": 0,
        }]
        f_by_size = {
            (20, 20): torch.tensor([2.0] + [0.0] * 511),
            (24, 24): torch.tensor([-2.0] + [0.0] * 511),
            (30, 30): torch.tensor([1.0] + [0.0] * 511),
        }
        preprocess = make_preprocess({key: float(i + 1) for i, key in enumerate(f_by_size)})
        encoder = MockCLIPEncoder({float(i + 1): value for i, value in enumerate(f_by_size.values())})
        result = classify_proposals(
            image, proposals, encoder, preprocess, {**self.params, "small_head_context_rule": "maximum"}, context_expansions=[0.0, 0.2, 0.5]
        )
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["classification"]["contextRule"], "small-head-maximum-hardhat-probability")

    def test_invalid_context_sequence_rejects(self) -> None:
        """Requirement D: Invalid context sequence rejects including bool/NaN."""
        image = Image.new("RGB", (400, 400), color=(128, 128, 128))
        proposals = [{"box": [50.0, 50.0, 100.0, 100.0], "confidence": 0.8}]
        encoder = MockCLIPEncoder()
        preprocess = lambda img: torch.zeros(3, 224, 224)

        invalid_cases = [
            [],  # Nonempty required
            [True],  # bool rejected
            [0.1, False],  # bool rejected
            [float("nan")],  # NaN rejected
            [float("inf")],  # Inf rejected
            [-0.05],  # Out of [0, 0.75]
            [0.80],  # Out of [0, 0.75]
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],  # >6 unique scales
            "0.1,0.2",  # String instead of sequence
        ]

        for invalid in invalid_cases:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    classify_proposals(
                        image, proposals, encoder, preprocess, self.params, context_expansions=invalid  # type: ignore
                    )

    def test_original_image_border_boxes_not_refined(self) -> None:
        """Requirement D: Original-image-border boxes not refined."""
        image = Image.new("RGB", (1000, 1000), color=(128, 128, 128))
        # Candidate touching the left image boundary (x1=0.0)
        proposals = [{
            "box": [0.0, 50.0, 40.0, 90.0],
            "confidence": 0.75,
            "classId": 1,
            "origin": {"region_box": [0.0, 0.0, 500.0, 500.0]},
        }]

        detector = MockDetector(boxes=[[0, 50, 60, 90]], classes=[1], confs=[0.85])
        refined = refine_clipped_proposals(detector, image, proposals, confidence=0.35)

        self.assertEqual(len(detector.calls), 0, "Detector should not be called for image-border boxes")
        self.assertEqual(len(refined), 1)
        self.assertEqual(refined[0]["box"], [0.0, 50.0, 40.0, 90.0], "Original box must remain unchanged")

    def test_internal_edge_detection_refined_with_local_to_global_mapping(self) -> None:
        """Requirement D: Internal-edge detection is refined with local-to-global mapping."""
        image = Image.new("RGB", (1000, 1000), color=(128, 128, 128))
        # Proposal touching right internal tile boundary (rx2 = 500.0 < 1000 - 2)
        orig_box = [450.0, 100.0, 500.0, 160.0]
        region_box = [200.0, 0.0, 500.0, 400.0]
        proposals = [{
            "box": orig_box,
            "confidence": 0.55,
            "classId": 1,
            "rawConfidence": 0.55,
            "rawClassId": 1,
            "label": "person",
            "origin": {"region_box": region_box, "source": "tile_0"},
        }]

        # ROI for orig_box with expansion=0.5:
        # orig_w=50, orig_h=60; exp_w=25, exp_h=30 -> roi_box = [425, 70, 525, 190]
        # In local ROI coords: unclipped head is [25.0, 30.0, 95.0, 90.0] (w=70, h=60)
        # Mapped to global: [25+425, 30+70, 95+425, 90+70] = [450.0, 100.0, 520.0, 160.0]
        detector = MockDetector(
            boxes=[[25.0, 30.0, 95.0, 90.0]],
            classes=[0],
            confs=[0.85],
        )

        refined = refine_clipped_proposals(
            detector, image, proposals, confidence=0.35, expansion=0.5
        )

        self.assertEqual(len(detector.calls), 1, "Detector must be called on ROI")
        self.assertEqual(len(refined), 1)
        res = refined[0]

        # Check local-to-global mapping
        self.assertEqual(res["box"], [450.0, 100.0, 520.0, 160.0])
        self.assertEqual(res["classId"], 0)
        self.assertEqual(res["rawClassId"], 0)
        self.assertAlmostEqual(res["confidence"], 0.85)
        self.assertAlmostEqual(res["rawConfidence"], 0.85)
        self.assertEqual(res["label"], "hat")

        # Provenance checks
        prov = res.get("origin", {})
        self.assertEqual(prov.get("method"), "clipped_edge_refinement")
        self.assertEqual(prov.get("roi_box"), [425, 70, 525, 190])
        self.assertEqual(prov.get("original_box"), orig_box)
        self.assertEqual(prov.get("original_origin"), {"region_box": region_box, "source": "tile_0"})

    def test_internal_edge_still_refines_when_another_edge_is_image_border(self) -> None:
        image = Image.new('RGB', (1000, 1000))
        proposal = {'box': [900., 450., 1000., 500.], 'confidence': .6, 'classId': 1,
                    'origin': {'region_box': [800., 200., 1000., 500.]}}
        detector = MockDetector(boxes=[[50., 25., 150., 95.]], classes=[1], confs=[.85])
        result = refine_clipped_proposals(detector, image, [proposal])
        self.assertEqual(len(detector.calls), 1)
        self.assertEqual(result[0]['box'], [900., 450., 1000., 520.])

    def test_nonfinite_roi_detection_does_not_replace_a_valid_head(self) -> None:
        image = Image.new('RGB', (1000, 1000))
        proposal = {'box': [450., 100., 500., 160.], 'confidence': .6, 'classId': 1,
                    'origin': {'region_box': [200., 0., 500., 400.]}}
        detector = MockDetector(boxes=[[float('nan'), 30., 95., 90.]], classes=[0], confs=[.9])
        result = refine_clipped_proposals(detector, image, [proposal])
        self.assertEqual(result[0]['box'], proposal['box'])
        self.assertEqual(result[0]['confidence'], .6)

    def test_empty_refinements_preserve_original(self) -> None:
        """Requirement D: Empty refinements preserve original."""
        image = Image.new("RGB", (1000, 1000), color=(128, 128, 128))
        orig_box = [450.0, 100.0, 500.0, 160.0]
        proposals = [{
            "box": orig_box,
            "confidence": 0.60,
            "classId": 1,
            "origin": {"region_box": [200.0, 0.0, 500.0, 400.0]},
        }]

        # Detector returns no detections on ROI
        detector = MockDetector(boxes=[], classes=[], confs=[])
        refined = refine_clipped_proposals(detector, image, proposals, confidence=0.35)

        self.assertEqual(len(detector.calls), 1)
        self.assertEqual(len(refined), 1)
        self.assertEqual(refined[0]["box"], orig_box, "Must preserve original box when predict empty")
        self.assertEqual(refined[0]["confidence"], 0.60)

    def test_neighboring_distinct_heads_preserved(self) -> None:
        """Requirement D: Neighboring distinct heads preserved."""
        image = Image.new("RGB", (1000, 1000), color=(128, 128, 128))
        # Two non-overlapping neighboring heads
        head1 = {
            "box": [100.0, 100.0, 150.0, 160.0],
            "confidence": 0.80,
            "classId": 0,
            "label": "hat",
        }
        head2 = {
            "box": [200.0, 100.0, 250.0, 160.0],
            "confidence": 0.85,
            "classId": 1,
            "label": "person",
        }

        detector = MockDetector()
        refined = refine_clipped_proposals(detector, image, [head1, head2], confidence=0.35)

        self.assertEqual(len(refined), 2, "Both neighboring distinct heads must be preserved")
        boxes = [r["box"] for r in refined]
        self.assertIn([100.0, 100.0, 150.0, 160.0], boxes)
        self.assertIn([200.0, 100.0, 250.0, 160.0], boxes)

    def test_low_score_original_survives_without_replacement(self) -> None:
        image = Image.new('RGB', (1000, 1000))
        for box in ([100., 100., 150., 160.], [450., 100., 500., 160.]):
            with self.subTest(box=box):
                proposal = {'box': box, 'confidence': .2, 'classId': 1,
                            'origin': {'region_box': [200., 0., 500., 400.]},
                            'classification': {'pHardhat': .1}, 'classProbability': .9}
                original = copy.deepcopy(proposal)
                result = refine_clipped_proposals(MockDetector(), image, [proposal], confidence=.35)
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0]['confidence'], .2)
                self.assertEqual(result[0]['classification'], proposal['classification'])
                self.assertEqual(proposal, original)

    def test_replacement_tracks_real_score_and_invalidates_old_classification(self) -> None:
        image = Image.new('RGB', (1000, 1000))
        proposal = {'box': [450., 100., 500., 160.], 'confidence': .8, 'classId': 1,
                    'origin': {'region_box': [200., 0., 500., 400.]},
                    'classification': {'pHardhat': .1}, 'classProbability': .9}
        original = copy.deepcopy(proposal)
        detector = MockDetector(boxes=[[25., 30., 95., 90.]], classes=[0], confs=[.4])
        result = refine_clipped_proposals(detector, image, [proposal], confidence=.35)[0]
        self.assertAlmostEqual(result['confidence'], .4)
        self.assertAlmostEqual(result['rawConfidence'], .4)
        self.assertEqual(result['provenance']['original_confidence'], .8)
        self.assertEqual(result['provenance']['original_raw_class_id'], 1)
        self.assertNotIn('classification', result)
        self.assertNotIn('classProbability', result)
        self.assertEqual(proposal, original)

    def test_malformed_original_predictions_are_rejected(self) -> None:
        image = Image.new('RGB', (1000, 1000))
        proposal = {'box': [100., 100., 150., 160.], 'confidence': .8, 'classId': 1}
        for key, value in [('classId', True), ('classId', .5), ('classId', float('nan')),
                           ('rawClassId', .5), ('confidence', True),
                           ('confidence', float('nan')), ('confidence', 1.1),
                           ('rawConfidence', float('inf')),
                           ('box', [100., 100., float('nan'), 160.])]:
            with self.subTest(key=key, value=value):
                malformed = {**proposal, key: value}
                self.assertEqual(refine_clipped_proposals(MockDetector(), image, [malformed]), [])

    def test_strict_confirmation_retains_failed_internal_edge_as_fallback(self) -> None:
        image = Image.new('RGB', (1000, 1000))
        clipped = {'box': [450., 100., 500., 160.], 'confidence': .8, 'classId': 1,
                   'origin': {'region_box': [200., 0., 500., 400.]}}
        full = {'box': [0., 100., 50., 160.], 'confidence': .8, 'classId': 1,
                'origin': {'region_box': [0., 0., 1000., 1000.]}}
        original = copy.deepcopy([clipped, full])
        result = refine_clipped_proposals(MockDetector(), image, [clipped, full],
                                          require_confirmation=True)
        self.assertEqual(len(result), 2)
        boxes = [item['box'] for item in result]
        self.assertIn(full['box'], boxes)
        self.assertIn(clipped['box'], boxes)
        clipped_result = next(item for item in result if item['box'] == clipped['box'])
        self.assertEqual(clipped_result['refinement']['status'], 'unconfirmed')
        self.assertEqual([clipped, full], original)

    def test_strict_confirmation_retains_real_roi_prediction(self) -> None:
        image = Image.new('RGB', (1000, 1000))
        clipped = {'box': [450., 100., 500., 160.], 'confidence': .8, 'classId': 1,
                   'origin': {'region_box': [200., 0., 500., 400.]}}
        detector = MockDetector(boxes=[[25., 30., 95., 90.]], classes=[1], confs=[.2])
        result = refine_clipped_proposals(detector, image, [clipped], confidence=.15,
                                          require_confirmation=True)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0]['confidence'], .2)
        self.assertEqual(result[0]['box'], [450., 100., 520., 160.])


if __name__ == "__main__":
    unittest.main()
