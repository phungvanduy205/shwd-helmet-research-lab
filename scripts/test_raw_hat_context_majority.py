"""Focused unit tests for opt-in raw-hat multi-context majority aggregation."""
from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.head_cascade import classify_proposals


class MockEncoder(torch.nn.Module):
    """Deterministic mock 512D CLIP encoder fixture."""

    def encode_image(self, batch_tensors: torch.Tensor) -> torch.Tensor:
        bs = batch_tensors.shape[0]
        return torch.ones((bs, 512), dtype=torch.float32)


def mock_preprocess(_: Image.Image) -> torch.Tensor:
    return torch.zeros((3, 224, 224), dtype=torch.float32)


class TestRawHatContextMajority(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (640, 640), color=(128, 128, 128))
        self.encoder = MockEncoder()
        self.params = {
            "coefficients": [0.1] * 512,
            "bias": 0.0,
            "threshold": 0.5,
            "crop_expansion": 0.12,
            "min_side": 8,
            "method": "supervised_head",
            "require_head_presence": False,
        }
        self.default_expansions = [0.0, 0.12, 0.25]
        self.base_hat_proposal = {
            "box": [100.0, 100.0, 200.0, 200.0],
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.85,
            "rawConfidence": 0.85,
            "label": "hat",
        }

    def test_positive_majority_cohort_case_1(self) -> None:
        """Proves positive majority aggregation for [0.636, 0.803, 0.816] produces lower median 0.803."""
        with patch("backend.head_cascade.predict_prob", return_value=[0.636, 0.803, 0.816]):
            res = classify_proposals(
                self.image,
                [copy.deepcopy(self.base_hat_proposal)],
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(len(res), 1)
        det = res[0]
        self.assertEqual(det["classId"], 0)
        self.assertEqual(det["label"], "hat")
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.803, places=3)
        self.assertEqual(det["classification"]["contextRule"], "raw-hat-majority-hardhat-probability")
        self.assertEqual(det["classification"]["rawHatContextRule"], "majority")
        self.assertAlmostEqual(det["classification"]["pHardhatByContext"][0.0], 0.636, places=3)
        self.assertAlmostEqual(det["classification"]["pHardhatByContext"][0.12], 0.803, places=3)
        self.assertAlmostEqual(det["classification"]["pHardhatByContext"][0.25], 0.816, places=3)

    def test_positive_majority_cohort_case_2(self) -> None:
        """Proves positive majority aggregation for [0.673, 0.806, 0.901] produces lower median 0.806."""
        with patch("backend.head_cascade.predict_prob", return_value=[0.673, 0.806, 0.901]):
            res = classify_proposals(
                self.image,
                [copy.deepcopy(self.base_hat_proposal)],
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(len(res), 1)
        det = res[0]
        self.assertEqual(det["classId"], 0)
        self.assertEqual(det["label"], "hat")
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.806, places=3)
        self.assertEqual(det["classification"]["contextRule"], "raw-hat-majority-hardhat-probability")

    def test_weak_majority_rejected(self) -> None:
        """Proves weak majority [0.2, 0.3, 0.9] is rejected as non-hardhat (person)."""
        with patch("backend.head_cascade.predict_prob", return_value=[0.2, 0.3, 0.9]):
            res = classify_proposals(
                self.image,
                [copy.deepcopy(self.base_hat_proposal)],
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(len(res), 1)
        det = res[0]
        self.assertEqual(det["classId"], 1)
        self.assertEqual(det["label"], "person")
        self.assertEqual(det["rawClassId"], 0)
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.3, places=3)
        self.assertEqual(det["classification"]["contextRule"], "raw-hat-majority-hardhat-probability")

    def test_even_count_lower_median(self) -> None:
        """Proves 4 context expansions use lower central value rather than mean or upper median."""
        expansions = [0.0, 0.10, 0.20, 0.30]
        with patch("backend.head_cascade.predict_prob", return_value=[0.60, 0.72, 0.84, 0.92]):
            res = classify_proposals(
                self.image,
                [copy.deepcopy(self.base_hat_proposal)],
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(len(res), 1)
        det = res[0]
        self.assertEqual(det["classId"], 0)
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.72, places=3)
        self.assertEqual(det["classification"]["contextRule"], "raw-hat-majority-hardhat-probability")

    def test_class1_person_unchanged(self) -> None:
        """Proves raw class 1 proposals bypass majority aggregation and retain minimum rule."""
        person_proposal = {
            "box": [100.0, 100.0, 200.0, 200.0],
            "classId": 1,
            "rawClassId": 1,
            "confidence": 0.85,
            "rawConfidence": 0.85,
            "label": "person",
        }
        with patch("backend.head_cascade.predict_prob", return_value=[0.2, 0.85, 0.90]):
            res = classify_proposals(
                self.image,
                [person_proposal],
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(len(res), 1)
        det = res[0]
        self.assertEqual(det["classId"], 1)
        self.assertEqual(det["label"], "person")
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.2, places=3)
        self.assertEqual(det["classification"]["contextRule"], "minimum-hardhat-probability")

    def test_low_raw_confidence_falls_back_to_minimum(self) -> None:
        """Proves raw confidence < 0.35 does not qualify for majority rule and uses minimum."""
        low_conf_proposal = copy.deepcopy(self.base_hat_proposal)
        low_conf_proposal["confidence"] = 0.30
        low_conf_proposal["rawConfidence"] = 0.30
        with patch("backend.head_cascade.predict_prob", return_value=[0.2, 0.85, 0.90]):
            res = classify_proposals(
                self.image,
                [low_conf_proposal],
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(len(res), 1)
        det = res[0]
        self.assertEqual(det["classId"], 1)
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.2, places=3)
        self.assertEqual(det["classification"]["contextRule"], "minimum-hardhat-probability")

    def test_default_minimum_rule_preserved(self) -> None:
        """Proves default behavior when raw_hat_context_rule is omitted is minimum."""
        with patch("backend.head_cascade.predict_prob", return_value=[0.2, 0.85, 0.90]):
            res = classify_proposals(
                self.image,
                [copy.deepcopy(self.base_hat_proposal)],
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=self.default_expansions,
            )
        self.assertEqual(len(res), 1)
        det = res[0]
        self.assertEqual(det["classId"], 1)
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.2, places=3)
        self.assertEqual(det["classification"]["contextRule"], "minimum-hardhat-probability")

    def test_explicit_invalid_rule_raises(self) -> None:
        """Proves unsupported raw_hat_context_rule strings raise ValueError."""
        for invalid_rule in ("average", "maximum", "unknown", ""):
            with self.assertRaises(ValueError):
                classify_proposals(
                    self.image,
                    [copy.deepcopy(self.base_hat_proposal)],
                    self.encoder,
                    mock_preprocess,
                    self.params,
                    context_expansions=self.default_expansions,
                    raw_hat_context_rule=invalid_rule,
                )

    def test_nan_inf_out_of_range_raises(self) -> None:
        """Proves non-finite or out-of-range probabilities raise ValueError."""
        bad_outputs = [
            [float("nan"), 0.8, 0.9],
            [0.7, float("inf"), 0.9],
            [-0.1, 0.8, 0.9],
            [0.7, 1.2, 0.9],
            [float("-inf"), 0.8, 0.9],
        ]
        for bad in bad_outputs:
            with patch("backend.head_cascade.predict_prob", return_value=bad):
                with self.assertRaises(ValueError):
                    classify_proposals(
                        self.image,
                        [copy.deepcopy(self.base_hat_proposal)],
                        self.encoder,
                        mock_preprocess,
                        self.params,
                        context_expansions=self.default_expansions,
                        raw_hat_context_rule="majority",
                    )

    def test_input_immutability(self) -> None:
        """Proves classify_proposals does not mutate input proposals list or nested dicts."""
        input_list = [copy.deepcopy(self.base_hat_proposal)]
        snapshot = copy.deepcopy(input_list)
        with patch("backend.head_cascade.predict_prob", return_value=[0.636, 0.803, 0.816]):
            res = classify_proposals(
                self.image,
                input_list,
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(input_list, snapshot)
        self.assertIsNot(res[0], input_list[0])

    def test_raw_confidence_preserved(self) -> None:
        """Proves raw confidence and objectness score are preserved without calibration conflation."""
        prop = copy.deepcopy(self.base_hat_proposal)
        prop["confidence"] = 0.771
        prop["rawConfidence"] = 0.771
        with patch("backend.head_cascade.predict_prob", return_value=[0.636, 0.803, 0.816]):
            res = classify_proposals(
                self.image,
                [prop],
                self.encoder,
                mock_preprocess,
                self.params,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(res[0]["confidence"], 0.771)
        self.assertEqual(res[0]["rawConfidence"], 0.771)

    def test_small_head_and_native_priority_preserved(self) -> None:
        """Proves small_head_context_rule='maximum' and native small head paths take priority."""
        small_prop = {
            "box": [10.0, 10.0, 40.0, 40.0],  # 30x30 <= 72px
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.85,
            "rawConfidence": 0.85,
            "label": "hat",
        }
        params_with_small = {
            **self.params,
            "small_head_context_rule": "maximum",
        }
        with patch("backend.head_cascade.predict_prob", return_value=[0.2, 0.3, 0.88]):
            res = classify_proposals(
                self.image,
                [small_prop],
                self.encoder,
                mock_preprocess,
                params_with_small,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(len(res), 1)
        det = res[0]
        self.assertEqual(det["classId"], 0)
        self.assertAlmostEqual(det["classification"]["pHardhat"], 0.88, places=2)
        self.assertEqual(det["classification"]["contextRule"], "small-head-maximum-hardhat-probability")

        # Native small head profile priority check
        params_with_native = {
            **self.params,
            "small_head_profile": {
                "sha256": "mocksha",
                "head": {
                    "coefficients": [0.1] * 512,
                    "bias": 0.0,
                    "threshold": 0.5,
                },
            },
        }
        # predict_prob is called twice: first for normal features, second for native features
        with patch("backend.head_cascade.predict_prob", side_effect=[[0.2, 0.3, 0.4], [0.1, 0.2, 0.95]]):
            res_native = classify_proposals(
                self.image,
                [small_prop],
                self.encoder,
                mock_preprocess,
                params_with_native,
                context_expansions=self.default_expansions,
                raw_hat_context_rule="majority",
            )
        self.assertEqual(len(res_native), 1)
        det_native = res_native[0]
        self.assertEqual(det_native["classId"], 0)
        self.assertAlmostEqual(det_native["classification"]["pHardhat"], 0.95, places=2)
        self.assertEqual(det_native["classification"]["contextRule"], "native-small-head-maximum-context")


if __name__ == "__main__":
    unittest.main()
