"""Unit tests for learned head-presence integration in backend/head_cascade.py.

Verifies:
- Default legacy head presence called unchanged when learned profile path is not set.
- Explicit disabled presence (require_head_presence=False) returns proposals unchanged.
- Learned profile validation: path traversal/absolute paths, mismatched encoder SHA256,
  ineligible profile, and missing profile fail closed with explicit ValueError (no silent fallback).
- Learned profile correctly accepts synthetic heads and rejects synthetic backgrounds
  while preserving class, score, geometry, provenance, and input immutability.
- Rejected proposals collector receives rejected items.
- No high-confidence large-box rescue override on learned rejections.
- Result metadata contains pHead, threshold, profileSha256, and never synthesizes legacy
  CLIP similarities or margin.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.head_cascade import _resolve_bounded_presence_path, _with_head_presence

VALID_ENCODER_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


class MockClipEncoder(torch.nn.Module):
    """Deterministic mock 512D CLIP encoder returning configured features."""

    def __init__(self, feature_rows: list[torch.Tensor] | None = None) -> None:
        super().__init__()
        self.feature_rows = feature_rows
        self.cursor = 0

    def encode_image(self, batch_tensors: torch.Tensor) -> torch.Tensor:
        bs = batch_tensors.shape[0]
        if self.feature_rows is not None and self.cursor < len(self.feature_rows):
            res = self.feature_rows[self.cursor]
            self.cursor += 1
            return res
        return torch.ones((bs, 512), dtype=torch.float32)


def dummy_preprocess(img: Image.Image) -> torch.Tensor:
    return torch.zeros((3, 224, 224), dtype=torch.float32)


class TestCurrentPresenceIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (300, 300), color=(128, 128, 128))
        self.temp_directory = tempfile.TemporaryDirectory(prefix="presence_integration_", dir=ROOT / "runs")
        self.tmp_dir = Path(self.temp_directory.name)
        self.profile_file = self.tmp_dir / "valid_profile.json"
        self.rel_profile_path = str(self.profile_file.relative_to(ROOT)).replace("\\", "/")

        # Logistic weights: first feature +10.0, rest 0.0, bias -2.0, threshold 0.50
        weights = [0.0] * 512
        weights[0] = 10.0
        self.valid_profile_data = {
            "protocol": "head-presence-logistic-clip-v1",
            "encoderSha256": VALID_ENCODER_SHA,
            "coefficients": weights,
            "bias": -2.0,
            "threshold": 0.50,
            "eligible": True,
        }
        self.profile_file.write_text(json.dumps(self.valid_profile_data), encoding="utf-8")

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def test_disabled_presence_unchanged(self) -> None:
        """When require_head_presence=False, proposals are returned completely unchanged."""
        proposals = [
            {"box": [10, 10, 50, 50], "classId": 0, "confidence": 0.8},
            {"box": [60, 60, 100, 100], "classId": 1, "confidence": 0.4},
        ]
        params = {"require_head_presence": False}
        encoder = MockClipEncoder()
        res = _with_head_presence(self.image, proposals, encoder, dummy_preprocess, params, "cpu")
        self.assertEqual(res, proposals)

    def test_default_legacy_called_unchanged_when_no_opt_in(self) -> None:
        """When require_head_presence=True but learned profile path is omitted, legacy filter runs."""
        proposals = [{"box": [10, 10, 50, 50], "classId": 0, "confidence": 0.8}]
        params = {"require_head_presence": True}
        encoder = MockClipEncoder()

        mock_accepted = [copy.deepcopy(proposals[0])]
        mock_accepted[0]["headPresence"] = {"margin": 0.05, "similarities": {"head": 0.25}}
        mock_rejected = []

        with patch("backend.head_presence.filter_head_regions", return_value=(mock_accepted, mock_rejected)) as mock_leg:
            res = _with_head_presence(self.image, proposals, encoder, dummy_preprocess, params, "cpu")
            mock_leg.assert_called_once()
            self.assertEqual(len(res), 1)
            self.assertIn("margin", res[0]["headPresence"])

    def test_learned_profile_path_escape_refused(self) -> None:
        """Path traversal or absolute paths in learned_presence_profile_path raise explicit ValueError."""
        params = {
            "require_head_presence": True,
            "learned_presence_profile_path": "../outside.json",
            "encoder_sha256": VALID_ENCODER_SHA,
        }
        encoder = MockClipEncoder()
        with self.assertRaises(ValueError) as ctx:
            _with_head_presence(self.image, [], encoder, dummy_preprocess, params, "cpu")
        self.assertIn("Path traversal", str(ctx.exception))

        # Absolute path check
        params["learned_presence_profile_path"] = "C:/Windows/system32/cmd.exe"
        with self.assertRaises(ValueError) as ctx:
            _with_head_presence(self.image, [], encoder, dummy_preprocess, params, "cpu")
        self.assertIn("Absolute", str(ctx.exception))

    def test_learned_profile_mismatched_or_invalid_encoder_sha_refused(self) -> None:
        """Missing or mismatched encoder_sha256 fails closed with explicit ValueError."""
        encoder = MockClipEncoder()

        # Missing encoder_sha256
        params = {
            "require_head_presence": True,
            "learned_presence_profile_path": self.rel_profile_path,
        }
        with self.assertRaises(ValueError) as ctx:
            _with_head_presence(self.image, [], encoder, dummy_preprocess, params, "cpu")
        self.assertIn("Valid 64-hex encoder_sha256 is required", str(ctx.exception))

        # Invalid format (non-64 hex)
        params["encoder_sha256"] = "invalid_short_sha"
        with self.assertRaises(ValueError) as ctx:
            _with_head_presence(self.image, [], encoder, dummy_preprocess, params, "cpu")
        self.assertIn("Valid 64-hex encoder_sha256 is required", str(ctx.exception))

        # Mismatched SHA (profile declares VALID_ENCODER_SHA)
        params["encoder_sha256"] = "a" * 64
        with self.assertRaises(ValueError) as ctx:
            _with_head_presence(self.image, [], encoder, dummy_preprocess, params, "cpu")
        self.assertIn("Head-presence profile/encoder mismatch", str(ctx.exception))

    def test_learned_profile_ineligible_refused(self) -> None:
        """Profile with eligible=False fails closed with explicit ValueError."""
        ineligible_profile = self.tmp_dir / "ineligible.json"
        data = copy.deepcopy(self.valid_profile_data)
        data["eligible"] = False
        ineligible_profile.write_text(json.dumps(data), encoding="utf-8")

        params = {
            "require_head_presence": True,
            "learned_presence_profile_path": str(ineligible_profile.relative_to(ROOT)).replace("\\", "/"),
            "encoder_sha256": VALID_ENCODER_SHA,
        }
        encoder = MockClipEncoder()
        with self.assertRaises(ValueError) as ctx:
            _with_head_presence(self.image, [], encoder, dummy_preprocess, params, "cpu")
        self.assertIn("did not pass validation admission", str(ctx.exception))

    def test_learned_accepts_head_rejects_background_preserving_invariants(self) -> None:
        """Learned filter accepts high-probability head and rejects low-probability background."""
        # Proposal 1: Head crop -> positive feature [1.0, 0, ...] -> sigmoid(10*1 - 2) ~ 0.9997 >= 0.50 -> accepted
        # Proposal 2: Background crop -> negative feature [-1.0, 0, ...] -> sigmoid(-10*1 - 2) ~ 0.000006 < 0.50 -> rejected
        feat_head = torch.zeros((1, 512), dtype=torch.float32)
        feat_head[0, 0] = 1.0

        feat_bg = torch.zeros((1, 512), dtype=torch.float32)
        feat_bg[0, 0] = -1.0

        # filter_learned_regions stacks valid crops and runs batch encode
        combined_features = torch.zeros((2, 512), dtype=torch.float32)
        combined_features[0, 0] = 1.0
        combined_features[1, 0] = -1.0
        encoder = MockClipEncoder(feature_rows=[combined_features])

        proposals = [
            {
                "box": [10.0, 10.0, 50.0, 50.0],
                "classId": 0,
                "confidence": 0.82,
                "rawClassId": 0,
                "rawConfidence": 0.82,
                "origin": {"method": "baseline_detector"},
            },
            {
                "box": [60.0, 60.0, 100.0, 100.0],
                "classId": 1,
                "confidence": 0.65,
                "rawClassId": 1,
                "rawConfidence": 0.65,
                "origin": {"method": "baseline_detector"},
            },
        ]
        proposals_copy = copy.deepcopy(proposals)
        rejected_collector: list[dict] = []
        params = {
            "require_head_presence": True,
            "learned_presence_profile_path": self.rel_profile_path,
            "encoder_sha256": VALID_ENCODER_SHA,
            "rejected_proposals": rejected_collector,
        }

        accepted = _with_head_presence(self.image, proposals, encoder, dummy_preprocess, params, "cpu")

        # Input proposals must remain completely immutable
        self.assertEqual(proposals, proposals_copy)

        # Exactly 1 accepted (the head proposal)
        self.assertEqual(len(accepted), 1)
        accepted_item = accepted[0]
        self.assertEqual(accepted_item["box"], [10.0, 10.0, 50.0, 50.0])
        self.assertEqual(accepted_item["classId"], 0)
        self.assertEqual(accepted_item["confidence"], 0.82)
        self.assertEqual(accepted_item["rawClassId"], 0)
        self.assertEqual(accepted_item["rawConfidence"], 0.82)
        self.assertEqual(accepted_item["origin"], {"method": "baseline_detector"})

        # Exactly 1 rejected in rejected_collector
        self.assertEqual(len(rejected_collector), 1)
        rejected_item = rejected_collector[0]
        self.assertEqual(rejected_item["box"], [60.0, 60.0, 100.0, 100.0])
        self.assertEqual(rejected_item["confidence"], 0.65)

        # Metadata checks: pHead, threshold, profileSha256 present; similarities/margin absent
        hp_acc = accepted_item["headPresence"]
        self.assertIn("pHead", hp_acc)
        self.assertGreater(hp_acc["pHead"], 0.90)
        self.assertEqual(hp_acc["threshold"], 0.50)
        self.assertEqual(hp_acc["method"], "head-presence-logistic-clip-v1")
        self.assertIn("profileSha256", hp_acc)

        self.assertNotIn("margin", hp_acc)
        self.assertNotIn("similarities", hp_acc)
        self.assertNotIn("rejection", hp_acc)
        self.assertNotIn("rescue", hp_acc)

        hp_rej = rejected_item["headPresence"]
        self.assertIn("pHead", hp_rej)
        self.assertLess(hp_rej["pHead"], 0.10)
        self.assertNotIn("margin", hp_rej)
        self.assertNotIn("similarities", hp_rej)

    def test_no_high_confidence_rescue_override_on_learned_rejection(self) -> None:
        """High-confidence large box (legacy rescue candidate) is NOT rescued when learned filter rejects it."""
        # Proposal: conf 0.95, side 60px (side >= 40), class 0.
        # Under legacy, large_body_artifact with conf >= 0.80 was rescued.
        # Under learned profile, learned rejection stays rejected!
        bg_features = torch.zeros((1, 512), dtype=torch.float32)
        bg_features[0, 0] = -1.0  # -> logit -12 -> rejected
        encoder = MockClipEncoder(feature_rows=[bg_features])

        proposals = [
            {
                "box": [10.0, 10.0, 70.0, 70.0],  # side = 60 >= 40
                "classId": 0,
                "confidence": 0.95,
                "rawClassId": 0,
                "rawConfidence": 0.95,
            }
        ]
        rejected_collector: list[dict] = []
        params = {
            "require_head_presence": True,
            "learned_presence_profile_path": self.rel_profile_path,
            "encoder_sha256": VALID_ENCODER_SHA,
            "rejected_proposals": rejected_collector,
        }

        accepted = _with_head_presence(self.image, proposals, encoder, dummy_preprocess, params, "cpu")
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected_collector), 1)
        self.assertNotIn("rescue", rejected_collector[0]["headPresence"])


if __name__ == "__main__":
    unittest.main()
