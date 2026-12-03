"""Unit tests for runtime context MLP presence gating in backend/learned_head_presence.py."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

from backend.learned_head_presence import (
    filter_learned_regions,
    load_profile,
)


class TestContextPresenceRuntime(unittest.TestCase):
    def setUp(self) -> None:
        runs_dir = ROOT / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        self._temp_dir_obj = tempfile.TemporaryDirectory(dir=runs_dir, prefix="tmp_test_ctx_rt_")
        self.tmp_dir = Path(self._temp_dir_obj.name).resolve()

        self.fake_encoder_sha = "1" * 64

        # Create synthetic valid state dict for MLP
        self.state_dict = {
            "net.0.weight": torch.zeros((64, 1024), dtype=torch.float32),
            "net.0.bias": torch.zeros((64,), dtype=torch.float32),
            "net.3.weight": torch.zeros((1, 64), dtype=torch.float32),
            "net.3.bias": torch.zeros((1,), dtype=torch.float32),
        }
        self.state_file = self.tmp_dir / "model_state.pt"
        torch.save(self.state_dict, self.state_file)
        self.state_sha = hashlib.sha256(self.state_file.read_bytes()).hexdigest().lower()

        # Relative statePath from ROOT
        rel_state_path = str(self.state_file.relative_to(ROOT)).replace("\\", "/")

        self.valid_context_profile = {
            "protocol": "head-presence-context-mlp-clip-v1",
            "encoderSha256": self.fake_encoder_sha,
            "manifestSha256": "2" * 64,
            "cropManifestSha256": "3" * 64,
            "threshold": 0.55,
            "eligible": True,
            "featurePolicy": "unit-tight-unit-context-concat",
            "contextExpansion": 0.5,
            "architecture": {"input": 1024, "hidden": 64, "output": 1},
            "candidateVal": {
                "headRecall": 0.985,
                "class0_precision": 0.94,
                "class0_recall": 0.985,
                "class1_precision": 0.94,
                "class1_recall": 0.94,
            },
            "calibrationScope": "Train/Val crops; not independent Test",
            "statePath": rel_state_path,
            "stateSha256": self.state_sha,
        }

        self.prof_file = self.tmp_dir / "profile.json"
        self.prof_file.write_text(json.dumps(self.valid_context_profile, indent=2), encoding="utf-8")

    def tearDown(self) -> None:
        self._temp_dir_obj.cleanup()

    def test_load_context_profile_success(self) -> None:
        prof = load_profile(self.prof_file, self.fake_encoder_sha)
        self.assertEqual(prof["protocol"], "head-presence-context-mlp-clip-v1")
        self.assertIn("loaded_state", prof)
        self.assertIn("sha256", prof)
        state = prof["loaded_state"]
        self.assertEqual(state["net.0.weight"].shape, (64, 1024))
        self.assertEqual(state["net.0.bias"].shape, (64,))
        self.assertEqual(state["net.3.weight"].shape, (1, 64))
        self.assertEqual(state["net.3.bias"].shape, (1,))

    def test_load_context_profile_rejects_encoder_mismatch(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            load_profile(self.prof_file, "0" * 64)
        self.assertIn("profile/encoder mismatch", str(ctx.exception))

    def test_load_context_profile_rejects_ineligible_or_metrics(self) -> None:
        bad_prof = copy.deepcopy(self.valid_context_profile)
        bad_prof["eligible"] = False
        f = self.tmp_dir / "ineligible.json"
        f.write_text(json.dumps(bad_prof), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_profile(f, self.fake_encoder_sha)
        self.assertIn("eligible", str(ctx.exception))

        # Inadmissible candidateVal metric
        bad_prof2 = copy.deepcopy(self.valid_context_profile)
        bad_prof2["candidateVal"]["headRecall"] = 0.95
        f2 = self.tmp_dir / "bad_metric.json"
        f2.write_text(json.dumps(bad_prof2), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_profile(f2, self.fake_encoder_sha)
        self.assertIn("headRecall", str(ctx.exception))

    def test_load_context_profile_rejects_path_traversal_and_tampered_state(self) -> None:
        # Traversal in statePath
        bad_prof = copy.deepcopy(self.valid_context_profile)
        bad_prof["statePath"] = "../outside/state.pt"
        f = self.tmp_dir / "traversal.json"
        f.write_text(json.dumps(bad_prof), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_profile(f, self.fake_encoder_sha)
        self.assertIn("statePath", str(ctx.exception))

        # Tampered state SHA
        bad_prof2 = copy.deepcopy(self.valid_context_profile)
        bad_prof2["stateSha256"] = "f" * 64
        f2 = self.tmp_dir / "bad_sha.json"
        f2.write_text(json.dumps(bad_prof2), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_profile(f2, self.fake_encoder_sha)
        self.assertIn("State SHA mismatch", str(ctx.exception))

    def test_filter_context_regions_decision_boundary_and_immutability(self) -> None:
        # Set weights such that positive bias yields pHead > 0.55 and negative bias yields pHead < 0.55
        # net.3.bias = +2.0 -> sigmoid(2.0) ~ 0.88 >= 0.55 -> accepted
        # net.3.bias = -2.0 -> sigmoid(-2.0) ~ 0.12 < 0.55 -> rejected
        prof = load_profile(self.prof_file, self.fake_encoder_sha)

        image = Image.new("RGB", (100, 100), color=(100, 150, 200))
        proposals = [
            {"box": [20, 20, 40, 40], "classId": 0, "confidence": 0.85, "rawConfidence": 0.85},
            {"box": [50, 50, 70, 70], "classId": 1, "confidence": 0.70, "rawConfidence": 0.70},
        ]
        proposals_copy = copy.deepcopy(proposals)

        # Mock encoder that returns unit-norm 512D vectors
        class MockEncoder(torch.nn.Module):
            def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
                feats = torch.ones((tensors.shape[0], 512), dtype=torch.float32)
                return feats / feats.norm(dim=-1, keepdim=True)

        encoder = MockEncoder()
        preprocess = lambda img: torch.zeros(3, 224, 224)

        # Case 1: High logit -> All accepted
        prof["loaded_state"]["net.3.bias"] = torch.tensor([2.0], dtype=torch.float32)
        accepted, rejected = filter_learned_regions(image, proposals, encoder, preprocess, prof)

        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(rejected), 0)
        self.assertEqual(proposals, proposals_copy)  # Non-mutation
        for a in accepted:
            self.assertIn("headPresence", a)
            hp = a["headPresence"]
            self.assertEqual(hp["method"], "head-presence-context-mlp-clip-v1")
            self.assertGreaterEqual(hp["pHead"], prof["threshold"])
            self.assertNotIn("margin", hp)  # No cosine margin invented
            self.assertNotIn("similarities", hp)

        # Case 2: Low logit -> All rejected
        prof["loaded_state"]["net.3.bias"] = torch.tensor([-2.0], dtype=torch.float32)
        accepted, rejected = filter_learned_regions(image, proposals, encoder, preprocess, prof)

        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 2)
        for r in rejected:
            self.assertIn("headPresence", r)
            hp = r["headPresence"]
            self.assertLess(hp["pHead"], prof["threshold"])
            self.assertEqual(hp["rejection"], "learned_head_background")
            self.assertNotIn("margin", hp)

    def test_pixel_crop_expansion_and_batch_bounding(self) -> None:
        """Verify view tensors are encoded in batches of at most 32 (16 proposals)."""
        prof = load_profile(self.prof_file, self.fake_encoder_sha)
        image = Image.new("RGB", (200, 200), color=(50, 50, 50))

        # Create 20 proposals (requires two batches: 16 proposals -> 32 tensors, then 4 proposals -> 8 tensors)
        proposals = [
            {"box": [10 + i * 5, 10 + i * 5, 25 + i * 5, 25 + i * 5], "classId": 0, "confidence": 0.9}
            for i in range(20)
        ]

        batch_sizes_seen = []

        class BatchTrackerEncoder(torch.nn.Module):
            def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
                batch_sizes_seen.append(tensors.shape[0])
                feats = torch.ones((tensors.shape[0], 512), dtype=torch.float32)
                return feats / feats.norm(dim=-1, keepdim=True)

        encoder = BatchTrackerEncoder()
        preprocess = lambda img: torch.zeros(3, 224, 224)

        accepted, rejected = filter_learned_regions(image, proposals, encoder, preprocess, prof)
        self.assertEqual(len(accepted) + len(rejected), 20)
        # Verify batch bounds: first batch 32, second batch 8
        self.assertEqual(batch_sizes_seen, [32, 8])

    def test_legacy_logistic_profile_unchanged(self) -> None:
        """Verify legacy logistic profile still loads and filters as before."""
        legacy_prof = {
            "protocol": "head-presence-logistic-clip-v1",
            "encoderSha256": self.fake_encoder_sha,
            "coefficients": [0.01] * 512,
            "bias": 0.5,
            "threshold": 0.50,
            "eligible": True,
        }
        leg_file = self.tmp_dir / "legacy_profile.json"
        leg_file.write_text(json.dumps(legacy_prof), encoding="utf-8")

        prof = load_profile(leg_file, self.fake_encoder_sha)
        self.assertEqual(prof["protocol"], "head-presence-logistic-clip-v1")

        image = Image.new("RGB", (100, 100), color=(100, 100, 100))
        proposals = [{"box": [20, 20, 40, 40], "classId": 0, "confidence": 0.8}]

        class MockEncoder(torch.nn.Module):
            def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
                feats = torch.ones((tensors.shape[0], 512), dtype=torch.float32)
                return feats / feats.norm(dim=-1, keepdim=True)

        accepted, rejected = filter_learned_regions(
            image, proposals, MockEncoder(), lambda img: torch.zeros(3, 224, 224), prof
        )
        self.assertEqual(len(accepted) + len(rejected), 1)
        res = (accepted + rejected)[0]
        self.assertEqual(res["headPresence"]["method"], "head-presence-logistic-clip-v1")

    def test_pixel_views_and_feature_order_match_training(self):
        image = Image.new('RGB', (23, 21))
        image.putdata([(x * 7, y * 9, (x + y) * 3) for y in range(21) for x in range(23)])
        boxes = [[1.2, 2.3, 7.1, 9.9], [16., 17., 23., 21.]]
        # Floor/ceil tight crops, then expand their integer dimensions by ceil(0.5*s).
        expected = [(1, 2, 8, 10), (0, 0, 12, 14), (16, 17, 23, 21), (12, 15, 23, 21)]
        seen = []

        def preprocess(crop):
            seen.append((crop.size, list(crop.getdata())))
            return torch.tensor([float(len(seen))])

        features = torch.zeros(4, 512)
        features[:, 0] = torch.tensor([1., 2., 3., 4.])
        features[:, 1] = 1.

        class Encoder:
            def encode_image(self, tensors):
                self_input = tensors[:, 0].tolist()
                self.assertEqual(self_input, [1., 2., 3., 4.])
                return features

        outer = self
        encoder = Encoder()
        encoder.assertEqual = outer.assertEqual
        profile = load_profile(self.prof_file, self.fake_encoder_sha)
        profile['loaded_state']['net.0.weight'][0, 0] = 1.
        profile['loaded_state']['net.0.weight'][0, 512] = -0.5
        profile['loaded_state']['net.3.weight'][0, 0] = 1.
        proposals = [{'box': b, 'classId': 0, 'confidence': .35, 'origin': {'n': i}}
                     for i, b in enumerate(boxes)]
        kept, rejected = filter_learned_regions(image, proposals, encoder, preprocess, profile)
        self.assertEqual(seen, [(image.crop(b).size, list(image.crop(b).getdata())) for b in expected])
        unit = features / features.norm(dim=-1, keepdim=True)
        expected_p = torch.sigmoid(torch.relu(unit[::2, 0] - 0.5 * unit[1::2, 0])).tolist()
        by_id = {r['origin']['n']: r for r in kept + rejected}
        for i, probability in enumerate(expected_p):
            self.assertAlmostEqual(by_id[i]['headPresence']['pHead'], probability, places=7)
            self.assertEqual(by_id[i]['confidence'], .35)
            self.assertEqual(by_id[i]['box'], boxes[i])

    def test_strict_schema_and_state_validation(self):
        for edits in ({'contextExpansion': .500001}, {'architecture': {'input': 1024, 'hidden': 64, 'output': True}},
                      {'manifestSha256': None}, {'statePath': 'C:outside.pt'},
                      {'statePath': '/outside.pt'}, {'statePath': '\\outside.pt'},
                      {'threshold': True}, {'threshold': float('nan')},
                      {'candidateVal': {**self.valid_context_profile['candidateVal'], 'class1_precision': .929}},
                      {'candidateVal': {**self.valid_context_profile['candidateVal'], 'class0_recall': .94}}):
            with self.subTest(edits=edits):
                self.prof_file.write_text(json.dumps({**self.valid_context_profile, **edits}), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_profile(self.prof_file, self.fake_encoder_sha)
        for kind in ('keys', 'shape', 'nan', 'dtype'):
            bad = copy.deepcopy(self.state_dict)
            if kind == 'keys':
                bad['unexpected'] = torch.zeros(1)
            elif kind == 'shape':
                bad['net.3.bias'] = torch.zeros(2)
            elif kind == 'nan':
                bad['net.3.bias'][0] = float('nan')
            else:
                bad['net.3.bias'] = torch.zeros(1, dtype=torch.int64)
            torch.save(bad, self.state_file)
            prof = {**self.valid_context_profile, 'stateSha256': hashlib.sha256(self.state_file.read_bytes()).hexdigest()}
            self.prof_file.write_text(json.dumps(prof), encoding='utf-8')
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                load_profile(self.prof_file, self.fake_encoder_sha)

    def test_state_tampering_checked_before_and_after_deserialization(self):
        self.prof_file.write_text(json.dumps({**self.valid_context_profile, 'stateSha256': 'f' * 64}), encoding='utf-8')
        with patch('backend.learned_head_presence.torch.load') as loader, self.assertRaises(ValueError):
            load_profile(self.prof_file, self.fake_encoder_sha)
        loader.assert_not_called()
        self.prof_file.write_text(json.dumps(self.valid_context_profile), encoding='utf-8')
        real_load = torch.load

        def mutate(*args, **kwargs):
            result = real_load(*args, **kwargs)
            self.state_file.write_bytes(b'changed during read')
            return result

        with patch('backend.learned_head_presence.torch.load', side_effect=mutate), self.assertRaisesRegex(ValueError, 'changed during loading'):
            load_profile(self.prof_file, self.fake_encoder_sha)


if __name__ == "__main__":
    unittest.main()
