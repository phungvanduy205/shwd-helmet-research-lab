"""Unit tests for the fail-closed CLIP helmet verifier module."""

import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Sequence
from unittest.mock import patch

import torch
from PIL import Image

from backend.helmet_verifier import (
    EXPECTED_CLIP_SHA256,
    EXPECTED_CLIP_SIZE,
    EXPECTED_SCORING_PROTOCOL,
    EXPECTED_SOURCE_REVISION,
    EXPECTED_STATUS,
    EXPECTED_VERSION,
    HelmetVerifier,
    clear_verifier_cache,
    load_verifier,
    stream_sha256,
    validate_config,
)


class MockClipModel(torch.nn.Module):
    """Mock CLIP model with controllable text and image embeddings."""

    def __init__(self, feature_dim: int = 16) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.encode_image_calls: list[int] = []
        self.encode_text_calls: int = 0
        self.fixed_image_features: torch.Tensor | None = None
        self.custom_text_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
        self.fail_encode_image: bool = False
        self.non_finite_image: bool = False
        self.non_finite_text: bool = False

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        self.encode_text_calls += 1
        if self.non_finite_text:
            return torch.full((len(tokens), self.feature_dim), float("nan"), dtype=torch.float32)

        if self.custom_text_fn is not None:
            return self.custom_text_fn(tokens)

        count = len(tokens)
        feats = torch.zeros((count, self.feature_dim), dtype=torch.float32)
        stride = max(2, self.feature_dim // 4)
        for i in range(count):
            sem_id = int(tokens[i, 0].item()) if tokens.shape[1] > 0 and tokens[i, 0].item() != 0 else (i + 1)
            var_id = int(tokens[i, 1].item()) if tokens.shape[1] > 1 and tokens[i, 1].item() != 0 else (sem_id * 17 + i + 1)
            offset = ((sem_id - 1) % 4) * stride
            d0 = offset % self.feature_dim
            d1 = (offset + 1) % self.feature_dim
            feats[i, d0] = 1.5 + math.sin(var_id * 0.7)
            feats[i, d1] = 1.5 + math.cos(var_id * 0.7)
        return feats

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.shape[0]
        self.encode_image_calls.append(batch_size)

        if self.fail_encode_image:
            raise RuntimeError("Underlying image encoder execution error")

        if self.non_finite_image:
            return torch.full((batch_size, self.feature_dim), float("inf"), dtype=torch.float32)

        if self.fixed_image_features is not None:
            if self.fixed_image_features.dim() == 1:
                return self.fixed_image_features.unsqueeze(0).repeat(batch_size, 1)
            return self.fixed_image_features

        feats = torch.zeros((batch_size, self.feature_dim), dtype=torch.float32)
        feats[:, 0] = 1.0
        return feats


def dummy_preprocess(img: Image.Image) -> torch.Tensor:
    """Mock preprocess converting PIL Image to a dummy tensor."""
    return torch.zeros((3, 224, 224), dtype=torch.float32)


def dummy_tokenize(texts: Sequence[str]) -> torch.Tensor:
    """Mock tokenizer returning token IDs with distinct semantic category IDs and text hashes."""
    tokens = torch.zeros((len(texts), 77), dtype=torch.long)
    for i, text in enumerate(texts):
        t = text.lower()
        if "without" in t or "bare" in t:
            sem_id = 2
        elif "cap" in t:
            sem_id = 3
        elif "helmet" in t or "hat" in t:
            sem_id = 1
        else:
            sem_id = (sum(ord(c) for c in text) % 4) + 4
        val = sum((idx + 1) * ord(c) for idx, c in enumerate(text)) % 10000 + 1
        tokens[i, 0] = sem_id
        tokens[i, 1] = val
    return tokens


def make_controlled_feature_vector(
    verifier: HelmetVerifier,
    target_pos: float,
    target_neg: float,
) -> torch.Tensor:
    """Construct an 8-dim unit vector with controlled positive and negative cosine similarities."""
    proto = verifier._prototype[0]
    neg0 = verifier._neg_prototypes[0]
    ortho = torch.zeros_like(proto)
    ortho[6] = 1.0

    alpha = float(target_pos)
    beta = float(target_neg)
    rem = 1.0 - alpha * alpha - beta * beta
    delta = math.sqrt(max(0.0, rem))

    vec = alpha * proto + beta * neg0 + delta * ortho
    return vec / vec.norm()


def make_valid_config_dict(weights_rel: str = "weights/clip/ViT-B-32.pt") -> dict:
    """Create a valid config dictionary conforming to the manifest schema."""
    return {
        "version": EXPECTED_VERSION,
        "status": EXPECTED_STATUS,
        "scoringProtocol": EXPECTED_SCORING_PROTOCOL,
        "clipWeights": weights_rel,
        "clipSha256": EXPECTED_CLIP_SHA256,
        "sourceRevision": EXPECTED_SOURCE_REVISION,
        "positivePrompts": [
            "a photo of a person wearing a safety helmet",
            "a worker wearing a hard hat",
        ],
        "negativePrompts": {
            "bare_head": [
                "a photo of a bare head",
                "a worker without a helmet",
            ],
            "baseball_cap": [
                "a photo of a baseball cap",
                "a casual cap worn on head",
            ],
        },
        "threshold": 0.15,
        "cropExpansion": 0.12,
        "minSide": 16,
    }


class TestHelmetVerifierUnit(unittest.TestCase):
    """Test unit behavior of HelmetVerifier."""

    def test_competing_category_can_reject_with_passing_global_margin(self):
        config = make_valid_config_dict()
        config["threshold"] = -0.05
        config["negativeCategoryThresholds"] = {"bare_head": 0.01}
        model = MockClipModel(feature_dim=8)
        verifier = HelmetVerifier(model, dummy_preprocess, config, EXPECTED_CLIP_SHA256,
                                  tokenize_fn=dummy_tokenize)
        # Controlled embeddings test the decision rule without relying on real CLIP.
        model.fixed_image_features = make_controlled_feature_vector(verifier, 0.30, 0.32)
        det = {"classId": 0, "label": "hat", "confidence": 0.92,
               "box": [10, 10, 60, 60], "classification": {"pHardhat": 0.98}}
        before = copy.deepcopy(det)
        rejected = verifier.verify(Image.new("RGB", (100, 100)), [det])[0]
        self.assertGreaterEqual(rejected["verification"]["margin"], config["threshold"])
        self.assertEqual(rejected["classId"], 2)
        self.assertEqual(rejected["verification"]["reason"], "non_industrial_helmet")
        self.assertEqual(rejected["verification"]["rejectedCategories"], ["bare_head"])
        self.assertEqual(rejected["classification"], det["classification"])
        self.assertEqual(rejected["confidence"], 0.92)
        self.assertEqual(det, before)
        model.fixed_image_features = make_controlled_feature_vector(verifier, 0.50, 0.10)
        self.assertEqual(verifier.verify(Image.new("RGB", (100, 100)), [det])[0]["classId"], 0)

    def test_protected_category_config_validation(self):
        for invalid in ([], {"missing": 0}, {"bare_head": True}, {"bare_head": float("nan")},
                        {"bare_head": float("inf")}, {"bare_head": 3}, {"bare_head": "0.01"}):
            config = make_valid_config_dict()
            config["negativeCategoryThresholds"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_config(config, Path.cwd())
        config = make_valid_config_dict()
        config["negativeCategoryThresholds"] = {"bare_head": 0.01}
        validated, _ = validate_config(config, Path.cwd())
        self.assertEqual(validated["negativeCategoryThresholds"], {"bare_head": 0.01})

    def setUp(self) -> None:
        clear_verifier_cache()
        self.config = make_valid_config_dict()
        self.model = MockClipModel(feature_dim=8)
        self.verifier = HelmetVerifier(
            model=self.model,
            preprocess=dummy_preprocess,
            config=self.config,
            weights_sha256=EXPECTED_CLIP_SHA256,
            device="cpu",
            tokenize_fn=dummy_tokenize,
        )

    def test_normalized_prototype_and_margin_threshold_boundary(self) -> None:
        """Test prototype normalization and margin boundary comparison."""
        # Prototype is a normalized unit vector
        proto = self.verifier._prototype
        self.assertEqual(proto.shape, (1, 8))
        self.assertAlmostEqual(float(proto.norm(dim=-1).item()), 1.0, places=5)

        # Negative prototypes are normalized unit vectors
        neg_protos = self.verifier._neg_prototypes
        self.assertEqual(neg_protos.shape, (2, 8))
        for i in range(2):
            self.assertAlmostEqual(float(neg_protos[i].norm(dim=-1).item()), 1.0, places=5)

        threshold = self.config["threshold"]  # 0.15
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        det = {"classId": 0, "label": "hat", "confidence": 0.92, "box": [10, 10, 50, 50]}

        # Test case A: Image features match prototype exactly -> high margin
        self.model.fixed_image_features = proto.squeeze(0).clone()
        res_high = self.verifier.verify(img, [det])
        self.assertEqual(len(res_high), 1)
        self.assertEqual(res_high[0]["classId"], 0)
        self.assertEqual(res_high[0]["label"], "hat")
        self.assertEqual(res_high[0]["verification"]["status"], "verified")
        self.assertGreaterEqual(res_high[0]["verification"]["margin"], threshold)
        self.assertEqual(res_high[0]["verification"]["method"], "clip")
        self.assertEqual(res_high[0]["verification"]["threshold"], threshold)

        # Test case B: Image features match negative prototype exactly -> negative margin
        self.model.fixed_image_features = neg_protos[0].clone()
        res_low = self.verifier.verify(img, [det])
        self.assertEqual(len(res_low), 1)
        self.assertEqual(res_low[0]["classId"], 2)
        self.assertEqual(res_low[0]["label"], "uncertain")
        self.assertEqual(res_low[0]["rawClassId"], 0)
        self.assertEqual(res_low[0]["verification"]["status"], "uncertain")
        self.assertEqual(res_low[0]["verification"]["reason"], "non_helmet_or_ambiguous")
        self.assertLess(res_low[0]["verification"]["margin"], threshold)

        # Test case C: Exact boundary threshold check
        self.model.fixed_image_features = proto.squeeze(0).clone()
        p_cos = float(torch.matmul(proto, proto.t()).item())
        n_cos = float(torch.max(torch.matmul(proto, neg_protos.t())).item())
        expected_p_margin = float(
            (torch.matmul(proto, proto.t()).squeeze(-1) - torch.max(torch.matmul(proto, neg_protos.t()))).item()
        )
        self.assertAlmostEqual(expected_p_margin, p_cos - n_cos, places=5)

        # If threshold equals margin exactly, verify() must verify
        self.verifier.threshold = expected_p_margin
        res_exact = self.verifier.verify(img, [det])
        self.assertEqual(res_exact[0]["classId"], 0)
        self.assertEqual(res_exact[0]["verification"]["status"], "verified")

        # If threshold is above margin by 0.001, verify() must reject as uncertain
        self.verifier.threshold = expected_p_margin + 0.001
        res_under = self.verifier.verify(img, [det])
        self.assertEqual(res_under[0]["classId"], 2)
        self.assertEqual(res_under[0]["verification"]["status"], "uncertain")

        # If threshold is below margin by 0.001, verify() must verify
        self.verifier.threshold = expected_p_margin - 0.001
        res_over = self.verifier.verify(img, [det])
        self.assertEqual(res_over[0]["classId"], 0)
        self.assertEqual(res_over[0]["verification"]["status"], "verified")

        # Reset threshold
        self.verifier.threshold = threshold

    def test_category_averaging_mathematical_correctness(self) -> None:
        """Genuinely exercise category averaging with 2 categories and multiple prompts."""
        # 1. Categories and ordering preserved
        self.assertEqual(self.verifier.negative_categories, ["bare_head", "baseball_cap"])
        self.assertEqual(self.verifier._neg_prototypes.shape, (2, 8))

        # 2. Recompute expected category prototype for bare_head manually
        p_bare = self.config["negativePrompts"]["bare_head"]
        t_bare = dummy_tokenize(p_bare)
        e_bare = self.model.encode_text(t_bare).float()
        n_bare = e_bare / e_bare.norm(dim=-1, keepdim=True)
        m_bare = n_bare.mean(dim=0, keepdim=True)
        expected_proto_bare = m_bare / m_bare.norm(dim=-1, keepdim=True)

        self.assertTrue(
            torch.allclose(self.verifier._neg_prototypes[0:1], expected_proto_bare, atol=1e-5)
        )
        # Ensure category prototype is distinct from each individual prompt vector
        self.assertFalse(torch.allclose(expected_proto_bare, n_bare[0:1], atol=1e-3))
        self.assertFalse(torch.allclose(expected_proto_bare, n_bare[1:2], atol=1e-3))

        # 3. Recompute expected category prototype for baseball_cap manually
        p_cap = self.config["negativePrompts"]["baseball_cap"]
        t_cap = dummy_tokenize(p_cap)
        e_cap = self.model.encode_text(t_cap).float()
        n_cap = e_cap / e_cap.norm(dim=-1, keepdim=True)
        m_cap = n_cap.mean(dim=0, keepdim=True)
        expected_proto_cap = m_cap / m_cap.norm(dim=-1, keepdim=True)

        self.assertTrue(
            torch.allclose(self.verifier._neg_prototypes[1:2], expected_proto_cap, atol=1e-5)
        )
        self.assertFalse(torch.allclose(expected_proto_cap, n_cap[0:1], atol=1e-3))
        self.assertFalse(torch.allclose(expected_proto_cap, n_cap[1:2], atol=1e-3))

        # 4. Image crop matching an individual prompt does NOT equal 1.0 against averaged category prototype
        img = Image.new("RGB", (100, 100))
        det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [10, 10, 50, 50]}

        self.model.fixed_image_features = n_bare[0].clone()
        res = self.verifier.verify(img, [det])
        # negativeCosine must be max over category prototypes
        sim_bare = float((n_bare[0:1] @ expected_proto_bare.t()).item())
        sim_cap = float((n_bare[0:1] @ expected_proto_cap.t()).item())
        expected_max_neg = max(sim_bare, sim_cap)

        self.assertAlmostEqual(res[0]["verification"]["negativeCosine"], expected_max_neg, places=5)
        self.assertLess(res[0]["verification"]["negativeCosine"], 0.999)

    def test_zero_or_nonfinite_category_mean_guard(self) -> None:
        """Test zero and non-finite guards when category mean prototype is computed."""
        # 1. Opposing prompt vectors cancel out to zero norm
        def opposing_vectors_fn(tokens: torch.Tensor) -> torch.Tensor:
            if len(tokens) == 2:
                t = torch.zeros((2, 8), dtype=torch.float32)
                t[0, 0] = 1.0
                t[1, 0] = -1.0
                return t
            return torch.ones((len(tokens), 8), dtype=torch.float32)

        opposing_model = MockClipModel(feature_dim=8)
        opposing_model.custom_text_fn = opposing_vectors_fn

        with self.assertRaises(RuntimeError) as ctx:
            HelmetVerifier(
                model=opposing_model,
                preprocess=dummy_preprocess,
                config=self.config,
                weights_sha256=EXPECTED_CLIP_SHA256,
                device="cpu",
                tokenize_fn=dummy_tokenize,
            )
        self.assertIn("zero or non-finite norm", str(ctx.exception))

        # 2. Non-finite text in negative prompts
        call_count = [0]

        def nan_negative_fn(tokens: torch.Tensor) -> torch.Tensor:
            call_count[0] += 1
            if call_count[0] > 1:
                return torch.full((len(tokens), 8), float("nan"), dtype=torch.float32)
            return torch.ones((len(tokens), 8), dtype=torch.float32)

        nan_model = MockClipModel(feature_dim=8)
        nan_model.custom_text_fn = nan_negative_fn

        with self.assertRaises(RuntimeError):
            HelmetVerifier(
                model=nan_model,
                preprocess=dummy_preprocess,
                config=self.config,
                weights_sha256=EXPECTED_CLIP_SHA256,
                device="cpu",
                tokenize_fn=dummy_tokenize,
            )

    def test_class1_preserved(self) -> None:
        """Test that class 1 (person) detections are preserved completely unchanged."""
        img = Image.new("RGB", (100, 100))
        detections = [
            {"classId": 1, "label": "person", "confidence": 0.85, "box": [5, 5, 45, 45]},
            {"classId": 1, "label": "person", "confidence": 0.72, "box": [50, 50, 90, 90]},
        ]
        results = self.verifier.verify(img, detections)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], detections[0])
        self.assertEqual(results[1], detections[1])
        # Image encoder must NOT be called for class 1 detections
        self.assertEqual(len(self.model.encode_image_calls), 0)

    def test_rejected_hat_uncertain_not_person(self) -> None:
        """Test that rejected hats become classId 2 uncertain, NEVER classId 1 person."""
        img = Image.new("RGB", (100, 100))
        self.model.fixed_image_features = self.verifier._neg_prototypes[0].clone()

        det = {"classId": 0, "label": "hat", "confidence": 0.88, "box": [10, 10, 50, 50]}
        results = self.verifier.verify(img, [det])

        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertEqual(res["classId"], 2)
        self.assertEqual(res["label"], "uncertain")
        self.assertEqual(res["rawClassId"], 0)
        self.assertEqual(res["confidence"], 0.88)
        self.assertEqual(res["box"], [10, 10, 50, 50])
        self.assertEqual(res["verification"]["status"], "uncertain")
        self.assertEqual(res["verification"]["reason"], "non_helmet_or_ambiguous")

        # Must NEVER reclassify rejected candidate into class 1 person
        self.assertNotEqual(res["classId"], 1)
        self.assertNotEqual(res["label"], "person")

    def test_no_input_mutation(self) -> None:
        """Verify that verify() never mutates input detections or internal dicts."""
        img = Image.new("RGB", (100, 100))
        detections = [
            {"classId": 0, "label": "hat", "confidence": 0.9, "box": [10, 10, 50, 50]},
            {"classId": 1, "label": "person", "confidence": 0.8, "box": [20, 20, 60, 60]},
        ]
        copied_input = copy.deepcopy(detections)

        results = self.verifier.verify(img, detections)

        self.assertEqual(detections, copied_input)
        self.assertIsNot(results, detections)
        for original, out in zip(detections, results):
            self.assertIsNot(original, out)

    def test_cropped_context_bounds_and_coordinate_validation(self) -> None:
        """Test 12% expansion on each side, floor left/top, ceil right/bottom, and boundary clamping."""
        crop_calls: list[tuple[int, int, int, int]] = []

        real_img = Image.new("RGB", (100, 100))
        original_crop = real_img.crop

        def spy_crop(box: tuple[int, int, int, int]) -> Image.Image:
            crop_calls.append(box)
            return original_crop(box)

        real_img.crop = spy_crop  # type: ignore

        det_center = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [10.0, 10.0, 50.0, 50.0]}
        det_topleft = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [2.0, 2.0, 22.0, 22.0]}
        det_bottomright = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [80.0, 80.0, 99.0, 99.0]}

        self.verifier.verify(real_img, [det_center, det_topleft, det_bottomright])

        self.assertEqual(crop_calls[0], (5, 5, 55, 55))
        self.assertEqual(crop_calls[1], (0, 0, 25, 25))
        self.assertEqual(crop_calls[2], (77, 77, 100, 100))

    def test_focused_crop_is_not_focused_again(self) -> None:
        image = Image.new("RGB", (547, 365))
        source = [244.0, 105.0, 381.0, 261.0]
        focused = [252.0, 105.0, 374.0, 196.0]
        calls = []
        original_crop = image.crop

        def crop(box):
            calls.append(box)
            return original_crop(box)

        image.crop = crop
        self.verifier.crop_expansion = 0.0
        metadata = {"cropStrategy": "large-upper-body-head-focus",
                    "sourceBox": source, "focusedBox": focused}
        for box in (source, focused):
            self.verifier.verify(image, [{"classId": 0, "label": "hat", "confidence": 0.9,
                                         "box": box, "classification": metadata}])
        self.assertEqual(calls, [(252, 105, 374, 196), (252, 105, 374, 196)])

    def test_tiny_and_empty_cases(self) -> None:
        """Test rejection of empty detections, non-finite coords, and boxes smaller than minSide."""
        img = Image.new("RGB", (100, 100))

        # 1. Empty list
        self.assertEqual(self.verifier.verify(img, []), [])

        # 2. Non-finite box coordinates
        nan_det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [float("nan"), 10, 50, 50]}
        inf_det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [10, float("inf"), 50, 50]}
        res_nan = self.verifier.verify(img, [nan_det, inf_det])
        for r in res_nan:
            self.assertEqual(r["classId"], 2)
            self.assertEqual(r["label"], "uncertain")
            self.assertEqual(r["rawClassId"], 0)
            self.assertEqual(r["verification"]["status"], "uncertain")
            self.assertEqual(r["verification"]["reason"], "invalid_box")
            self.assertIsNone(r["verification"]["margin"])
            self.assertIsNone(r["verification"]["positiveCosine"])
            self.assertIsNone(r["verification"]["negativeCosine"])

        # 3. Inverted / zero area box
        inverted_det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [50, 50, 10, 10]}
        zero_det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [20, 20, 20, 50]}
        outside_det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [200, 200, 300, 300]}
        res_inv = self.verifier.verify(img, [inverted_det, zero_det, outside_det])
        for r in res_inv:
            self.assertEqual(r["verification"]["reason"], "invalid_box")
            self.assertIsNone(r["verification"]["margin"])

        # 4. Box smaller than minSide (minSide = 16)
        tiny_w_det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [10, 10, 22, 50]}  # w = 12 < 16
        tiny_h_det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [10, 10, 50, 20]}  # h = 10 < 16
        res_tiny = self.verifier.verify(img, [tiny_w_det, tiny_h_det])
        for r in res_tiny:
            self.assertEqual(r["classId"], 2)
            self.assertEqual(r["label"], "uncertain")
            self.assertEqual(r["rawClassId"], 0)
            self.assertEqual(r["verification"]["status"], "uncertain")
            self.assertEqual(r["verification"]["reason"], "small_region")
            self.assertIsNone(r["verification"]["margin"])

        # Encoder must NOT have been called for any invalid/tiny boxes
        self.assertEqual(len(self.model.encode_image_calls), 0)

    def test_small_head_12px_candidate_not_automatically_uncertain(self) -> None:
        """Prove 12px candidate is not automatically uncertain when allow_small_heads=True."""
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        cand_12px = {
            "classId": 0,
            "rawClassId": 0,
            "label": "hat",
            "confidence": 0.82,
            "rawConfidence": 0.82,
            "box": [10.0, 10.0, 22.0, 22.0],  # 12x12, within [8, 16)
            "rescue": {"method": "small_head_rescue"},
        }
        # 1. Standard verification (allow_small_heads=False): rejected as small_region (minSide=16)
        self.model.encode_image_calls.clear()
        res_standard = self.verifier.verify(img, [cand_12px])
        self.assertEqual(len(res_standard), 1)
        self.assertEqual(res_standard[0]["classId"], 2)
        self.assertEqual(res_standard[0]["verification"]["status"], "uncertain")
        self.assertEqual(res_standard[0]["verification"]["reason"], "small_region")
        self.assertEqual(len(self.model.encode_image_calls), 0)

        # 2. allow_small_heads=True: 12px candidate is evaluated by CLIP
        proto = self.verifier._prototype.squeeze(0).clone()
        self.model.fixed_image_features = proto
        res_verified = self.verifier.verify(img, [cand_12px], allow_small_heads=True)
        self.assertEqual(len(res_verified), 1)
        self.assertEqual(res_verified[0]["classId"], 0)
        self.assertEqual(res_verified[0]["label"], "hat")
        self.assertEqual(res_verified[0]["verification"]["status"], "verified")
        # Detector confidence preserved unchanged
        self.assertEqual(res_verified[0]["confidence"], 0.82)
        self.assertEqual(res_verified[0]["rawConfidence"], 0.82)
        self.assertGreater(len(self.model.encode_image_calls), 0)

        # 3. verify_small_heads method gives identical result
        res_small_heads_method = self.verifier.verify_small_heads(img, [cand_12px])
        self.assertEqual(res_small_heads_method[0]["classId"], 0)
        self.assertEqual(res_small_heads_method[0]["verification"]["status"], "verified")

        # 4. If CLIP features match negative category, candidate is rejected (not turned into hat)
        neg_proto = self.verifier._neg_prototypes[0].clone()
        self.model.fixed_image_features = neg_proto
        res_neg = self.verifier.verify(img, [cand_12px], allow_small_heads=True)
        self.assertEqual(res_neg[0]["classId"], 2)
        self.assertEqual(res_neg[0]["verification"]["status"], "uncertain")
        self.assertNotEqual(res_neg[0]["verification"]["status"], "verified")

        # 5. Candidate smaller than 8px (<8px) is still rejected as small_region
        tiny_6px = {
            "classId": 0,
            "rawClassId": 0,
            "label": "hat",
            "confidence": 0.82,
            "box": [10.0, 10.0, 16.0, 16.0],  # 6x6 < 8
            "rescue": {"method": "small_head_rescue"},
        }
        res_tiny = self.verifier.verify(img, [tiny_6px], allow_small_heads=True)
        self.assertEqual(res_tiny[0]["classId"], 2)
        self.assertEqual(res_tiny[0]["verification"]["reason"], "small_region")

        # 6. Candidate with low confidence (<0.05) or rawClassId != 0 keeps normal minSide 16
        low_conf = {
            "classId": 0,
            "rawClassId": 0,
            "label": "hat",
            "confidence": 0.03,
            "box": [10.0, 10.0, 22.0, 22.0],
            "rescue": {"method": "small_head_rescue"},
        }
        res_low_conf = self.verifier.verify(img, [low_conf], allow_small_heads=True)
        self.assertEqual(res_low_conf[0]["classId"], 2)
        self.assertEqual(res_low_conf[0]["verification"]["reason"], "small_region")

        # 7. Candidate WITHOUT explicit origin/rescue metadata keeps normal minSide 16
        no_metadata = {
            "classId": 0,
            "rawClassId": 0,
            "label": "hat",
            "confidence": 0.82,
            "box": [10.0, 10.0, 22.0, 22.0],
        }
        res_no_meta = self.verifier.verify(img, [no_metadata], allow_small_heads=True)
        self.assertEqual(res_no_meta[0]["classId"], 2)
        self.assertEqual(res_no_meta[0]["verification"]["reason"], "small_region")

        # 8. Candidate with origin metadata down to 8px is evaluated by CLIP
        cand_origin = {
            "classId": 0,
            "rawClassId": 0,
            "label": "hat",
            "confidence": 0.82,
            "box": [10.0, 10.0, 18.0, 18.0],  # 8x8
            "origin": {"method": "highres_corner"},
        }
        self.model.fixed_image_features = proto
        res_origin = self.verifier.verify(img, [cand_origin], allow_small_heads=True)
        self.assertEqual(res_origin[0]["classId"], 0)
        self.assertEqual(res_origin[0]["verification"]["status"], "verified")

    def test_unknown_raw_class_raises(self) -> None:
        """Test that detections with unsupported classId raise ValueError."""
        img = Image.new("RGB", (100, 100))
        with self.assertRaises(ValueError):
            self.verifier.verify(img, [{"classId": 2, "label": "uncertain", "box": [10, 10, 50, 50]}])
        with self.assertRaises(ValueError):
            self.verifier.verify(img, [{"classId": -1, "label": "other", "box": [10, 10, 50, 50]}])
        with self.assertRaises(ValueError):
            self.verifier.verify(img, [{"label": "hat", "box": [10, 10, 50, 50]}])

    def test_non_finite_and_encoder_fail_raises(self) -> None:
        """Test that encoder failures and non-finite embeddings raise RuntimeError."""
        img = Image.new("RGB", (100, 100))
        det = {"classId": 0, "label": "hat", "confidence": 0.9, "box": [10, 10, 50, 50]}

        self.model.fail_encode_image = True
        with self.assertRaises(RuntimeError):
            self.verifier.verify(img, [det])
        self.model.fail_encode_image = False

        self.model.non_finite_image = True
        with self.assertRaises(RuntimeError):
            self.verifier.verify(img, [det])
        self.model.non_finite_image = False

        bad_model = MockClipModel(feature_dim=8)
        bad_model.non_finite_text = True
        with self.assertRaises(RuntimeError):
            HelmetVerifier(
                model=bad_model,
                preprocess=dummy_preprocess,
                config=self.config,
                weights_sha256=EXPECTED_CLIP_SHA256,
                device="cpu",
                tokenize_fn=dummy_tokenize,
            )

    def test_batch_chunking(self) -> None:
        """Test that valid hat crops are batched with chunk size bounded to 16."""
        img = Image.new("RGB", (200, 200))
        detections = [
            {"classId": 0, "label": "hat", "confidence": 0.9, "box": [10, 10, 40, 40]}
            for _ in range(25)
        ]
        results = self.verifier.verify(img, detections)
        self.assertEqual(len(results), 25)
        self.assertEqual(self.model.encode_image_calls, [16, 9])

    def test_verification_info(self) -> None:
        """Test verification_info exposes lightweight metadata without paths or secrets."""
        info = self.verifier.verification_info()
        expected = {
            "method": "clip",
            "ready": True,
            "threshold": 0.15,
            "minSide": 16,
            "sourceRevision": EXPECTED_SOURCE_REVISION,
            "weightsSha256": EXPECTED_CLIP_SHA256,
            "scoringProtocol": EXPECTED_SCORING_PROTOCOL,
            "decisionRule": "margin-only-v1",
            "minPositiveCosine": None,
        }
        self.assertEqual(info, expected)
        for key in info:
            self.assertNotIn("path", key.lower())
            self.assertNotIn("prompt", key.lower())

    def test_scene_category_margin_positive_and_negative_embeddings(self) -> None:
        """Prove scene_category_margin computes positive cosine minus selected negative cosine."""
        img = Image.new("RGB", (100, 100), color=(100, 150, 200))
        proto = self.verifier._prototype[0]
        neg_protos = self.verifier._neg_prototypes

        # Case 1: Image features match positive prototype -> positive margin
        self.model.fixed_image_features = proto.clone()
        cat_idx = self.verifier.negative_categories.index("bare_head")
        pos_cos = float(torch.matmul(proto.unsqueeze(0), self.verifier._prototype.t()).item())
        neg_cos = float(torch.matmul(proto.unsqueeze(0), self.verifier._neg_prototypes[cat_idx : cat_idx + 1].t()).item())
        expected_margin = pos_cos - neg_cos

        margin = self.verifier.scene_category_margin(img, "bare_head")
        self.assertAlmostEqual(margin, expected_margin, places=5)
        self.assertGreater(margin, 0.0)

        # Case 2: Image features match negative bare_head prototype -> negative margin
        self.model.fixed_image_features = neg_protos[0].clone()
        pos_cos_neg = float(torch.matmul(neg_protos[0:1], self.verifier._prototype.t()).item())
        neg_cos_neg = float(torch.matmul(neg_protos[0:1], self.verifier._neg_prototypes[cat_idx : cat_idx + 1].t()).item())
        expected_neg_margin = pos_cos_neg - neg_cos_neg

        margin_neg = self.verifier.scene_category_margin(img, "bare_head")
        self.assertAlmostEqual(margin_neg, expected_neg_margin, places=5)
        self.assertLess(margin_neg, 0.0)

        # Case 3: Controlled feature vector with precise cosines
        controlled_feat = make_controlled_feature_vector(self.verifier, target_pos=0.20, target_neg=0.45)
        self.model.fixed_image_features = controlled_feat
        margin_ctrl = self.verifier.scene_category_margin(img, "bare_head")
        self.assertAlmostEqual(margin_ctrl, 0.20 - 0.45, places=3)

    def test_scene_category_margin_validates_inputs_and_fails_closed(self) -> None:
        """Prove scene_category_margin validates inputs and fails closed on encoder error/non-finite."""
        img = Image.new("RGB", (100, 100))

        # Invalid category
        with self.assertRaises(ValueError):
            self.verifier.scene_category_margin(img, "")
        with self.assertRaises(ValueError):
            self.verifier.scene_category_margin(img, "non_existent_category")
        with self.assertRaises(ValueError):
            self.verifier.scene_category_margin(img, 123)  # type: ignore

        # Invalid picture
        with self.assertRaises(ValueError):
            self.verifier.scene_category_margin(None, "bare_head")  # type: ignore
        with self.assertRaises(ValueError):
            self.verifier.scene_category_margin("not an image", "bare_head")  # type: ignore

        # Encoder error fail-closed
        self.model.fail_encode_image = True
        with self.assertRaises(RuntimeError):
            self.verifier.scene_category_margin(img, "bare_head")
        self.model.fail_encode_image = False

        # Non-finite image features fail-closed
        self.model.non_finite_image = True
        with self.assertRaises(RuntimeError):
            self.verifier.scene_category_margin(img, "bare_head")
        self.model.non_finite_image = False


class TestConfigAndLoader(unittest.TestCase):
    """Test manifest schema validation and load_verifier caching."""

    def setUp(self) -> None:
        clear_verifier_cache()

    def test_validate_config_strict_schema(self) -> None:
        """Test schema validation rejects missing or invalid fields."""
        root = Path(".").resolve()

        bad_cfg = make_valid_config_dict()
        del bad_cfg["threshold"]
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["version"] = 2
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["status"] = "draft"
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        del bad_cfg["scoringProtocol"]
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["scoringProtocol"] = "clip-category-mean-v2"
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["sourceRevision"] = "invalid_hash"
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["clipSha256"] = "123456"
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        # positivePrompts validation
        bad_cfg = make_valid_config_dict()
        bad_cfg["positivePrompts"] = []
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["positivePrompts"] = [""]
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["positivePrompts"] = {"hat": ["a hat"]}  # type: ignore
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        # negativePrompts validation: reject flat list
        bad_cfg = make_valid_config_dict()
        bad_cfg["negativePrompts"] = ["bare head", "baseball cap"]
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        # negativePrompts validation: empty dict
        bad_cfg = make_valid_config_dict()
        bad_cfg["negativePrompts"] = {}
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        # negativePrompts validation: invalid category keys
        bad_cfg = make_valid_config_dict()
        bad_cfg["negativePrompts"] = {"": ["bare head"]}
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["negativePrompts"] = {123: ["bare head"]}  # type: ignore
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        # negativePrompts validation: invalid category prompt lists
        bad_cfg = make_valid_config_dict()
        bad_cfg["negativePrompts"] = {"bare_head": []}
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["negativePrompts"] = {"bare_head": [""]}
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["negativePrompts"] = {"bare_head": [123]}  # type: ignore
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["threshold"] = 2.5
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["threshold"] = -2.1
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["cropExpansion"] = 0.6
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["cropExpansion"] = -0.01
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["minSide"] = 0
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["clipWeights"] = "C:/abs/path.pt"
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["clipWeights"] = "../../secret.pt"
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        # minPositiveCosine validation in strict schema
        bad_cfg = make_valid_config_dict()
        bad_cfg["minPositiveCosine"] = True
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["minPositiveCosine"] = float("nan")
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

        bad_cfg = make_valid_config_dict()
        bad_cfg["minPositiveCosine"] = 1.5
        with self.assertRaises(ValueError):
            validate_config(bad_cfg, root)

    def test_scene_gate_config_validation(self) -> None:
        """Test validation of sceneGate configuration object."""
        root = Path(".").resolve()

        # Valid sceneGate
        cfg = make_valid_config_dict()
        cfg["sceneGate"] = {
            "category": "bare_head",
            "threshold": 0.0,
            "rationale": "Test rationale",
        }
        validated, _ = validate_config(cfg, root)
        self.assertIn("sceneGate", validated)
        self.assertEqual(validated["sceneGate"]["category"], "bare_head")
        self.assertEqual(validated["sceneGate"]["threshold"], 0.0)
        self.assertEqual(validated["sceneGate"]["rationale"], "Test rationale")

        # Invalid sceneGate cases
        for bad_sg in (
            "not a dict",
            {"category": ""},
            {"category": "unknown_cat", "threshold": 0.0},
            {"category": "bare_head", "threshold": "0.0"},
            {"category": "bare_head", "threshold": float("nan")},
            {"category": "bare_head", "threshold": 5.0},
            {"category": "bare_head", "threshold": 0.0, "rationale": 123},
        ):
            bad_cfg = make_valid_config_dict()
            bad_cfg["sceneGate"] = bad_sg
            with self.subTest(bad_sg=bad_sg), self.assertRaises(ValueError):
                validate_config(bad_cfg, root)

    def test_calibration_metadata_preserved_but_does_not_bypass_validation(self) -> None:
        """Test optional calibration metadata is preserved without bypassing validation."""
        root = Path(".").resolve()
        cfg = make_valid_config_dict()
        cfg["calibration"] = {"method": "platt", "scale": 1.05}
        validated, _ = validate_config(cfg, root)
        self.assertEqual(validated.get("calibration"), {"method": "platt", "scale": 1.05})

        cfg["threshold"] = 10.0
        with self.assertRaises(ValueError):
            validate_config(cfg, root)

    def test_missing_config_raises_oserror(self) -> None:
        """Test load_verifier raises OSError on non-existent config."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            with self.assertRaises(OSError):
                load_verifier(tmp_root)

    def test_malformed_json_config_raises_valueerror(self) -> None:
        """Test load_verifier raises ValueError on malformed JSON config."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            cfg_path = tmp_root / "config.json"
            cfg_path.write_text("{bad json syntax", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_verifier(tmp_root, config_path=cfg_path)

    def test_streamed_sha_mismatch(self) -> None:
        """Test streamed SHA computation and size check rejection."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            weights_file = tmp_root / "weights.pt"

            weights_file.write_bytes(b"short file")
            cfg = make_valid_config_dict("weights.pt")
            cfg_file = tmp_root / "config.json"
            cfg_file.write_text(json.dumps(cfg), encoding="utf-8")

            with self.assertRaises(ValueError) as ctx:
                load_verifier(tmp_root, config_path=cfg_file)
            self.assertIn("size mismatch", str(ctx.exception))

            with weights_file.open("wb") as handle:
                handle.truncate(EXPECTED_CLIP_SIZE)

            with self.assertRaises(ValueError) as ctx:
                load_verifier(tmp_root, config_path=cfg_file)
            self.assertIn("SHA256 mismatch", str(ctx.exception))

    def test_loader_reuse_after_stable_config_but_invalid_changed_config_not_stale(self) -> None:
        """Test cache reuse on identical config and no stale return on invalid config update."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            weights_file = tmp_root / "weights.pt"
            with weights_file.open("wb") as handle:
                handle.truncate(EXPECTED_CLIP_SIZE)

            cfg = make_valid_config_dict("weights.pt")
            cfg_file = tmp_root / "config.json"
            cfg_file.write_text(json.dumps(cfg), encoding="utf-8")

            load_calls = 0

            def mock_loader(weights_path: str, device: str = "cpu", jit: bool = False):
                nonlocal load_calls
                load_calls += 1
                model = MockClipModel(feature_dim=8)
                model.tokenize = dummy_tokenize  # type: ignore
                return model, dummy_preprocess

            with patch(
                "backend.helmet_verifier.stream_sha256", return_value=EXPECTED_CLIP_SHA256
            ):
                # 1. First load: calls loader
                verifier1 = load_verifier(
                    tmp_root,
                    config_path=cfg_file,
                    _clip_loader=mock_loader,
                )
                self.assertEqual(load_calls, 1)

                # 2. Second load with identical config: should hit cache
                verifier2 = load_verifier(
                    tmp_root,
                    config_path=cfg_file,
                    _clip_loader=mock_loader,
                )
                self.assertEqual(load_calls, 1)
                self.assertIs(verifier1, verifier2)

                # 3. Update config file on disk to be INVALID (threshold > 2.0)
                cfg_invalid = copy.deepcopy(cfg)
                cfg_invalid["threshold"] = 5.0
                cfg_file.write_text(json.dumps(cfg_invalid), encoding="utf-8")

                with self.assertRaises(ValueError):
                    load_verifier(
                        tmp_root,
                        config_path=cfg_file,
                        _clip_loader=mock_loader,
                    )

                # 4. Update config file on disk to be MALFORMED JSON
                cfg_file.write_text("not json content", encoding="utf-8")

                with self.assertRaises(ValueError):
                    load_verifier(
                        tmp_root,
                        config_path=cfg_file,
                        _clip_loader=mock_loader,
                    )

    def test_real_weights_file_sha_and_size_if_present(self) -> None:
        """If ViT-B-32.pt exists in project root, verify its exact size and SHA256."""
        real_weights = Path(__file__).resolve().parents[1] / "weights" / "clip" / "ViT-B-32.pt"
        if real_weights.is_file():
            self.assertEqual(real_weights.stat().st_size, EXPECTED_CLIP_SIZE)
            actual_sha = stream_sha256(real_weights)
            self.assertEqual(actual_sha.lower(), EXPECTED_CLIP_SHA256.lower())


class TestSemanticEvidenceGate(unittest.TestCase):
    """Test bounded optional semantic evidence gate (minPositiveCosine)."""

    def setUp(self) -> None:
        clear_verifier_cache()
        self.config = make_valid_config_dict()
        self.model = MockClipModel(feature_dim=8)

    def _create_verifier(self, floor: float | None = None) -> HelmetVerifier:
        cfg = copy.deepcopy(self.config)
        if floor is not None:
            cfg["minPositiveCosine"] = floor
        return HelmetVerifier(
            model=self.model,
            preprocess=dummy_preprocess,
            config=cfg,
            weights_sha256=EXPECTED_CLIP_SHA256,
            device="cpu",
            tokenize_fn=dummy_tokenize,
        )

    def test_invalid_floors_validation(self) -> None:
        """Test validate_config rejects bool, NaN, Inf, strings, out-of-range floats, and non-numbers."""
        root = Path(".").resolve()
        invalid_floors = [
            True,
            False,
            float("nan"),
            float("inf"),
            float("-inf"),
            "0.5",
            "invalid",
            1.0001,
            2.0,
            -1.0001,
            -2.0,
            [0.5],
            {"val": 0.5},
        ]
        for val in invalid_floors:
            with self.subTest(invalid_floor=val):
                bad_cfg = copy.deepcopy(self.config)
                bad_cfg["minPositiveCosine"] = val
                with self.assertRaises(ValueError):
                    validate_config(bad_cfg, root)

    def test_valid_floors_normalized(self) -> None:
        """Test validate_config accepts and normalizes valid floors in [-1, 1] to float."""
        root = Path(".").resolve()
        valid_floors = [
            (0, 0.0),
            (1, 1.0),
            (-1, -1.0),
            (0.25, 0.25),
            (-0.5, -0.5),
            (1.0, 1.0),
            (-1.0, -1.0),
        ]
        for val, expected in valid_floors:
            with self.subTest(valid_floor=val):
                cfg = copy.deepcopy(self.config)
                cfg["minPositiveCosine"] = val
                validated, _ = validate_config(cfg, root)
                self.assertIsInstance(validated["minPositiveCosine"], float)
                self.assertEqual(validated["minPositiveCosine"], expected)

    def test_absent_and_null_old_behavior(self) -> None:
        """Test absent or null minPositiveCosine preserves previous margin-only behavior."""
        root = Path(".").resolve()

        # Case A: absent
        cfg_absent = copy.deepcopy(self.config)
        self.assertNotIn("minPositiveCosine", cfg_absent)
        val_absent, _ = validate_config(cfg_absent, root)
        self.assertIsNone(val_absent["minPositiveCosine"])

        verifier_absent = HelmetVerifier(
            model=self.model,
            preprocess=dummy_preprocess,
            config=val_absent,
            weights_sha256=EXPECTED_CLIP_SHA256,
            device="cpu",
            tokenize_fn=dummy_tokenize,
        )
        self.assertIsNone(verifier_absent.min_positive_cosine)
        info_absent = verifier_absent.verification_info()
        self.assertEqual(info_absent["decisionRule"], "margin-only-v1")
        self.assertIsNone(info_absent["minPositiveCosine"])
        self.assertEqual(info_absent["scoringProtocol"], EXPECTED_SCORING_PROTOCOL)

        # Case B: null (None)
        cfg_null = copy.deepcopy(self.config)
        cfg_null["minPositiveCosine"] = None
        val_null, _ = validate_config(cfg_null, root)
        self.assertIsNone(val_null["minPositiveCosine"])

        verifier_null = HelmetVerifier(
            model=self.model,
            preprocess=dummy_preprocess,
            config=val_null,
            weights_sha256=EXPECTED_CLIP_SHA256,
            device="cpu",
            tokenize_fn=dummy_tokenize,
        )
        self.assertIsNone(verifier_null.min_positive_cosine)
        info_null = verifier_null.verification_info()
        self.assertEqual(info_null["decisionRule"], "margin-only-v1")
        self.assertIsNone(info_null["minPositiveCosine"])

        # Operational check: absent floor accepts hat when relative margin >= threshold,
        # even if positive cosine is low
        feat = make_controlled_feature_vector(verifier_absent, target_pos=0.20, target_neg=0.0)
        self.model.fixed_image_features = feat
        img = Image.new("RGB", (100, 100))
        det = {"classId": 0, "label": "hat", "confidence": 0.90, "box": [10, 10, 50, 50]}
        res = verifier_absent.verify(img, [det])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["classId"], 0)
        self.assertEqual(res[0]["label"], "hat")
        self.assertEqual(res[0]["verification"]["status"], "verified")
        self.assertIsNone(res[0]["verification"]["minPositiveCosine"])

    def test_relative_pass_but_floor_fail_becomes_uncertain(self) -> None:
        """When relative margin passes but absolute positive cosine fails floor -> uncertain."""
        floor = 0.40
        verifier = self._create_verifier(floor=floor)
        self.assertEqual(verifier.min_positive_cosine, floor)

        info = verifier.verification_info()
        self.assertEqual(info["decisionRule"], "margin-and-positive-floor-v1")
        self.assertEqual(info["minPositiveCosine"], floor)
        self.assertEqual(info["scoringProtocol"], EXPECTED_SCORING_PROTOCOL)

        # target_pos=0.30 (< floor 0.40), target_neg=0.05 -> margin = 0.25 (>= threshold 0.15)
        feat = make_controlled_feature_vector(verifier, target_pos=0.30, target_neg=0.05)
        self.model.fixed_image_features = feat

        img = Image.new("RGB", (100, 100))
        raw_det = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.87,
            "box": [15, 15, 55, 55],
            "custom_attr": "preserve_me",
        }
        res = verifier.verify(img, [raw_det])
        self.assertEqual(len(res), 1)
        item = res[0]

        # Must become uncertain, NEVER class 1 person
        self.assertEqual(item["classId"], 2)
        self.assertEqual(item["label"], "uncertain")
        self.assertEqual(item["rawClassId"], 0)
        self.assertEqual(item["confidence"], 0.87)
        self.assertEqual(item["box"], [15, 15, 55, 55])
        self.assertEqual(item["custom_attr"], "preserve_me")
        self.assertNotEqual(item["classId"], 1)
        self.assertNotEqual(item["label"], "person")

        # Priority reason: insufficient_helmet_evidence
        verif = item["verification"]
        self.assertEqual(verif["status"], "uncertain")
        self.assertEqual(verif["reason"], "insufficient_helmet_evidence")
        self.assertEqual(verif["minPositiveCosine"], floor)
        self.assertEqual(verif["threshold"], verifier.threshold)
        self.assertAlmostEqual(verif["positiveCosine"], 0.30, places=4)
        self.assertAlmostEqual(verif["negativeCosine"], 0.05, places=4)
        self.assertAlmostEqual(verif["margin"], 0.25, places=4)

    def test_strong_absolute_and_margin_pass_becomes_hat(self) -> None:
        """When absolute evidence and relative margin both pass -> verified hat."""
        floor = 0.40
        verifier = self._create_verifier(floor=floor)

        # target_pos=0.50 (>= floor 0.40), target_neg=0.10 -> margin = 0.40 (>= threshold 0.15)
        feat = make_controlled_feature_vector(verifier, target_pos=0.50, target_neg=0.10)
        self.model.fixed_image_features = feat

        img = Image.new("RGB", (100, 100))
        raw_det = {"classId": 0, "label": "hat", "confidence": 0.93, "box": [10, 10, 60, 60]}
        res = verifier.verify(img, [raw_det])
        self.assertEqual(len(res), 1)
        item = res[0]

        self.assertEqual(item["classId"], 0)
        self.assertEqual(item["label"], "hat")
        self.assertEqual(item["confidence"], 0.93)
        self.assertEqual(item["box"], [10, 10, 60, 60])

        verif = item["verification"]
        self.assertEqual(verif["status"], "verified")
        self.assertNotIn("reason", verif)
        self.assertEqual(verif["minPositiveCosine"], floor)
        self.assertEqual(verif["threshold"], verifier.threshold)
        self.assertAlmostEqual(verif["positiveCosine"], 0.50, places=4)
        self.assertAlmostEqual(verif["negativeCosine"], 0.10, places=4)
        self.assertAlmostEqual(verif["margin"], 0.40, places=4)

    def test_strong_positive_but_margin_fail_becomes_uncertain(self) -> None:
        """When positive evidence is strong (passes floor) but relative margin fails -> uncertain."""
        floor = 0.40
        verifier = self._create_verifier(floor=floor)

        # target_pos=0.50 (>= floor 0.40), target_neg=0.45 -> margin = 0.05 (< threshold 0.15)
        feat = make_controlled_feature_vector(verifier, target_pos=0.50, target_neg=0.45)
        self.model.fixed_image_features = feat

        img = Image.new("RGB", (100, 100))
        raw_det = {"classId": 0, "label": "hat", "confidence": 0.89, "box": [20, 20, 70, 70]}
        res = verifier.verify(img, [raw_det])
        self.assertEqual(len(res), 1)
        item = res[0]

        self.assertEqual(item["classId"], 2)
        self.assertEqual(item["label"], "uncertain")
        self.assertEqual(item["rawClassId"], 0)
        self.assertEqual(item["confidence"], 0.89)
        self.assertEqual(item["box"], [20, 20, 70, 70])
        self.assertNotEqual(item["classId"], 1)

        verif = item["verification"]
        self.assertEqual(verif["status"], "uncertain")
        self.assertEqual(verif["reason"], "non_helmet_or_ambiguous")
        self.assertEqual(verif["minPositiveCosine"], floor)
        self.assertEqual(verif["threshold"], verifier.threshold)
        self.assertAlmostEqual(verif["positiveCosine"], 0.50, places=4)
        self.assertAlmostEqual(verif["negativeCosine"], 0.45, places=4)
        self.assertAlmostEqual(verif["margin"], 0.05, places=4)

    def test_exact_floor_boundary_inclusive_float32(self) -> None:
        """Test boundary inclusiveness (p_val >= floor) using exact float32 computation."""
        verifier = self._create_verifier(floor=0.40)
        # Construct feature vector with positive cosine ~ 0.40, margin ~ 0.25 (>= threshold 0.15)
        feat = make_controlled_feature_vector(verifier, target_pos=0.40, target_neg=0.15)
        self.model.fixed_image_features = feat

        # Compute exact float32 positive cosine produced by this feature
        exact_p_val = float(torch.matmul(feat.unsqueeze(0), verifier._prototype.t()).squeeze(-1).item())
        img = Image.new("RGB", (100, 100))
        det = {"classId": 0, "label": "hat", "confidence": 0.90, "box": [10, 10, 50, 50]}

        # Subcase 1: floor equals exact p_val -> must be verified (inclusive >=)
        verifier.min_positive_cosine = exact_p_val
        res_exact = verifier.verify(img, [det])
        self.assertEqual(res_exact[0]["classId"], 0)
        self.assertEqual(res_exact[0]["verification"]["status"], "verified")
        self.assertEqual(res_exact[0]["verification"]["positiveCosine"], exact_p_val)
        self.assertEqual(res_exact[0]["verification"]["minPositiveCosine"], exact_p_val)

        # Subcase 2: floor just below exact p_val -> must be verified
        verifier.min_positive_cosine = exact_p_val - 0.001
        res_below = verifier.verify(img, [det])
        self.assertEqual(res_below[0]["classId"], 0)
        self.assertEqual(res_below[0]["verification"]["status"], "verified")

        # Subcase 3: floor just above exact p_val -> must fail floor -> uncertain
        verifier.min_positive_cosine = exact_p_val + 0.001
        res_above = verifier.verify(img, [det])
        self.assertEqual(res_above[0]["classId"], 2)
        self.assertEqual(res_above[0]["verification"]["status"], "uncertain")
        self.assertEqual(res_above[0]["verification"]["reason"], "insufficient_helmet_evidence")


class TestRidingCandidateVerifier(unittest.TestCase):
    """Test candidate verifier configuration and motorcycle helmet rejection."""

    def setUp(self) -> None:
        clear_verifier_cache()
        self.project_root = Path(__file__).resolve().parents[1]
        self.candidate_config_path = (
            self.project_root / "backend" / "verifier" / "riding-candidate.json"
        )
        self.baseline_config_path = (
            self.project_root / "backend" / "verifier" / "config.json"
        )

    def test_candidate_config_accepts_enriched_prompt_schema(self) -> None:
        """Prove candidate config validates and negative motorcycle prompts include enriched schema."""
        self.assertTrue(
            self.candidate_config_path.is_file(),
            f"Candidate config missing: {self.candidate_config_path}",
        )
        with self.candidate_config_path.open("r", encoding="utf-8") as f:
            raw_cand = json.load(f)

        validated, _ = validate_config(raw_cand, self.project_root)

        # Baseline frozen config check: candidate must be opt-in, activationApproved remains false
        self.assertFalse(
            raw_cand.get("semanticGateChange", {}).get("activationApproved", False)
        )

        # Verify negative categories and motorcycle category threshold
        self.assertIn("motorcycle_helmet", validated["negativePrompts"])
        self.assertIn("motorcycle_helmet", validated["negativeCategoryThresholds"])
        self.assertEqual(validated["negativeCategoryThresholds"]["motorcycle_helmet"], 0.01)

        # Verify scene gate configuration in candidate
        self.assertIn("sceneGate", validated)
        self.assertEqual(validated["sceneGate"]["category"], "motorcycle_helmet")
        self.assertEqual(validated["sceneGate"]["threshold"], 0.0)
        self.assertIsInstance(validated["sceneGate"].get("rationale"), str)
        self.assertTrue(len(validated["sceneGate"]["rationale"]) > 0)

        # Verify enriched prompts explicitly cover required semantic elements
        moto_prompts = validated["negativePrompts"]["motorcycle_helmet"]
        self.assertGreaterEqual(len(moto_prompts), 8)
        joined_prompts = " ".join(moto_prompts).lower()

        # Visor / peak
        self.assertTrue(
            any(w in joined_prompts for w in ("visor", "peak")),
            "Enriched prompts must describe visor or peak",
        )
        # Chin strap
        self.assertIn("chin strap", joined_prompts)
        # Ear coverage
        self.assertIn("ear", joined_prompts)
        # School children
        self.assertTrue(
            any(w in joined_prompts for w in ("school child", "child", "student")),
            "Enriched prompts must describe school children or students",
        )
        # Road / riding context
        self.assertTrue(
            any(w in joined_prompts for w in ("road", "riding", "traffic", "street")),
            "Enriched prompts must describe road or riding context",
        )

    def test_mock_feature_failing_motorcycle_category_margin_rejected(self) -> None:
        """Prove mock feature vector failing motorcycle category margin is rejected as uncertain."""
        with self.candidate_config_path.open("r", encoding="utf-8") as f:
            raw_cand = json.load(f)
        validated, _ = validate_config(raw_cand, self.project_root)

        model = MockClipModel(feature_dim=16)
        verifier = HelmetVerifier(
            model=model,
            preprocess=dummy_preprocess,
            config=validated,
            weights_sha256=EXPECTED_CLIP_SHA256,
            device="cpu",
            tokenize_fn=dummy_tokenize,
        )

        moto_idx = verifier.negative_categories.index("motorcycle_helmet")
        neg_moto = verifier._neg_prototypes[moto_idx]
        proto = verifier._prototype[0]

        # Set image features to match motorcycle prototype -> motorcycle margin fails
        model.fixed_image_features = neg_moto.clone()

        img = Image.new("RGB", (100, 100))
        det = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.95,
            "box": [15, 15, 65, 65],
            "classification": {"pHardhat": 0.92},
        }
        det_before = copy.deepcopy(det)

        results = verifier.verify(img, [det])
        self.assertEqual(len(results), 1)
        res = results[0]

        # Fail-closed: Must become classId 2 uncertain, NEVER classId 1 person
        self.assertEqual(res["classId"], 2)
        self.assertEqual(res["label"], "uncertain")
        self.assertEqual(res["rawClassId"], 0)
        self.assertNotEqual(res["classId"], 1)
        self.assertNotEqual(res["label"], "person")
        self.assertEqual(res["confidence"], 0.95)
        self.assertEqual(res["box"], [15, 15, 65, 65])
        self.assertEqual(res["classification"], det["classification"])
        self.assertEqual(res["verification"]["status"], "uncertain")
        self.assertEqual(res["verification"]["reason"], "non_industrial_helmet")
        self.assertIn("motorcycle_helmet", res["verification"]["rejectedCategories"])

        # Detection dict must not be mutated
        self.assertEqual(det, det_before)

        # Conversely: feature matching safety helmet prototype is verified as hat
        # The candidate's calibrated riding threshold is intentionally strict; use
        # a zero-threshold control here to isolate the positive-prototype decision.
        original_moto_threshold = verifier.category_thresholds["motorcycle_helmet"]
        verifier.category_thresholds["motorcycle_helmet"] = 0.0
        model.fixed_image_features = proto.clone()
        res_pass = verifier.verify(img, [det])
        verifier.category_thresholds["motorcycle_helmet"] = original_moto_threshold
        self.assertEqual(len(res_pass), 1)
        self.assertEqual(res_pass[0]["classId"], 0)
        self.assertEqual(res_pass[0]["label"], "hat")
        self.assertEqual(res_pass[0]["verification"]["status"], "verified")
        self.assertEqual(res_pass[0]["verification"]["rejectedCategories"], [])

    def test_candidate_verifier_scene_category_margin(self) -> None:
        """Prove candidate verifier scene margin evaluates motorcycle_helmet category margin."""
        with self.candidate_config_path.open("r", encoding="utf-8") as f:
            raw_cand = json.load(f)
        validated, _ = validate_config(raw_cand, self.project_root)

        model = MockClipModel(feature_dim=16)
        verifier = HelmetVerifier(
            model=model,
            preprocess=dummy_preprocess,
            config=validated,
            weights_sha256=EXPECTED_CLIP_SHA256,
            device="cpu",
            tokenize_fn=dummy_tokenize,
        )

        moto_idx = verifier.negative_categories.index("motorcycle_helmet")
        neg_moto = verifier._neg_prototypes[moto_idx]
        proto = verifier._prototype[0]

        img = Image.new("RGB", (100, 100))

        # Motorcycle scene: feature matches motorcycle prototype -> margin < 0.0
        model.fixed_image_features = neg_moto.clone()
        margin_moto = verifier.scene_category_margin(img, "motorcycle_helmet")
        self.assertLess(margin_moto, 0.0)

        # Worksite scene: feature matches safety hardhat prototype -> margin > 0.0
        model.fixed_image_features = proto.clone()
        margin_hardhat = verifier.scene_category_margin(img, "motorcycle_helmet")
        self.assertGreater(margin_hardhat, 0.0)

    def test_frozen_baseline_config_unchanged(self) -> None:
        """Prove frozen baseline config.json is preserved and candidate remains opt-in."""
        self.assertTrue(self.baseline_config_path.is_file())
        with self.baseline_config_path.open("r", encoding="utf-8") as f:
            baseline_cfg = json.load(f)

        validated, _ = validate_config(baseline_cfg, self.project_root)
        self.assertEqual(validated["status"], "validated")
        self.assertEqual(validated["version"], 1)
        # Frozen baseline does not enable motorcycle_helmet category margin gate
        self.assertNotIn("motorcycle_helmet", baseline_cfg.get("negativeCategoryThresholds", {}))


if __name__ == "__main__":
    unittest.main()
