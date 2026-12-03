"""Serving regressions for size-specific verification and context rejection."""
import copy
import unittest

from PIL import Image
from backend.small_head_profile import _route_small_head_candidates, verify_serving_heads


class FakeVerifier:
    crop_expansion = .45
    threshold = -.01
    min_positive_cosine = .23
    min_side = 16
    category_thresholds = {"motorcycle_helmet": .01}

    def __init__(self, reject_wider=False, reject_baseline=False):
        self.reject_wider = reject_wider
        self.reject_baseline = reject_baseline
        self.calls = []

    def verify(self, image, detections, allow_small_heads=False):
        self.calls.append((self.crop_expansion, self.min_side, self.threshold, len(detections)))
        rows = copy.deepcopy(detections)
        for row in rows:
            reject = self.reject_wider if self.crop_expansion == .65 else self.reject_baseline
            row["classId"] = 2 if reject else row["classId"]
            row["verification"] = {"status": "rejected" if reject else "verified"}
        return rows


class TestSmallHeadProfile(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (200, 200))
        self.det = {"classId": 0, "rawClassId": 0, "confidence": .61, "rawConfidence": .61, "box": [20, 20, 100, 110]}
        self.profile = {"sha256": "a"*64, "calibration": {"positiveFloor": .21, "marginThreshold": -.038, "categoryThresholds": {"motorcycle_helmet": -.012, "bicycle_sports_helmet": -.005}, "protocol": "val-hardhat-lower-quantile-0.01-v1"}}

    def test_wider_context_rejection_wins_and_preserves_detector_score(self):
        original = copy.deepcopy(self.det)
        result = verify_serving_heads(FakeVerifier(reject_wider=True), self.image, [self.det])
        self.assertEqual(result[0]["classId"], 2)
        self.assertEqual(result[0]["confidence"], .61)
        self.assertEqual(self.det, original)

    def test_wider_positive_never_restores_baseline_rejection(self):
        result = verify_serving_heads(FakeVerifier(reject_baseline=True), self.image, [self.det])
        self.assertEqual(result[0]["classId"], 2)

    def test_unconfirmed_tiny_head_keeps_normal_calibration(self):
        tiny = {**self.det, "box": [20, 20, 32, 32]}
        verifier = FakeVerifier()
        verify_serving_heads(verifier, self.image, [tiny], self.profile)
        self.assertEqual(len(verifier.calls), 1)
        self.assertEqual(verifier.calls[0][1], 16)

    def test_matching_tiny_head_uses_matching_calibration_without_score_change(self):
        tiny = {**self.det, "box": [20, 20, 32, 32], "classification": {"smallHeadProfileSha256": self.profile["sha256"]}}
        verifier = FakeVerifier()
        result = verify_serving_heads(verifier, self.image, [tiny], self.profile)
        self.assertEqual(verifier.calls[-1][1:3], (8, -.038))
        self.assertEqual(result[0]["confidence"], .61)
        self.assertEqual(result[0]["verification"]["smallHeadCalibration"]["headSha256"], self.profile["sha256"])

    def ambiguous_candidate(self):
        self.profile["head"] = {"threshold": .585}
        return {**self.det, "classId": 1, "label": "person", "box": [20, 20, 40, 40],
                "headPresence": {"margin": .02},
                "classification": {"pHardhat": .52, "threshold": .585,
                                   "smallHeadProfileSha256": self.profile["sha256"],
                                   "contextRule": "small-head-verifier-candidate"}}

    def test_ambiguous_candidate_reaches_verifier_without_input_mutation(self):
        candidate = self.ambiguous_candidate()
        before = copy.deepcopy(candidate)
        result = verify_serving_heads(FakeVerifier(), self.image, [candidate], self.profile)
        self.assertEqual(result[0]["classId"], 0)
        self.assertTrue(result[0]["verificationRouting"]["requiresIndustrialVerification"])
        self.assertEqual(result[0]["confidence"], .61)
        self.assertEqual(candidate, before)

    def test_industrial_rejection_wins_for_ambiguous_candidate(self):
        candidate = self.ambiguous_candidate()
        result = verify_serving_heads(FakeVerifier(reject_baseline=True), self.image,
                                      [candidate], self.profile)
        self.assertEqual(result[0]["classId"], 2)
        self.assertEqual(result[0]["verification"]["status"], "rejected")

    def test_routing_does_not_admit_background_or_person_or_invalid_scores(self):
        candidate = self.ambiguous_candidate()
        mutations = [
            {"rawClassId": 1}, {"rawClassId": False},
            {"headPresence": {"margin": -.01}},
            {"headPresence": {"margin": .02, "rejection": "large_body_artifact"}},
            {"confidence": .2, "rawConfidence": .2},
            {"rawConfidence": float("nan")}, {"box": [20, 20, 200, 200]},
            {"verification": {"status": "rejected", "rejectedCategories": ["motorcycle_helmet"]}},
            {"classification": {**candidate["classification"], "pHardhat": .2}},
            {"classification": {**candidate["classification"], "smallHeadProfileSha256": "b" * 64}},
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                modified = {**candidate, **mutation}
                result = _route_small_head_candidates([modified], self.profile)
                self.assertEqual(result[0]["classId"], 1)
                self.assertNotIn("verificationRouting", result[0])


if __name__ == "__main__":
    unittest.main()
