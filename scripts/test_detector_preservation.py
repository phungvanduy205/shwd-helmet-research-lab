"""Regression checks for routing detector heads to final industrial verification."""
import copy
import unittest

from backend.head_cascade import associate_with_baseline
from backend.small_head_profile import verify_serving_heads
from scripts.test_small_head_profile import FakeVerifier
from PIL import Image


class TestDetectorPreservation(unittest.TestCase):
    def candidate(self):
        return {
            "box": [80, 80, 100, 104], "classId": 1, "rawClassId": 0,
            "label": "person", "confidence": .65, "rawConfidence": .65,
            "classification": {
                "pHardhat": .42, "threshold": .585,
                "contextRule": "small-head-verifier-candidate",
                "smallHeadProfileSha256": "a" * 64,
            },
            "headPresence": {"margin": -.004, "smallDetectorRescue": True},
        }

    def associate(self, candidate, confidence=.35):
        return associate_with_baseline(
            [], [candidate], candidate_confidence=confidence,
            min_candidate_side=8, semantic_threshold=.68,
            prefer_candidates=True, image_width=400, image_height=300,
        )

    def test_supported_head_reaches_verifier_with_score_and_input_unchanged(self):
        candidate = self.candidate()
        before = copy.deepcopy(candidate)
        result = self.associate(candidate)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["confidence"], .65)
        self.assertEqual(result[0]["rawConfidence"], .65)
        self.assertEqual(result[0]["classification"]["pHardhat"], .42)
        self.assertEqual(candidate, before)

    def test_industrial_rejection_still_wins(self):
        associated = self.associate(self.candidate())
        result = verify_serving_heads(
            FakeVerifier(reject_baseline=True), Image.new("RGB", (400, 300)), associated)
        self.assertEqual(result[0]["classId"], 2)
        self.assertEqual(result[0]["verification"]["status"], "rejected")

    def test_higher_user_confidence_excludes_candidate(self):
        self.assertEqual(self.associate(self.candidate(), confidence=.8), [])

    def test_unsupported_or_negative_evidence_never_promotes(self):
        original = self.candidate()
        changes = [
            {"rawClassId": 1}, {"rawClassId": False},
            {"rawConfidence": float("nan")}, {"rawConfidence": True},
            {"rawConfidence": .2},
            {"headPresence": {"margin": -.004}},
            {"headPresence": {"margin": float("nan")}},
            {"headPresence": {"margin": -.1, "smallDetectorRescue": True}},
            {"headPresence": {"margin": float("nan"), "smallDetectorRescue": True}},
            {"headPresence": {"margin": True, "smallDetectorRescue": True}},
            {"headPresence": {"margin": .02, "rejection": "large_body_artifact"}},
            {"headPresence": {"margin": .02, "rejection": "lower_body_artifact"}},
            {"verification": {"status": "rejected"}},
            {"verification": {"rejectedCategories": ["motorcycle_helmet"]}},
            {"classification": {**original["classification"], "pHardhat": .1}},
            {"classification": {**original["classification"], "smallHeadProfileSha256": None}},
            {"classification": {**original["classification"], "smallHeadProfileSha256": "z" * 64}},
            {"classification": {**original["classification"], "threshold": -1}},
            {"rawConfidence": 1.2},
        ]
        for change in changes:
            with self.subTest(change=change):
                result = self.associate({**original, **change})
                self.assertTrue(all(row["classId"] != 0 for row in result))


if __name__ == "__main__":
    unittest.main()
