import copy
import unittest

from scripts.serve_calibrated_small_guard_probe import make_guard


class CalibratedGuardTests(unittest.TestCase):
    def setUp(self):
        self.profile = {"sha256": "profile", "head": {"threshold": .585},
                        "calibration": {"protocol": "calibrated", "marginThreshold": -.039,
                                        "positiveFloor": .211, "categoryThresholds": {"motorcycle_helmet": -.012}}}
        self.item = {"classId": 0, "rawClassId": 0, "confidence": .42, "rawConfidence": .42,
                     "box": [10, 20, 30, 50], "headPresence": {"margin": .01},
                     "classification": {"threshold": .585, "smallHeadProfileSha256": "profile",
                                        "pHardhatByContext": {"0.0": .72, "0.12": .73, "0.25": .63}},
                     "verification": {"status": "verified", "margin": -.024, "threshold": -.039,
                                      "minPositiveCosine": .211, "positiveCosine": .255,
                                      "categoryThresholds": {"motorcycle_helmet": -.012},
                                      "categoryMargins": {"motorcycle_helmet": .01}, "rejectedCategories": [],
                                      "smallHeadCalibration": {"headSha256": "profile", "protocol": "calibrated"}}}

    def original(self, rows):
        result = copy.deepcopy(rows)
        for item in result:
            item["classId"] = 1
            item["label"] = "person"
            item["verification"]["reason"] = "low_confidence_helmet_ambiguity"
        return result, len(rows)

    def test_calibrated_three_context_agreement_preserves_actual_confidence(self):
        original = copy.deepcopy(self.item)
        rows, count = make_guard(self.original, self.profile)([self.item])
        self.assertEqual(rows[0]["classId"], 0)
        self.assertEqual(rows[0]["confidence"], .42)
        self.assertEqual(rows[0]["rawConfidence"], .42)
        self.assertEqual(count, 0)
        self.assertEqual(self.item, original)

    def test_runtime_float_context_keys_match_serialized_string_keys(self):
        item = copy.deepcopy(self.item)
        item["classification"]["pHardhatByContext"] = {
            float(k): v for k, v in item["classification"]["pHardhatByContext"].items()}
        rows, count = make_guard(self.original, self.profile)([item])
        self.assertEqual(rows[0]["classId"], 0)
        self.assertEqual(count, 0)

    def test_missing_mismatched_or_contrary_evidence_never_bypasses(self):
        mutations = [lambda r:r["classification"]["pHardhatByContext"].update({"0.25": .5}),
                     lambda r:r["classification"]["pHardhatByContext"].pop("0.0"),
                     lambda r:r["classification"].update(smallHeadProfileSha256="other"),
                     lambda r:r["verification"].update(rejectedCategories=["motorcycle_helmet"]),
                     lambda r:r["verification"].update(margin=-.1),
                     lambda r:r["headPresence"].update(margin=-.01),
                     lambda r:r.update(rawClassId=1),
                     lambda r:r.update(box=[10, 20, 90, 110]),
                     lambda r:r["verification"].update(positiveCosine=float("nan")),
                     lambda r:r["verification"].update(status="rejected"),
                     lambda r:r["verification"].update(threshold=-.2)]
        for mutate in mutations:
            row = copy.deepcopy(self.item)
            mutate(row)
            with self.subTest(row=row):
                result, count = make_guard(self.original, self.profile)([row])
                self.assertEqual(result[0]["classId"], 1)
                self.assertEqual(count, 1)

    def test_no_profile_or_no_guard_downgrade_is_unchanged(self):
        rows, count = make_guard(self.original, None)([self.item])
        self.assertEqual(rows[0]["classId"], 1)
        keep = lambda rows:(copy.deepcopy(rows), 0)
        rows, count = make_guard(keep, self.profile)([self.item])
        self.assertNotIn("calibratedContextConsensus", rows[0]["verification"])
