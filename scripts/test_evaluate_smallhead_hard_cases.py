import unittest

from scripts.evaluate_smallhead_hard_cases import score_reviewed_case, summarize_rows, validate_http_overrides


class HardCaseTests(unittest.TestCase):
    def test_http_contract_rejects_silently_ignored_ablation(self):
        from scripts import evaluate_smallhead_hard_cases as evaluation
        check = getattr(evaluation, 'http_contract_passed', None)
        self.assertTrue(callable(check))
        payload = {'detections': [], 'robustParameters': {
            'scanScope': 'full_frame', 'semanticThresholdFloor': .68,
            'preserveProposalSource': False}}
        self.assertTrue(check(payload, {}))
        self.assertFalse(check(payload, {'SHWD_SEMANTIC_THRESHOLD_FLOOR': '0.58'}))
        self.assertFalse(check(payload, {'SHWD_PRESERVE_PROPOSAL_SOURCE': 'on'}))
        payload['robustParameters']['preserveProposalSource'] = True
        self.assertTrue(check(payload, {'SHWD_PRESERVE_PROPOSAL_SOURCE': 'on'}))

    def test_source_integrity_override_and_invalid_numeric_values(self):
        validate_http_overrides({'SHWD_PRESERVE_PROPOSAL_SOURCE': 'on'})
        for value in ('nan', 'inf', True, None, 'not-a-number'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_http_overrides({'SHWD_SEMANTIC_THRESHOLD_FLOOR': value})
        with self.assertRaises(ValueError):
            validate_http_overrides({'SHWD_PRESERVE_PROPOSAL_SOURCE': 'maybe'})

    def test_http_binding_uses_requested_model_slot(self):
        from scripts import evaluate_smallhead_hard_cases as evaluation
        binder = getattr(evaluation, 'http_model_binding', None)
        self.assertTrue(callable(binder), 'HTTP candidate model-slot binding is missing')
        self.assertEqual(binder('yolov8'), ('SHWD_YOLOV8_WEIGHTS', 'yolov8'))
        self.assertEqual(binder('yolo11'), ('SHWD_YOLO11_WEIGHTS', 'yolo11'))
        with self.assertRaises(ValueError):
            binder('unknown')

    def test_wrong_class_is_located_but_not_correct_and_negative_hit_is_separate(self):
        case = {"objects": [{"id": "a", "classId": 0, "box": [0, 0, 10, 10]},
                            {"id": "b", "classId": 1, "box": [20, 0, 30, 10]}],
                "negativeRegions": [{"id": "bg", "box": [40, 0, 50, 10]}]}
        detections = [{"classId": 0, "box": [0, 0, 10, 10]},
                      {"classId": 0, "box": [20, 0, 30, 10]},
                      {"classId": 0, "box": [40, 0, 50, 10]}]
        result = score_reviewed_case(case, detections)
        self.assertEqual(result["correctlyClassifiedReviewedObjects"], 1)
        self.assertEqual(result["locatedReviewedObjects"], 2)
        self.assertEqual(result["perClassReviewed"]["hat"], {"reviewed": 1, "correct": 1})
        self.assertEqual(result["perClassReviewed"]["person"], {"reviewed": 1, "correct": 0})
        summary = summarize_rows([{"case": "one", "score": result, "wallSeconds": 1.25}])
        self.assertEqual(summary["negativeRegionHits"], 1)
        self.assertEqual(summary["correctRate"], 0.5)
        self.assertEqual(summary["missedReviewed"], 0)
        self.assertIsNone(summary["globalPrecision"])

    def test_empty_cohort_cannot_be_reported_as_pass(self):
        with self.assertRaises(ValueError):
            summarize_rows([])

    def test_ablation_allows_only_declared_guard_and_refinement_controls(self):
        validate_http_overrides({"SHWD_AMBIGUOUS_HAT_GUARD": "off", "SHWD_REFINEMENT_IMGSZ": "960", "SHWD_SEMANTIC_THRESHOLD_FLOOR": "0.58"})
        for overrides in ({"SHWD_UNKNOWN": "on"}, {"SHWD_REFINEMENT_IMGSZ": "2000"},
                          {"SHWD_AMBIGUOUS_HAT_GUARD": "maybe"},
                          {"SHWD_SEMANTIC_THRESHOLD_FLOOR": "0.4"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_http_overrides(overrides)


if __name__ == "__main__":
    unittest.main()
