import copy
import unittest

from scripts.evaluate_smallhead_http_val import build_cases, predictions_from_http, is_retryable_http_status


class FrozenHttpValTests(unittest.TestCase):
    def test_resume_cannot_mix_old_and_new_source_policies(self):
        from scripts import evaluate_smallhead_http_val as evaluation
        check = getattr(evaluation, 'validate_resume_source_policy', None)
        self.assertTrue(callable(check))
        legacy = {'modes': {'on': {'effectiveOverrides': {}}}}
        check(legacy, False)
        with self.assertRaises(ValueError):
            check(legacy, True)
        current = {'modes': {'on': {'effectiveOverrides': {'SHWD_PRESERVE_PROPOSAL_SOURCE': 'on'}}}}
        check(current, True)
        with self.assertRaises(ValueError):
            check(current, False)

    def test_full_annotations_keep_exact_names_boxes_and_input_identity(self):
        images = {"001.JPG": {"file_name": "001.JPG", "annotations": [
            {"id": 7, "category_id": 1, "bbox": [10, 20, 8, 12]},
            {"id": 8, "category_id": 2, "bbox": [30, 40, 6, 9]},
        ]}}
        rows = [{"image": "source/images/001.JPG", "sha256": "a" * 64}]
        original = copy.deepcopy(images)
        cases = build_cases(rows, images)
        self.assertEqual(cases["001.JPG"]["objects"], [
            {"id": "7", "classId": 0, "box": [10, 20, 18, 32]},
            {"id": "8", "classId": 1, "box": [30, 40, 36, 49]},
        ])
        self.assertEqual(cases["001.JPG"]["inputSha256"], "a" * 64)
        self.assertTrue(cases["001.JPG"]["exhaustive"])
        self.assertEqual(images, original)

    def test_missing_coverage_and_duplicate_http_rows_never_score_as_complete(self):
        row = {"case": "a.jpg", "contractPassed": True, "response": {"detections": []}}
        for rows, names in [([], {"a.jpg"}), ([row, row], {"a.jpg"}), ([row], {"b.jpg"})]:
            with self.subTest(rows=rows, names=names), self.assertRaises(ValueError):
                predictions_from_http(rows, names)

    def test_http_boxes_convert_to_xywh_without_score_inflation(self):
        rows = [{"case": "a.jpg", "contractPassed": True, "response": {"detections": [
            {"classId": 1, "confidence": 0.4, "rawConfidence": 0.4, "box": [10, 20, 18, 32]},
        ]}}]
        self.assertEqual(predictions_from_http(rows, {"a.jpg"}), [
            {"file_name": "a.jpg", "category_id": 2, "score": 0.4, "bbox": [10, 20, 8, 12]},
        ])

    def test_invalid_contract_or_nonfinite_scores_fail_closed(self):
        base = {"case": "a.jpg", "contractPassed": True, "response": {"detections": [
            {"classId": 0, "confidence": 0.4, "rawConfidence": 0.4, "box": [1, 2, 8, 9]},
        ]}}
        mutations = [lambda r: r.update(contractPassed=False),
                     lambda r: r["response"]["detections"][0].update(confidence=float("nan")),
                     lambda r: r["response"]["detections"][0].update(rawConfidence=0.39),
                     lambda r: r["response"]["detections"][0].update(confidence=0.2, rawConfidence=0.2),
                     lambda r: r["response"]["detections"][0].update(box=[1, 2, 1, 9])]
        for mutate in mutations:
            row = copy.deepcopy(base)
            mutate(row)
            with self.subTest(row=row), self.assertRaises(ValueError):
                predictions_from_http([row], {"a.jpg"})

    def test_upload_rejections_count_as_zero_predictions_not_successful_inference(self):
        rejected = {"case": "large.jpg", "contractPassed": False, "status": 400,
                    "uploadRejected": True, "response": {"detail": "Image exceeds allowed pixels"}}
        self.assertEqual(predictions_from_http([rejected], {"large.jpg"}), [])
        rejected["status"] = 503
        with self.assertRaises(ValueError):
            predictions_from_http([rejected], {"large.jpg"})

    def test_only_transient_server_failures_are_retryable(self):
        self.assertTrue(is_retryable_http_status(503))
        self.assertTrue(is_retryable_http_status(502))
        self.assertFalse(is_retryable_http_status(400))
        self.assertFalse(is_retryable_http_status(500))

    def test_recorded_service_failures_are_misses_and_not_upload_success(self):
        failure = {"case": "a.jpg", "contractPassed": False, "status": 503,
                   "serviceFailed": True, "response": {"detail": "failed inference"}}
        self.assertEqual(predictions_from_http([failure], {"a.jpg"}), [])


if __name__ == "__main__":
    unittest.main()
