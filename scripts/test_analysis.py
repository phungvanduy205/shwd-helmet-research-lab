"""Check error counts cannot double-match truth or conceal class confusion."""
import unittest

from scripts.analyze_errors import match_boxes


class ErrorMatchingTests(unittest.TestCase):
    def setUp(self):
        self.truth = [{"classId": 0, "box": [0, 0, 10, 10]}]

    def test_duplicate_prediction_is_false_positive(self):
        predictions = [{"classId": 0, "box": [0, 0, 10, 10], "confidence": score} for score in (0.9, 0.8)]
        self.assertEqual(match_boxes(self.truth, predictions)["hat"], {"tp": 1, "fp": 1, "fn": 0})

    def test_wrong_class_counts_fp_and_fn(self):
        result = match_boxes(self.truth, [{"classId": 1, "box": [0, 0, 10, 10], "confidence": 0.9}])
        self.assertEqual(result["hat"]["fn"], 1)
        self.assertEqual(result["person"]["fp"], 1)
        self.assertEqual(result["hat"]["tp"] + result["person"]["tp"], 0)

    def test_empty_prediction_keeps_false_negative(self):
        self.assertEqual(match_boxes(self.truth, [])["hat"]["fn"], 1)


if __name__ == "__main__":
    unittest.main()
