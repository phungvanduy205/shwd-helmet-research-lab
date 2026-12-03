"""Protect paired metric accounting and source-label validation boundaries."""
import unittest

import torch

from backend.head_cascade import match_detections_to_ground_truth
from scripts.evaluate_head_detectors import aggregate_metrics, calc_prf1, compute_metrics
from scripts.refine_supervised_head import validate_raw_binary_labels


class EvaluationAccountingTests(unittest.TestCase):
    def test_wrong_class_is_both_false_positive_and_false_negative(self):
        ground_truth = [{"classId": 1, "box": [0, 0, 10, 10]},
                        {"classId": 0, "box": [20, 0, 30, 10]}]
        detections = [{"classId": 0, "box": [0, 0, 10, 10], "confidence": .9},
                      {"classId": 0, "box": [40, 0, 50, 10], "confidence": .8}]
        result = compute_metrics(detections, ground_truth,
                                 match_detections_to_ground_truth(detections, ground_truth))
        self.assertEqual((result["tp_0"], result["fp_0"], result["fn_0"]), (0, 2, 1))
        self.assertEqual(result["fn_1"], 1)
        self.assertEqual(result["confusion_matrix"]["gt_1"]["pred_0"], 1)
        self.assertEqual(result["confusion_matrix"]["gt_0"]["background"], 1)
        self.assertEqual(result["confusion_matrix"]["background"]["pred_0"], 1)
        self.assertEqual(result["total_false_hardhat"], 2)
        self.assertEqual(result["loc_recall"], .5)

    def test_duplicate_does_not_increase_recall(self):
        gt = [{"classId": 1, "box": [0, 0, 10, 10]}]
        ds = [{"classId": 1, "box": [0, 0, 10, 10], "confidence": c} for c in (.9, .8)]
        result = compute_metrics(ds, gt, match_detections_to_ground_truth(ds, gt))
        self.assertEqual((result["tp_1"], result["fp_1"], result["loc_recall"]), (1, 1, 1))
        self.assertEqual(result["loc_precision"], .5)

    def test_micro_aggregation_uses_counts_not_average_image_rates(self):
        def evaluate(gt, ds):
            return compute_metrics(ds, gt, match_detections_to_ground_truth(ds, gt))
        first_gt = [{"classId": 1, "box": [0, 0, 10, 10]}]
        first_ds = [{**first_gt[0], "confidence": .8}]
        second_gt = [{"classId": 1, "box": [20*i, 0, 20*i+10, 10]} for i in range(3)]
        total = aggregate_metrics([evaluate(first_gt, first_ds), evaluate(second_gt, [])])
        self.assertEqual(total["loc_recall"], .25)
        self.assertEqual(total["r_1"], .25)
        self.assertEqual(total["fn_1"], 3)

    def test_zero_f1_differs_from_no_data(self):
        self.assertEqual(calc_prf1(0, 1, 1), (0, 0, 0))
        self.assertEqual(calc_prf1(0, 0, 0), (None, None, None))

    def test_raw_labels_reject_fractional_nan_and_wrong_shape(self):
        for bad in (torch.tensor([0., .5]), torch.tensor([0., float("nan")]),
                    torch.tensor([[0, 1]]), torch.tensor([0, 2])):
            with self.subTest(labels=bad), self.assertRaises(ValueError):
                validate_raw_binary_labels(bad, "test")
        self.assertEqual(validate_raw_binary_labels(torch.tensor([0, 1]), "test").tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
