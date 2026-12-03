import unittest

from scripts.optimization_sampling import score_image, select_hard_examples


class TestScoreImage(unittest.TestCase):
    def test_exact_matches_zero_error(self):
        gt = [
            {"class_id": 0, "box": [10.0, 10.0, 50.0, 50.0]},
            {"class_id": 1, "box": [60.0, 60.0, 90.0, 90.0]},
        ]
        preds = [
            {"class_id": 0, "box": [10.0, 10.0, 50.0, 50.0], "confidence": 0.95},
            {"class_id": 1, "box": [60.0, 60.0, 90.0, 90.0], "confidence": 0.88},
        ]
        result = score_image(preds, gt)
        self.assertEqual(result["conflicts"], 0)
        self.assertEqual(result["missed_hat"], 0)
        self.assertEqual(result["missed_head"], 0)
        self.assertEqual(result["false_hat"], 0)
        self.assertEqual(result["score"], 0.0)

    def test_class_swap_conflict(self):
        gt = [
            {"class_id": 1, "box": [20.0, 20.0, 60.0, 60.0]},
        ]
        preds = [
            {"class_id": 0, "box": [20.0, 20.0, 60.0, 60.0], "confidence": 0.92},
        ]
        result = score_image(preds, gt)
        self.assertEqual(result["conflicts"], 1)
        self.assertEqual(result["missed_hat"], 0)
        self.assertEqual(result["missed_head"], 1)
        self.assertEqual(result["false_hat"], 1)
        expected_score = 4.0 * 1 + 2.0 * 0 + 1.0 + 0.25 * 1
        self.assertEqual(result["score"], expected_score)

    def test_duplicate_predictions_conflict_count(self):
        gt = [
            {"class_id": 1, "box": [10.0, 10.0, 50.0, 50.0]},
        ]
        preds = [
            {"class_id": 0, "box": [10.0, 10.0, 50.0, 50.0], "confidence": 0.9},
            {"class_id": 0, "box": [12.0, 12.0, 50.0, 50.0], "confidence": 0.85},
            {"class_id": 0, "box": [14.0, 14.0, 50.0, 50.0], "confidence": 0.8},
        ]
        result = score_image(preds, gt)
        self.assertEqual(result["conflicts"], 1)
        self.assertEqual(result["false_hat"], 3)
        self.assertEqual(result["missed_head"], 1)
        self.assertEqual(result["missed_hat"], 0)
        expected_score = 4.0 * 1 + 2.0 * 0 + 3.0 + 0.25 * 1
        self.assertEqual(result["score"], expected_score)

    def test_missing_helmet_and_head(self):
        gt = [
            {"class_id": 0, "box": [10.0, 10.0, 40.0, 40.0]},
            {"class_id": 1, "box": [50.0, 50.0, 80.0, 80.0]},
        ]
        result_empty = score_image([], gt)
        self.assertEqual(result_empty["conflicts"], 0)
        self.assertEqual(result_empty["missed_hat"], 1)
        self.assertEqual(result_empty["missed_head"], 1)
        self.assertEqual(result_empty["false_hat"], 0)
        self.assertEqual(result_empty["score"], 2.25)

        preds_head_only = [
            {"class_id": 1, "box": [50.0, 50.0, 80.0, 80.0], "confidence": 0.9},
        ]
        result_missing_hat = score_image(preds_head_only, gt)
        self.assertEqual(result_missing_hat["missed_hat"], 1)
        self.assertEqual(result_missing_hat["missed_head"], 0)
        self.assertEqual(result_missing_hat["score"], 2.0)

        preds_hat_only = [
            {"class_id": 0, "box": [10.0, 10.0, 40.0, 40.0], "confidence": 0.9},
        ]
        result_missing_head = score_image(preds_hat_only, gt)
        self.assertEqual(result_missing_head["missed_hat"], 0)
        self.assertEqual(result_missing_head["missed_head"], 1)
        self.assertEqual(result_missing_head["score"], 0.25)

    def test_deterministic_tie_resolution_score_image(self):
        gt = [
            {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0]},
        ]
        preds = [
            {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0], "confidence": 0.9},
            {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0], "confidence": 0.9},
        ]
        res = score_image(preds, gt)
        self.assertEqual(res["missed_hat"], 0)
        self.assertEqual(res["false_hat"], 1)

        gt_two = [
            {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0]},
            {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0]},
        ]
        pred_single = [
            {"class_id": 0, "box": [0.0, 0.0, 10.0, 10.0], "confidence": 0.9},
        ]
        res_two = score_image(pred_single, gt_two)
        self.assertEqual(res_two["missed_hat"], 1)
        self.assertEqual(res_two["false_hat"], 0)

        gt_head = [
            {"class_id": 1, "box": [0.0, 0.0, 10.0, 10.0]},
        ]
        res_conflict_tie = score_image(preds, gt_head)
        self.assertEqual(res_conflict_tie["conflicts"], 1)
        self.assertEqual(res_conflict_tie["false_hat"], 2)

    def test_nan_bool_zero_area_invalid_values_score_image(self):
        valid_box = [0.0, 0.0, 10.0, 10.0]

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": [float("nan"), 0.0, 10.0, 10.0], "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": [0.0, 0.0, float("inf"), 10.0], "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": [True, 0.0, 10.0, 10.0], "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": [10.0, 0.0, 10.0, 10.0], "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": [0.0, 10.0, 10.0, 10.0], "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": [20.0, 0.0, 10.0, 10.0], "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": [0.0, 20.0, 10.0, 10.0], "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": True, "box": valid_box, "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 2, "box": valid_box, "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": -1, "box": valid_box, "confidence": 0.9}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": valid_box, "confidence": True}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": valid_box, "confidence": float("nan")}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": valid_box, "confidence": -0.01}], [])

        with self.assertRaises(ValueError):
            score_image([{"class_id": 0, "box": valid_box, "confidence": 1.01}], [])

        with self.assertRaises(ValueError):
            score_image([], [{"class_id": 0, "box": [float("nan"), 0.0, 10.0, 10.0]}])

        with self.assertRaises(ValueError):
            score_image([], [{"class_id": True, "box": valid_box}])

        with self.assertRaises(ValueError):
            score_image([], [], iou_threshold=-0.1)

        with self.assertRaises(ValueError):
            score_image([], [], iou_threshold=1.1)

        with self.assertRaises(ValueError):
            score_image([], [], iou_threshold=True)

        with self.assertRaises(ValueError):
            score_image([], [], iou_threshold=float("nan"))


class TestSelectHardExamples(unittest.TestCase):
    def _create_record(self, rec_id, group, score, conflicts=0, missed_hat=0, missed_head=0, false_hat=0, split="train"):
        return {
            "id": rec_id,
            "group": group,
            "split": split,
            "conflicts": conflicts,
            "missed_hat": missed_hat,
            "missed_head": missed_head,
            "false_hat": false_hat,
            "score": score,
        }

    def test_group_cap_across_priority_and_fill(self):
        records = [
            self._create_record("r1", "grp_a", score=10.0, conflicts=1),
            self._create_record("r2", "grp_a", score=9.0, conflicts=1),
            self._create_record("r3", "grp_a", score=8.0, conflicts=1),
            self._create_record("r4", "grp_a", score=7.0, conflicts=0),
            self._create_record("r5", "grp_b", score=6.0, conflicts=0),
            self._create_record("r6", "grp_b", score=5.0, conflicts=0),
            self._create_record("r7", "grp_b", score=4.0, conflicts=0),
        ]
        selected = select_hard_examples(records, limit=5, max_per_group=2)
        grp_a_selected = [r for r in selected if r["group"] == "grp_a"]
        grp_b_selected = [r for r in selected if r["group"] == "grp_b"]

        self.assertEqual(len(grp_a_selected), 2)
        self.assertEqual(len(grp_b_selected), 2)
        self.assertEqual(len(selected), 4)

    def test_split_leakage_rejection(self):
        bad_splits = ["val", "test", "TRAIN", "", "train_extra"]
        for s in bad_splits:
            rec = [self._create_record("r1", "grp_1", score=1.0, split=s)]
            with self.assertRaises(ValueError):
                select_hard_examples(rec)

    def test_duplicate_ids(self):
        records = [
            self._create_record("dup_id", "grp_1", score=5.0),
            self._create_record("dup_id", "grp_2", score=4.0),
        ]
        with self.assertRaises(ValueError):
            select_hard_examples(records)

    def test_deterministic_tie_resolution(self):
        records = [
            self._create_record("id_c", "grp_1", score=5.0),
            self._create_record("id_a", "grp_1", score=5.0),
            self._create_record("id_b", "grp_1", score=5.0),
        ]
        selected = select_hard_examples(records, limit=2, max_per_group=5)
        self.assertEqual([r["id"] for r in selected], ["id_a", "id_b"])

    def test_nan_bool_zero_area_invalid_values_select(self):
        with self.assertRaises(ValueError):
            select_hard_examples([], limit=0)

        with self.assertRaises(ValueError):
            select_hard_examples([], limit=-1)

        with self.assertRaises(ValueError):
            select_hard_examples([], limit=True)

        with self.assertRaises(ValueError):
            select_hard_examples([], max_per_group=0)

        with self.assertRaises(ValueError):
            select_hard_examples([], max_per_group=-5)

        with self.assertRaises(ValueError):
            select_hard_examples([], max_per_group=True)

        with self.assertRaises(ValueError):
            rec = [self._create_record("r1", "", score=1.0)]
            select_hard_examples(rec)

        with self.assertRaises(ValueError):
            rec = [self._create_record("", "grp_1", score=1.0)]
            select_hard_examples(rec)

        with self.assertRaises(ValueError):
            rec = [self._create_record("r1", "grp_1", score=float("nan"))]
            select_hard_examples(rec)

        with self.assertRaises(ValueError):
            rec = [self._create_record("r1", "grp_1", score=-1.0)]
            select_hard_examples(rec)

        with self.assertRaises(ValueError):
            rec = [self._create_record("r1", "grp_1", score=True)]
            select_hard_examples(rec)

        with self.assertRaises(ValueError):
            rec = [self._create_record("r1", "grp_1", score=1.0, conflicts=True)]
            select_hard_examples(rec)

        with self.assertRaises(ValueError):
            rec = [self._create_record("r1", "grp_1", score=1.0, conflicts=-1)]
            select_hard_examples(rec)

    def test_zero_score_records_not_selected_and_shortfall_allowed(self):
        records = [
            self._create_record("r1", "grp_1", score=2.0),
            self._create_record("r2", "grp_2", score=0.0),
            self._create_record("r3", "grp_3", score=0.0),
        ]
        selected = select_hard_examples(records, limit=5, max_per_group=5)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["id"], "r1")

    def test_priority_cap_enforcement(self):
        records = [
            self._create_record("high_no_conflict", "g1", score=30.0, conflicts=0),
            self._create_record("p1", "g2", score=20.0, conflicts=1),
            self._create_record("p2", "g3", score=19.0, conflicts=1),
            self._create_record("p3", "g4", score=18.0, conflicts=1),
            self._create_record("low", "g5", score=5.0, conflicts=0),
        ]
        # limit = 3, priority cap = ceil(0.6 * 3) = 2
        # Pass 1 prioritizes conflicts>0: selects p1, p2
        # Pass 2 fills remaining 1 slot from highest score>0: selects high_no_conflict
        selected = select_hard_examples(records, limit=3, max_per_group=5)
        self.assertEqual(len(selected), 3)
        self.assertEqual([r["id"] for r in selected], ["p1", "p2", "high_no_conflict"])


if __name__ == "__main__":
    unittest.main()
