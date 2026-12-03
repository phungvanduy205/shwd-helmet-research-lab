import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import evaluate_p2_frozen_candidate as evaluation


class CandidateGateTests(unittest.TestCase):
    def row(self, name, correct, missed, hits=0, no_hat=None):
        return {"case": name, "contractPassed": True, "knownNoHatPassed": no_hat,
                "score": {"correctlyClassifiedReviewedObjects": correct,
                          "notCorrectlyClassifiedIds": missed,
                          "negativeRegionHits": [object()] * hits}}

    def test_aggregate_gain_cannot_hide_distant_regression(self):
        baseline = [self.row("distant-workers", 3, ["a"]), self.row("other", 4, ["b", "c"])]
        candidate = [self.row("distant-workers", 2, ["a", "d"]), self.row("other", 7, [])]
        result = evaluation.hard_gate(baseline, candidate)
        self.assertFalse(result["passed"])
        self.assertIn("distant_gain_below_three", result["reasons"])

    def test_old_correct_head_losses_and_negative_hits_are_blockers(self):
        baseline = [self.row("distant-workers", 3, ["a", "b", "c"]), self.row("old", 2, [])]
        candidate = [self.row("distant-workers", 6, []), self.row("old", 2, ["old-correct"], 1)]
        result = evaluation.hard_gate(baseline, candidate)
        self.assertFalse(result["passed"])
        self.assertIn("previous_correct_head_lost", result["reasons"])
        self.assertIn("negative_region_hits_increased", result["reasons"])

    def test_missing_case_is_unknown_not_a_pass(self):
        result = evaluation.hard_gate([self.row("distant-workers", 3, [])], [])
        self.assertFalse(result["passed"])

    def test_clear_gain_with_no_regressions_can_proceed_not_activate(self):
        baseline = [self.row("distant-workers", 3, ["a", "b", "c"])]
        candidate = [self.row("distant-workers", 6, [])]
        result = evaluation.hard_gate(baseline, candidate)
        self.assertTrue(result["passed"])
        self.assertFalse(result["activationApproved"])

    def test_duplicate_case_cannot_be_silently_overwritten(self):
        baseline = [self.row("distant-workers", 3, [])]
        candidate = [self.row("distant-workers", 6, []), self.row("distant-workers", 7, [])]
        self.assertFalse(evaluation.hard_gate(baseline, candidate)["passed"])

    def test_failed_baseline_contract_invalidates_comparison(self):
        before = self.row("distant-workers", 3, [])
        before["contractPassed"] = False
        self.assertFalse(evaluation.hard_gate([before], [self.row("distant-workers", 6, [])])["passed"])


class CompletedCheckpointTests(unittest.TestCase):
    def test_only_completed_hash_bound_best_checkpoint_is_accepted(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "weights").mkdir()
            best = run / "weights/best.pt"
            best.write_bytes(b"fixture-checkpoint")
            metadata = {"status": "completed", "completed": True, "testEvaluated": False,
                        "architecture": "yolov8-p2", "weights": str(best),
                        "weightsSha256": evaluation.sha(best)}
            path = run / "metadata.json"
            for bad in ({"status": "training"}, {"completed": False},
                        {"weightsSha256": "wrong"}, {"testEvaluated": True},
                        {"architecture": "yolo11"}, {"weights": str(run / "other.pt")}):
                path.write_text(json.dumps({**metadata, **bad}), encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    evaluation.completed_checkpoint(best)
            path.write_text(json.dumps(metadata), encoding="utf-8")
            self.assertEqual(evaluation.completed_checkpoint(best), metadata)

    def test_missing_completion_metadata_is_rejected(self):
        with TemporaryDirectory() as tmp:
            best = Path(tmp) / "weights/best.pt"
            with self.assertRaises(ValueError):
                evaluation.completed_checkpoint(best)


class TargetStatusTests(unittest.TestCase):
    def test_each_class_must_meet_declared_target(self):
        metrics = {"per_class": {"hat": {"precision": .94, "recall": .9},
                                  "person": {"precision": .91, "recall": .95}}}
        result = evaluation.target_status(metrics)
        self.assertFalse(result["allClassesMet"])
        self.assertTrue(result["perClass"]["hat"]["met"])
        self.assertFalse(result["perClass"]["person"]["met"])
        self.assertFalse(result["activationApproved"])

    def test_unknown_metric_stays_unknown(self):
        result = evaluation.target_status({"per_class": {"hat": {"precision": None, "recall": .9}}})
        self.assertIsNone(result["allClassesMet"])
        self.assertIsNone(result["perClass"]["hat"]["met"])
        self.assertIsNone(result["perClass"]["person"]["met"])

    def test_raw_target_pass_is_not_activation(self):
        result = evaluation.target_status({"per_class": {
            name: {"precision": .92, "recall": .89} for name in ("hat", "person")}})
        self.assertTrue(result["allClassesMet"])
        self.assertFalse(result["activationApproved"])


if __name__ == "__main__":
    unittest.main()
