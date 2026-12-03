"""Standard-library unit tests for reviewed hard sampling plan and runner validation.

Runs without torch or GPU using tiny synthetic manifests and plans.
Validates path counters, heldout split boundaries, and fail-closed checks.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.reviewed_hard_sampling import build_reviewed_plan, sha256_file


HASH_V8 = "1111111111111111111111111111111111111111111111111111111111111111"
HASH_11 = "2222222222222222222222222222222222222222222222222222222222222222"
EXPECTED_HASHES = {"yolov8": HASH_V8, "yolo11": HASH_11}


def _create_synthetic_dataset(root: Path) -> tuple[dict, dict]:
    """Create a tiny dataset on disk with train, val, test splits and valid manifest."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "images/train").mkdir(parents=True, exist_ok=True)
    (root / "images/val").mkdir(parents=True, exist_ok=True)
    (root / "images/test").mkdir(parents=True, exist_ok=True)

    rows = []
    # 4 train images
    for tid in ("t1", "t2", "t3", "t4"):
        img_rel = f"images/train/img_{tid}.jpg"
        img_path = root / img_rel
        img_path.write_bytes(f"train-{tid}".encode("utf-8"))
        rows.append({"id": tid, "split": "train", "image": img_rel})

    # 2 val images (holdout)
    for vid in ("v1", "v2"):
        img_rel = f"images/val/img_{vid}.jpg"
        img_path = root / img_rel
        img_path.write_bytes(f"val-{vid}".encode("utf-8"))
        rows.append({"id": vid, "split": "val", "image": img_rel})

    # 2 test images (holdout)
    for sid in ("s1", "s2"):
        img_rel = f"images/test/img_{sid}.jpg"
        img_path = root / img_rel
        img_path.write_bytes(f"test-{sid}".encode("utf-8"))
        rows.append({"id": sid, "split": "test", "image": img_rel})

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)

    base_train_paths = [
        str((root / f"images/train/img_{tid}.jpg").resolve())
        for tid in ("t1", "t2", "t3", "t4")
    ]
    base_plan = {
        "datasetManifestSha256": manifest_sha,
        "baseTrainPaths": base_train_paths,
    }

    valid_review = {
        "schemaVersion": 1,
        "datasetManifestSha256": manifest_sha,
        "sourceWeightsSha256": copy.deepcopy(EXPECTED_HASHES),
        "reviewedIds": ["t2", "t3"],
        "approvedIds": ["t2"],
        "excludeIds": ["t3"],
        "extraRepeats": 2,
        "decisions": [
            {"id": "t2", "approvedForTraining": True, "reason": "Verified false negative"},
            {"id": "t3", "approvedForTraining": False, "reason": "Ambiguous annotation"},
        ],
    }

    return base_plan, valid_review


class TestReviewedHardSampling(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._temp_dir.name)
        self.dataset_dir = self.tmp_path / "dataset"
        self.base_plan, self.review_data = _create_synthetic_dataset(self.dataset_dir)
        self.review_path = self.tmp_path / "review.json"
        self.review_path.write_text(json.dumps(self.review_data), encoding="utf-8")

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def test_exact_repeats_original_train_kept_and_heldout_boundary(self) -> None:
        plan = build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        self.assertEqual(plan["reviewSha256"], sha256_file(self.review_path))
        self.assertEqual(plan["datasetManifestSha256"], self.base_plan["datasetManifestSha256"])
        self.assertEqual(plan["approvedIds"], ["t2"])
        self.assertEqual(plan["repeatedImages"], 1)
        self.assertEqual(plan["extraRepeats"], 2)
        self.assertEqual(plan["effectiveTrainRows"], 6)

        # Verify all base paths are unchanged at the start
        self.assertEqual(plan["trainPaths"][:4], self.base_plan["baseTrainPaths"])

        # Verify concrete path counters
        counts = Counter(plan["trainPaths"])
        t1_p = str((self.dataset_dir / "images/train/img_t1.jpg").resolve())
        t2_p = str((self.dataset_dir / "images/train/img_t2.jpg").resolve())
        t3_p = str((self.dataset_dir / "images/train/img_t3.jpg").resolve())
        t4_p = str((self.dataset_dir / "images/train/img_t4.jpg").resolve())
        v1_p = str((self.dataset_dir / "images/val/img_v1.jpg").resolve())
        s1_p = str((self.dataset_dir / "images/test/img_s1.jpg").resolve())

        self.assertEqual(counts[t1_p], 1)  # unreviewed candidate kept once
        self.assertEqual(counts[t2_p], 3)  # approved candidate repeated exactly extraRepeats (1 + 2 = 3)
        self.assertEqual(counts[t3_p], 1)  # excluded candidate kept once, NOT repeated
        self.assertEqual(counts[t4_p], 1)  # unreviewed candidate kept once
        self.assertEqual(counts[v1_p], 0)  # val holdout strictly absent
        self.assertEqual(counts[s1_p], 0)  # test holdout strictly absent

    def test_deterministic_manifest_order_with_multiple_approved(self) -> None:
        # Approve t4 and t1 (in review order t4 then t1; manifest order is t1 then t4)
        self.review_data["reviewedIds"] = ["t1", "t4"]
        self.review_data["approvedIds"] = ["t4", "t1"]
        self.review_data["excludeIds"] = []
        self.review_data["extraRepeats"] = 2
        self.review_data["decisions"] = [
            {"id": "t4", "approvedForTraining": True, "reason": "Clear hat miss"},
            {"id": "t1", "approvedForTraining": True, "reason": "Difficult person head"},
        ]
        self.review_path.write_text(json.dumps(self.review_data), encoding="utf-8")

        plan = build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Manifest order for train is t1, t2, t3, t4. Approved rows order is [t1, t4].
        self.assertEqual(plan["approvedIds"], ["t1", "t4"])
        self.assertEqual(plan["repeatedImages"], 2)
        self.assertEqual(plan["extraRepeats"], 2)
        self.assertEqual(plan["effectiveTrainRows"], 4 + 2 * 2)

        t1_p = str((self.dataset_dir / "images/train/img_t1.jpg").resolve())
        t4_p = str((self.dataset_dir / "images/train/img_t4.jpg").resolve())
        # Appended paths must follow deterministic manifest order [t1, t4] repeated 2 times
        self.assertEqual(plan["trainPaths"][4:], [t1_p, t4_p, t1_p, t4_p])

    def test_idempotence_and_no_mutation(self) -> None:
        base_plan_snapshot = copy.deepcopy(self.base_plan)
        review_bytes_snapshot = self.review_path.read_bytes()

        res1 = build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)
        res2 = build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        self.assertEqual(res1, res2)
        self.assertEqual(self.base_plan, base_plan_snapshot)
        self.assertEqual(self.review_path.read_bytes(), review_bytes_snapshot)

    def test_unseen_candidates_never_repeated(self) -> None:
        # Only t2 reviewed and approved. t1, t3, t4 unreviewed.
        self.review_data["reviewedIds"] = ["t2"]
        self.review_data["approvedIds"] = ["t2"]
        self.review_data["excludeIds"] = []
        self.review_data["extraRepeats"] = 3
        self.review_data["decisions"] = [
            {"id": "t2", "approvedForTraining": True, "reason": "Approved hard"},
        ]
        self.review_path.write_text(json.dumps(self.review_data), encoding="utf-8")

        plan = build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        counts = Counter(plan["trainPaths"])
        for tid in ("t1", "t3", "t4"):
            p = str((self.dataset_dir / f"images/train/img_{tid}.jpg").resolve())
            self.assertEqual(counts[p], 1, f"Unseen candidate {tid} was repeated")

    def test_wrong_or_stale_hashes_fail_closed(self) -> None:
        # 1. Stale review datasetManifestSha256
        stale_review = copy.deepcopy(self.review_data)
        stale_review["datasetManifestSha256"] = "0" * 64
        self.review_path.write_text(json.dumps(stale_review), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "datasetManifestSha256 does not match base plan"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # 2. Stale review sourceWeightsSha256 for yolov8
        stale_weights_review = copy.deepcopy(self.review_data)
        stale_weights_review["sourceWeightsSha256"]["yolov8"] = "0" * 64
        self.review_path.write_text(json.dumps(stale_weights_review), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sourceWeightsSha256 does not match"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # 3. Missing model in expected_source_hashes
        self.review_path.write_text(json.dumps(self.review_data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "expected_source_hashes must have keys"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, {"yolov8": HASH_V8})

    def test_foreign_and_holdout_candidate_ids_fail_closed(self) -> None:
        # Val holdout ID in approved
        rev_val = copy.deepcopy(self.review_data)
        rev_val["reviewedIds"] = ["v1"]
        rev_val["approvedIds"] = ["v1"]
        rev_val["excludeIds"] = []
        rev_val["decisions"] = [{"id": "v1", "approvedForTraining": True, "reason": "Accidental val"}]
        self.review_path.write_text(json.dumps(rev_val), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"Holdout image v1 cannot be reviewed"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Test holdout ID in exclude
        rev_test = copy.deepcopy(self.review_data)
        rev_test["reviewedIds"] = ["t2", "s1"]
        rev_test["approvedIds"] = ["t2"]
        rev_test["excludeIds"] = ["s1"]
        rev_test["decisions"] = [
            {"id": "t2", "approvedForTraining": True, "reason": "Ok"},
            {"id": "s1", "approvedForTraining": False, "reason": "Test image"},
        ]
        self.review_path.write_text(json.dumps(rev_test), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"Holdout image s1 cannot be reviewed"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Unknown foreign ID
        rev_foreign = copy.deepcopy(self.review_data)
        rev_foreign["reviewedIds"] = ["t2", "foreign_999"]
        rev_foreign["approvedIds"] = ["t2"]
        rev_foreign["excludeIds"] = ["foreign_999"]
        rev_foreign["decisions"] = [
            {"id": "t2", "approvedForTraining": True, "reason": "Ok"},
            {"id": "foreign_999", "approvedForTraining": False, "reason": "Foreign"},
        ]
        self.review_path.write_text(json.dumps(rev_foreign), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown to dataset manifest"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

    def test_malformed_review_arrays_and_duplicate_ids_fail_closed(self) -> None:
        # Duplicate in reviewedIds
        bad_rev = copy.deepcopy(self.review_data)
        bad_rev["reviewedIds"] = ["t2", "t2"]
        self.review_path.write_text(json.dumps(bad_rev), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate IDs found in reviewedIds"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Overlap between approvedIds and excludeIds
        bad_rev = copy.deepcopy(self.review_data)
        bad_rev["approvedIds"] = ["t2"]
        bad_rev["excludeIds"] = ["t2"]
        bad_rev["decisions"] = [{"id": "t2", "approvedForTraining": True, "reason": "Confused"}]
        self.review_path.write_text(json.dumps(bad_rev), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "approvedIds and excludeIds must be disjoint"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Union does not partition reviewedIds
        bad_rev = copy.deepcopy(self.review_data)
        bad_rev["reviewedIds"] = ["t2", "t3", "t4"]
        bad_rev["approvedIds"] = ["t2"]
        bad_rev["excludeIds"] = ["t3"]
        bad_rev["decisions"] = [
            {"id": "t2", "approvedForTraining": True, "reason": "Ok"},
            {"id": "t3", "approvedForTraining": False, "reason": "Ok"},
        ]
        self.review_path.write_text(json.dumps(bad_rev), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "partition reviewedIds exactly"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

    def test_contradictory_decisions_fail_closed(self) -> None:
        # Decision boolean contradicts partition (approvedForTraining=False for approvedId)
        bad_dec = copy.deepcopy(self.review_data)
        bad_dec["decisions"][0]["approvedForTraining"] = False
        self.review_path.write_text(json.dumps(bad_dec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Decision for t2 is False but ID is not in excludeIds"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Non-boolean approvedForTraining (int 1 instead of bool)
        bad_dec = copy.deepcopy(self.review_data)
        bad_dec["decisions"][0]["approvedForTraining"] = 1
        self.review_path.write_text(json.dumps(bad_dec), encoding="utf-8")
        with self.assertRaisesRegex(TypeError, "must be strict bool"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Empty reason
        bad_dec = copy.deepcopy(self.review_data)
        bad_dec["decisions"][0]["reason"] = "   "
        self.review_path.write_text(json.dumps(bad_dec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"reason.*non-empty string"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Duplicate decision
        bad_dec = copy.deepcopy(self.review_data)
        bad_dec["decisions"].append(bad_dec["decisions"][0])
        self.review_path.write_text(json.dumps(bad_dec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate decision for ID"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

    def test_invalid_repeats_fail_closed(self) -> None:
        for invalid in (0, 4, -1, True, "2"):
            bad_rep = copy.deepcopy(self.review_data)
            bad_rep["extraRepeats"] = invalid
            self.review_path.write_text(json.dumps(bad_rep), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "extraRepeats must be an integer between 1 and 3"):
                build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

    def test_missing_approval_fail_closed(self) -> None:
        # Exclude all candidates
        self.review_data["approvedIds"] = []
        self.review_data["excludeIds"] = ["t2", "t3"]
        self.review_data["decisions"] = [
            {"id": "t2", "approvedForTraining": False, "reason": "Exclude 1"},
            {"id": "t3", "approvedForTraining": False, "reason": "Exclude 2"},
        ]
        self.review_path.write_text(json.dumps(self.review_data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "At least 1 candidate must be approved in approvedIds"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

    def test_changed_manifest_fail_closed(self) -> None:
        # Tamper with manifest file on disk
        manifest_path = self.dataset_dir / "manifest.json"
        manifest_path.write_text(manifest_path.read_text(encoding="utf-8") + " ", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Dataset manifest SHA on disk does not match base plan"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

    def test_bad_paths_and_holdout_boundary_fail_closed(self) -> None:
        # 1. Base plan contains a val path
        bad_plan = copy.deepcopy(self.base_plan)
        val_path = str((self.dataset_dir / "images/val/img_v1.jpg").resolve())
        bad_plan["baseTrainPaths"] = [val_path, bad_plan["baseTrainPaths"][1], bad_plan["baseTrainPaths"][2], bad_plan["baseTrainPaths"][3]]
        with self.assertRaisesRegex(ValueError, "Holdout path found in baseTrainPaths|outside images/train"):
            build_reviewed_plan(self.review_path, self.dataset_dir, bad_plan, EXPECTED_HASHES)

        # 2. Base plan contains a crop
        crop_path = self.dataset_dir / "images/train/img_t1_crop.jpg"
        crop_path.write_bytes(b"crop")
        bad_plan_crop = copy.deepcopy(self.base_plan)
        bad_plan_crop["baseTrainPaths"][0] = str(crop_path.resolve())
        with self.assertRaisesRegex(ValueError, "Crop image detected in baseTrainPaths"):
            build_reviewed_plan(self.review_path, self.dataset_dir, bad_plan_crop, EXPECTED_HASHES)

        # 3. Base plan is a subset (missing 1 image)
        bad_plan_subset = copy.deepcopy(self.base_plan)
        bad_plan_subset["baseTrainPaths"] = bad_plan_subset["baseTrainPaths"][:3]
        with self.assertRaisesRegex(ValueError, "does not match train split count"):
            build_reviewed_plan(self.review_path, self.dataset_dir, bad_plan_subset, EXPECTED_HASHES)

        # 4. Base plan contains duplicate
        bad_plan_dup = copy.deepcopy(self.base_plan)
        bad_plan_dup["baseTrainPaths"][3] = bad_plan_dup["baseTrainPaths"][0]
        with self.assertRaisesRegex(ValueError, "baseTrainPaths contains duplicates"):
            build_reviewed_plan(self.review_path, self.dataset_dir, bad_plan_dup, EXPECTED_HASHES)

    def test_strict_schema_types(self) -> None:
        # schemaVersion is 2
        bad_schema = copy.deepcopy(self.review_data)
        bad_schema["schemaVersion"] = 2
        self.review_path.write_text(json.dumps(bad_schema), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "schemaVersion must be integer 1"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # schemaVersion is True (bool not int)
        bad_schema["schemaVersion"] = True
        self.review_path.write_text(json.dumps(bad_schema), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "schemaVersion must be integer 1"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

        # Unexpected extra key
        bad_schema = copy.deepcopy(self.review_data)
        bad_schema["extraKey"] = "malicious"
        self.review_path.write_text(json.dumps(bad_schema), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Review schema keys mismatch"):
            build_reviewed_plan(self.review_path, self.dataset_dir, self.base_plan, EXPECTED_HASHES)

    def test_runner_argument_validation(self) -> None:
        """Validate that train_balanced_v11 argument parser enforces mutually exclusive sampling."""
        from scripts.train_balanced_v11 import parse_args

        # 1. Valid reviewed-hard with uniform sampling
        args = parse_args(["--name", "test_run", "--sampling", "uniform", "--reviewed-hard", "review.json"])
        self.assertEqual(args.sampling, "uniform")
        self.assertEqual(args.reviewed_hard, Path("review.json"))
        self.assertIsNone(args.context_crops)

        # 2. Preserved defaults
        default_args = parse_args(["--name", "default_run"])
        self.assertEqual(default_args.sampling, "balanced")
        self.assertIsNone(default_args.reviewed_hard)
        self.assertIsNone(default_args.context_crops)

        # 3. Reviewed-hard with balanced sampling rejected
        with self.assertRaises(SystemExit):
            parse_args(["--name", "test_run", "--sampling", "balanced", "--reviewed-hard", "review.json"])

        # 4. Reviewed-hard combined with context-crops rejected
        with self.assertRaises(SystemExit):
            parse_args([
                "--name", "test_run",
                "--sampling", "uniform",
                "--reviewed-hard", "review.json",
                "--context-crops", "crops_dir",
            ])


if __name__ == "__main__":
    unittest.main()
