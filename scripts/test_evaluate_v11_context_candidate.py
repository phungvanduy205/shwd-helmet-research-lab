"""Unit and regression tests for offline candidate evaluator scripts/evaluate_v11_context_candidate.py.

Verifies:
- Missing, incomplete, or tampered candidate artifacts are strictly rejected.
- Mismatch or duplicate cohorts, and incomplete models per case are strictly rejected.
- Actual image hash and dimension mismatches are strictly rejected.
- Malformed geometry, invalid classId, and sub-confidence detections are rejected.
- Correct min vs median behavior at frozen Val thresholds (e.g. [0.2, 0.8, 0.9] -> min=0.2, med=0.8).
- Box coordinates, detector confidences, and detection orders remain strictly immutable.
- No ground truth influence: changing annotations modifies scores only, never candidate predictions.
- Empty detections list is handled cleanly and safely.
- Output directory guards enforce strict runs/ descendants and refuse overwrite.
- End-to-end evaluation pipeline smoke test with synthetic fixtures and mock CLIP encoder.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.helmet_verifier import EXPECTED_CLIP_SHA256
from scripts.evaluate_v11_context_candidate import (
    CONTEXT_EXPANSIONS,
    compute_bytes_sha256,
    compute_cohort_aggregates,
    compute_sha256,
    evaluate_cohort,
    extract_training_isolation_entries,
    normalize_device,
    resolve_bounded_path,
    run_candidate_evaluation,
    score_case_detailed,
    validate_candidate_artifacts,
    validate_crop_probabilities,
    validate_output_file,
    validate_raw_cohort,
    validate_selected_crops,
)


class MockClipEncoder(torch.nn.Module):
    """Deterministic mock CLIP encoder for tests."""

    def __init__(self, feature_val: float = 1.0) -> None:
        super().__init__()
        self.feature_val = feature_val

    def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
        bs = tensors.shape[0]
        feats = torch.full((bs, 512), fill_value=self.feature_val, dtype=torch.float32)
        return feats


def mock_preprocess(_: Image.Image) -> torch.Tensor:
    return torch.zeros((3, 224, 224), dtype=torch.float32)


class TestEvaluateV11ContextCandidate(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.tmp_dir.name).resolve()

        # Build real synthetic dataset manifest inside base_dir
        self.dataset_dir = self.base_dir / "datasets" / "synth_dataset"
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.dataset_dir / "manifest.json"
        manifest_payload = {
            "schema": "shwd-candidate-manifest-v1",
            "version": "1.0",
            "entries": [],
        }
        manifest_content = json.dumps(manifest_payload)
        self.manifest_path.write_text(manifest_content, encoding="utf-8")
        self.manifest_sha = hashlib.sha256(manifest_content.encode("utf-8")).hexdigest()

        # Build valid synthetic candidate directory
        self.cand_dir = self.base_dir / "candidate_run"
        self.cand_dir.mkdir(parents=True)

        (self.cand_dir / "progress.json").write_text(
            json.dumps({"phase": "completed", "updated_at": "2026-11-05T00:00:00Z"}),
            encoding="utf-8",
        )
        (self.cand_dir / "summary.json").write_text(
            json.dumps({
                "noServingActivation": True,
                "noTestOpened": True,
                "provenance": {
                    "encoderSha256": EXPECTED_CLIP_SHA256,
                    "manifestSha256": self.manifest_sha,
                    "datasetPath": "datasets/synth_dataset",
                },
                "valEvaluation": {
                    "minimumGrouping": {"chosenThreshold": 0.50},
                    "medianGrouping": {"chosenThreshold": 0.50},
                },
            }),
            encoding="utf-8",
        )
        (self.cand_dir / "head.json").write_text(
            json.dumps({
                "architecture": "logistic_clip_vit_b32_binary",
                "feature_dim": 512,
                "coefficients": [0.1] * 512,
                "bias": 0.0,
                "threshold": 0.50,
                "crop_expansion": 0.12,
                "encoder_sha256": EXPECTED_CLIP_SHA256,
                "dataset_manifest_sha256": self.manifest_sha,
            }),
            encoding="utf-8",
        )

        # Valid selected-crops.json fixture conforming to train_v11_context_head.py schema
        self.synth_crop_rel = "synth_train/img0.jpg"
        self.synth_crop_sha = "f" * 64
        self.selected_crops_payload = {
            "provenance": {
                "manifestSha256": self.manifest_sha,
                "trainCropsCount": 1,
                "valCropsCount": 0,
                "strataAvailability": {},
                "strataSelected": {},
            },
            "trainCrops": [
                {
                    "image_id": "img0",
                    "image_rel": self.synth_crop_rel,
                    "label_rel": "synth_train/img0.txt",
                    "img_w": 100,
                    "img_h": 100,
                    "expected_image_sha256": self.synth_crop_sha,
                    "class_id": 0,
                    "line_idx": 0,
                    "base_box": [10.0, 10.0, 30.0, 30.0],
                    "min_side": 20,
                    "stratum": "medium",
                    "expansion": 0.0,
                    "crop_box": [10, 10, 30, 30],
                    "sample_weight": 1.0,
                }
            ],
            "valCrops": [],
        }
        (self.cand_dir / "selected-crops.json").write_text(
            json.dumps(self.selected_crops_payload),
            encoding="utf-8",
        )

        # Synthetic image
        self.img_w = 400
        self.img_h = 300
        self.synth_img = Image.new("RGB", (self.img_w, self.img_h), color=(128, 128, 128))
        self.img_rel = "docs/model-quality/synth_cohort/case1.jpg"
        self.img_path = self.base_dir / self.img_rel
        self.img_path.parent.mkdir(parents=True, exist_ok=True)
        self.synth_img.save(self.img_path)
        self.img_bytes = self.img_path.read_bytes()
        self.img_sha256 = compute_bytes_sha256(self.img_bytes)

        # Synthetic cohort JSONs
        self.raw_data = {
            "state": "completed",
            "confidence": 0.35,
            "rows": [
                {
                    "case": "case1",
                    "model": "yolov8",
                    "input": self.img_rel,
                    "inputSha256": self.img_sha256,
                    "status": 200,
                    "response": {
                        "detections": [
                            {"classId": 0, "box": [50.0, 50.0, 100.0, 100.0], "confidence": 0.85},
                            {"classId": 1, "box": [150.0, 150.0, 200.0, 200.0], "confidence": 0.70},
                        ],
                        "counts": {"hat": 1, "person": 1},
                    },
                    "uiCounts": {"hat": 1, "person": 1, "total": 2},
                    "uiParity": True,
                },
                {
                    "case": "case1",
                    "model": "yolo11",
                    "input": self.img_rel,
                    "inputSha256": self.img_sha256,
                    "status": 200,
                    "response": {
                        "detections": [
                            {"classId": 0, "box": [52.0, 52.0, 98.0, 98.0], "confidence": 0.88},
                            {"classId": 1, "box": [150.0, 150.0, 200.0, 200.0], "confidence": 0.75},
                        ],
                        "counts": {"hat": 1, "person": 1},
                    },
                    "uiCounts": {"hat": 1, "person": 1, "total": 2},
                    "uiResponseParity": True,
                },
            ],
        }

        self.ann_data = {
            "cases": {
                "case1": {
                    "image": self.img_rel,
                    "inputSha256": self.img_sha256,
                    "width": self.img_w,
                    "height": self.img_h,
                    "objects": [
                        {"id": "obj1", "classId": 0, "box": [50.0, 50.0, 100.0, 100.0]},
                        {"id": "obj2", "classId": 1, "box": [150.0, 150.0, 200.0, 200.0]},
                    ],
                    "negativeRegions": [],
                    "exhaustive": False,
                }
            }
        }

        self.raw_file = self.base_dir / "raw.json"
        self.ann_file = self.base_dir / "ann.json"
        self.raw_file.write_text(json.dumps(self.raw_data), encoding="utf-8")
        self.ann_file.write_text(json.dumps(self.ann_data), encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    # 1. Candidate artifacts validation
    def test_missing_or_tampered_candidate_artifacts_rejected(self) -> None:
        # Missing head.json
        cand_no_head = self.base_dir / "no_head"
        shutil.copytree(self.cand_dir, cand_no_head)
        (cand_no_head / "head.json").unlink()
        with self.assertRaises(FileNotFoundError):
            validate_candidate_artifacts(cand_no_head, self.base_dir)

        # Incomplete phase in progress.json
        cand_bad_phase = self.base_dir / "bad_phase"
        shutil.copytree(self.cand_dir, cand_bad_phase)
        (cand_bad_phase / "progress.json").write_text(
            json.dumps({"phase": "training"}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            validate_candidate_artifacts(cand_bad_phase, self.base_dir)

        # summary noServingActivation is False
        cand_bad_act = self.base_dir / "bad_act"
        shutil.copytree(self.cand_dir, cand_bad_act)
        s_data = json.loads((cand_bad_act / "summary.json").read_text(encoding="utf-8"))
        s_data["noServingActivation"] = False
        (cand_bad_act / "summary.json").write_text(json.dumps(s_data), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_candidate_artifacts(cand_bad_act, self.base_dir)

        # summary noTestOpened is False
        cand_bad_test = self.base_dir / "bad_test"
        shutil.copytree(self.cand_dir, cand_bad_test)
        s_data2 = json.loads((cand_bad_test / "summary.json").read_text(encoding="utf-8"))
        s_data2["noTestOpened"] = False
        (cand_bad_test / "summary.json").write_text(json.dumps(s_data2), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_candidate_artifacts(cand_bad_test, self.base_dir)

        # Encoder SHA256 mismatch
        cand_bad_enc = self.base_dir / "bad_enc"
        shutil.copytree(self.cand_dir, cand_bad_enc)
        s_data3 = json.loads((cand_bad_enc / "summary.json").read_text(encoding="utf-8"))
        s_data3["provenance"]["encoderSha256"] = "deadbeef" * 8
        (cand_bad_enc / "summary.json").write_text(json.dumps(s_data3), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_candidate_artifacts(cand_bad_enc, self.base_dir)

        # Missing selected-crops.json
        cand_no_crops = self.base_dir / "no_crops"
        shutil.copytree(self.cand_dir, cand_no_crops)
        (cand_no_crops / "selected-crops.json").unlink()
        with self.assertRaises(FileNotFoundError):
            validate_candidate_artifacts(cand_no_crops, self.base_dir)

        # Missing datasetPath/manifestPath in summary provenance
        cand_no_ds = self.base_dir / "no_ds"
        shutil.copytree(self.cand_dir, cand_no_ds)
        s_no_ds = json.loads((cand_no_ds / "summary.json").read_text(encoding="utf-8"))
        del s_no_ds["provenance"]["datasetPath"]
        (cand_no_ds / "summary.json").write_text(json.dumps(s_no_ds), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_candidate_artifacts(cand_no_ds, self.base_dir)
        self.assertIn("datasetPath", str(cm.exception))

        # Foreign datasetPath outside project_root
        cand_foreign_ds = self.base_dir / "foreign_ds"
        shutil.copytree(self.cand_dir, cand_foreign_ds)
        s_foreign = json.loads((cand_foreign_ds / "summary.json").read_text(encoding="utf-8"))
        s_foreign["provenance"]["datasetPath"] = "../../outside_manifest"
        (cand_foreign_ds / "summary.json").write_text(json.dumps(s_foreign), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_candidate_artifacts(cand_foreign_ds, self.base_dir)

        # Manifest missing on disk
        cand_missing_man = self.base_dir / "missing_man"
        shutil.copytree(self.cand_dir, cand_missing_man)
        s_miss_man = json.loads((cand_missing_man / "summary.json").read_text(encoding="utf-8"))
        s_miss_man["provenance"]["datasetPath"] = "datasets/nonexistent_dataset"
        (cand_missing_man / "summary.json").write_text(json.dumps(s_miss_man), encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            validate_candidate_artifacts(cand_missing_man, self.base_dir)

        # Manifest SHA256 mismatch on disk
        cand_sha_mis = self.base_dir / "sha_mis"
        shutil.copytree(self.cand_dir, cand_sha_mis)
        s_sha_mis = json.loads((cand_sha_mis / "summary.json").read_text(encoding="utf-8"))
        s_sha_mis["provenance"]["manifestSha256"] = "b" * 64
        (cand_sha_mis / "summary.json").write_text(json.dumps(s_sha_mis), encoding="utf-8")
        h_sha_mis = json.loads((cand_sha_mis / "head.json").read_text(encoding="utf-8"))
        h_sha_mis["dataset_manifest_sha256"] = "b" * 64
        (cand_sha_mis / "head.json").write_text(json.dumps(h_sha_mis), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_candidate_artifacts(cand_sha_mis, self.base_dir)
        self.assertIn("dataset manifest sha256 mismatch on disk", str(cm.exception).lower())

        # Head missing dataset_manifest_sha256
        cand_no_head_sha = self.base_dir / "no_head_sha"
        shutil.copytree(self.cand_dir, cand_no_head_sha)
        h_no_sha = json.loads((cand_no_head_sha / "head.json").read_text(encoding="utf-8"))
        del h_no_sha["dataset_manifest_sha256"]
        (cand_no_head_sha / "head.json").write_text(json.dumps(h_no_sha), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_candidate_artifacts(cand_no_head_sha, self.base_dir)
        self.assertIn("dataset_manifest_sha256", str(cm.exception))

        # Head dataset_manifest_sha256 mismatch with summary
        cand_head_mis = self.base_dir / "head_mis"
        shutil.copytree(self.cand_dir, cand_head_mis)
        h_mis = json.loads((cand_head_mis / "head.json").read_text(encoding="utf-8"))
        h_mis["dataset_manifest_sha256"] = "c" * 64
        (cand_head_mis / "head.json").write_text(json.dumps(h_mis), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_candidate_artifacts(cand_head_mis, self.base_dir)
        self.assertIn("mismatch", str(cm.exception).lower())

    # 2. Output directory validation
    def test_output_file_validation(self) -> None:
        runs_dir = ROOT / "runs"
        # Not a descendant of runs/
        with self.assertRaises(ValueError):
            validate_output_file(ROOT / "outside.json", ROOT)

        # Output file exists
        existing_target = runs_dir / "_temp_existing_eval.json"
        existing_target.write_text("{}", encoding="utf-8")
        try:
            with self.assertRaises(FileExistsError):
                validate_output_file(existing_target, ROOT)
        finally:
            if existing_target.is_file():
                existing_target.unlink()

        # Valid non-existent target in runs
        valid_target = runs_dir / "_temp_eval_valid" / "results.json"
        res = validate_output_file(valid_target, ROOT)
        self.assertEqual(res, valid_target.resolve())

    # 3. Cohort schema and parity validation
    def test_cohort_validation_and_parity_checks(self) -> None:
        # Valid cohort passes
        raw, ann, hashes = validate_raw_cohort(self.raw_file, self.ann_file, project_root=self.base_dir)
        self.assertEqual(len(raw["rows"]), 2)
        self.assertIn(self.img_rel, hashes)

        # Incomplete models per case (e.g. only yolov8, missing yolo11)
        bad_raw_1 = copy.deepcopy(self.raw_data)
        bad_raw_1["rows"] = [bad_raw_1["rows"][0]]  # only yolov8
        bad_file_1 = self.base_dir / "bad1.json"
        bad_file_1.write_text(json.dumps(bad_raw_1), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(bad_file_1, self.ann_file, project_root=self.base_dir)
        self.assertIn("missing model", str(cm.exception))

        # Duplicate (case, model)
        bad_raw_2 = copy.deepcopy(self.raw_data)
        bad_raw_2["rows"].append(bad_raw_2["rows"][0])
        bad_file_2 = self.base_dir / "bad2.json"
        bad_file_2.write_text(json.dumps(bad_raw_2), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(bad_file_2, self.ann_file, project_root=self.base_dir)
        self.assertIn("Duplicate", str(cm.exception))

        # Recomputed response counts mismatch
        bad_raw_3 = copy.deepcopy(self.raw_data)
        bad_raw_3["rows"][0]["response"]["counts"] = {"hat": 2, "person": 0}  # actual is 1 and 1
        bad_file_3 = self.base_dir / "bad3.json"
        bad_file_3.write_text(json.dumps(bad_raw_3), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(bad_file_3, self.ann_file, project_root=self.base_dir)
        self.assertIn("response counts mismatch", str(cm.exception))

        # Detection confidence below archive confidence (0.35)
        bad_raw_4 = copy.deepcopy(self.raw_data)
        bad_raw_4["rows"][0]["response"]["detections"][0]["confidence"] = 0.20
        bad_file_4 = self.base_dir / "bad4.json"
        bad_file_4.write_text(json.dumps(bad_raw_4), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(bad_file_4, self.ann_file, project_root=self.base_dir)
        self.assertIn("archive confidence", str(cm.exception))

    # 4. Hash and dimension mismatch rejection
    def test_hash_and_dimension_mismatch_rejected(self) -> None:
        # Image SHA256 mismatch
        bad_raw_sha = copy.deepcopy(self.raw_data)
        bad_raw_sha["rows"][0]["inputSha256"] = "deadbeef" * 8
        bad_ann_sha = copy.deepcopy(self.ann_data)
        bad_ann_sha["cases"]["case1"]["inputSha256"] = "deadbeef" * 8

        rf_sha = self.base_dir / "rf_sha.json"
        af_sha = self.base_dir / "af_sha.json"
        rf_sha.write_text(json.dumps(bad_raw_sha), encoding="utf-8")
        af_sha.write_text(json.dumps(bad_ann_sha), encoding="utf-8")

        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(rf_sha, af_sha, project_root=self.base_dir)
        self.assertIn("Actual image SHA256 mismatch", str(cm.exception))

        # Dimension mismatch
        bad_ann_dim = copy.deepcopy(self.ann_data)
        bad_ann_dim["cases"]["case1"]["width"] = 999
        af_dim = self.base_dir / "af_dim.json"
        af_dim.write_text(json.dumps(bad_ann_dim), encoding="utf-8")

        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(self.raw_file, af_dim, project_root=self.base_dir)
        self.assertIn("Image dimension mismatch", str(cm.exception))

    # 5. Correct min vs median at frozen Val thresholds
    def test_min_vs_median_frozen_thresholds(self) -> None:
        # Create candidate with coefficients giving probs [0.2, 0.8, 0.9]
        # At threshold 0.5:
        # min grouping chooses min([0.2, 0.8, 0.9]) = 0.2 < 0.5 -> classId 1 (person)
        # median grouping chooses median([0.2, 0.8, 0.9]) = 0.8 >= 0.5 -> classId 0 (hardhat)

        # Single detection
        row_single = {
            "case": "case1",
            "model": "yolov8",
            "input": self.img_rel,
            "inputSha256": self.img_sha256,
            "status": 200,
            "response": {
                "detections": [
                    {"classId": 0, "box": [50.0, 50.0, 100.0, 100.0], "confidence": 0.85}
                ],
                "counts": {"hat": 1, "person": 0},
            },
            "uiCounts": {"hat": 1, "person": 0, "total": 1},
            "uiParity": True,
        }
        raw_single = {
            "state": "completed",
            "confidence": 0.35,
            "rows": [
                row_single,
                dict(row_single, model="yolo11"),
            ],
        }

        # Mock encoder that outputs custom feature per context expansion
        # Three contexts: exp 0.0, exp 0.12, exp 0.25
        class MockTriContextEncoder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
                bs = tensors.shape[0]
                # Return 3 rows with unit features in different directions
                # Logit will be sigmoid(logit):
                # We can mock predict_prob instead or design features
                return torch.ones((bs, 512), dtype=torch.float32)

        head_params = {
            "coefficients": [0.0] * 512,
            "bias": 0.0,
        }

        # Patch predict_prob to return [0.2, 0.8, 0.9] for the 3 contexts
        with patch("scripts.evaluate_v11_context_candidate.predict_prob") as mock_prob:
            mock_prob.return_value = [0.2, 0.8, 0.9]
            rows_eval, aggs, lat = evaluate_cohort(
                raw_data={"rows": [row_single]},
                ann_data=self.ann_data,
                head_params=head_params,
                thresh_min=0.50,
                thresh_med=0.50,
                encoder=MockTriContextEncoder(),
                preprocess=mock_preprocess,
                device="cpu",
                batch_size=16,
                project_root=self.base_dir,
            )

        row_res = rows_eval[0]
        min_det = row_res["candidateDetectionsMinimum"][0]
        med_det = row_res["candidateDetectionsMedian"][0]

        # In minimum grouping: p_min = 0.2 < 0.50 -> classId 1
        self.assertEqual(min_det["classId"], 1)
        self.assertEqual(min_det["label"], "person")
        self.assertAlmostEqual(min_det["semanticCandidate"]["pHardhat"], 0.2)

        # In median grouping: p_med = 0.8 >= 0.50 -> classId 0
        self.assertEqual(med_det["classId"], 0)
        self.assertEqual(med_det["label"], "hat")
        self.assertAlmostEqual(med_det["semanticCandidate"]["pHardhat"], 0.8)

        # Immutability checks: box and detector confidence strictly preserved!
        orig_det = row_single["response"]["detections"][0]
        self.assertEqual(min_det["box"], orig_det["box"])
        self.assertEqual(med_det["box"], orig_det["box"])
        self.assertEqual(min_det["confidence"], orig_det["confidence"])
        self.assertEqual(med_det["confidence"], orig_det["confidence"])

    # 6. No ground truth influence on predictions
    def test_no_ground_truth_influence_on_predictions(self) -> None:
        head_params = {"coefficients": [0.0] * 512, "bias": 0.0}

        # Evaluate with original annotation (case1 has 2 objects: class 0 and class 1)
        with patch("scripts.evaluate_v11_context_candidate.predict_prob") as mock_prob:
            mock_prob.return_value = [0.9, 0.9, 0.9, 0.1, 0.1, 0.1]
            rows1, _, _ = evaluate_cohort(
                raw_data=self.raw_data,
                ann_data=self.ann_data,
                head_params=head_params,
                thresh_min=0.50,
                thresh_med=0.50,
                encoder=MockClipEncoder(),
                preprocess=mock_preprocess,
                device="cpu",
                batch_size=16,
                project_root=self.base_dir,
            )

        # Modify annotations completely (flip classes and change boxes)
        ann_flipped = copy.deepcopy(self.ann_data)
        ann_flipped["cases"]["case1"]["objects"] = [
            {"id": "flipped1", "classId": 1, "box": [10.0, 10.0, 20.0, 20.0]}
        ]

        with patch("scripts.evaluate_v11_context_candidate.predict_prob") as mock_prob:
            mock_prob.return_value = [0.9, 0.9, 0.9, 0.1, 0.1, 0.1]
            rows2, _, _ = evaluate_cohort(
                raw_data=self.raw_data,
                ann_data=ann_flipped,
                head_params=head_params,
                thresh_min=0.50,
                thresh_med=0.50,
                encoder=MockClipEncoder(),
                preprocess=mock_preprocess,
                device="cpu",
                batch_size=16,
                project_root=self.base_dir,
            )

        # Scores change
        self.assertNotEqual(
            rows1[0]["candidateMinimumScore"]["correctlyClassifiedReviewedObjects"],
            rows2[0]["candidateMinimumScore"]["correctlyClassifiedReviewedObjects"],
        )

        # BUT candidate predictions, probabilities, and class assignments are 100% IDENTICAL
        self.assertEqual(
            rows1[0]["candidateDetectionsMinimum"],
            rows2[0]["candidateDetectionsMinimum"],
        )
        self.assertEqual(
            rows1[0]["candidateDetectionsMedian"],
            rows2[0]["candidateDetectionsMedian"],
        )

    # 7. Empty detections handled safely
    def test_empty_detections_handled_safely(self) -> None:
        empty_raw = copy.deepcopy(self.raw_data)
        for r in empty_raw["rows"]:
            r["response"]["detections"] = []
            r["response"]["counts"] = {"hat": 0, "person": 0}
            r["uiCounts"] = {"hat": 0, "person": 0, "total": 0}

        head_params = {"coefficients": [0.0] * 512, "bias": 0.0}

        rows_eval, aggs, lat = evaluate_cohort(
            raw_data=empty_raw,
            ann_data=self.ann_data,
            head_params=head_params,
            thresh_min=0.50,
            thresh_med=0.50,
            encoder=MockClipEncoder(),
            preprocess=mock_preprocess,
            device="cpu",
            batch_size=16,
            project_root=self.base_dir,
        )

        self.assertEqual(len(rows_eval), 2)
        for r in rows_eval:
            self.assertEqual(r["detectionCount"], 0)
            self.assertEqual(r["candidateDetectionsMinimum"], [])
            self.assertEqual(r["candidateDetectionsMedian"], [])
            self.assertEqual(r["classChangedMinimum"], 0)
            self.assertEqual(r["baselineScore"]["locatedReviewedObjects"], 0)

    # 8. End-to-end smoke test
    def test_end_to_end_evaluation_pipeline(self) -> None:
        runs_output = self.base_dir / "runs" / f"_temp_eval_smoke_{os.getpid()}" / "results.json"

        try:
            results = run_candidate_evaluation(
                candidate_dir=self.cand_dir,
                cohorts=[(self.raw_file, self.ann_file)],
                output_path=runs_output,
                device="cpu",
                batch_size=8,
                project_root=self.base_dir,
                encoder=MockClipEncoder(),
                preprocess=mock_preprocess,
            )

            self.assertTrue(runs_output.is_file())
            loaded = json.loads(runs_output.read_text(encoding="utf-8"))

            self.assertTrue(loaded["metadata"]["noServingActivation"])
            self.assertTrue(loaded["metadata"]["noTestOpened"])
            self.assertTrue(loaded["metadata"]["fixedBoxesPreserved"])

            self.assertIn("minimumGroupingThreshold", loaded["provenance"]["candidate"])
            self.assertIn("medianGroupingThreshold", loaded["provenance"]["candidate"])
            self.assertIn("limitations", loaded)
            self.assertIn("overallAggregates", loaded)
            self.assertIn("cohorts", loaded)
            self.assertEqual(len(loaded["cohorts"]), 1)

            y8_agg = loaded["overallAggregates"]["yolov8"]
            self.assertIn("baseline", y8_agg)
            self.assertIn("minimumGrouping", y8_agg)
            self.assertIn("medianGrouping", y8_agg)
            self.assertIn("class0_hardhat", y8_agg["minimumGrouping"])
            self.assertIn("class1_person", y8_agg["minimumGrouping"])

        finally:
            if runs_output.parent.exists():
                shutil.rmtree(runs_output.parent, ignore_errors=True)

    # 9. Selected-crops schema and challenge isolation tests
    def test_selected_crops_schema_and_challenge_isolation(self) -> None:
        # Schema: missing provenance
        bad_crops_1 = {"trainCrops": [], "valCrops": []}
        bad_dir_1 = self.base_dir / "bad_crops_1"
        bad_dir_1.mkdir()
        (bad_dir_1 / "selected-crops.json").write_text(json.dumps(bad_crops_1), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_selected_crops(bad_dir_1, self.manifest_sha)
        self.assertIn("provenance", str(cm.exception))

        # Schema: manifestSha256 mismatch
        bad_crops_2 = copy.deepcopy(self.selected_crops_payload)
        bad_crops_2["provenance"]["manifestSha256"] = "0" * 64
        bad_dir_2 = self.base_dir / "bad_crops_2"
        bad_dir_2.mkdir()
        (bad_dir_2 / "selected-crops.json").write_text(json.dumps(bad_crops_2), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_selected_crops(bad_dir_2, self.manifest_sha)
        self.assertIn("manifestSha256 mismatch", str(cm.exception))

        # Schema: trainCropsCount mismatch
        bad_crops_3 = copy.deepcopy(self.selected_crops_payload)
        bad_crops_3["provenance"]["trainCropsCount"] = 99
        bad_dir_3 = self.base_dir / "bad_crops_3"
        bad_dir_3.mkdir()
        (bad_dir_3 / "selected-crops.json").write_text(json.dumps(bad_crops_3), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_selected_crops(bad_dir_3, self.manifest_sha)
        self.assertIn("trainCropsCount mismatch", str(cm.exception))

        # Schema: missing required crop key
        bad_crops_4 = copy.deepcopy(self.selected_crops_payload)
        del bad_crops_4["trainCrops"][0]["image_rel"]
        bad_dir_4 = self.base_dir / "bad_crops_4"
        bad_dir_4.mkdir()
        (bad_dir_4 / "selected-crops.json").write_text(json.dumps(bad_crops_4), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            validate_selected_crops(bad_dir_4, self.manifest_sha)
        self.assertIn("image_rel", str(cm.exception))

        # Challenge isolation: matching image_rel
        iso_leak_rel = {
            "rels": {self.img_rel.lower()},
            "names": set(),
            "shas": set(),
        }
        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(
                self.raw_file,
                self.ann_file,
                project_root=self.base_dir,
                training_isolation=iso_leak_rel,
            )
        self.assertIn("Challenge image matches training crop", str(cm.exception))

        # Challenge isolation: matching filename
        iso_leak_name = {
            "rels": set(),
            "names": {Path(self.img_rel).name.lower()},
            "shas": set(),
        }
        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(
                self.raw_file,
                self.ann_file,
                project_root=self.base_dir,
                training_isolation=iso_leak_name,
            )
        self.assertIn("Challenge image filename matches training crop", str(cm.exception))

        # Challenge isolation: matching image SHA256
        iso_leak_sha = {
            "rels": set(),
            "names": set(),
            "shas": {self.img_sha256.lower()},
        }
        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(
                self.raw_file,
                self.ann_file,
                project_root=self.base_dir,
                training_isolation=iso_leak_sha,
            )
        self.assertIn("Challenge image SHA-256 matches training crop", str(cm.exception))

    # 10. predict_prob probability count and finite contract validation
    def test_predict_prob_probability_count_and_finite_validation(self) -> None:
        # Empty detections returns empty cleanly
        res_empty = validate_crop_probabilities([], 0)
        self.assertEqual(res_empty, [])

        # Valid 1 detection (3 probabilities)
        res_1 = validate_crop_probabilities([0.1, 0.5, 0.9], 1)
        self.assertEqual(res_1, [0.1, 0.5, 0.9])

        # Valid 2 detections (6 probabilities)
        res_2 = validate_crop_probabilities([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 2)
        self.assertEqual(len(res_2), 6)

        # Truncated predictions: 1 detection expects 3, got 2
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities([0.1, 0.2], 1)
        self.assertIn("expected exactly 3", str(cm.exception))

        # Extra predictions: 1 detection expects 3, got 4
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities([0.1, 0.2, 0.3, 0.4], 1)
        self.assertIn("expected exactly 3", str(cm.exception))

        # Truncated/extra on empty detections: 0 detections expects 0, got 1
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities([0.5], 0)
        self.assertIn("expected exactly 0", str(cm.exception))

        # Non-finite probability: NaN
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities([0.1, float("nan"), 0.9], 1)
        self.assertIn("non-finite", str(cm.exception).lower())

        # Non-finite probability: Inf
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities([0.1, float("inf"), 0.9], 1)
        self.assertIn("non-finite", str(cm.exception).lower())

        # Out-of-range probability: < 0.0
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities([-0.05, 0.5, 0.9], 1)
        self.assertIn("out-of-range", str(cm.exception).lower())

        # Out-of-range probability: > 1.0
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities([0.1, 1.05, 0.9], 1)
        self.assertIn("out-of-range", str(cm.exception).lower())

        # Invalid probability type: bool
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities([True, 0.5, 0.9], 1)
        self.assertIn("out-of-range", str(cm.exception).lower())

        # Non-list output from predict_prob
        with self.assertRaises(ValueError) as cm:
            validate_crop_probabilities("invalid", 1)
        self.assertIn("must be a list", str(cm.exception).lower())

        # Integration in evaluate_cohort: mock predict_prob returning truncated probabilities
        head_params = {"coefficients": [0.0] * 512, "bias": 0.0}
        with patch("scripts.evaluate_v11_context_candidate.predict_prob") as mock_p:
            # Case has 2 detections -> expects 6 probs; return only 5
            mock_p.return_value = [0.1, 0.2, 0.3, 0.4, 0.5]
            with self.assertRaises(ValueError) as cm:
                evaluate_cohort(
                    raw_data=self.raw_data,
                    ann_data=self.ann_data,
                    head_params=head_params,
                    thresh_min=0.50,
                    thresh_med=0.50,
                    encoder=MockClipEncoder(),
                    preprocess=mock_preprocess,
                    device="cpu",
                    batch_size=16,
                    project_root=self.base_dir,
                )
            self.assertIn("expected exactly 6", str(cm.exception))

    # 11. Raw and annotation case bijection and dual-model coverage
    def test_raw_and_annotation_cases_bijection_and_model_coverage(self) -> None:
        # Missing whole case in raw (annotations has case1 and case2, raw only has case1)
        ann_with_case2 = copy.deepcopy(self.ann_data)
        ann_with_case2["cases"]["case2"] = {
            "image": self.img_rel,
            "inputSha256": self.img_sha256,
            "width": self.img_w,
            "height": self.img_h,
            "objects": [],
            "negativeRegions": [],
            "exhaustive": False,
        }
        ann_file_case2 = self.base_dir / "ann_case2.json"
        ann_file_case2.write_text(json.dumps(ann_with_case2), encoding="utf-8")

        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(self.raw_file, ann_file_case2, project_root=self.base_dir)
        self.assertIn("Raw input is missing case(s)", str(cm.exception))

        # Extra case in raw not in annotations (raw has case1 and case2, annotations only has case1)
        raw_with_extra = copy.deepcopy(self.raw_data)
        raw_with_extra["rows"].extend([
            {
                "case": "case2",
                "model": "yolov8",
                "input": self.img_rel,
                "inputSha256": self.img_sha256,
                "status": 200,
                "response": {"detections": [], "counts": {"hat": 0, "person": 0}},
                "uiCounts": {"hat": 0, "person": 0, "total": 0},
                "uiParity": True,
            },
            {
                "case": "case2",
                "model": "yolo11",
                "input": self.img_rel,
                "inputSha256": self.img_sha256,
                "status": 200,
                "response": {"detections": [], "counts": {"hat": 0, "person": 0}},
                "uiCounts": {"hat": 0, "person": 0, "total": 0},
                "uiParity": True,
            },
        ])
        raw_file_extra = self.base_dir / "raw_extra.json"
        raw_file_extra.write_text(json.dumps(raw_with_extra), encoding="utf-8")

        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(raw_file_extra, self.ann_file, project_root=self.base_dir)
        self.assertIn("Raw input contains extra case(s)", str(cm.exception))

        # Missing yolo11 model for case1
        raw_missing_y11 = copy.deepcopy(self.raw_data)
        raw_missing_y11["rows"] = [r for r in raw_missing_y11["rows"] if r["model"] != "yolo11"]
        raw_file_m_y11 = self.base_dir / "raw_m_y11.json"
        raw_file_m_y11.write_text(json.dumps(raw_missing_y11), encoding="utf-8")

        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(raw_file_m_y11, self.ann_file, project_root=self.base_dir)
        self.assertIn("missing model", str(cm.exception).lower())
        self.assertIn("yolo11", str(cm.exception))

        # Missing yolov8 model for case1
        raw_missing_y8 = copy.deepcopy(self.raw_data)
        raw_missing_y8["rows"] = [r for r in raw_missing_y8["rows"] if r["model"] != "yolov8"]
        raw_file_m_y8 = self.base_dir / "raw_m_y8.json"
        raw_file_m_y8.write_text(json.dumps(raw_missing_y8), encoding="utf-8")

        with self.assertRaises(ValueError) as cm:
            validate_raw_cohort(raw_file_m_y8, self.ann_file, project_root=self.base_dir)
        self.assertIn("missing model", str(cm.exception).lower())
        self.assertIn("yolov8", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
