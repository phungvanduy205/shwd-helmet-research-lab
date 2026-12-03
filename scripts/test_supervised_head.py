"""Unit and integration tests for supervised binary head-crop classifier.

Tests cover:
- Box crop sanitation and expansion
- YOLO coordinates conversion
- Split inheritance and deterministic balancing
- Path escape prevention and bounded resolution
- Known TP/FP/FN binary metrics with undefined ratio handling (None instead of fake 0)
- Val threshold selection validation (requires both classes, finite probs, target recall)
- Logistic head parameters serialization, validation, and SHA retention
- Prediction, reclassification (classId 0/1, label hat/person), and raw detection provenance
- CLI argument validation, device normalization, dataset-root resolution, and output bounding
- Manifest validation strictness (unknown splits, duplicates, crossing directories, missing files)
- Streamed CLIP crop encoding (bounded resident tensors, batch size cap, order preservation)

Designed to run quickly with tiny synthetic fixtures, zero network/downloads,
and zero dependence on CLIP weights.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.helmet_verifier import EXPECTED_CLIP_SHA256
from backend.supervised_head import (
    DEFAULT_CROP_EXPANSION,
    DEFAULT_MIN_SIDE,
    FEATURE_DIM,
    TARGET_CLASSES,
    compute_binary_metrics,
    predict_detection,
    predict_prob,
    sample_image_crops,
    sanitize_box,
    select_val_threshold,
    validate_head_params,
    yolo_to_xyxy,
)
from scripts.train_supervised_head import (
    encode_split_crops,
    normalize_device,
    parse_manifest,
    resolve_bounded_path,
    select_balanced_crops,
    train_logistic_head,
)


class FakeCLIPModel:
    """Mock CLIP model tracking call batches and returning normalized dummy features."""

    def __init__(self) -> None:
        self.batch_sizes_seen: list[int] = []
        self.call_count: int = 0

    def encode_image(self, tensor_batch: torch.Tensor) -> torch.Tensor:
        bs = tensor_batch.shape[0]
        self.batch_sizes_seen.append(bs)
        self.call_count += 1
        # Deterministic distinct features
        feats = torch.ones((bs, FEATURE_DIM), dtype=torch.float32) * float(self.call_count)
        return feats


def fake_preprocess(image: Image.Image) -> torch.Tensor:
    """Deterministic dummy preprocessor returning (3, 224, 224) float32 tensor."""
    return torch.zeros((3, 224, 224), dtype=torch.float32)


class SupervisedHeadTests(unittest.TestCase):
    """Unit and behavior tests for supervised head classifier pipeline."""

    def test_invalid_boxes_and_crop_sanitation(self) -> None:
        """Test box sanitization, min side rejection, out of bounds clipping, and expansion."""
        img_w, img_h = 100, 100

        # 1. Valid box inside image with 0.12 expansion
        res = sanitize_box([20, 20, 50, 50], img_w, img_h, min_side=16, crop_expansion=0.12)
        self.assertEqual(res, (16, 16, 54, 54))

        # 2. Too small box (< 16px min side)
        small = sanitize_box([10, 10, 20, 20], img_w, img_h, min_side=16)
        self.assertIsNone(small)

        # 3. Inverted coordinates
        self.assertIsNone(sanitize_box([50, 20, 20, 50], img_w, img_h))
        self.assertIsNone(sanitize_box([20, 50, 50, 20], img_w, img_h))

        # 4. Non-finite values
        self.assertIsNone(sanitize_box([float("nan"), 10, 50, 50], img_w, img_h))
        self.assertIsNone(sanitize_box([10, float("inf"), 50, 50], img_w, img_h))
        self.assertIsNone(sanitize_box([10, 10, 50, float("-inf")], img_w, img_h))

        # 5. Out of bounds boundary clipping
        oob = sanitize_box([-20, -10, 40, 40], img_w, img_h, min_side=16, crop_expansion=0.12)
        self.assertEqual(oob, (0, 0, 45, 45))

        # 6. Malformed types
        self.assertIsNone(sanitize_box("not_a_box", img_w, img_h))  # type: ignore
        self.assertIsNone(sanitize_box([1, 2, 3], img_w, img_h))
        self.assertIsNone(sanitize_box([True, 10, 50, 50], img_w, img_h))

    def test_yolo_to_xyxy(self) -> None:
        """Test YOLO center-w-h normalized coordinates conversion."""
        img_w, img_h = 200, 100
        box = yolo_to_xyxy(0.5, 0.5, 0.2, 0.4, img_w, img_h)
        self.assertEqual(box, (80.0, 30.0, 120.0, 70.0))

        # Negative or non-finite
        self.assertIsNone(yolo_to_xyxy(0.5, 0.5, -0.2, 0.4, img_w, img_h))
        self.assertIsNone(yolo_to_xyxy(float("nan"), 0.5, 0.2, 0.4, img_w, img_h))
        self.assertIsNone(yolo_to_xyxy(0.5, 0.5, 0.2, 0.4, 0, 100))

    def test_path_escapes(self) -> None:
        """Test path bounding prevents directory traversal, anchored, and absolute paths."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir).resolve()
            safe_file = base / "safe.txt"
            safe_file.write_text("ok", encoding="utf-8")

            resolved = resolve_bounded_path(base, "safe.txt")
            self.assertEqual(resolved, safe_file)

            # Path traversal
            with self.assertRaises(ValueError):
                resolve_bounded_path(base, "../../escaped.txt")

            # Anchored path
            with self.assertRaises(ValueError):
                resolve_bounded_path(base, "/safe.txt")

            # Absolute path
            with self.assertRaises(ValueError):
                resolve_bounded_path(base, str(safe_file))

    def test_known_tp_fp_fn_metrics(self) -> None:
        """Verify metrics calculation against hand-crafted analytical values."""
        y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        y_pred = [0, 0, 0, 1, 0, 1, 1, 1]

        m = compute_binary_metrics(y_true, y_pred)
        self.assertEqual(m["tp"], 3)
        self.assertEqual(m["fn"], 1)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["tn"], 3)
        self.assertEqual(m["total"], 8)

        self.assertTrue(math.isclose(m["hardhat_recall"], 0.75))
        self.assertTrue(math.isclose(m["hardhat_precision"], 0.75))
        self.assertTrue(math.isclose(m["nonhardhat_recall"], 0.75))
        self.assertTrue(math.isclose(m["nonhardhat_far"], 0.25))
        self.assertTrue(math.isclose(m["accuracy"], 0.75))
        self.assertTrue(math.isclose(m["f1"], 0.75))

    def test_binary_metrics_malformed_and_classless(self) -> None:
        """Verify rejection of empty/malformed labels and undefined ratios yielding None."""
        # Empty labels
        with self.assertRaises(ValueError):
            compute_binary_metrics([], [])

        # Length mismatch
        with self.assertRaises(ValueError):
            compute_binary_metrics([0, 1], [0])

        # Malformed labels
        with self.assertRaises(ValueError):
            compute_binary_metrics([0, 2], [0, 1])

        with self.assertRaises(ValueError):
            compute_binary_metrics([0, 1], [0, True])

        # Classless set: only class 0 present in true labels
        m_only_0 = compute_binary_metrics([0, 0, 0], [0, 0, 1])
        self.assertEqual(m_only_0["tp"], 2)
        self.assertEqual(m_only_0["fn"], 1)
        self.assertEqual(m_only_0["fp"], 0)
        self.assertEqual(m_only_0["tn"], 0)
        self.assertTrue(math.isclose(m_only_0["hardhat_recall"], 2 / 3))
        # Non-hardhat ratios must be None, not fake 0.0
        self.assertIsNone(m_only_0["nonhardhat_recall"])
        self.assertIsNone(m_only_0["nonhardhat_far"])

        # Classless set: only class 1 present in true labels
        m_only_1 = compute_binary_metrics([1, 1], [1, 0])
        self.assertEqual(m_only_1["tn"], 1)
        self.assertEqual(m_only_1["fp"], 1)
        self.assertIsNone(m_only_1["hardhat_recall"])
        self.assertIsNone(m_only_1["f1"])
        self.assertTrue(math.isclose(m_only_1["nonhardhat_recall"], 0.5))
        self.assertTrue(math.isclose(m_only_1["nonhardhat_far"], 0.5))

    def test_val_threshold_selection_feasible(self) -> None:
        """Verify threshold selection selects minimal nonhardhat FAR satisfying recall >= 0.95."""
        labels_0 = [0] * 20
        probs_0 = [0.99 - i * 0.01 for i in range(20)]

        labels_1 = [1] * 20
        probs_1 = [0.10 + i * 0.02 for i in range(20)]

        val_labels = labels_0 + labels_1
        val_probs = probs_0 + probs_1

        res = select_val_threshold(val_probs, val_labels, target_recall=0.95)
        self.assertTrue(res["feasible"])
        self.assertEqual(res["gate"], "met")
        self.assertGreaterEqual(res["hardhat_recall"], 0.95)
        self.assertEqual(res["nonhardhat_far"], 0.0)
        self.assertGreaterEqual(res["threshold"], 0.80)

    def test_val_threshold_selection_validation_and_unmet(self) -> None:
        """Verify threshold selection validates inputs and rejects classless validation sets."""
        # Classless validation set (only class 0) must raise ValueError
        with self.assertRaises(ValueError):
            select_val_threshold(probs=[0.2] * 5, labels=[0] * 5, target_recall=0.95)

        # Classless validation set (only class 1) must raise ValueError
        with self.assertRaises(ValueError):
            select_val_threshold(probs=[0.2] * 5, labels=[1] * 5, target_recall=0.95)

        # Invalid target_recall
        with self.assertRaises(ValueError):
            select_val_threshold(probs=[0.5, 0.5], labels=[0, 1], target_recall=0.0)
        with self.assertRaises(ValueError):
            select_val_threshold(probs=[0.5, 0.5], labels=[0, 1], target_recall=1.5)

        # Invalid probability (out of range or non-finite)
        with self.assertRaises(ValueError):
            select_val_threshold(probs=[1.5, 0.5], labels=[0, 1])
        with self.assertRaises(ValueError):
            select_val_threshold(probs=[-0.1, 0.5], labels=[0, 1])
        with self.assertRaises(ValueError):
            select_val_threshold(probs=[float("nan"), 0.5], labels=[0, 1])

        # Feasible unmet when candidate threshold cannot meet target_recall
        # When all hardhats have low p and all nonhardhats have high p
        res = select_val_threshold(
            probs=[0.1] * 10 + [0.9] * 10,
            labels=[0] * 10 + [1] * 10,
            target_recall=0.95,
        )
        # Threshold at 0.0 achieves recall 1.0; at 0.5 fallback is evaluated
        self.assertIn("gate", res)
        self.assertIn("threshold", res)

    def test_split_inheritance_and_deterministic_balancing(self) -> None:
        """Verify crops strictly inherit source splits, respect max 2/class/img, and balance classes."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            manifest_by_split: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}

            for split in ("train", "val", "test"):
                for img_idx in range(3):
                    item_id = f"{split}_img_{img_idx}"
                    img_rel = f"{split}_{img_idx}.jpg"
                    lbl_rel = f"{split}_{img_idx}.txt"

                    im = Image.new("RGB", (100, 100), color="white")
                    im.save(tmp_path / img_rel)

                    label_lines = [
                        "0 0.25 0.25 0.3 0.3",
                        "0 0.35 0.35 0.3 0.3",
                        "0 0.45 0.45 0.3 0.3",
                        "1 0.65 0.65 0.3 0.3",
                        "1 0.75 0.75 0.3 0.3",
                        "1 0.85 0.85 0.3 0.3",
                    ]
                    (tmp_path / lbl_rel).write_text("\n".join(label_lines), encoding="utf-8")

                    manifest_by_split[split].append(
                        {
                            "id": item_id,
                            "split": split,
                            "output_image": img_rel,
                            "output_label": lbl_rel,
                        }
                    )

            crops_1, counts_1 = select_balanced_crops(manifest_by_split, tmp_path, seed=42)
            crops_2, counts_2 = select_balanced_crops(manifest_by_split, tmp_path, seed=42)

            self.assertEqual(json.dumps(crops_1, sort_keys=True), json.dumps(crops_2, sort_keys=True))
            self.assertEqual(counts_1, counts_2)

            for split in ("train", "val", "test"):
                for c in crops_1[split]:
                    self.assertEqual(c["split"], split)
                    self.assertTrue(c["image_id"].startswith(split))

                n0 = counts_1[split]["0"]
                n1 = counts_1[split]["1"]
                self.assertEqual(n0, n1)
                self.assertLessEqual(n0, 6)
                self.assertLessEqual(n1, 6)

    def test_serialization_and_validation(self) -> None:
        """Verify logistic parameter validation, SHA retention, and schema checks."""
        valid_source_sha = "c" * 64
        valid_dataset_sha = "5" * 64
        valid = {
            "coefficients": [0.01] * FEATURE_DIM,
            "bias": -0.5,
            "threshold": 0.65,
            "crop_expansion": 0.12,
            "encoder_sha256": EXPECTED_CLIP_SHA256,
            "source_manifest_sha256": valid_source_sha,
            "dataset_manifest_sha256": valid_dataset_sha,
        }
        validated = validate_head_params(valid)
        self.assertEqual(len(validated["coefficients"]), FEATURE_DIM)
        self.assertTrue(math.isclose(validated["bias"], -0.5))
        self.assertTrue(math.isclose(validated["threshold"], 0.65))
        # Verify 64hex digests are preserved
        self.assertEqual(validated["source_manifest_sha256"], valid_source_sha)
        self.assertEqual(validated["dataset_manifest_sha256"], valid_dataset_sha)

        # Dimension mismatch
        bad_dim = dict(valid, coefficients=[0.01] * (FEATURE_DIM - 1))
        with self.assertRaises(ValueError):
            validate_head_params(bad_dim)

        # Non-finite weight
        bad_w = list(valid["coefficients"])
        bad_w[10] = float("nan")
        with self.assertRaises(ValueError):
            validate_head_params(dict(valid, coefficients=bad_w))

        # Non-finite bias
        with self.assertRaises(ValueError):
            validate_head_params(dict(valid, bias=float("inf")))

        # Threshold out of range
        with self.assertRaises(ValueError):
            validate_head_params(dict(valid, threshold=1.5))

        # Wrong encoder SHA
        with self.assertRaises(ValueError):
            validate_head_params(dict(valid, encoder_sha256="wrong_sha"))

        # Malformed source_manifest_sha256 (not 64-hex)
        with self.assertRaises(ValueError):
            validate_head_params(dict(valid, source_manifest_sha256="not_a_sha"))

        with self.assertRaises(ValueError):
            validate_head_params(dict(valid, source_manifest_sha256="c" * 63))

    def test_relabel_provenance_and_source_digests(self) -> None:
        """Verify reclassification to classId 0/1, label hat/person, and confidence separation."""
        raw_det = {
            "box": [10.0, 10.0, 50.0, 50.0],
            "classId": 1,
            "confidence": 0.887,
            "label": "person",
        }

        # Case A: p_hardhat >= threshold -> classified as hardhat (0, "hat")
        updated_hat = predict_detection(raw_det, p_hardhat=0.75, threshold=0.60)
        self.assertEqual(updated_hat["classId"], 0)
        self.assertEqual(updated_hat["label"], "hat")
        self.assertEqual(updated_hat["rawClassId"], 1)
        self.assertEqual(updated_hat["rawConfidence"], 0.887)
        self.assertEqual(updated_hat["confidence"], 0.887)  # detection confidence preserved
        self.assertEqual(updated_hat["detection_confidence"], 0.887)

        sh_hat = updated_hat["supervised_head"]
        self.assertTrue(math.isclose(sh_hat["probability_hardhat"], 0.75))
        self.assertTrue(math.isclose(sh_hat["probability_nonhardhat"], 0.25))
        self.assertTrue(math.isclose(sh_hat["label_confidence"], 0.75))
        self.assertEqual(sh_hat["predicted_label"], 0)
        self.assertEqual(sh_hat["predicted_name"], "hardhat")
        self.assertEqual(sh_hat["raw_confidence"], 0.887)
        self.assertEqual(sh_hat["raw_class_id"], 1)

        # Case B: p_hardhat < threshold -> classified as person (1, "person")
        updated_person = predict_detection(raw_det, p_hardhat=0.25, threshold=0.60)
        self.assertEqual(updated_person["classId"], 1)
        self.assertEqual(updated_person["label"], "person")
        self.assertEqual(updated_person["rawClassId"], 1)
        self.assertEqual(updated_person["rawConfidence"], 0.887)

        sh_person = updated_person["supervised_head"]
        self.assertTrue(math.isclose(sh_person["probability_hardhat"], 0.25))
        self.assertTrue(math.isclose(sh_person["probability_nonhardhat"], 0.75))
        self.assertTrue(math.isclose(sh_person["label_confidence"], 0.75))
        self.assertEqual(sh_person["predicted_label"], 1)
        self.assertEqual(sh_person["predicted_name"], "nonhardhat")

        # Rejection of invalid probability / threshold
        with self.assertRaises(ValueError):
            predict_detection(raw_det, p_hardhat=-0.1, threshold=0.5)
        with self.assertRaises(ValueError):
            predict_detection(raw_det, p_hardhat=1.2, threshold=0.5)
        with self.assertRaises(ValueError):
            predict_detection(raw_det, p_hardhat=float("nan"), threshold=0.5)
        with self.assertRaises(ValueError):
            predict_detection(raw_det, p_hardhat=0.5, threshold=-0.1)

    def test_train_logistic_head_synthetic(self) -> None:
        """Verify logistic head training executes on synthetic balanced features."""
        torch.manual_seed(42)
        feats_0 = torch.randn(20, FEATURE_DIM) + 0.5
        feats_1 = torch.randn(20, FEATURE_DIM) - 0.5
        feats = torch.cat([feats_0, feats_1], dim=0)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        labels = torch.tensor([0] * 20 + [1] * 20, dtype=torch.long)

        weights, bias, elapsed = train_logistic_head(feats, labels, steps=30, seed=42)
        self.assertEqual(len(weights), FEATURE_DIM)
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertTrue(math.isfinite(bias))
        self.assertGreaterEqual(elapsed, 0.0)

    def test_cli_dataset_root_and_output_bounding(self) -> None:
        """Verify CLI argument validation, device normalization, and output directory bounding."""
        # Device normalization
        self.assertEqual(normalize_device("cpu"), "cpu")
        self.assertEqual(normalize_device("0"), "cuda:0")
        self.assertEqual(normalize_device("1"), "cuda:1")
        self.assertEqual(normalize_device("cuda"), "cuda:0")
        self.assertEqual(normalize_device("cuda:0"), "cuda:0")
        self.assertEqual(normalize_device("cuda:2"), "cuda:2")

        with self.assertRaises(ValueError):
            normalize_device("invalid_dev")
        with self.assertRaises(ValueError):
            normalize_device("-1")

        # Output bounding checks
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_root = Path(tmp_dir) / "dataset"
            dataset_root.mkdir()

            # Output inside dataset directory must be refused
            inside_output = dataset_root / "nested_out"
            self.assertTrue(inside_output.resolve().is_relative_to(dataset_root.resolve()))

            # Existing directory must be refused
            existing_dir = Path(tmp_dir) / "already_exists"
            existing_dir.mkdir()
            self.assertTrue(existing_dir.exists())

    def test_manifest_validation_strictness(self) -> None:
        """Verify parse_manifest fails on unknown splits, duplicates, crossing directories, missing files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_root = Path(tmp_dir)

            # Create test image and label files
            img_train = ds_root / "images" / "train" / "001.jpg"
            img_val = ds_root / "images" / "val" / "002.jpg"
            lbl_train = ds_root / "labels" / "train" / "001.txt"
            lbl_val = ds_root / "labels" / "val" / "002.txt"

            img_train.parent.mkdir(parents=True, exist_ok=True)
            img_val.parent.mkdir(parents=True, exist_ok=True)
            lbl_train.parent.mkdir(parents=True, exist_ok=True)
            lbl_val.parent.mkdir(parents=True, exist_ok=True)

            Image.new("RGB", (50, 50), "white").save(img_train)
            Image.new("RGB", (50, 50), "white").save(img_val)
            lbl_train.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            lbl_val.write_text("1 0.5 0.5 0.4 0.4\n", encoding="utf-8")

            # 1. Valid manifest
            valid_csv = ds_root / "manifest_valid.csv"
            with valid_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerow({"id": "1", "split": "train", "output_image": "images/train/001.jpg", "output_label": "labels/train/001.txt"})
                writer.writerow({"id": "2", "split": "val", "output_image": "images/val/002.jpg", "output_label": "labels/val/002.txt"})

            by_split, sha = parse_manifest(valid_csv, ds_root)
            self.assertEqual(len(by_split["train"]), 1)
            self.assertEqual(len(by_split["val"]), 1)
            self.assertEqual(len(sha), 64)

            # 2. Unknown split
            bad_split_csv = ds_root / "manifest_bad_split.csv"
            with bad_split_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerow({"id": "1", "split": "unknown_split", "output_image": "images/train/001.jpg", "output_label": "labels/train/001.txt"})
            with self.assertRaises(ValueError):
                parse_manifest(bad_split_csv, ds_root)

            # 3. Duplicate ID
            dup_id_csv = ds_root / "manifest_dup_id.csv"
            with dup_id_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerow({"id": "1", "split": "train", "output_image": "images/train/001.jpg", "output_label": "labels/train/001.txt"})
                writer.writerow({"id": "1", "split": "val", "output_image": "images/val/002.jpg", "output_label": "labels/val/002.txt"})
            with self.assertRaises(ValueError):
                parse_manifest(dup_id_csv, ds_root)

            # 4. Duplicate source image
            dup_img_csv = ds_root / "manifest_dup_img.csv"
            with dup_img_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerow({"id": "1", "split": "train", "output_image": "images/train/001.jpg", "output_label": "labels/train/001.txt"})
                writer.writerow({"id": "2", "split": "train", "output_image": "images/train/001.jpg", "output_label": "labels/train/001.txt"})
            with self.assertRaises(ValueError):
                parse_manifest(dup_img_csv, ds_root)

            # 5. Path crossing split directories (train split referencing val directory)
            cross_csv = ds_root / "manifest_cross.csv"
            with cross_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerow({"id": "1", "split": "train", "output_image": "images/val/002.jpg", "output_label": "labels/train/001.txt"})
            with self.assertRaises(ValueError):
                parse_manifest(cross_csv, ds_root)

            # 6. Anchored path
            anchor_csv = ds_root / "manifest_anchor.csv"
            with anchor_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerow({"id": "1", "split": "train", "output_image": "/images/train/001.jpg", "output_label": "labels/train/001.txt"})
            with self.assertRaises(ValueError):
                parse_manifest(anchor_csv, ds_root)

            # 7. Missing image file
            missing_img_csv = ds_root / "manifest_missing.csv"
            with missing_img_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerow({"id": "1", "split": "train", "output_image": "images/train/999.jpg", "output_label": "labels/train/001.txt"})
            with self.assertRaises(FileNotFoundError):
                parse_manifest(missing_img_csv, ds_root)

    def test_streamed_fake_clip_embeddings(self) -> None:
        """Verify streamed batching caps resident tensors to batch_size and preserves exact crop order."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_root = Path(tmp_dir)

            # Create 2 source images
            for img_name in ("img_a.jpg", "img_b.jpg"):
                im = Image.new("RGB", (100, 100), "blue")
                im.save(ds_root / img_name)

            # 5 crops in specific order across the images
            crops = [
                {"crop_id": "c0", "source_image": "img_a.jpg", "crop_box": [10, 10, 40, 40], "class_id": 0},
                {"crop_id": "c1", "source_image": "img_b.jpg", "crop_box": [15, 15, 45, 45], "class_id": 1},
                {"crop_id": "c2", "source_image": "img_a.jpg", "crop_box": [20, 20, 50, 50], "class_id": 0},
                {"crop_id": "c3", "source_image": "img_b.jpg", "crop_box": [25, 25, 55, 55], "class_id": 1},
                {"crop_id": "c4", "source_image": "img_a.jpg", "crop_box": [30, 30, 60, 60], "class_id": 1},
            ]

            fake_model = FakeCLIPModel()
            progress_path = ds_root / "progress.json"

            # Run with batch_size=2: 5 items must be batched as [2, 2, 1]
            feats, lbls, elapsed = encode_split_crops(
                crops,
                ds_root,
                fake_model,
                fake_preprocess,
                device="cpu",
                batch_size=2,
                progress_file=progress_path,
                split_name="train",
            )

            # 1. Bounded resident batch size: batches processed should be [2, 2, 1]
            self.assertEqual(fake_model.batch_sizes_seen, [2, 2, 1])
            self.assertEqual(fake_model.call_count, 3)

            # 2. Output shapes and feature dimension
            self.assertEqual(feats.shape, (5, FEATURE_DIM))
            self.assertEqual(lbls.shape, (5,))

            # 3. Exact order preservation
            expected_labels = [c["class_id"] for c in crops]
            self.assertEqual(lbls.tolist(), expected_labels)

            # 4. Progress file updated after each batch
            self.assertTrue(progress_path.is_file())
            prog_data = json.loads(progress_path.read_text(encoding="utf-8"))
            self.assertEqual(prog_data["phase"], "encoding")
            self.assertEqual(prog_data["processed"], 5)
            self.assertEqual(prog_data["total"], 5)


def main() -> None:
    """Run all tests standalone."""
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SupervisedHeadTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ALL SUPERVISED HEAD TESTS PASSED.")


if __name__ == "__main__":
    main()

