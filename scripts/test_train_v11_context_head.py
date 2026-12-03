"""Focused unit and regression tests for offline candidate trainer scripts/train_v11_context_head.py.

Verifies:
- Test rows and test files are NEVER opened or accessed (Strengthened Access Spy).
- Path traversal and symlink escapes are strictly rejected.
- Invalid YOLO labels (including extra tokens > 5) are strictly rejected.
- Deterministic size selection retains tiny heads (<16px) despite abundance of large heads (>=32px).
- Regression test: 8 large rows FIRST then 2 tiny rows; tiny selection must be nonzero and total <= 8.
- Global quotas, shared per-image/class caps, and selection determinism.
- Provenance & integrity: label SHA256, class_counts, image SHA256 (sha256/image_sha256 aliases) and dimensions.
- Grouped probabilities validation: array lengths, prob ranges, duplicate contexts, conflicting keys.
- Threshold selection optimizes strictly on Val and reports targets for BOTH class 0 and class 1.
- Undefined binary metrics yield None instead of fake 0.0.
- Output directory guards strictly enforce new descendants of runs/.
- End-to-end smoke test with mock CLIP encoder and synthetic dataset.
"""
from __future__ import annotations

import builtins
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
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.helmet_verifier import EXPECTED_CLIP_SHA256
from backend.supervised_head import compute_binary_metrics, validate_head_params
from scripts.train_v11_context_head import (
    CONTEXT_EXPANSIONS,
    STRATA_KEYS,
    encode_crops_streaming,
    evaluate_per_size_metrics,
    evaluate_threshold_on_grouped,
    get_stratum_key,
    group_val_predictions,
    load_manifest,
    optimize_threshold_val,
    parse_yolo_line,
    resolve_bounded_path,
    run_training_pipeline,
    select_train_crops,
    select_val_crops,
    validate_class_counts,
    validate_output_directory,
)


class AccessSpy:
    """Spy on builtins.open, io.open, and Path open/read methods to track all file accesses."""

    def __init__(self) -> None:
        self.opened_paths: list[str] = []

    def record(self, p: Any) -> None:
        self.opened_paths.append(str(p))

    def __enter__(self) -> AccessSpy:
        self._orig_open = builtins.open
        self._orig_io_open = io.open
        self._orig_path_open = Path.open
        self._orig_path_read_bytes = Path.read_bytes
        self._orig_path_read_text = Path.read_text

        spy = self

        def spy_builtin_open(f: Any, *args: Any, **kwargs: Any) -> Any:
            spy.record(f)
            return spy._orig_open(f, *args, **kwargs)

        def spy_io_open(f: Any, *args: Any, **kwargs: Any) -> Any:
            spy.record(f)
            return spy._orig_io_open(f, *args, **kwargs)

        def spy_path_open(path_obj: Any, *args: Any, **kwargs: Any) -> Any:
            spy.record(path_obj)
            return spy._orig_path_open(path_obj, *args, **kwargs)

        def spy_path_read_bytes(path_obj: Any) -> Any:
            spy.record(path_obj)
            return spy._orig_path_read_bytes(path_obj)

        def spy_path_read_text(path_obj: Any, *args: Any, **kwargs: Any) -> Any:
            spy.record(path_obj)
            return spy._orig_path_read_text(path_obj, *args, **kwargs)

        self._p1 = patch("builtins.open", new=spy_builtin_open)
        self._p2 = patch("io.open", new=spy_io_open)
        self._p3 = patch.object(Path, "open", new=spy_path_open)
        self._p4 = patch.object(Path, "read_bytes", new=spy_path_read_bytes)
        self._p5 = patch.object(Path, "read_text", new=spy_path_read_text)

        self._p1.start()
        self._p2.start()
        self._p3.start()
        self._p4.start()
        self._p5.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._p5.stop()
        self._p4.stop()
        self._p3.stop()
        self._p2.stop()
        self._p1.stop()


class TestTrainV11ContextHead(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.tmp_dir.name).resolve()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    # 1. Path traversal and symlink escapes
    def test_traversal_and_symlink_escapes_rejected(self) -> None:
        dataset_dir = self.base_dir / "dataset"
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "valid.txt").write_text("ok", encoding="utf-8")

        resolved = resolve_bounded_path(dataset_dir, "valid.txt")
        self.assertEqual(resolved, (dataset_dir / "valid.txt").resolve())

        invalid_paths = [
            "../outside.txt",
            "sub/../../outside.txt",
            "/absolute.txt",
            "\\anchored.txt",
            "",
            "   ",
        ]
        if os.name == "nt":
            invalid_paths.extend(["C:\\escape.txt", "D:/escape.txt"])

        for bad in invalid_paths:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_bounded_path(dataset_dir, bad)

    # 2. Output directory guards
    def test_output_directory_guards(self) -> None:
        runs_dir = ROOT / "runs"

        with self.assertRaises(ValueError):
            validate_output_directory(ROOT / "backend" / "models" / "candidate", ROOT)

        with self.assertRaises(ValueError):
            validate_output_directory("runs", ROOT)

        existing_dir = runs_dir / "_temp_test_existing_guard"
        existing_dir.mkdir(parents=True, exist_ok=True)
        try:
            with self.assertRaises(FileExistsError):
                validate_output_directory(existing_dir, ROOT)
        finally:
            if existing_dir.exists():
                existing_dir.rmdir()

        valid_target = runs_dir / "_temp_test_nonexistent_valid"
        out = validate_output_directory(valid_target, ROOT)
        self.assertEqual(out, valid_target.resolve())

    # 3. Invalid YOLO labels (contract is exactly 5 tokens)
    def test_invalid_yolo_labels_rejected(self) -> None:
        w, h = 640, 480

        # Valid line
        valid_box = parse_yolo_line("0 0.5 0.5 0.2 0.2", 1, w, h)
        self.assertEqual(valid_box["class_id"], 0)
        self.assertAlmostEqual(valid_box["min_side"], 0.2 * 480)

        # Extra tokens (> 5 tokens must be rejected!)
        with self.assertRaises(ValueError):
            parse_yolo_line("0 0.5 0.5 0.2 0.2 0.9", 1, w, h)
        with self.assertRaises(ValueError):
            parse_yolo_line("0 0.5 0.5 0.2 0.2 extra", 1, w, h)

        # Fewer than 5 tokens
        with self.assertRaises(ValueError):
            parse_yolo_line("0 0.5 0.5 0.2", 1, w, h)

        # Class not 0 or 1
        with self.assertRaises(ValueError):
            parse_yolo_line("2 0.5 0.5 0.2 0.2", 1, w, h)
        with self.assertRaises(ValueError):
            parse_yolo_line("-1 0.5 0.5 0.2 0.2", 1, w, h)

        # Non-finite coordinates
        with self.assertRaises(ValueError):
            parse_yolo_line("0 nan 0.5 0.2 0.2", 1, w, h)
        with self.assertRaises(ValueError):
            parse_yolo_line("0 0.5 inf 0.2 0.2", 1, w, h)

        # Out of bounds coordinates
        with self.assertRaises(ValueError):
            parse_yolo_line("0 1.5 0.5 0.2 0.2", 1, w, h)
        with self.assertRaises(ValueError):
            parse_yolo_line("0 0.5 0.5 0.0 0.2", 1, w, h)

    # 4. Stratum assignment
    def test_stratum_assignment(self) -> None:
        self.assertEqual(get_stratum_key(0, 10.0), "0_<16")
        self.assertEqual(get_stratum_key(0, 15.9), "0_<16")
        self.assertEqual(get_stratum_key(0, 16.0), "0_16-32")
        self.assertEqual(get_stratum_key(0, 31.9), "0_16-32")
        self.assertEqual(get_stratum_key(0, 32.0), "0_>=32")
        self.assertEqual(get_stratum_key(1, 8.0), "1_<16")
        self.assertEqual(get_stratum_key(1, 24.0), "1_16-32")
        self.assertEqual(get_stratum_key(1, 48.0), "1_>=32")

    # 5. Explicit regression: 8 large rows FIRST then 2 tiny rows
    def test_regression_8_large_first_then_2_tiny(self) -> None:
        dataset_dir = self.base_dir / "synth_regression"
        dataset_dir.mkdir(parents=True)
        img_w, img_h = 1000, 1000

        dummy_img = Image.new("RGB", (img_w, img_h), color=(100, 100, 100))
        img_rel = "reg_1.jpg"
        lbl_rel = "reg_1.txt"
        dummy_img.save(dataset_dir / img_rel)

        # Label file with 8 large rows FIRST, then 2 tiny rows
        lines = [
            f"0 0.{i}0 0.{i}0 0.05 0.05" for i in range(1, 9)  # 8 large (50px >= 32px)
        ] + [
            "0 0.91 0.91 0.01 0.01",  # tiny 1 (10px < 16px)
            "0 0.95 0.95 0.01 0.01",  # tiny 2 (10px < 16px)
        ]
        lbl_text = "\n".join(lines) + "\n"
        (dataset_dir / lbl_rel).write_text(lbl_text, encoding="utf-8")

        train_items = [{
            "id": "item_reg",
            "image": img_rel,
            "label": lbl_rel,
            "width": img_w,
            "height": img_h,
        }]

        crops, avail, sel, _, _ = select_train_crops(
            train_items=train_items,
            dataset_root=dataset_dir,
            train_per_stratum=100,
            seed=42,
            max_per_image_class=8,
        )

        # Availability must mean all valid boxes before caps
        self.assertEqual(avail["0_<16"], 2)
        self.assertEqual(avail["0_>=32"], 8)
        self.assertEqual(avail["0_16-32"], 0)

        # Tiny selection must be nonzero!
        self.assertEqual(sel["0_<16"], 2)
        self.assertEqual(sel["0_>=32"], 6)

        # Total selected for image class must not exceed 8
        total_selected = sel["0_<16"] + sel["0_>=32"]
        self.assertEqual(total_selected, 8)
        self.assertLessEqual(total_selected, 8)

        # Verify all crops have valid weights
        self.assertEqual(len(crops), 8 * 3)

    # 6. Global quota, shared cap across size groups, and determinism
    def test_global_quota_shared_cap_and_determinism(self) -> None:
        dataset_dir = self.base_dir / "synth_determinism"
        dataset_dir.mkdir(parents=True)
        img_w, img_h = 1000, 1000

        dummy_img = Image.new("RGB", (img_w, img_h), color=(120, 120, 120))
        img_rel = "det.jpg"
        lbl_rel = "det.txt"
        dummy_img.save(dataset_dir / img_rel)

        # 5 tiny, 5 medium, 5 large
        lines = (
            [f"0 0.{i}1 0.{i}1 0.01 0.01" for i in range(1, 6)]
            + [f"0 0.{i}3 0.{i}3 0.02 0.02" for i in range(1, 6)]
            + [f"0 0.{i}5 0.{i}5 0.05 0.05" for i in range(1, 6)]
        )
        (dataset_dir / lbl_rel).write_text("\n".join(lines) + "\n", encoding="utf-8")

        train_items = [{
            "id": "det_item",
            "image": img_rel,
            "label": lbl_rel,
            "width": img_w,
            "height": img_h,
        }]

        # Test shared cap of 8 across size groups
        crops1, avail1, sel1, _, _ = select_train_crops(
            train_items=train_items,
            dataset_root=dataset_dir,
            train_per_stratum=100,
            seed=42,
            max_per_image_class=8,
        )
        total_sel = sum(sel1.values())
        self.assertEqual(total_sel, 8)

        # Test global stratum quota (train_per_stratum=2)
        _, _, sel_quota, _, _ = select_train_crops(
            train_items=train_items,
            dataset_root=dataset_dir,
            train_per_stratum=2,
            seed=42,
            max_per_image_class=8,
        )
        for s_key, count in sel_quota.items():
            self.assertLessEqual(count, 2)

        # Test determinism: second run produces exact same crops
        crops2, avail2, sel2, _, _ = select_train_crops(
            train_items=train_items,
            dataset_root=dataset_dir,
            train_per_stratum=100,
            seed=42,
            max_per_image_class=8,
        )
        self.assertEqual(sel1, sel2)
        self.assertEqual(len(crops1), len(crops2))
        for c1, c2 in zip(crops1, crops2):
            self.assertEqual(c1["crop_box"], c2["crop_box"])
            self.assertEqual(c1["expansion"], c2["expansion"])
            self.assertEqual(c1["line_idx"], c2["line_idx"])

    # 7. Provenance & integrity validation: label sha256, class_counts, image sha256 & dimensions
    def test_provenance_and_label_validation(self) -> None:
        dataset_dir = self.base_dir / "synth_integrity"
        dataset_dir.mkdir(parents=True)
        img_w, img_h = 200, 200

        dummy_img = Image.new("RGB", (img_w, img_h), color=(200, 200, 200))
        img_rel = "integ.jpg"
        lbl_rel = "integ.txt"
        dummy_img.save(dataset_dir / img_rel)

        lbl_content = "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n"
        raw_lbl_bytes = lbl_content.encode("utf-8")
        (dataset_dir / lbl_rel).write_bytes(raw_lbl_bytes)
        correct_lbl_sha = hashlib.sha256(raw_lbl_bytes).hexdigest()

        raw_img_bytes = (dataset_dir / img_rel).read_bytes()
        correct_img_sha = hashlib.sha256(raw_img_bytes).hexdigest()

        # Valid item with sha256 alias and class_counts
        valid_item = {
            "id": "integ_1",
            "image": img_rel,
            "label": lbl_rel,
            "width": img_w,
            "height": img_h,
            "sha256": correct_img_sha,
            "label_sha256": correct_lbl_sha,
            "class_counts": {"0": 1, "1": 1},
        }

        # Mismatched label_sha256 raises ValueError
        bad_lbl_item = dict(valid_item, label_sha256="deadbeef" * 8)
        with self.assertRaises(ValueError) as cm:
            select_train_crops([bad_lbl_item], dataset_dir)
        self.assertIn("Label SHA256 mismatch", str(cm.exception))

        # Mismatched class_counts raises ValueError
        bad_counts_item = dict(valid_item, class_counts={"0": 2, "1": 1})
        with self.assertRaises(ValueError) as cm:
            select_train_crops([bad_counts_item], dataset_dir)
        self.assertIn("Class 0 count mismatch", str(cm.exception))

        # Mismatched image sha256 during encoding raises ValueError
        crops, _, _, _, _ = select_train_crops([valid_item], dataset_dir)
        bad_crops = [dict(c, expected_image_sha256="wronghash" * 7) for c in crops]

        class DummyEncoder:
            def encode_image(self, t: torch.Tensor) -> torch.Tensor:
                return torch.ones((t.shape[0], 512), dtype=torch.float32)

        def dummy_pre(im: Image.Image) -> torch.Tensor:
            return torch.zeros((3, 224, 224), dtype=torch.float32)

        with self.assertRaises(ValueError) as cm:
            encode_crops_streaming(bad_crops, dataset_dir, DummyEncoder(), dummy_pre, device="cpu")
        self.assertIn("Image SHA256 mismatch", str(cm.exception))

        # Mismatched dimensions during encoding raises ValueError
        bad_dim_crops = [dict(c, img_w=999) for c in crops]
        with self.assertRaises(ValueError) as cm:
            encode_crops_streaming(bad_dim_crops, dataset_dir, DummyEncoder(), dummy_pre, device="cpu")
        self.assertIn("Image width mismatch", str(cm.exception))

    # 8. Grouped probabilities validation
    def test_grouped_probabilities_validation(self) -> None:
        base_crops = [
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.0},
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.12},
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.25},
        ]
        valid_probs = [0.35, 0.85, 0.90]

        # Valid grouping
        grouped = group_val_predictions(base_crops, valid_probs)
        self.assertEqual(len(grouped), 1)
        self.assertAlmostEqual(grouped[0]["p_min"], 0.35)
        self.assertAlmostEqual(grouped[0]["p_median"], 0.85)

        # Length mismatch
        with self.assertRaises(ValueError):
            group_val_predictions(base_crops, [0.5, 0.6])

        # Non-finite or out-of-range probability
        with self.assertRaises(ValueError):
            group_val_predictions(base_crops, [0.35, float("nan"), 0.90])
        with self.assertRaises(ValueError):
            group_val_predictions(base_crops, [0.35, -0.1, 0.90])
        with self.assertRaises(ValueError):
            group_val_predictions(base_crops, [0.35, 1.2, 0.90])

        # Duplicate context expansion on same base box
        dup_crops = [
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.0},
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.0},
        ]
        with self.assertRaises(ValueError):
            group_val_predictions(dup_crops, [0.35, 0.85], expected_contexts=None)

        # Conflicting class_id on same base box
        conflict_crops = [
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.0},
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 1, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.12},
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.25},
        ]
        with self.assertRaises(ValueError):
            group_val_predictions(conflict_crops, [0.3, 0.4, 0.5])

        # Missing required context from [0.0, 0.12, 0.25]
        missing_context_crops = [
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.0},
            {"image_id": "img1", "image_rel": "img1.jpg", "line_idx": 0, "class_id": 0, "base_box": [10, 10, 30, 30], "min_side": 20, "stratum": "0_16-32", "expansion": 0.12},
        ]
        with self.assertRaises(ValueError):
            group_val_predictions(missing_context_crops, [0.35, 0.85])

    # 9. Undefined binary metrics return None
    def test_undefined_binary_metrics_return_none(self) -> None:
        metrics_no_hat = compute_binary_metrics([1, 1, 1], [1, 1, 1])
        self.assertIsNone(metrics_no_hat["hardhat_recall"])
        self.assertIsNone(metrics_no_hat["hardhat_precision"])
        self.assertEqual(metrics_no_hat["tn"], 3)
        self.assertAlmostEqual(metrics_no_hat["nonhardhat_recall"], 1.0)

        metrics_no_person = compute_binary_metrics([0, 0], [0, 0])
        self.assertIsNone(metrics_no_person["nonhardhat_recall"])
        self.assertIsNone(metrics_no_person["nonhardhat_far"])
        self.assertEqual(metrics_no_person["tp"], 2)
        self.assertAlmostEqual(metrics_no_person["hardhat_recall"], 1.0)

    # 10. Threshold selection on Val reports targets for BOTH class 0 and class 1
    def test_threshold_selection_on_val(self) -> None:
        grouped_boxes = [
            {"image_id": "1", "line_idx": 0, "class_id": 0, "p_min": 0.95, "min_side": 25.0},
            {"image_id": "1", "line_idx": 1, "class_id": 0, "p_min": 0.92, "min_side": 12.0},
            {"image_id": "1", "line_idx": 2, "class_id": 1, "p_min": 0.10, "min_side": 35.0},
            {"image_id": "1", "line_idx": 3, "class_id": 1, "p_min": 0.15, "min_side": 14.0},
        ]
        thresh, metrics, target_status = optimize_threshold_val(grouped_boxes, group_key="p_min", target_pr=0.93)
        self.assertTrue(0.05 <= thresh <= 0.95)
        self.assertIn("class0_hardhat", target_status)
        self.assertIn("class1_person", target_status)
        self.assertIn("all_targets_met", target_status)

        self.assertTrue(target_status["class0_hardhat"]["precision_met"])
        self.assertTrue(target_status["class0_hardhat"]["recall_met"])
        self.assertTrue(target_status["class1_person"]["precision_met"])
        self.assertTrue(target_status["class1_person"]["recall_met"])
        self.assertTrue(target_status["all_targets_met"])

    # 11. Strengthened Test Access Spy: verifies Test split rows or files are NEVER opened or accessed
    def test_access_spy_confirms_no_test_files_opened(self) -> None:
        dataset_dir = self.base_dir / "spy_dataset"
        dataset_dir.mkdir(parents=True)

        (dataset_dir / "train.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)
        (dataset_dir / "train.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        (dataset_dir / "val.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)
        (dataset_dir / "val.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        # Test files - MUST NEVER BE TOUCHED
        (dataset_dir / "test.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)
        (dataset_dir / "test.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        manifest = [
            {"id": "tr1", "split": "train", "image": "train.jpg", "label": "train.txt", "width": 100, "height": 100},
            {"id": "va1", "split": "val", "image": "val.jpg", "label": "val.txt", "width": 100, "height": 100},
            {"id": "te1", "split": "test", "image": "test.jpg", "label": "test.txt", "width": 100, "height": 100},
        ]
        manifest_file = dataset_dir / "manifest.json"
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

        with AccessSpy() as spy:
            by_split, m_sha, test_rows_filtered = load_manifest(manifest_file, dataset_dir)

        self.assertEqual(test_rows_filtered, 1)
        self.assertIn("train", by_split)
        self.assertIn("val", by_split)
        self.assertNotIn("test", by_split)

        test_file_opens = [
            p for p in spy.opened_paths
            if "test.jpg" in p.lower() or "test.txt" in p.lower()
        ]
        self.assertEqual(test_file_opens, [], f"Test files were opened: {test_file_opens}")

    # 12. End-to-end smoke test with mock CLIP encoder and synthetic dataset
    def test_smoke_training_pipeline_end_to_end(self) -> None:
        dataset_dir = self.base_dir / "smoke_dataset"
        dataset_dir.mkdir(parents=True)

        img1 = Image.new("RGB", (200, 200), color=(128, 128, 128))
        img1.save(dataset_dir / "tr_img.jpg")
        (dataset_dir / "tr_lbl.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n1 0.3 0.3 0.2 0.2\n", encoding="utf-8"
        )

        img2 = Image.new("RGB", (200, 200), color=(150, 150, 150))
        img2.save(dataset_dir / "va_img.jpg")
        (dataset_dir / "va_lbl.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n1 0.4 0.4 0.2 0.2\n", encoding="utf-8"
        )

        # Include test row to prove it is ignored
        (dataset_dir / "te_img.jpg").write_text("dummy", encoding="utf-8")
        (dataset_dir / "te_lbl.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

        manifest = [
            {"id": "tr1", "split": "train", "image": "tr_img.jpg", "label": "tr_lbl.txt", "width": 200, "height": 200},
            {"id": "va1", "split": "val", "image": "va_img.jpg", "label": "va_lbl.txt", "width": 200, "height": 200},
            {"id": "te1", "split": "test", "image": "te_img.jpg", "label": "te_lbl.txt", "width": 200, "height": 200},
        ]
        (dataset_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        class MockEncoder(torch.nn.Module):
            def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
                bs = tensors.shape[0]
                return torch.ones((bs, 512), dtype=torch.float32)

        def mock_preprocess(_: Image.Image) -> torch.Tensor:
            return torch.zeros((3, 224, 224), dtype=torch.float32)

        runs_output = ROOT / "runs" / f"_temp_smoke_{os.getpid()}"

        try:
            with patch("backend.supervised_head.load_clip_encoder") as mock_load:
                mock_load.return_value = (MockEncoder(), mock_preprocess, EXPECTED_CLIP_SHA256, {})
                with AccessSpy() as spy:
                    summary = run_training_pipeline(
                        dataset_path=dataset_dir,
                        output_path=runs_output,
                        device="cpu",
                        batch_size=8,
                        train_per_stratum=10,
                        val_per_image=4,
                        steps=10,
                        seed=42,
                    )

            self.assertTrue((runs_output / "head.json").is_file())
            self.assertTrue((runs_output / "summary.json").is_file())
            self.assertTrue((runs_output / "selected-crops.json").is_file())
            self.assertTrue((runs_output / "progress.json").is_file())

            head_data = json.loads((runs_output / "head.json").read_text(encoding="utf-8"))
            validated = validate_head_params(head_data)
            self.assertEqual(len(validated["coefficients"]), 512)
            self.assertTrue(0.0 <= validated["threshold"] <= 1.0)

            self.assertTrue(summary["noTestOpened"])
            self.assertEqual(summary["testRowsFilteredBeforeOpening"], 1)
            self.assertTrue(summary["noServingActivation"])
            self.assertIn("minimumGrouping", summary["valEvaluation"])
            self.assertIn("medianGrouping", summary["valEvaluation"])
            self.assertIn("target93", summary["valEvaluation"]["minimumGrouping"])
            self.assertIn("class0_hardhat", summary["valEvaluation"]["minimumGrouping"]["target93"])
            self.assertIn("class1_person", summary["valEvaluation"]["minimumGrouping"]["target93"])

            test_accesses = [f for f in spy.opened_paths if "te_img" in f or "te_lbl" in f]
            self.assertEqual(test_accesses, [], f"Test files were opened during training: {test_accesses}")

        finally:
            if runs_output.exists():
                shutil.rmtree(runs_output, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

