"""Unit tests for evaluate_serving_pipeline.py.

Fast, isolated tests avoiding real model weights, CUDA leases, or heavy inference.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_serving_pipeline import (
    EXPECTED_SPLIT_COUNTS,
    compute_p95,
    compute_summary_and_metrics,
    load_and_recover_journal,
    load_and_validate_manifest,
    normalize_device_arg,
    sanitize_for_json,
    select_cohort,
    validate_detections,
    validate_resume_config,
    write_status,
)


class TestEvaluateServingPipeline(unittest.TestCase):
    def test_compute_p95_and_sanitize(self):
        self.assertIsNone(compute_p95([]))
        self.assertEqual(compute_p95([10.0]), 10.0)
        vals = [float(i) for i in range(1, 101)]
        p95 = compute_p95(vals)
        self.assertIsNotNone(p95)
        self.assertAlmostEqual(p95, 95.05, places=1)

        payload = {
            "valid": 12.5,
            "nan": float("nan"),
            "inf": float("inf"),
            "nested": [1.0, float("-inf"), {"inner_nan": float("nan")}],
        }
        sanitized = sanitize_for_json(payload)
        self.assertEqual(sanitized["valid"], 12.5)
        self.assertIsNone(sanitized["nan"])
        self.assertIsNone(sanitized["inf"])
        self.assertIsNone(sanitized["nested"][1])
        self.assertIsNone(sanitized["nested"][2]["inner_nan"])
        # Strict serialization test
        serialized = json.dumps(sanitized, allow_nan=False)
        self.assertIn('"nan": null', serialized)

    def test_normalize_device_arg(self):
        env_dev, torch_dev, is_gpu = normalize_device_arg("cpu")
        self.assertEqual(env_dev, "cpu")
        self.assertEqual(torch_dev, "cpu")
        self.assertFalse(is_gpu)

        env_dev, torch_dev, is_gpu = normalize_device_arg("0")
        self.assertEqual(env_dev, "0")
        self.assertEqual(torch_dev, "cuda:0")
        self.assertTrue(is_gpu)

        env_dev, torch_dev, is_gpu = normalize_device_arg("cuda:0")
        self.assertEqual(env_dev, "0")
        self.assertEqual(torch_dev, "cuda:0")
        self.assertTrue(is_gpu)

        with self.assertRaises(ValueError):
            normalize_device_arg("tpu")

    def test_validate_detections_contract(self):
        # Valid detections
        valid = [
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.85},
            {"box": [60.0, 60.0, 90.0, 90.0], "classId": 1, "confidence": 0.50},
        ]
        self.assertEqual(len(validate_detections(valid)), 2)

        # Empty detections is valid
        self.assertEqual(validate_detections([]), [])

        # Invalid classId
        with self.assertRaises(ValueError):
            validate_detections([{"box": [10, 10, 50, 50], "classId": 2, "confidence": 0.8}])

        # Non-finite confidence
        with self.assertRaises(ValueError):
            validate_detections([{"box": [10, 10, 50, 50], "classId": 0, "confidence": float("nan")}])

        # Negative / inverted coordinates
        with self.assertRaises(ValueError):
            validate_detections([{"box": [50, 50, 10, 10], "classId": 0, "confidence": 0.8}])

        # Malformed box
        with self.assertRaises(ValueError):
            validate_detections([{"box": [10, 10, 50], "classId": 0, "confidence": 0.8}])

    def test_load_and_validate_manifest_counts_and_uniqueness(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            dataset_dir = tmppath / "dataset"
            dataset_dir.mkdir()
            manifest_csv = tmppath / "split_manifest.csv"

            # Create mock dataset files for 6300 train, 1350 val, 1350 test
            rows = []
            for i in range(6300):
                rows.append({"id": f"tr_{i}", "split": "train", "output_image": "images/train/1.jpg", "output_label": "labels/train/1.txt"})
            for i in range(1350):
                rows.append({"id": f"va_{i}", "split": "val", "output_image": "images/val/1.jpg", "output_label": "labels/val/1.txt"})
            for i in range(1350):
                rows.append({"id": f"te_{i}", "split": "test", "output_image": "images/test/1.jpg", "output_label": "labels/test/1.txt"})

            with manifest_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerows(rows)

            parsed = load_and_validate_manifest(dataset_dir, manifest_csv)
            self.assertEqual(len(parsed), 9000)

            # Test duplicate ID failure
            rows_dup = list(rows)
            rows_dup[1]["id"] = rows_dup[0]["id"]
            with manifest_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerows(rows_dup)

            with self.assertRaises(ValueError):
                load_and_validate_manifest(dataset_dir, manifest_csv)

            # Test split count mismatch failure
            with manifest_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerows(rows[:-1])  # 8999 rows

            with self.assertRaises(ValueError):
                load_and_validate_manifest(dataset_dir, manifest_csv)

    def test_path_traversal_rejection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            dataset_dir = tmppath / "dataset"
            dataset_dir.mkdir()
            manifest_csv = tmppath / "split_manifest.csv"

            rows = [
                {"id": "tr_0", "split": "train", "output_image": "../escape.jpg", "output_label": "labels/train/1.txt"}
            ]
            with manifest_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "split", "output_image", "output_label"])
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaises(ValueError):
                load_and_validate_manifest(dataset_dir, manifest_csv)

    def test_deterministic_selection_and_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = Path(tmpdir)
            manifest_rows = []
            for i in range(20):
                img_rel = f"img_{i}.jpg"
                lbl_rel = f"lbl_{i}.txt"
                (dataset_dir / img_rel).write_text("fake_image", encoding="utf-8")
                (dataset_dir / lbl_rel).write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
                manifest_rows.append({
                    "id": f"val_{i}",
                    "split": "val",
                    "output_image": img_rel,
                    "output_label": lbl_rel,
                })

            # Check deterministic selection with same seed
            c1 = select_cohort(manifest_rows, "val", seed=42, limit=5, dataset_dir=dataset_dir)
            c2 = select_cohort(manifest_rows, "val", seed=42, limit=5, dataset_dir=dataset_dir)
            self.assertEqual([r["id"] for r in c1], [r["id"] for r in c2])
            self.assertEqual(len(c1), 5)

            # Check different seed produces different ordering
            c3 = select_cohort(manifest_rows, "val", seed=999, limit=5, dataset_dir=dataset_dir)
            self.assertNotEqual([r["id"] for r in c1], [r["id"] for r in c3])

            # Zero selected rows fails
            with self.assertRaises(ValueError):
                select_cohort(manifest_rows, "test", seed=42, limit=5, dataset_dir=dataset_dir)

    def test_journal_partial_tail_recovery(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "predictions.jsonl"

            rec1 = {
                "model": "yolov8",
                "pipeline": "baseline",
                "image_id": "val_1",
                "detections": [],
                "metrics": {"gt_count": 0},
            }
            rec2 = {
                "model": "yolov8",
                "pipeline": "baseline",
                "image_id": "val_2",
                "detections": [],
                "metrics": {"gt_count": 0},
            }

            # Write two valid records plus a trailing truncated line
            with jsonl_path.open("w", encoding="utf-8") as f:
                f.write(json.dumps(rec1) + "\n")
                f.write(json.dumps(rec2) + "\n")
                f.write('{"model": "yolov8", "pipeline": "base')  # partial line

            recovered, count = load_and_recover_journal(jsonl_path)
            self.assertEqual(count, 2)
            self.assertIn(("yolov8", "baseline", "val_1"), recovered)
            self.assertIn(("yolov8", "baseline", "val_2"), recovered)

            # Verify that the file was safely truncated to the valid lines
            content = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(content), 2)

    def test_journal_corrupted_middle_rejection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "predictions.jsonl"

            rec1 = {"model": "yolov8", "pipeline": "baseline", "image_id": "val_1", "detections": [], "metrics": {}}
            rec2 = {"model": "yolov8", "pipeline": "baseline", "image_id": "val_2", "detections": [], "metrics": {}}

            # Corrupted middle line
            with jsonl_path.open("w", encoding="utf-8") as f:
                f.write(json.dumps(rec1) + "\n")
                f.write('{"corrupted_json_middle\n')
                f.write(json.dumps(rec2) + "\n")

            with self.assertRaises(ValueError):
                load_and_recover_journal(jsonl_path)

    def test_journal_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "predictions.jsonl"
            rec1 = {"model": "yolov8", "pipeline": "baseline", "image_id": "val_1", "detections": [], "metrics": {}}

            with jsonl_path.open("w", encoding="utf-8") as f:
                f.write(json.dumps(rec1) + "\n")
                f.write(json.dumps(rec1) + "\n")

            with self.assertRaises(ValueError):
                load_and_recover_journal(jsonl_path)

    def test_resume_config_and_source_mismatch_rejection(self):
        saved_config = {
            "split": "val",
            "models": ["yolov8"],
            "pipelines": ["baseline"],
            "confidence": 0.35,
            "seed": 42,
            "limit": 10,
            "selected_ids": ["img_1", "img_2"],
            "hashes": {
                "active_registry": {"sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
            },
        }

        selected_cohort = [{"id": "img_1"}, {"id": "img_2"}]
        current_hashes = {
            "active_registry": {"sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
        }

        # Valid resume passes
        validate_resume_config(
            saved_config=saved_config,
            split="val",
            models=["yolov8"],
            pipelines=["baseline"],
            confidence=0.35,
            seed=42,
            limit=10,
            selected_cohort=selected_cohort,
            current_hashes=current_hashes,
        )

        # Mismatch split
        with self.assertRaises(ValueError):
            validate_resume_config(
                saved_config=saved_config,
                split="test",
                models=["yolov8"],
                pipelines=["baseline"],
                confidence=0.35,
                seed=42,
                limit=10,
                selected_cohort=selected_cohort,
                current_hashes=current_hashes,
            )

        # Mismatch confidence
        with self.assertRaises(ValueError):
            validate_resume_config(
                saved_config=saved_config,
                split="val",
                models=["yolov8"],
                pipelines=["baseline"],
                confidence=0.50,
                seed=42,
                limit=10,
                selected_cohort=selected_cohort,
                current_hashes=current_hashes,
            )

        # Drifted source SHA256
        drifted_hashes = {
            "active_registry": {"sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
        }
        with self.assertRaises(ValueError):
            validate_resume_config(
                saved_config=saved_config,
                split="val",
                models=["yolov8"],
                pipelines=["baseline"],
                confidence=0.35,
                seed=42,
                limit=10,
                selected_cohort=selected_cohort,
                current_hashes=drifted_hashes,
            )

    def test_summary_gating_incomplete_vs_complete(self):
        selected_cohort = [{"id": "img_1"}, {"id": "img_2"}]
        models = ["yolov8"]
        pipelines = ["baseline"]

        mock_record_1 = {
            "model": "yolov8",
            "pipeline": "baseline",
            "image_id": "img_1",
            "local_infer_call_latency_ms": 25.0,
            "response_latency_ms": 24.5,
            "metrics": {
                "gt_count": 1, "gt_0": 1, "gt_1": 0, "pred_count": 1, "pred_0": 1, "pred_1": 0,
                "loc_matched": 1, "loc_precision": 1.0, "loc_recall": 1.0,
                "tp_0": 1, "fp_0": 0, "fn_0": 0, "p_0": 1.0, "r_0": 1.0, "f1_0": 1.0,
                "tp_1": 0, "fp_1": 0, "fn_1": 0, "p_1": None, "r_1": None, "f1_1": None,
                "confusion_matrix": {
                    "gt_0": {"pred_0": 1, "pred_1": 0, "background": 0},
                    "gt_1": {"pred_0": 0, "pred_1": 0, "background": 0},
                    "background": {"pred_0": 0, "pred_1": 0, "background": 0},
                },
                "wrong_hardhat_on_matched_nonhardhat": 0,
                "wrong_hardhat_per_negative_head": None,
                "unmatched_hardhat": 0,
                "total_false_hardhat": 0,
            },
        }

        # Incomplete run (only 1 of 2 images finished)
        incomplete_summary, _ = compute_summary_and_metrics(
            records=[mock_record_1],
            models=models,
            pipelines=pipelines,
            split="val",
            seed=42,
            limit=2,
            selected_cohort=selected_cohort,
            confidence=0.35,
            device="cpu",
            threads=4,
            warmup_latencies={("yolov8", "baseline"): 30.0},
            hashes_verified=False,
            total_wall_time=1.0,
            is_complete=False,
        )
        self.assertFalse(incomplete_summary["complete"])
        self.assertFalse(incomplete_summary["independentTest"])
        self.assertIn("diagnostic", incomplete_summary["independentTestNote"])

        mock_record_2 = dict(mock_record_1)
        mock_record_2["image_id"] = "img_2"

        # Complete run (all 2 images finished, hashes verified)
        complete_summary, _ = compute_summary_and_metrics(
            records=[mock_record_1, mock_record_2],
            models=models,
            pipelines=pipelines,
            split="val",
            seed=42,
            limit=2,
            selected_cohort=selected_cohort,
            confidence=0.35,
            device="cpu",
            threads=4,
            warmup_latencies={("yolov8", "baseline"): 30.0},
            hashes_verified=True,
            total_wall_time=2.0,
            is_complete=True,
        )
        self.assertTrue(complete_summary["complete"])
        self.assertFalse(complete_summary["independentTest"])

    def test_write_status_atomic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            status_p = Path(tmpdir) / "status.json"
            write_status(
                status_path=status_p,
                state="running",
                records_complete=5,
                records_expected=10,
                current_model="yolov8",
                current_pipeline="baseline",
                current_image="val_10",
                elapsed_seconds=12.34,
                eta_seconds=12.34,
            )
            self.assertTrue(status_p.is_file())
            data = json.loads(status_p.read_text(encoding="utf-8"))
            self.assertEqual(data["state"], "running")
            self.assertFalse(data["complete"])
            self.assertEqual(data["records_complete"], 5)
            self.assertEqual(data["records_expected"], 10)


if __name__ == "__main__":
    unittest.main()
