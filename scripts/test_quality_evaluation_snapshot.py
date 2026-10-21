"""Isolated unit tests for frozen quality evaluation snapshot recovery and reconstruction."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import yaml

from scripts.build_quality_report import atomic_json, digest
from scripts.complete_quality_evaluation import (
    load_or_reconstruct_manifest,
    reconstruct_metadata_from_args,
    recover_or_create_snapshot,
)


class TestQualityEvaluationSnapshot(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name).resolve()

        # Set up canonical SHWD dataset data.yaml
        self.data_yaml_path = self.root / "datasets/shwd_yolo_v1/data.yaml"
        self.data_yaml_path.parent.mkdir(parents=True, exist_ok=True)
        self.data_yaml_path.write_text("names:\n  0: hat\n  1: person\nnc: 2\n", encoding="utf-8")

        # Set up canonical original run directory
        self.orig_run_name = "yolo11n_shwd_full_20261019"
        self.original = self.root / "runs" / self.orig_run_name
        self.original_weights = self.original / "weights"
        self.original_weights.mkdir(parents=True, exist_ok=True)

        self.best_checkpoint = self.original_weights / "best.pt"
        self.checkpoint_content = b"SIMULATED_YOLO11N_CHECKPOINT_V1_VERIFIED100"
        self.best_checkpoint.write_bytes(self.checkpoint_content)
        self.expected_sha = hashlib.sha256(self.checkpoint_content).hexdigest()

        # Set up valid results.csv with 100 completed epochs
        self.results_csv = self.original / "results.csv"
        self._write_results_csv(self.results_csv, epochs=100)

        # Set up valid args.yaml
        self.args_yaml = self.original / "args.yaml"
        self._write_args_yaml(self.args_yaml)

        # Set up valid baseline resume result
        self.resume_dir = self.root / "docs/model-quality/yolo11_baseline_resume_20261021"
        self.resume_dir.mkdir(parents=True, exist_ok=True)
        self.resume_result_path = self.resume_dir / "result.json"
        self.resume_result = {
            "completed_epochs": 100,
            "additional_epochs": 30,
            "best_sha256": self.expected_sha,
            "original70rows_preserved": True,
            "autoactivated": False,
        }
        atomic_json(self.resume_result_path, self.resume_result)

        # Target snapshot folder
        self.snapshot_folder = self.root / "runs/quality_yolo11_100_20261021"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_results_csv(self, path: Path, epochs: int = 100):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "time", "train/box_loss", "train/cls_loss", "train/dfl_loss",
                             "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
                             "metrics/mAP50-95(B)", "val/box_loss", "val/cls_loss", "val/dfl_loss"])
            for ep in range(1, epochs + 1):
                writer.writerow([ep, 100.0 + ep, 1.5, 0.8, 1.0, 0.9, 0.85, 0.92, 0.60, 1.4, 0.7, 0.95])

    def _write_args_yaml(self, path: Path, **overrides):
        args = {
            "task": "detect",
            "mode": "train",
            "model": str(self.original / "weights/last.pt"),
            "data": str(self.data_yaml_path),
            "epochs": 100,
            "batch": 8,
            "imgsz": 640,
            "device": "0",
            "workers": 0,
            "project": str(self.root / "runs"),
            "name": self.orig_run_name,
            "seed": 42,
            "resume": str(self.original / "weights/last.pt"),
        }
        args.update(overrides)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(args), encoding="utf-8")

    # --- Missing Manifest Recovery Tests ---

    def test_reconstruct_metadata_from_args_yaml(self):
        """Reconstruct metadata ONLY from args.yaml when shwd-run.json is absent."""
        self.assertFalse((self.original / "shwd-run.json").is_file())
        manifest = reconstruct_metadata_from_args(
            original=self.original,
            resume_result=self.resume_result,
            resume_result_path=self.resume_result_path,
            root=self.root,
        )
        self.assertEqual(manifest["model"], "yolo11")
        self.assertEqual(manifest["variant"], "n")
        self.assertEqual(manifest["dataset"], "SHWD")
        self.assertTrue(manifest["completed"])
        self.assertEqual(manifest["epochsCompleted"], 100)
        self.assertEqual(manifest["weights"], "weights/best.pt")
        self.assertEqual(manifest["imgsz"], 640)
        self.assertEqual(manifest["batch"], 8)
        self.assertEqual(manifest["seed"], 42)
        self.assertEqual(manifest["sourceRun"], self.orig_run_name)
        # Verify no invented hardware or environment
        self.assertNotIn("environment", manifest)
        self.assertNotIn("hardware", manifest)
        # Verify provenance
        self.assertIn("provenance", manifest)
        prov = manifest["provenance"]
        self.assertEqual(prov["bestSha256"], self.expected_sha)
        self.assertEqual(prov["completedEpochs"], 100)
        self.assertTrue(prov["original70rowsPreserved"])
        self.assertEqual(prov["sourceRun"], self.orig_run_name)

    def test_recover_incomplete_snapshot_folder_missing_manifest(self):
        """Folder contains copied weights/results but no manifest; recover atomically."""
        # Simulate current state: weights/best.pt and results.csv exist, shwd-run.json absent
        (self.snapshot_folder / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.best_checkpoint, self.snapshot_folder / "weights/best.pt")
        shutil.copy2(self.results_csv, self.snapshot_folder / "results.csv")
        self.assertFalse((self.snapshot_folder / "shwd-run.json").is_file())

        manifest = reconstruct_metadata_from_args(
            original=self.original,
            resume_result=self.resume_result,
            resume_result_path=self.resume_result_path,
            root=self.root,
        )
        out = recover_or_create_snapshot(
            original=self.original,
            folder=self.snapshot_folder,
            manifest=manifest,
            expected_sha=self.expected_sha,
        )
        self.assertEqual(out, self.snapshot_folder)
        self.assertTrue((self.snapshot_folder / "shwd-run.json").is_file())
        recovered_manifest = json.loads((self.snapshot_folder / "shwd-run.json").read_text(encoding="utf-8"))
        self.assertEqual(recovered_manifest["completed"], True)
        self.assertEqual(recovered_manifest["dataset"], "SHWD")
        self.assertEqual(recovered_manifest["epochsCompleted"], 100)
        self.assertEqual(digest(self.snapshot_folder / "weights/best.pt"), self.expected_sha)
        self.assertEqual(digest(self.snapshot_folder / "results.csv"), digest(self.results_csv))

    def test_create_snapshot_when_target_does_not_exist(self):
        """Target folder does not exist; create folder, copy artifacts, write manifest."""
        self.assertFalse(self.snapshot_folder.exists())
        manifest = reconstruct_metadata_from_args(
            original=self.original,
            resume_result=self.resume_result,
            resume_result_path=self.resume_result_path,
            root=self.root,
        )
        recover_or_create_snapshot(
            original=self.original,
            folder=self.snapshot_folder,
            manifest=manifest,
            expected_sha=self.expected_sha,
        )
        self.assertTrue((self.snapshot_folder / "weights/best.pt").is_file())
        self.assertTrue((self.snapshot_folder / "results.csv").is_file())
        self.assertTrue((self.snapshot_folder / "shwd-run.json").is_file())
        self.assertEqual(digest(self.snapshot_folder / "weights/best.pt"), self.expected_sha)

    # --- Refusal Tests: Mismatching Dataset, Checkpoint, History, Model ---

    def test_refuse_mismatching_dataset_path(self):
        """Refuse when data in args.yaml does not resolve to datasets/shwd_yolo_v1/data.yaml."""
        other_data = self.root / "datasets/other/data.yaml"
        other_data.parent.mkdir(parents=True, exist_ok=True)
        other_data.write_text("names: [a]\n", encoding="utf-8")
        self._write_args_yaml(self.args_yaml, data=str(other_data))

        with self.assertRaises(ValueError) as ctx:
            reconstruct_metadata_from_args(
                original=self.original,
                resume_result=self.resume_result,
                resume_result_path=self.resume_result_path,
                root=self.root,
            )
        self.assertIn("does not resolve to", str(ctx.exception))

    def test_refuse_mismatching_checkpoint_in_resume_result(self):
        """Refuse when resume result best_sha256 does not match actual best.pt digest."""
        bad_resume = dict(self.resume_result, best_sha256="0000000000000000000000000000000000000000000000000000000000000000")
        with self.assertRaises(ValueError) as ctx:
            reconstruct_metadata_from_args(
                original=self.original,
                resume_result=bad_resume,
                resume_result_path=self.resume_result_path,
                root=self.root,
            )
        self.assertIn("does not match best.pt sha", str(ctx.exception))

    def test_refuse_conflicting_checkpoint_in_snapshot_folder(self):
        """Refuse when snapshot folder already contains a different checkpoint digest."""
        (self.snapshot_folder / "weights").mkdir(parents=True, exist_ok=True)
        (self.snapshot_folder / "weights/best.pt").write_bytes(b"CONFLICTING_FOREIGN_CHECKPOINT")
        manifest = reconstruct_metadata_from_args(
            original=self.original,
            resume_result=self.resume_result,
            resume_result_path=self.resume_result_path,
            root=self.root,
        )
        with self.assertRaises(ValueError) as ctx:
            recover_or_create_snapshot(
                original=self.original,
                folder=self.snapshot_folder,
                manifest=manifest,
                expected_sha=self.expected_sha,
            )
        self.assertIn("Conflicting checkpoint digest", str(ctx.exception))
        # Ensure checkpoint was never overwritten
        self.assertEqual((self.snapshot_folder / "weights/best.pt").read_bytes(), b"CONFLICTING_FOREIGN_CHECKPOINT")

    def test_refuse_conflicting_results_csv_in_snapshot_folder(self):
        """Refuse when snapshot folder already contains a different results.csv digest."""
        (self.snapshot_folder / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.best_checkpoint, self.snapshot_folder / "weights/best.pt")
        (self.snapshot_folder / "results.csv").write_text("epoch,loss\n1,999.0\n", encoding="utf-8")
        manifest = reconstruct_metadata_from_args(
            original=self.original,
            resume_result=self.resume_result,
            resume_result_path=self.resume_result_path,
            root=self.root,
        )
        with self.assertRaises(ValueError) as ctx:
            recover_or_create_snapshot(
                original=self.original,
                folder=self.snapshot_folder,
                manifest=manifest,
                expected_sha=self.expected_sha,
            )
        self.assertIn("Conflicting results.csv digest", str(ctx.exception))

    def test_refuse_incomplete_epochs_in_resume_result(self):
        """Refuse when completed_epochs != 100 in resume result."""
        bad_resume = dict(self.resume_result, completed_epochs=70)
        with self.assertRaises(ValueError) as ctx:
            reconstruct_metadata_from_args(
                original=self.original,
                resume_result=bad_resume,
                resume_result_path=self.resume_result_path,
                root=self.root,
            )
        self.assertIn("Expected completed_epochs=100", str(ctx.exception))

    def test_refuse_unpreserved_70_rows_in_resume_result(self):
        """Refuse when original70rows_preserved is not True."""
        bad_resume = dict(self.resume_result, original70rows_preserved=False)
        with self.assertRaises(ValueError) as ctx:
            reconstruct_metadata_from_args(
                original=self.original,
                resume_result=bad_resume,
                resume_result_path=self.resume_result_path,
                root=self.root,
            )
        self.assertIn("Expected original70rows_preserved=True", str(ctx.exception))

    def test_refuse_results_csv_with_fewer_than_100_epochs(self):
        """Refuse when results.csv contains fewer than 100 epochs."""
        self._write_results_csv(self.results_csv, epochs=70)
        with self.assertRaises(ValueError) as ctx:
            reconstruct_metadata_from_args(
                original=self.original,
                resume_result=self.resume_result,
                resume_result_path=self.resume_result_path,
                root=self.root,
            )
        self.assertIn("Expected results.csv with exactly 100 completed epochs", str(ctx.exception))

    def test_refuse_task_not_detect(self):
        """Refuse when task in args.yaml is not detect."""
        self._write_args_yaml(self.args_yaml, task="segment")
        with self.assertRaises(ValueError) as ctx:
            reconstruct_metadata_from_args(
                original=self.original,
                resume_result=self.resume_result,
                resume_result_path=self.resume_result_path,
                root=self.root,
            )
        self.assertIn("Expected task 'detect'", str(ctx.exception))

    def test_refuse_model_family_not_yolo11(self):
        """Refuse when source run name is not YOLO11 family."""
        v8_original = self.root / "runs/yolov8n_shwd_full_20261019"
        v8_original.mkdir(parents=True, exist_ok=True)
        (v8_original / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.best_checkpoint, v8_original / "weights/best.pt")
        shutil.copy2(self.results_csv, v8_original / "results.csv")
        self._write_args_yaml(v8_original / "args.yaml", name="yolov8n_shwd_full_20261019")

        with self.assertRaises(ValueError) as ctx:
            reconstruct_metadata_from_args(
                original=v8_original,
                resume_result=self.resume_result,
                resume_result_path=self.resume_result_path,
                root=self.root,
            )
        self.assertIn("Source run name", str(ctx.exception))

    def test_refuse_variant_not_n(self):
        """Refuse when variant inferred from source run name is not n."""
        s_original = self.root / "runs/yolo11s_shwd_full_20261019"
        s_original.mkdir(parents=True, exist_ok=True)
        (s_original / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.best_checkpoint, s_original / "weights/best.pt")
        shutil.copy2(self.results_csv, s_original / "results.csv")
        self._write_args_yaml(s_original / "args.yaml", name="yolo11s_shwd_full_20261019")

        with self.assertRaises(ValueError) as ctx:
            reconstruct_metadata_from_args(
                original=s_original,
                resume_result=self.resume_result,
                resume_result_path=self.resume_result_path,
                root=self.root,
            )
        self.assertIn("Expected variant 'n'", str(ctx.exception))

    # --- Idempotency and Existing Manifest Preservation ---

    def test_existing_completed_snapshot_reuse(self):
        """Normal idempotency: completed snapshot with matching evidence is reused without overwrite."""
        (self.snapshot_folder / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.best_checkpoint, self.snapshot_folder / "weights/best.pt")
        shutil.copy2(self.results_csv, self.snapshot_folder / "results.csv")
        manifest = reconstruct_metadata_from_args(
            original=self.original,
            resume_result=self.resume_result,
            resume_result_path=self.resume_result_path,
            root=self.root,
        )
        atomic_json(self.snapshot_folder / "shwd-run.json", manifest)

        mtime_before = (self.snapshot_folder / "shwd-run.json").stat().st_mtime_ns
        out = recover_or_create_snapshot(
            original=self.original,
            folder=self.snapshot_folder,
            manifest=manifest,
            expected_sha=self.expected_sha,
        )
        self.assertEqual(out, self.snapshot_folder)
        mtime_after = (self.snapshot_folder / "shwd-run.json").stat().st_mtime_ns
        self.assertEqual(mtime_before, mtime_after)

    def test_existing_snapshot_conflicting_manifest_refusal(self):
        """Never overwrite a manifest from different evidence."""
        (self.snapshot_folder / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.best_checkpoint, self.snapshot_folder / "weights/best.pt")
        shutil.copy2(self.results_csv, self.snapshot_folder / "results.csv")
        conflicting_manifest = {
            "model": "yolov8",
            "variant": "s",
            "dataset": "FOREIGN_DATASET",
            "completed": True,
            "epochsCompleted": 50,
        }
        atomic_json(self.snapshot_folder / "shwd-run.json", conflicting_manifest)

        manifest = reconstruct_metadata_from_args(
            original=self.original,
            resume_result=self.resume_result,
            resume_result_path=self.resume_result_path,
            root=self.root,
        )
        with self.assertRaises(ValueError) as ctx:
            recover_or_create_snapshot(
                original=self.original,
                folder=self.snapshot_folder,
                manifest=manifest,
                expected_sha=self.expected_sha,
            )
        self.assertIn("conflicts with expected evidence", str(ctx.exception))
        # Ensure manifest was NOT overwritten
        self.assertEqual(
            json.loads((self.snapshot_folder / "shwd-run.json").read_text(encoding="utf-8"))["model"],
            "yolov8",
        )

    def test_existing_manifest_preserved_normally(self):
        """When original run already has shwd-run.json, preserve it normally."""
        orig_manifest = {
            "model": "yolo11",
            "variant": "n",
            "dataset": "SHWD",
            "epochs": 70,
            "completed": False,
            "customSetting": "preserved_val",
        }
        atomic_json(self.original / "shwd-run.json", orig_manifest)

        loaded = load_or_reconstruct_manifest(
            original=self.original,
            resume_result=self.resume_result,
            resume_result_path=self.resume_result_path,
            root=self.root,
        )
        self.assertTrue(loaded["completed"])
        self.assertEqual(loaded["epochsCompleted"], 100)
        self.assertEqual(loaded["epochs"], 100)
        self.assertEqual(loaded["customSetting"], "preserved_val")


    def test_duplicate_epoch_history_rejected(self):
        rows = self.results_csv.read_text(encoding="utf-8").splitlines()
        rows[1] = rows[2]
        self.results_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            reconstruct_metadata_from_args(self.original, self.resume_result, root=self.root)

    def test_original_checkpoint_must_match_expected_digest(self):
        with self.assertRaises(ValueError):
            recover_or_create_snapshot(self.original, self.snapshot_folder, {}, "0" * 64)
        self.assertFalse(self.snapshot_folder.exists())

    def test_existing_snapshot_different_image_size_rejected(self):
        manifest = reconstruct_metadata_from_args(self.original, self.resume_result, root=self.root)
        recover_or_create_snapshot(self.original, self.snapshot_folder, manifest, self.expected_sha)
        manifest["imgsz"] = 320
        with self.assertRaises(ValueError):
            recover_or_create_snapshot(self.original, self.snapshot_folder, manifest, self.expected_sha)
        self.assertEqual(json.loads((self.snapshot_folder / "shwd-run.json").read_text())["imgsz"], 640)


if __name__ == "__main__":
    unittest.main()
