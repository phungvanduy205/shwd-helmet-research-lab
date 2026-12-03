"""Unit tests for offline paired head-localization workflow (scripts/train_head_detectors.py).

Verifies:
- Strict counts, digest, and ontology checks
- single_cls=True and planned training hyperparameters
- Local generic source weights mapping and rejection of SHWD best.pt
- Dataset validation, bounded path traversal rejection, unique imageIDs, no unknown splits
- Summary manifest SHA verification before output writes
- Output directory overwrite prevention
- Clean dry-run execution without GPU or file creation
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from typing import Any

from scripts.train_head_detectors import (
    APPROXIMATE_ANNOTATION_WARNING,
    DEFAULT_DATASET,
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_TOTAL_ROWS,
    FROZEN_MANIFEST_SHA256,
    GENERIC_PRETRAINED_WEIGHTS,
    ROOT,
    check_output_dir,
    execute_dry_run,
    get_training_settings,
    parse_args,
    sha256_file,
    validate_dataset,
    validate_manifest,
    validate_source_weight,
    verify_trained_head_model,
)


def create_mock_dataset(
    base_dir: Path,
    splits: dict[str, int] | None = None,
    include_summary: bool = True,
    summary_digest_override: str | None = None,
    summary_splits_override: dict[str, int] | None = None,
    corrupt_image_path: str | None = None,
    corrupt_label_path: str | None = None,
    duplicate_image_id: bool = False,
    unknown_split_name: str | None = None,
) -> tuple[Path, str]:
    """Helper to construct a self-contained pure mock dataset fixture with bounded paths."""
    if splits is None:
        splits = {"train": 2, "val": 1, "test": 1}

    dataset_dir = base_dir / "mock_dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Create dummy data.yaml
    data_yaml = dataset_dir / "data.yaml"
    data_yaml.write_text(
        "names:\n  0: head\nnc: 1\ntrain: images/train\nval: images/val\ntest: images/test\n",
        encoding="utf-8",
    )

    rows = []
    headers = ["image_id", "split", "image", "label"]

    img_counter = 1
    for split_name, count in splits.items():
        effective_split = unknown_split_name if (unknown_split_name and split_name == "train") else split_name
        for i in range(count):
            img_id = "dup_id" if (duplicate_image_id and img_counter > 1) else f"img_{img_counter:04d}"
            img_rel = f"images/{split_name}/{img_id}.jpg"
            lbl_rel = f"labels/{split_name}/{img_id}.txt"

            if corrupt_image_path and img_counter == 1:
                img_rel = corrupt_image_path
            if corrupt_label_path and img_counter == 1:
                lbl_rel = corrupt_label_path

            # Create physical dummy image and label files if paths are bounded
            if not img_rel.startswith("..") and not Path(img_rel).is_absolute():
                full_img = dataset_dir / img_rel
                full_img.parent.mkdir(parents=True, exist_ok=True)
                full_img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32)  # Dummy JPEG magic

            if not lbl_rel.startswith("..") and not Path(lbl_rel).is_absolute():
                full_lbl = dataset_dir / lbl_rel
                full_lbl.parent.mkdir(parents=True, exist_ok=True)
                full_lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            rows.append({
                "image_id": img_id,
                "split": effective_split,
                "image": img_rel,
                "label": lbl_rel,
            })
            img_counter += 1

    manifest_csv = dataset_dir / "manifest.csv"
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    manifest_sha = sha256_file(manifest_csv)

    if include_summary:
        summary_path = dataset_dir / "summary.json"
        summary_payload = {
            "name": "mock_shwd",
            "manifest_digest": summary_digest_override or manifest_sha,
            "splits": summary_splits_override or splits,
            "total_images": len(rows),
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return dataset_dir, manifest_sha


class TestHeadDetectorsWorkflow(unittest.TestCase):
    """Test suite covering strict counts, digests, source weights, and settings."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_planned_training_settings(self) -> None:
        """Verify training settings enforce single_cls=True, workers=0, AdamW, and modest augmentations."""
        data_yaml = self.test_root / "data.yaml"
        settings = get_training_settings(
            data_yaml=data_yaml,
            epochs=12,
            batch=8,
            imgsz=640,
            device="0",
            project_dir=self.test_root / "output",
            run_name="yolov8",
        )

        self.assertTrue(settings["single_cls"], "single_cls must be True to map annotations to head class")
        self.assertEqual(settings["workers"], 0, "workers must be 0 for offline torchthreads control")
        self.assertEqual(settings["optimizer"], "AdamW", "optimizer must be AdamW")
        self.assertEqual(settings["lr0"], 0.001, "lr0 must be 0.001")
        self.assertEqual(settings["patience"], 0, "patience must be 0 to disable early stopping")
        self.assertFalse(settings["amp"], "amp must be False")
        self.assertEqual(settings["save_period"], 1, "save_period must be 1 (checkpoint each epoch)")
        self.assertTrue(settings["val"], "val must be True")
        self.assertEqual(settings["seed"], 42, "seed must be 42")
        self.assertTrue(settings["deterministic"], "deterministic must be True")
        self.assertFalse(settings["plots"], "plots must be False")

        # Verify modest augmentations
        self.assertEqual(settings["mosaic"], 0.5)
        self.assertEqual(settings["mixup"], 0.0)
        self.assertEqual(settings["copy_paste"], 0.0)
        self.assertEqual(settings["fliplr"], 0.5)
        self.assertEqual(settings["degrees"], 0.0)

    def test_approximate_annotation_warning_verbatim(self) -> None:
        """Verify the exact approximate annotation warning text is present."""
        expected_warning = (
            "Existing bbox definitions differ (some helmet-only vs whole head); "
            "this run is an approximate proposal experiment requiring box consistency review, "
            "not a proven perfect head dataset."
        )
        self.assertEqual(APPROXIMATE_ANNOTATION_WARNING, expected_warning)

    def test_manifest_validation_pure_fixture(self) -> None:
        """Verify manifest validation succeeds with valid fixture and custom expected counts."""
        splits = {"train": 3, "val": 2, "test": 1}
        ds_dir, manifest_sha = create_mock_dataset(self.test_root, splits=splits)

        meta = validate_manifest(
            manifest_path=ds_dir / "manifest.csv",
            dataset_root=ds_dir,
            expected_sha=manifest_sha,
            expected_counts=splits,
        )
        self.assertEqual(meta["split_counts"], splits)
        self.assertEqual(meta["total_rows"], 6)
        self.assertEqual(meta["unique_images"], 6)
        self.assertEqual(meta["manifest_sha"], manifest_sha)

    def test_strict_counts_enforcement(self) -> None:
        """Verify validator rejects manifests whose counts do not match expected split counts."""
        # Dataset has 2 train, 1 val, 1 test
        ds_dir, manifest_sha = create_mock_dataset(self.test_root, splits={"train": 2, "val": 1, "test": 1})

        # Expecting canonical 6300/1350/1350 should strictly fail
        with self.assertRaises(ValueError) as ctx:
            validate_manifest(
                manifest_path=ds_dir / "manifest.csv",
                dataset_root=ds_dir,
                expected_sha=manifest_sha,
                expected_counts=EXPECTED_SPLIT_COUNTS,
            )
        self.assertIn("counts mismatch", str(ctx.exception).lower())

    def test_manifest_sha_digest_mismatch(self) -> None:
        """Verify validator rejects manifest when actual SHA does not match expected SHA."""
        ds_dir, manifest_sha = create_mock_dataset(self.test_root)
        wrong_sha = "0" * 64

        with self.assertRaises(ValueError) as ctx:
            validate_manifest(
                manifest_path=ds_dir / "manifest.csv",
                dataset_root=ds_dir,
                expected_sha=wrong_sha,
                expected_counts={"train": 2, "val": 1, "test": 1},
            )
        self.assertIn("sha256 mismatch", str(ctx.exception).lower())

    def test_summary_manifest_digest_mismatch(self) -> None:
        """Verify validate_dataset rejects summary.json with mismatched manifest digest."""
        ds_dir, manifest_sha = create_mock_dataset(
            self.test_root,
            summary_digest_override="a" * 64,
        )

        with self.assertRaises(ValueError) as ctx:
            validate_dataset(
                dataset_dir=ds_dir,
                expected_manifest_sha=manifest_sha,
                expected_split_counts={"train": 2, "val": 1, "test": 1},
                require_summary=True,
            )
        self.assertIn("summary manifest digest mismatch", str(ctx.exception).lower())

    def test_missing_summary_json(self) -> None:
        """Verify validate_dataset raises FileNotFoundError if summary.json is absent when required."""
        ds_dir, manifest_sha = create_mock_dataset(self.test_root, include_summary=False)

        with self.assertRaises(FileNotFoundError) as ctx:
            validate_dataset(
                dataset_dir=ds_dir,
                expected_manifest_sha=manifest_sha,
                expected_split_counts={"train": 2, "val": 1, "test": 1},
                require_summary=True,
            )
        self.assertIn("missing required summary.json", str(ctx.exception).lower())

    def test_unknown_split_rejection(self) -> None:
        """Verify validator strictly rejects rows with unknown split names."""
        ds_dir, manifest_sha = create_mock_dataset(
            self.test_root,
            unknown_split_name="validation_extra",
        )

        with self.assertRaises(ValueError) as ctx:
            validate_manifest(
                manifest_path=ds_dir / "manifest.csv",
                dataset_root=ds_dir,
                expected_sha=manifest_sha,
                expected_counts={"train": 2, "val": 1, "test": 1},
            )
        self.assertIn("unknown or disallowed split", str(ctx.exception).lower())

    def test_duplicate_image_id_rejection(self) -> None:
        """Verify validator rejects manifests containing duplicate imageIDs."""
        ds_dir, manifest_sha = create_mock_dataset(
            self.test_root,
            duplicate_image_id=True,
        )

        with self.assertRaises(ValueError) as ctx:
            validate_manifest(
                manifest_path=ds_dir / "manifest.csv",
                dataset_root=ds_dir,
                expected_sha=manifest_sha,
                expected_counts={"train": 2, "val": 1, "test": 1},
            )
        self.assertIn("duplicate imageid", str(ctx.exception).lower())

    def test_bounded_relative_paths_traversal(self) -> None:
        """Verify validator rejects directory traversal (..) in image or label paths."""
        ds_dir, manifest_sha = create_mock_dataset(
            self.test_root,
            corrupt_image_path="../../etc/passwd.jpg",
        )

        with self.assertRaises(ValueError) as ctx:
            validate_manifest(
                manifest_path=ds_dir / "manifest.csv",
                dataset_root=ds_dir,
                expected_sha=manifest_sha,
                expected_counts={"train": 2, "val": 1, "test": 1},
            )
        self.assertIn("escapes dataset root", str(ctx.exception).lower())

    def test_missing_referenced_file(self) -> None:
        """Verify validator raises FileNotFoundError if referenced image file does not exist."""
        ds_dir, manifest_sha = create_mock_dataset(self.test_root)
        # Delete one image file
        missing_img = ds_dir / "images/train/img_0001.jpg"
        if missing_img.is_file():
            missing_img.unlink()

        with self.assertRaises(FileNotFoundError) as ctx:
            validate_manifest(
                manifest_path=ds_dir / "manifest.csv",
                dataset_root=ds_dir,
                expected_sha=manifest_sha,
                expected_counts={"train": 2, "val": 1, "test": 1},
            )
        self.assertIn("image file missing", str(ctx.exception).lower())

    def test_local_generic_source_weights_mapping(self) -> None:
        """Verify generic weights map to root yolov8n.pt / yolo11n.pt and reject best.pt."""
        # Generic pretrained mappings
        self.assertEqual(GENERIC_PRETRAINED_WEIGHTS["yolov8"], ROOT / "yolov8n.pt")
        self.assertEqual(GENERIC_PRETRAINED_WEIGHTS["yolo11"], ROOT / "yolo11n.pt")

        # Create dummy generic weight
        dummy_v8 = self.test_root / "yolov8n.pt"
        dummy_v8.write_bytes(b"dummy_coco_v8_weights")
        path, sha = validate_source_weight("yolov8", custom_path=dummy_v8)
        self.assertEqual(path, dummy_v8.resolve())
        self.assertEqual(sha, sha256_file(dummy_v8))

        # Rejection of best.pt
        dummy_best = self.test_root / "best.pt"
        dummy_best.write_bytes(b"trained_best_weights")
        with self.assertRaises(ValueError) as ctx:
            validate_source_weight("yolov8", custom_path=dummy_best)
        self.assertIn("cannot initialize head detector from shwd-trained best.pt", str(ctx.exception).lower())

        # Rejection of weights inside runs/
        runs_weight = self.test_root / "runs" / "exp1" / "weights" / "last.pt"
        runs_weight.parent.mkdir(parents=True, exist_ok=True)
        runs_weight.write_bytes(b"runs_weights")
        with self.assertRaises(ValueError) as ctx:
            validate_source_weight("yolov8", custom_path=runs_weight)
        self.assertIn("cannot initialize head detector from shwd-trained best.pt", str(ctx.exception).lower())

        # Rejection of missing weight (prevent downloads)
        non_existent = self.test_root / "does_not_exist.pt"
        with self.assertRaises(FileNotFoundError) as ctx:
            validate_source_weight("yolov8", custom_path=non_existent)
        self.assertIn("downloads are prohibited", str(ctx.exception).lower())

    def test_prevent_output_directory_overwrites(self) -> None:
        """Verify check_output_dir refuses to overwrite an existing directory."""
        existing_dir = self.test_root / "existing_run"
        existing_dir.mkdir(parents=True, exist_ok=True)

        with self.assertRaises(FileExistsError) as ctx:
            check_output_dir(existing_dir)
        self.assertIn("refusing overwrite", str(ctx.exception).lower())

        # Non-existing output path passes
        fresh_dir = self.test_root / "fresh_run"
        resolved = check_output_dir(fresh_dir)
        self.assertEqual(resolved, fresh_dir.resolve())

    def test_trained_model_nc1_verification(self) -> None:
        """Verify verify_trained_head_model passes for nc=1 and fails for nc != 1."""
        class DummyModel:
            def __init__(self, names: Any):
                self.names = names

        # Passing case: nc=1
        model_1 = DummyModel({0: "head"})
        names = verify_trained_head_model(model_1, Path("dummy/best.pt"))
        self.assertEqual(names, {0: "head"})

        # Passing case: list with 1 element
        model_list = DummyModel(["head"])
        names_list = verify_trained_head_model(model_list, Path("dummy/best.pt"))
        self.assertEqual(names_list, {0: "head"})

        # Failing case: nc=2 (e.g. hat, person)
        model_2 = DummyModel({0: "hat", 1: "person"})
        with self.assertRaises(RuntimeError) as ctx:
            verify_trained_head_model(model_2, Path("dummy/best.pt"))
        self.assertIn("expected single_cls nc=1, but got nc=2", str(ctx.exception))

        # Failing case: nc=80 (COCO generic base)
        model_coco = DummyModel({i: f"class_{i}" for i in range(80)})
        with self.assertRaises(RuntimeError) as ctx:
            verify_trained_head_model(model_coco, Path("dummy/best.pt"))
        self.assertIn("expected single_cls nc=1, but got nc=80", str(ctx.exception))

    def test_dry_run_pure_fixture(self) -> None:
        """Verify execute_dry_run validates without writing files or loading GPU."""
        splits = {"train": 2, "val": 1, "test": 1}
        ds_dir, manifest_sha = create_mock_dataset(self.test_root, splits=splits)

        # Create dummy generic weights
        v8_w = self.test_root / "yolov8n.pt"
        v11_w = self.test_root / "yolo11n.pt"
        v8_w.write_bytes(b"dummy_v8")
        v11_w.write_bytes(b"dummy_v11")

        # Temporarily mock GENERIC_PRETRAINED_WEIGHTS
        orig_weights = dict(GENERIC_PRETRAINED_WEIGHTS)
        GENERIC_PRETRAINED_WEIGHTS["yolov8"] = v8_w
        GENERIC_PRETRAINED_WEIGHTS["yolo11"] = v11_w

        try:
            output_dir = self.test_root / "dry_run_output"

            args = argparse.Namespace(
                output=output_dir,
                dataset=ds_dir,
                epochs=12,
                device="cpu",
                batch=8,
                imgsz=640,
                models=["yolov8", "yolo11"],
                dry_run=True,
            )

            # execute_dry_run should succeed with custom counts in validate_dataset
            # To allow pure fixture with small counts, we validate execute_dry_run directly
            # using monkey-patched EXPECTED_SPLIT_COUNTS for this test
            orig_counts = dict(EXPECTED_SPLIT_COUNTS)
            EXPECTED_SPLIT_COUNTS.clear()
            EXPECTED_SPLIT_COUNTS.update(splits)

            plan = execute_dry_run(args)
            self.assertEqual(plan["status"], "dry_run_success")
            self.assertIn("yolov8", plan["plannedSettings"])
            self.assertIn("yolo11", plan["plannedSettings"])
            self.assertTrue(plan["plannedSettings"]["yolov8"]["single_cls"])
            self.assertEqual(plan["plannedSettings"]["yolov8"]["workers"], 0)
            self.assertEqual(plan["plannedSettings"]["yolov8"]["optimizer"], "AdamW")
            self.assertEqual(plan["plannedSettings"]["yolov8"]["lr0"], 0.001)
            self.assertFalse(plan["plannedSettings"]["yolov8"]["amp"])

            # Ensure dry-run did NOT create the output directory
            self.assertFalse(output_dir.exists(), "Dry run must NOT create the output directory")

        finally:
            GENERIC_PRETRAINED_WEIGHTS.clear()
            GENERIC_PRETRAINED_WEIGHTS.update(orig_weights)
            EXPECTED_SPLIT_COUNTS.clear()
            EXPECTED_SPLIT_COUNTS.update(orig_counts)

    def test_cli_parsing_defaults_and_custom(self) -> None:
        """Verify CLI parser handles defaults, models normalization, and rejects invalid inputs."""
        # Defaults
        args = parse_args(["--output", "runs/test_exp"])
        self.assertEqual(args.epochs, 12)
        self.assertEqual(args.batch, 8)
        self.assertEqual(args.imgsz, 640)
        self.assertEqual(args.device, "0")
        self.assertEqual(args.models, ["yolov8", "yolo11"])
        self.assertFalse(args.dry_run)
        self.assertEqual(args.dataset, DEFAULT_DATASET)

        # Comma-separated models
        args2 = parse_args(["--output", "runs/test_exp2", "--models", "yolov8,yolo11"])
        self.assertEqual(args2.models, ["yolov8", "yolo11"])

        # Single model
        args3 = parse_args(["--output", "runs/test_exp3", "--models", "yolov8"])
        self.assertEqual(args3.models, ["yolov8"])

        # Rejection of invalid model
        with self.assertRaises(SystemExit):
            parse_args(["--output", "runs/test_exp4", "--models", "yolo_invalid"])

        # Rejection of invalid epoch
        with self.assertRaises(SystemExit):
            parse_args(["--output", "runs/test_exp5", "--epochs", "0"])

        # Rejection of invalid batch
        with self.assertRaises(SystemExit):
            parse_args(["--output", "runs/test_exp6", "--batch", "-1"])


if __name__ == "__main__":
    unittest.main()
