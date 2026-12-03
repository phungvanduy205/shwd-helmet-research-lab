#!/usr/bin/env python3
"""Comprehensive unit tests for semantic dataset label revision candidate builder."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import yaml
except ImportError:
    yaml = None

from scripts.prepare_semantic_label_revision import (
    apply_changes_to_label,
    calculate_dataset_statistics,
    compute_file_sha256,
    generate_data_yaml_text,
    parse_and_validate_yolo_label,
    prepare_semantic_label_revision,
    validate_output_directory,
    validate_review_patch,
)


def _sha256(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest().lower()


class SyntheticDatasetMixin:
    """Helper mixin to construct valid synthetic YOLO datasets in a temp directory."""

    def create_synthetic_dataset(
        self,
        base_dir: Path,
        dataset_name: str = "shwd_reviewed_v11",
        train_samples: int = 3,
        val_samples: int = 2,
        test_samples: int = 1,
    ) -> Path:
        ds_dir = base_dir / "datasets" / dataset_name
        for split in ("train", "val", "test"):
            (ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        manifest_rows: list[dict[str, Any]] = []

        # Helper to create one sample
        def _add_sample(image_id: str, split: str, boxes: list[tuple[int, float, float, float, float]]):
            img_rel = f"images/{split}/{image_id}.png"
            lbl_rel = f"labels/{split}/{image_id}.txt"

            img_path = ds_dir / img_rel
            im = Image.new("RGB", (64, 64), color=(40, 80, 120))
            im.save(img_path, "PNG")
            img_bytes = img_path.read_bytes()
            img_sha = _sha256(img_bytes)

            lbl_lines = [f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in boxes]
            lbl_text = "".join(lbl_lines)
            lbl_path = ds_dir / lbl_rel
            lbl_path.write_text(lbl_text, encoding="utf-8", newline="")
            lbl_bytes = lbl_path.read_bytes()
            lbl_sha = _sha256(lbl_bytes)

            count_0 = sum(1 for b in boxes if b[0] == 0)
            count_1 = sum(1 for b in boxes if b[0] == 1)

            manifest_rows.append({
                "id": image_id,
                "split": split,
                "image": img_rel,
                "label": lbl_rel,
                "sha256": img_sha,
                "label_sha256": lbl_sha,
                "width": 64,
                "height": 64,
                "class_counts": {"0": count_0, "1": count_1},
                "source_provenance": "synthetic_unit_fixture",
            })

        # Train samples
        # train_00: line 1 = class 0 (cap mistakenly hardhat, target 0->1)
        _add_sample("train_00", "train", [(0, 0.45, 0.45, 0.20, 0.20)])
        # train_01: line 1 = class 1 (hardhat mistakenly person, target 1->0)
        _add_sample("train_01", "train", [(1, 0.50, 0.50, 0.30, 0.30)])
        # train_02: line 1 = class 0, line 2 = class 1 (unchanged)
        _add_sample("train_02", "train", [(0, 0.25, 0.25, 0.15, 0.15), (1, 0.75, 0.75, 0.15, 0.15)])

        # Val samples
        _add_sample("val_00", "val", [(0, 0.30, 0.30, 0.20, 0.20)])
        _add_sample("val_01", "val", [(1, 0.60, 0.60, 0.25, 0.25)])

        # Test sample
        _add_sample("test_00", "test", [(0, 0.50, 0.50, 0.40, 0.40)])

        manifest_path = ds_dir / "manifest.json"
        manifest_text = json.dumps(manifest_rows, indent=2) + "\n"
        manifest_path.write_text(manifest_text, encoding="utf-8", newline="")

        return ds_dir

    def create_valid_review_patch(
        self,
        base_dir: Path,
        source_dataset_dir: Path,
        changes: list[dict[str, Any]] | None = None,
    ) -> Path:
        manifest_bytes = (source_dataset_dir / "manifest.json").read_bytes()
        manifest_sha = _sha256(manifest_bytes)
        manifest_data = json.loads(manifest_bytes.decode("utf-8"))
        manifest_by_id = {r["id"]: r for r in manifest_data}

        if changes is None:
            # Default changes: train_00 line 1: 0 -> 1, train_01 line 1: 1 -> 0
            row_00 = manifest_by_id["train_00"]
            row_01 = manifest_by_id["train_01"]
            changes = [
                {
                    "imageId": "train_00",
                    "lineNumber": 1,
                    "expectedOldClass": 0,
                    "newClass": 1,
                    "sourceImageSha256": row_00["sha256"],
                    "sourceLabelSha256": row_00["label_sha256"],
                    "reason": "visible ordinary fabric cap, not construction hardhat",
                    "reviewEvidence": "docs/model-quality/reviews/train_00.jpg",
                },
                {
                    "imageId": "train_01",
                    "lineNumber": 1,
                    "expectedOldClass": 1,
                    "newClass": 0,
                    "sourceImageSha256": row_01["sha256"],
                    "sourceLabelSha256": row_01["label_sha256"],
                    "reason": "clearly visible construction hardhat with brim and suspension",
                    "reviewEvidence": "docs/model-quality/reviews/train_01.jpg",
                },
            ]

        patch_payload = {
            "version": 1,
            "sourceManifestSha256": manifest_sha,
            "reviewAuthority": "AI coordinator direct visual review; not independent human verification",
            "reviewState": "candidate",
            "changes": changes,
        }

        reviews_dir = base_dir / "reviews"
        reviews_dir.mkdir(parents=True, exist_ok=True)
        patch_path = reviews_dir / "semantic_patch.json"
        patch_path.write_text(json.dumps(patch_payload, indent=2) + "\n", encoding="utf-8")
        return patch_path


class TestSemanticRevisionSuccess(unittest.TestCase, SyntheticDatasetMixin):
    """Test successful revision generation, file artifacts, and invariant preservation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source_dir = self.create_synthetic_dataset(self.root)
        self.patch_path = self.create_valid_review_patch(self.root, self.source_dir)
        self.out_rel = "datasets/shwd_reviewed_v12_semantic_candidate"
        self.out_dir = self.root / self.out_rel

    def tearDown(self):
        self.tmp.cleanup()

    def test_relabel_train_cap_0_to_1_and_hardhat_1_to_0_success(self):
        """Builds revision candidate with 0->1 and 1->0 corrections on train."""
        summary = prepare_semantic_label_revision(
            dataset=self.source_dir,
            review=self.patch_path,
            output=self.out_dir,
            root=self.root,
        )

        self.assertTrue(summary["candidate"])
        self.assertEqual(summary["review_state"], "candidate")
        self.assertTrue(summary["source_untouched"])
        self.assertEqual(summary["changed_train_images_count"], 2)
        self.assertEqual(summary["changed_boxes_count"], 2)
        self.assertEqual(summary["class_transitions"]["0_to_1"], 1)
        self.assertEqual(summary["class_transitions"]["1_to_0"], 1)
        self.assertEqual(summary["split_counts"]["train"], 3)
        self.assertEqual(summary["split_counts"]["val"], 2)
        self.assertEqual(summary["split_counts"]["test"], 1)
        self.assertEqual(summary["split_counts"]["total"], 6)

        # Artifacts existence
        for artifact in ("manifest.json", "data.yaml", "statistics.json", "review-changes.json", "revision-summary.json"):
            path = self.out_dir / artifact
            self.assertTrue(path.is_file(), f"Missing artifact: {artifact}")

        # Manifest checks
        out_manifest = json.loads((self.out_dir / "manifest.json").read_text(encoding="utf-8"))
        out_by_id = {r["id"]: r for r in out_manifest}

        # train_00: 0 -> 1
        t00 = out_by_id["train_00"]
        self.assertEqual(t00["class_counts"], {"0": 0, "1": 1})
        self.assertEqual(t00["semantic_review_state"], "reviewed_train_candidate")
        self.assertEqual(t00["reviewed_change_count"], 1)
        self.assertIn("source_label_sha256", t00)
        self.assertIn("review_patch_sha256", t00)

        # train_01: 1 -> 0
        t01 = out_by_id["train_01"]
        self.assertEqual(t01["class_counts"], {"0": 1, "1": 0})
        self.assertEqual(t01["semantic_review_state"], "reviewed_train_candidate")
        self.assertEqual(t01["reviewed_change_count"], 1)

        # train_02: unchanged
        t02 = out_by_id["train_02"]
        self.assertEqual(t02["class_counts"], {"0": 1, "1": 1})
        self.assertNotIn("semantic_review_state", t02)

        # data.yaml checks
        yaml_text = (self.out_dir / "data.yaml").read_text(encoding="utf-8")
        self.assertIn("train: images/train", yaml_text)
        self.assertIn("val: images/val", yaml_text)
        self.assertIn("test: images/test", yaml_text)
        self.assertIn("0: hat", yaml_text)
        self.assertIn("1: person", yaml_text)

        # statistics.json checks
        stats = json.loads((self.out_dir / "statistics.json").read_text(encoding="utf-8"))
        self.assertEqual(len(stats), 4)
        stats_by_split = {s["split"]: s for s in stats}

        train_s = stats_by_split["train"]
        # train_00: 1 person; train_01: 1 hat; train_02: 1 hat, 1 person -> total 2 hat, 2 person
        self.assertEqual(train_s["images"], 3)
        self.assertEqual(train_s["hat_objects"], 2)
        self.assertEqual(train_s["person_objects"], 2)
        self.assertEqual(train_s["total_objects"], 4)

        combined_s = stats_by_split["combined"]
        self.assertEqual(combined_s["images"], 6)

    def test_no_geometry_or_whitespace_drift(self):
        """Preserves exact whitespace, decimal precisions, and CRLF / LF line endings."""
        custom_line = "0   0.4500000000 0.5500000000 0.1234567890 0.2345678901\r\n"
        t0_lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        t0_lbl.write_text(custom_line, encoding="utf-8", newline="")

        # Update source manifest to reflect new label sha and counts
        new_sha = _sha256(t0_lbl.read_bytes())
        man_path = self.source_dir / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man[0]["label_sha256"] = new_sha
        man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

        # Update patch with new manifest and label SHA
        self.patch_path = self.create_valid_review_patch(self.root, self.source_dir)

        prepare_semantic_label_revision(
            dataset=self.source_dir,
            review=self.patch_path,
            output=self.out_dir,
            root=self.root,
        )

        dest_t0_lbl = self.out_dir / "labels" / "train" / "train_00.txt"
        with dest_t0_lbl.open("r", encoding="utf-8", newline="") as f:
            dest_text = f.read()
        expected_text = "1   0.4500000000 0.5500000000 0.1234567890 0.2345678901\r\n"
        self.assertEqual(dest_text, expected_text)
        # All characters after class token are byte-identical
        self.assertEqual(dest_text[1:], custom_line[1:])

    def test_source_dataset_bytes_and_manifest_unmodified(self):
        """Source manifest and raw files are byte-identical before and after run."""
        src_manifest_sha_before = compute_file_sha256(self.source_dir / "manifest.json")
        src_train00_img_before = compute_file_sha256(self.source_dir / "images" / "train" / "train_00.png")
        src_train00_lbl_before = compute_file_sha256(self.source_dir / "labels" / "train" / "train_00.txt")

        prepare_semantic_label_revision(
            dataset=self.source_dir,
            review=self.patch_path,
            output=self.out_dir,
            root=self.root,
        )

        self.assertEqual(compute_file_sha256(self.source_dir / "manifest.json"), src_manifest_sha_before)
        self.assertEqual(compute_file_sha256(self.source_dir / "images" / "train" / "train_00.png"), src_train00_img_before)
        self.assertEqual(compute_file_sha256(self.source_dir / "labels" / "train" / "train_00.txt"), src_train00_lbl_before)

    def test_val_and_test_labels_copied_byte_identical(self):
        """Val and Test labels are independent byte-for-byte copies of source."""
        prepare_semantic_label_revision(
            dataset=self.source_dir,
            review=self.patch_path,
            output=self.out_dir,
            root=self.root,
        )

        for rel in ("labels/val/val_00.txt", "labels/val/val_01.txt", "labels/test/test_00.txt"):
            src_bytes = (self.source_dir / rel).read_bytes()
            dst_bytes = (self.out_dir / rel).read_bytes()
            self.assertEqual(src_bytes, dst_bytes, f"Mismatch in {rel}")

    def test_all_split_and_image_ids_invariant(self):
        """All images, IDs, and inherited splits remain identical."""
        prepare_semantic_label_revision(
            dataset=self.source_dir,
            review=self.patch_path,
            output=self.out_dir,
            root=self.root,
        )

        src_manifest = json.loads((self.source_dir / "manifest.json").read_text(encoding="utf-8"))
        out_manifest = json.loads((self.out_dir / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(len(out_manifest), len(src_manifest))
        src_identities = [(r["id"], r["split"], r["image"]) for r in src_manifest]
        out_identities = [(r["id"], r["split"], r["image"]) for r in out_manifest]
        self.assertEqual(out_identities, src_identities)

    def test_hardlink_image_vs_independent_changed_label(self):
        """Editing output label does not alter source label; image is immutable."""
        prepare_semantic_label_revision(
            dataset=self.source_dir,
            review=self.patch_path,
            output=self.out_dir,
            root=self.root,
        )

        src_lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        dst_lbl = self.out_dir / "labels" / "train" / "train_00.txt"

        src_bytes_before = src_lbl.read_bytes()

        # Modify destination label file
        dst_lbl.write_text("1 0.1 0.1 0.1 0.1\n", encoding="utf-8")

        # Source label must remain completely unchanged!
        self.assertEqual(src_lbl.read_bytes(), src_bytes_before)


class TestTrainOnlyConstraintAndReviewValidation(unittest.TestCase, SyntheticDatasetMixin):
    """Test rejection of non-train changes and review schema validation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source_dir = self.create_synthetic_dataset(self.root)
        self.out_dir = self.root / "datasets" / "candidate"

    def tearDown(self):
        self.tmp.cleanup()

    def test_val_change_strictly_rejected(self):
        """Review change on Val image is rejected and no output directory is created."""
        man = json.loads((self.source_dir / "manifest.json").read_text(encoding="utf-8"))
        val_row = next(r for r in man if r["id"] == "val_00")
        bad_change = [{
            "imageId": "val_00",
            "lineNumber": 1,
            "expectedOldClass": 0,
            "newClass": 1,
            "sourceImageSha256": val_row["sha256"],
            "sourceLabelSha256": val_row["label_sha256"],
            "reason": "attempt to modify val",
            "reviewEvidence": "docs/evidence.jpg",
        }]
        patch = self.create_valid_review_patch(self.root, self.source_dir, changes=bad_change)

        with self.assertRaisesRegex(ValueError, "changes to Val/Test are strictly rejected"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

        self.assertFalse(self.out_dir.exists(), "Output directory must not be created on preflight failure")

    def test_test_change_strictly_rejected(self):
        """Review change on Test image is rejected."""
        man = json.loads((self.source_dir / "manifest.json").read_text(encoding="utf-8"))
        test_row = next(r for r in man if r["id"] == "test_00")
        bad_change = [{
            "imageId": "test_00",
            "lineNumber": 1,
            "expectedOldClass": 0,
            "newClass": 1,
            "sourceImageSha256": test_row["sha256"],
            "sourceLabelSha256": test_row["label_sha256"],
            "reason": "attempt to modify test",
            "reviewEvidence": "docs/evidence.jpg",
        }]
        patch = self.create_valid_review_patch(self.root, self.source_dir, changes=bad_change)

        with self.assertRaisesRegex(ValueError, "changes to Val/Test are strictly rejected"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

        self.assertFalse(self.out_dir.exists())

    def test_duplicate_change_target_rejected(self):
        """Duplicate (imageId, lineNumber) is rejected."""
        man = json.loads((self.source_dir / "manifest.json").read_text(encoding="utf-8"))
        t0 = next(r for r in man if r["id"] == "train_00")
        dup_changes = [
            {
                "imageId": "train_00",
                "lineNumber": 1,
                "expectedOldClass": 0,
                "newClass": 1,
                "sourceImageSha256": t0["sha256"],
                "sourceLabelSha256": t0["label_sha256"],
                "reason": "first change",
                "reviewEvidence": "docs/e1.jpg",
            },
            {
                "imageId": "train_00",
                "lineNumber": 1,
                "expectedOldClass": 0,
                "newClass": 1,
                "sourceImageSha256": t0["sha256"],
                "sourceLabelSha256": t0["label_sha256"],
                "reason": "duplicate change",
                "reviewEvidence": "docs/e2.jpg",
            },
        ]
        patch = self.create_valid_review_patch(self.root, self.source_dir, changes=dup_changes)

        with self.assertRaisesRegex(ValueError, "Duplicate change target"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

        self.assertFalse(self.out_dir.exists())

    def test_same_class_change_rejected(self):
        """expectedOldClass == newClass is rejected."""
        man = json.loads((self.source_dir / "manifest.json").read_text(encoding="utf-8"))
        t0 = next(r for r in man if r["id"] == "train_00")
        change = [{
            "imageId": "train_00",
            "lineNumber": 1,
            "expectedOldClass": 0,
            "newClass": 0,
            "sourceImageSha256": t0["sha256"],
            "sourceLabelSha256": t0["label_sha256"],
            "reason": "same class change",
            "reviewEvidence": "docs/e.jpg",
        }]
        patch = self.create_valid_review_patch(self.root, self.source_dir, changes=change)

        with self.assertRaisesRegex(ValueError, "Same-class change rejected"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

    def test_invalid_class_rejected(self):
        """Classes other than 0 or 1 are rejected."""
        man = json.loads((self.source_dir / "manifest.json").read_text(encoding="utf-8"))
        t0 = next(r for r in man if r["id"] == "train_00")
        change = [{
            "imageId": "train_00",
            "lineNumber": 1,
            "expectedOldClass": 0,
            "newClass": 2,
            "sourceImageSha256": t0["sha256"],
            "sourceLabelSha256": t0["label_sha256"],
            "reason": "invalid class",
            "reviewEvidence": "docs/e.jpg",
        }]
        patch = self.create_valid_review_patch(self.root, self.source_dir, changes=change)

        with self.assertRaisesRegex(ValueError, "Invalid newClass"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

    def test_class_mismatch_against_actual_source_label_rejected(self):
        """expectedOldClass not matching actual source line class is rejected."""
        man = json.loads((self.source_dir / "manifest.json").read_text(encoding="utf-8"))
        # train_00 has class 0, but change claims expectedOldClass is 1
        t0 = next(r for r in man if r["id"] == "train_00")
        change = [{
            "imageId": "train_00",
            "lineNumber": 1,
            "expectedOldClass": 1,
            "newClass": 0,
            "sourceImageSha256": t0["sha256"],
            "sourceLabelSha256": t0["label_sha256"],
            "reason": "wrong expectation",
            "reviewEvidence": "docs/e.jpg",
        }]
        patch = self.create_valid_review_patch(self.root, self.source_dir, changes=change)

        with self.assertRaisesRegex(ValueError, "Class mismatch"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

    def test_out_of_range_line_number_rejected(self):
        """Line number out of range is rejected."""
        man = json.loads((self.source_dir / "manifest.json").read_text(encoding="utf-8"))
        t0 = next(r for r in man if r["id"] == "train_00")
        change = [{
            "imageId": "train_00",
            "lineNumber": 99,
            "expectedOldClass": 0,
            "newClass": 1,
            "sourceImageSha256": t0["sha256"],
            "sourceLabelSha256": t0["label_sha256"],
            "reason": "out of range line",
            "reviewEvidence": "docs/e.jpg",
        }]
        patch = self.create_valid_review_patch(self.root, self.source_dir, changes=change)

        with self.assertRaisesRegex(ValueError, "out of range"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

    def test_blank_row_line_number_rejected(self):
        """Line number pointing to an empty line is rejected."""
        lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        lbl.write_text("0 0.5 0.5 0.2 0.2\n\n", encoding="utf-8")
        new_sha = _sha256(lbl.read_bytes())

        man_path = self.source_dir / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man[0]["label_sha256"] = new_sha
        man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

        change = [{
            "imageId": "train_00",
            "lineNumber": 2,
            "expectedOldClass": 0,
            "newClass": 1,
            "sourceImageSha256": man[0]["sha256"],
            "sourceLabelSha256": new_sha,
            "reason": "blank row",
            "reviewEvidence": "docs/e.jpg",
        }]
        # Line 2 is blank, so either label preflight rejects blank row or review validator rejects it
        patch = self.create_valid_review_patch(self.root, self.source_dir, changes=change)
        with self.assertRaisesRegex(ValueError, "blank row"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

    def test_missing_required_decision_fields_rejected(self):
        """Missing reason, reviewEvidence, or reviewAuthority is rejected."""
        patch_file = self.create_valid_review_patch(self.root, self.source_dir)
        patch_data = json.loads(patch_file.read_text(encoding="utf-8"))

        # Missing reason
        bad_data = copy.deepcopy(patch_data)
        del bad_data["changes"][0]["reason"]
        patch_file.write_text(json.dumps(bad_data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing required change field 'reason'"):
            prepare_semantic_label_revision(self.source_dir, patch_file, self.out_dir, root=self.root)

        # Empty reviewAuthority
        bad_data2 = copy.deepcopy(patch_data)
        bad_data2["reviewAuthority"] = "   "
        patch_file.write_text(json.dumps(bad_data2), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewAuthority is required"):
            prepare_semantic_label_revision(self.source_dir, patch_file, self.out_dir, root=self.root)

        # Invalid version
        bad_data3 = copy.deepcopy(patch_data)
        bad_data3["version"] = 2
        patch_file.write_text(json.dumps(bad_data3), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Review patch version must be 1"):
            prepare_semantic_label_revision(self.source_dir, patch_file, self.out_dir, root=self.root)

        # Non-candidate reviewState
        bad_data4 = copy.deepcopy(patch_data)
        bad_data4["reviewState"] = "approved"
        patch_file.write_text(json.dumps(bad_data4), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewState must be 'candidate'"):
            prepare_semantic_label_revision(self.source_dir, patch_file, self.out_dir, root=self.root)

    def test_unknown_image_id_rejected(self):
        """Change targeting an unknown image ID is rejected."""
        patch_file = self.create_valid_review_patch(self.root, self.source_dir)
        patch_data = json.loads(patch_file.read_text(encoding="utf-8"))
        patch_data["changes"][0]["imageId"] = "nonexistent_train_image"
        patch_file.write_text(json.dumps(patch_data), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unknown imageId"):
            prepare_semantic_label_revision(self.source_dir, patch_file, self.out_dir, root=self.root)


class TestHashAndDigestIntegrity(unittest.TestCase, SyntheticDatasetMixin):
    """Test SHA256 verification of manifest, image, and label files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source_dir = self.create_synthetic_dataset(self.root)
        self.out_dir = self.root / "datasets" / "candidate"

    def tearDown(self):
        self.tmp.cleanup()

    def test_source_manifest_digest_mismatch_rejected(self):
        """Patch declaring mismatched sourceManifestSha256 is rejected."""
        patch_file = self.create_valid_review_patch(self.root, self.source_dir)
        patch_data = json.loads(patch_file.read_text(encoding="utf-8"))
        patch_data["sourceManifestSha256"] = "f" * 64
        patch_file.write_text(json.dumps(patch_data), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "sourceManifestSha256 mismatch"):
            prepare_semantic_label_revision(self.source_dir, patch_file, self.out_dir, root=self.root)

        self.assertFalse(self.out_dir.exists())

    def test_source_image_hash_mismatch_rejected(self):
        """Patch declaring mismatched sourceImageSha256 is rejected."""
        patch_file = self.create_valid_review_patch(self.root, self.source_dir)
        patch_data = json.loads(patch_file.read_text(encoding="utf-8"))
        patch_data["changes"][0]["sourceImageSha256"] = "a" * 64
        patch_file.write_text(json.dumps(patch_data), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "sourceImageSha256 mismatch"):
            prepare_semantic_label_revision(self.source_dir, patch_file, self.out_dir, root=self.root)

        self.assertFalse(self.out_dir.exists())

    def test_source_label_hash_mismatch_rejected(self):
        """Patch declaring mismatched sourceLabelSha256 is rejected."""
        patch_file = self.create_valid_review_patch(self.root, self.source_dir)
        patch_data = json.loads(patch_file.read_text(encoding="utf-8"))
        patch_data["changes"][0]["sourceLabelSha256"] = "b" * 64
        patch_file.write_text(json.dumps(patch_data), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "sourceLabelSha256 mismatch"):
            prepare_semantic_label_revision(self.source_dir, patch_file, self.out_dir, root=self.root)

        self.assertFalse(self.out_dir.exists())


class TestSourceDatasetAndLabelPreflightSafety(unittest.TestCase, SyntheticDatasetMixin):
    """Test label parsing, finite bounds, class count checks, and path containment."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source_dir = self.create_synthetic_dataset(self.root)
        self.patch_path = self.create_valid_review_patch(self.root, self.source_dir)
        self.out_dir = self.root / "datasets" / "candidate"

    def tearDown(self):
        self.tmp.cleanup()

    def test_source_invalid_yolo_tokens_rejected(self):
        """Label with fewer than 5 fields is rejected."""
        lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        lbl.write_text("0 0.5 0.5 0.2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "expected exactly 5 fields"):
            parse_and_validate_yolo_label(lbl)

    def test_source_non_finite_coords_rejected(self):
        """NaN or inf coordinates are rejected."""
        lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        lbl.write_text("0 nan 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Non-finite coordinate"):
            parse_and_validate_yolo_label(lbl)

    def test_source_out_of_bounds_coords_rejected(self):
        """Bounding box center or extent outside [0, 1] is rejected."""
        lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        lbl.write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Box center .* outside"):
            parse_and_validate_yolo_label(lbl)

    def test_boundary_rounding_tolerance_allows_small_negative_edge_preserving_bytes(self):
        """Edge coordinate at -5e-9 from decimal rounding is allowed without clamping or modifying bytes."""
        lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        # cx = 0.249999995, w = 0.500000000 -> x1 = cx - w/2 = -0.000000005 (-5e-9)
        raw_text = "0 0.249999995 0.500000 0.500000 0.500000\n"
        raw_bytes = raw_text.encode("utf-8")
        lbl.write_bytes(raw_bytes)

        count_0, count_1, boxes = parse_and_validate_yolo_label(lbl)
        self.assertEqual(count_0, 1)
        self.assertEqual(count_1, 0)
        self.assertEqual(len(boxes), 1)
        # Original coordinates are strictly preserved and never clamped
        self.assertEqual(boxes[0][0], 0)
        self.assertEqual(boxes[0][1], 0.249999995)
        self.assertEqual(boxes[0][2], 0.5)
        self.assertEqual(boxes[0][3], 0.5)
        self.assertEqual(boxes[0][4], 0.5)
        # Bytes on disk remain completely unmodified
        self.assertEqual(lbl.read_bytes(), raw_bytes)

    def test_boundary_overshoot_1e4_rejected(self):
        """Real coordinate overshoot at 1e-4 outside [0, 1] is strictly rejected."""
        lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        # Real negative overshoot 1e-4: cx = 0.249900, w = 0.5 -> x1 = -0.0001 = -1e-4
        lbl.write_bytes(b"0 0.249900 0.500000 0.500000 0.500000\n")
        with self.assertRaisesRegex(ValueError, r"Box bounds .* extend outside \[0, 1\]"):
            parse_and_validate_yolo_label(lbl)

        # Real positive overshoot 1e-4: cx = 0.750100, w = 0.5 -> x2 = 1.0001 = 1.0 + 1e-4
        lbl.write_bytes(b"0 0.750100 0.500000 0.500000 0.500000\n")
        with self.assertRaisesRegex(ValueError, r"Box bounds .* extend outside \[0, 1\]"):
            parse_and_validate_yolo_label(lbl)

    def test_source_class_counts_mismatch_rejected(self):
        """Manifest class counts disagreeing with actual label counts raises ValueError."""
        lbl = self.source_dir / "labels" / "train" / "train_00.txt"
        with self.assertRaisesRegex(ValueError, "Class count mismatch"):
            parse_and_validate_yolo_label(lbl, expected_class_counts={"0": 0, "1": 1})

    def test_path_traversal_image_rejected(self):
        """Manifest image path attempting traversal is rejected."""
        man_path = self.source_dir / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man[0]["image"] = "images/train/../../outside.png"
        man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

        patch = self.create_valid_review_patch(self.root, self.source_dir)
        with self.assertRaisesRegex(ValueError, "Path traversal detected"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)

    def test_path_traversal_label_rejected(self):
        """Manifest label path attempting traversal is rejected."""
        man_path = self.source_dir / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man[0]["label"] = "labels/train/../../outside.txt"
        man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

        patch = self.create_valid_review_patch(self.root, self.source_dir)
        with self.assertRaisesRegex(ValueError, "Path traversal detected"):
            prepare_semantic_label_revision(self.source_dir, patch, self.out_dir, root=self.root)


class TestOutputDirectoryValidation(unittest.TestCase, SyntheticDatasetMixin):
    """Test strict containment under datasets/ and refusal of existing/ancestor/outside paths."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source_dir = self.create_synthetic_dataset(self.root)
        self.datasets_dir = self.root / "datasets"

    def tearDown(self):
        self.tmp.cleanup()

    def test_existing_output_directory_refused(self):
        existing = self.datasets_dir / "existing_candidate"
        existing.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            validate_output_directory(existing, self.source_dir, root=self.root)

    def test_output_outside_datasets_refused(self):
        outside = self.root / "other_folder" / "candidate"
        with self.assertRaisesRegex(ValueError, "must be located under 'datasets'"):
            validate_output_directory(outside, self.source_dir, root=self.root)

    def test_output_is_datasets_root_refused(self):
        with self.assertRaisesRegex(ValueError, "must be a subdirectory under datasets"):
            validate_output_directory(self.datasets_dir, self.source_dir, root=self.root)

    def test_output_same_as_source_refused(self):
        with self.assertRaisesRegex(ValueError, "Output path cannot be the same as source"):
            validate_output_directory(self.source_dir, self.source_dir, root=self.root)

    def test_output_ancestor_of_source_refused(self):
        # If source is datasets/sub/ds, output cannot be datasets/sub
        sub_source = self.datasets_dir / "sub" / "ds"
        sub_source.mkdir(parents=True)
        ancestor = self.datasets_dir / "sub"
        with self.assertRaises(Exception):
            validate_output_directory(ancestor, sub_source, root=self.root)

    def test_output_inside_source_refused(self):
        inside = self.source_dir / "candidate_subfolder"
        with self.assertRaisesRegex(ValueError, "Output path cannot be inside source"):
            validate_output_directory(inside, self.source_dir, root=self.root)

    def test_dot_dot_escape_from_datasets_refused(self):
        escape = self.datasets_dir / ".." / "escaped_folder"
        with self.assertRaisesRegex(ValueError, "must be located under 'datasets'"):
            validate_output_directory(escape, self.source_dir, root=self.root)

    def test_data_yaml_declares_candidate_root_with_whitespace_and_unicode(self):
        """Output data.yaml points unambiguously to candidate directory with safe YAML path quoting."""
        # 1. Default helper usage preserves path: .
        default_yaml = generate_data_yaml_text()
        self.assertTrue(default_yaml.startswith("path: .\n"))

        # 2. Candidate generation with whitespace and Unicode in output directory path
        unicode_out_dir = self.datasets_dir / "candidate với khoảng trắng và unicode"
        patch = self.create_valid_review_patch(self.root, self.source_dir)
        prepare_semantic_label_revision(
            dataset=self.source_dir,
            review=patch,
            output=unicode_out_dir,
            root=self.root,
        )

        yaml_file = unicode_out_dir / "data.yaml"
        self.assertTrue(yaml_file.is_file())
        yaml_text = yaml_file.read_text(encoding="utf-8")

        expected_posix = unicode_out_dir.resolve().as_posix()
        expected_quoted = json.dumps(expected_posix, ensure_ascii=False)
        self.assertIn(f"path: {expected_quoted}", yaml_text)
        self.assertIn("train: images/train", yaml_text)
        self.assertIn("val: images/val", yaml_text)
        self.assertIn("test: images/test", yaml_text)

        if yaml is not None:
            loaded = yaml.safe_load(yaml_text)
            self.assertEqual(loaded["path"], expected_posix)
            self.assertEqual(loaded["train"], "images/train")
            self.assertEqual(loaded["val"], "images/val")
            self.assertEqual(loaded["test"], "images/test")
            self.assertEqual(loaded["names"], {0: "hat", 1: "person"})
        else:
            match = re.search(r'^path:\s*"(.*)"\s*$', yaml_text, re.MULTILINE)
            self.assertIsNotNone(match)
            self.assertEqual(match.group(1), expected_posix)


if __name__ == "__main__":
    unittest.main()
