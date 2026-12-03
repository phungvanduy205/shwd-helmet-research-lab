#!/usr/bin/env python3
"""Standard library unit tests for prepare_train_image_revision builder.

Tests minimal 20-image synthetic dataset with genuine PNG images:
- Valid pixel geometry revision on Train split
- Immutability of parent baseline and holdouts
- Strict rejection of Val/Test targeted records
- Rejection of bad hashes, wrong dimensions, pixel-crop mismatches, and duplicates
- Preflight safety (no output created on error)
- Collision and existing output prevention
"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from PIL import Image

from scripts.prepare_train_image_revision import (
    prepare_train_image_revision,
    main as builder_main,
)
from scripts.training_dataset_revision import sha256_file, validate_training_dataset


def _create_png(path: Path, width: int, height: int, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=color)
    img.save(path, format="PNG")
    return sha256_file(path)


def _build_fixture_datasets(root: Path) -> dict[str, Any]:
    datasets_dir = root / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    base_dir = datasets_dir / "shwd_reviewed_v11"

    for s in ("train", "val", "test"):
        (base_dir / f"images/{s}").mkdir(parents=True, exist_ok=True)
        (base_dir / f"labels/{s}").mkdir(parents=True, exist_ok=True)

    # 14 train, 3 val, 3 test = 20 images total
    splits = ["train"] * 14 + ["val"] * 3 + ["test"] * 3
    manifest_rows: list[dict[str, Any]] = []

    for idx, split in enumerate(splits, start=1):
        rid = f"img_{split}_{idx:02d}"
        img_rel = f"images/{split}/{rid}.png"
        lbl_rel = f"labels/{split}/{rid}.txt"

        img_path = base_dir / img_rel
        lbl_path = base_dir / lbl_rel

        # Use 64x64 images
        img_sha = _create_png(img_path, 64, 64, (idx * 10 % 255, idx * 20 % 255, idx * 30 % 255))

        lbl_text = f"0 0.500000 0.500000 0.200000 0.200000\n"
        lbl_path.write_text(lbl_text, encoding="utf-8")
        lbl_sha = sha256_file(lbl_path)

        manifest_rows.append({
            "id": rid,
            "split": split,
            "image": img_rel,
            "label": lbl_rel,
            "sha256": img_sha,
            "label_sha256": lbl_sha,
            "width": 64,
            "height": 64,
            "class_counts": {"0": 1, "1": 0},
            "group": f"group_{idx % 4}",
        })

    manifest_file = base_dir / "manifest.json"
    manifest_file.write_text(json.dumps(manifest_rows, indent=2) + "\n", encoding="utf-8")
    manifest_sha = sha256_file(manifest_file)

    data_yaml_text = (
        f"path: {json.dumps(base_dir.as_posix())}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 2\n"
        "names:\n"
        "  0: hat\n"
        "  1: person\n"
    )
    (base_dir / "data.yaml").write_text(data_yaml_text, encoding="utf-8")

    stats = [
        {"split": "train", "images": 14, "hat_objects": 14, "person_objects": 0, "total_objects": 14},
        {"split": "val", "images": 3, "hat_objects": 3, "person_objects": 0, "total_objects": 3},
        {"split": "test", "images": 3, "hat_objects": 3, "person_objects": 0, "total_objects": 3},
    ]
    (base_dir / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    summary = {
        "complete": True,
        "totalImages": 20,
        "counts": {"train": 14, "val": 3, "test": 3},
        "manifestSha": manifest_sha,
    }
    (base_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Sources directory for uncropped original and single-crop replacement
    sources_dir = root / "local_sources"
    sources_dir.mkdir(parents=True, exist_ok=True)

    # Create uncropped original 128x128 image with distinct colors
    orig_path = sources_dir / "original_raw.png"
    orig_img = Image.new("RGB", (128, 128), color=(200, 200, 200))
    # Draw a 64x64 subregion at [10, 10, 74, 74]
    crop_region = Image.new("RGB", (64, 64), color=(12, 34, 56))
    orig_img.paste(crop_region, (10, 10))
    orig_img.save(orig_path, format="PNG")
    orig_sha = sha256_file(orig_path)

    # Replacement single-crop image matches orig_img.crop((10, 10, 74, 74)) exactly
    rep_path = sources_dir / "replacement_single_crop.png"
    crop_region.save(rep_path, format="PNG")
    rep_sha = sha256_file(rep_path)

    target_train_row = manifest_rows[0]  # img_train_01
    review_patch = {
        "version": 1,
        "source_manifest_sha256": manifest_sha,
        "review_state": "candidate",
        "records": [
            {
                "image_id": target_train_row["id"],
                "old_image_sha256": target_train_row["sha256"],
                "replacement_image": str(rep_path.resolve()),
                "replacement_sha256": rep_sha,
                "label_sha256": target_train_row["label_sha256"],
                "original_image": str(orig_path.resolve()),
                "original_image_sha256": orig_sha,
                "crop_xyxy": [10, 10, 74, 74],
                "decision": "approved_geometry_correction",
                "reason": "Coordinator verified single-crop reflection replacement",
            }
        ],
    }
    patch_path = sources_dir / "image_geometry_patch.json"
    patch_path.write_text(json.dumps(review_patch, indent=2) + "\n", encoding="utf-8")

    return {
        "datasets_dir": datasets_dir,
        "base_dir": base_dir,
        "manifest_sha": manifest_sha,
        "orig_path": orig_path,
        "orig_sha": orig_sha,
        "rep_path": rep_path,
        "rep_sha": rep_sha,
        "patch_path": patch_path,
        "target_row": target_train_row,
    }


class TestPrepareTrainImageRevision(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name).resolve()
        self.fixture = _build_fixture_datasets(self.root)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_successful_geometry_revision(self) -> None:
        base_dir = self.fixture["base_dir"]
        patch_path = self.fixture["patch_path"]
        output_dir = self.fixture["datasets_dir"] / "shwd_reviewed_v12_geom_candidate"

        initial_base_manifest_sha = sha256_file(base_dir / "manifest.json")

        summary = prepare_train_image_revision(
            dataset=base_dir,
            baseline=base_dir,
            review=patch_path,
            output=output_dir,
            root=self.root,
        )

        self.assertEqual(summary["changedTrainPixelImagesCount"], 1)
        self.assertTrue(output_dir.is_dir())
        self.assertEqual(sha256_file(base_dir / "manifest.json"), initial_base_manifest_sha)

        # Validate candidate manifest
        cand_manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cand_manifest), 20)
        changed_row = [r for r in cand_manifest if r["id"] == self.fixture["target_row"]["id"]][0]
        self.assertEqual(changed_row["sha256"], self.fixture["rep_sha"])
        self.assertIn("geometry_revision", changed_row)
        self.assertEqual(changed_row["geometry_revision"]["decision"], "approved_geometry_correction")

        # Validate holdouts are untouched
        base_manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
        base_holdouts = [r for r in base_manifest if r["split"] in ("val", "test")]
        cand_holdouts = [r for r in cand_manifest if r["split"] in ("val", "test")]
        self.assertEqual(base_holdouts, cand_holdouts)

        # Validate output review artifacts
        rev_summary = json.loads((output_dir / "revision-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(rev_summary["revision_kind"], "train_image_geometry_v1")
        self.assertTrue(rev_summary["candidate"])
        self.assertTrue(rev_summary["source_untouched"])

        img_review = json.loads((output_dir / "image-review.json").read_text(encoding="utf-8"))
        self.assertEqual(img_review["changed_train_pixel_images_count"], 1)

    def test_val_test_id_rejected(self) -> None:
        patch_path = self.fixture["patch_path"]
        patch = json.loads(patch_path.read_text(encoding="utf-8"))
        # Target a val split image
        patch["records"][0]["image_id"] = "img_val_15"
        patch["records"][0]["old_image_sha256"] = [
            r["sha256"] for r in json.loads((self.fixture["base_dir"] / "manifest.json").read_text(encoding="utf-8"))
            if r["id"] == "img_val_15"
        ][0]
        bad_patch = self.root / "local_sources/bad_val_patch.json"
        bad_patch.write_text(json.dumps(patch), encoding="utf-8")

        output_dir = self.fixture["datasets_dir"] / "shwd_geom_fail"
        with self.assertRaisesRegex(ValueError, "geometry revisions strictly forbidden on Val/Test"):
            prepare_train_image_revision(
                dataset=self.fixture["base_dir"],
                baseline=self.fixture["base_dir"],
                review=bad_patch,
                output=output_dir,
                root=self.root,
            )
        self.assertFalse(output_dir.exists())

    def test_bad_replacement_hash_rejected(self) -> None:
        patch_path = self.fixture["patch_path"]
        patch = json.loads(patch_path.read_text(encoding="utf-8"))
        patch["records"][0]["replacement_sha256"] = "0" * 64
        bad_patch = self.root / "local_sources/bad_hash_patch.json"
        bad_patch.write_text(json.dumps(patch), encoding="utf-8")

        output_dir = self.fixture["datasets_dir"] / "shwd_geom_fail"
        with self.assertRaisesRegex(ValueError, "replacement file sha256 mismatch"):
            prepare_train_image_revision(
                dataset=self.fixture["base_dir"],
                baseline=self.fixture["base_dir"],
                review=bad_patch,
                output=output_dir,
                root=self.root,
            )
        self.assertFalse(output_dir.exists())

    def test_wrong_dimensions_rejected(self) -> None:
        wrong_rep = self.root / "local_sources/wrong_dim.png"
        _create_png(wrong_rep, 32, 32, (1, 2, 3))

        patch_path = self.fixture["patch_path"]
        patch = json.loads(patch_path.read_text(encoding="utf-8"))
        patch["records"][0]["replacement_image"] = str(wrong_rep.resolve())
        patch["records"][0]["replacement_sha256"] = sha256_file(wrong_rep)
        patch["records"][0]["crop_xyxy"] = [0, 0, 32, 32]
        bad_patch = self.root / "local_sources/bad_dim_patch.json"
        bad_patch.write_text(json.dumps(patch), encoding="utf-8")

        output_dir = self.fixture["datasets_dir"] / "shwd_geom_fail"
        with self.assertRaisesRegex(ValueError, "do not match parent image dimensions"):
            prepare_train_image_revision(
                dataset=self.fixture["base_dir"],
                baseline=self.fixture["base_dir"],
                review=bad_patch,
                output=output_dir,
                root=self.root,
            )
        self.assertFalse(output_dir.exists())

    def test_wrong_crop_pixels_rejected(self) -> None:
        # Replacement has size 64x64 but different pixels than original crop
        wrong_rep = self.root / "local_sources/wrong_pixels.png"
        _create_png(wrong_rep, 64, 64, (99, 99, 99))

        patch_path = self.fixture["patch_path"]
        patch = json.loads(patch_path.read_text(encoding="utf-8"))
        patch["records"][0]["replacement_image"] = str(wrong_rep.resolve())
        patch["records"][0]["replacement_sha256"] = sha256_file(wrong_rep)
        bad_patch = self.root / "local_sources/bad_pixel_patch.json"
        bad_patch.write_text(json.dumps(patch), encoding="utf-8")

        output_dir = self.fixture["datasets_dir"] / "shwd_geom_fail"
        with self.assertRaisesRegex(ValueError, "decoded RGB does not match crop of original image"):
            prepare_train_image_revision(
                dataset=self.fixture["base_dir"],
                baseline=self.fixture["base_dir"],
                review=bad_patch,
                output=output_dir,
                root=self.root,
            )
        self.assertFalse(output_dir.exists())

    def test_duplicate_id_in_records_rejected(self) -> None:
        patch_path = self.fixture["patch_path"]
        patch = json.loads(patch_path.read_text(encoding="utf-8"))
        rec = copy.deepcopy(patch["records"][0])
        patch["records"].append(rec)
        bad_patch = self.root / "local_sources/dup_patch.json"
        bad_patch.write_text(json.dumps(patch), encoding="utf-8")

        output_dir = self.fixture["datasets_dir"] / "shwd_geom_fail"
        with self.assertRaisesRegex(ValueError, "Duplicate image_id in review patch"):
            prepare_train_image_revision(
                dataset=self.fixture["base_dir"],
                baseline=self.fixture["base_dir"],
                review=bad_patch,
                output=output_dir,
                root=self.root,
            )
        self.assertFalse(output_dir.exists())

    def test_existing_output_rejected(self) -> None:
        existing_dir = self.fixture["datasets_dir"] / "shwd_existing"
        existing_dir.mkdir(parents=True, exist_ok=True)

        with self.assertRaises(FileExistsError):
            prepare_train_image_revision(
                dataset=self.fixture["base_dir"],
                baseline=self.fixture["base_dir"],
                review=self.fixture["patch_path"],
                output=existing_dir,
                root=self.root,
            )

    def test_preflight_no_output_on_error(self) -> None:
        output_dir = self.fixture["datasets_dir"] / "never_created"
        with self.assertRaises(FileNotFoundError):
            prepare_train_image_revision(
                dataset=self.fixture["base_dir"],
                baseline=self.fixture["base_dir"],
                review=self.root / "non_existent_patch.json",
                output=output_dir,
                root=self.root,
            )
        self.assertFalse(output_dir.exists())

    def test_cli_invocation(self) -> None:
        output_dir = self.fixture["datasets_dir"] / "shwd_cli_cand"
        argv = [
            "--dataset", str(self.fixture["base_dir"]),
            "--baseline", str(self.fixture["base_dir"]),
            "--review", str(self.fixture["patch_path"]),
            "--output", str(output_dir),
            "--root", str(self.root),
        ]
        ret = builder_main(argv)
        self.assertEqual(ret, 0)
        self.assertTrue((output_dir / "manifest.json").is_file())

    def test_lineage_validation_accepts_geometry_candidate(self) -> None:
        base_dir = self.fixture["base_dir"]
        patch_path = self.fixture["patch_path"]
        output_dir = self.fixture["datasets_dir"] / "shwd_lineage_ok"

        prepare_train_image_revision(
            dataset=base_dir,
            baseline=base_dir,
            review=patch_path,
            output=output_dir,
            root=self.root,
        )

        lineage = validate_training_dataset(output_dir, base_dir)
        self.assertFalse(lineage["isBaseline"])
        self.assertEqual(lineage["changedTrainPixelImagesCount"], 1)
        self.assertEqual(lineage["changedBoxesCount"], 0)
        self.assertEqual(lineage["revisionKind"], "train_image_geometry_v1")

    def test_validation_rejects_mutated_holdout_image(self) -> None:
        base_dir = self.fixture["base_dir"]
        patch_path = self.fixture["patch_path"]
        output_dir = self.fixture["datasets_dir"] / "shwd_lineage_holdout_img_fail"

        prepare_train_image_revision(
            dataset=base_dir,
            baseline=base_dir,
            review=patch_path,
            output=output_dir,
            root=self.root,
        )

        val_img = output_dir / "images/val/img_val_15.png"
        _create_png(val_img, 64, 64, (255, 0, 0))
        with self.assertRaisesRegex(ValueError, "Holdout image bytes changed on disk"):
            validate_training_dataset(output_dir, base_dir)

    def test_validation_rejects_mutated_holdout_label(self) -> None:
        base_dir = self.fixture["base_dir"]
        patch_path = self.fixture["patch_path"]
        output_dir = self.fixture["datasets_dir"] / "shwd_lineage_holdout_lbl_fail"

        prepare_train_image_revision(
            dataset=base_dir,
            baseline=base_dir,
            review=patch_path,
            output=output_dir,
            root=self.root,
        )

        val_lbl = output_dir / "labels/val/img_val_15.txt"
        val_lbl.write_text("1 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Label bytes changed for img_val_15"):
            validate_training_dataset(output_dir, base_dir)

    def test_validation_rejects_unlisted_train_mutation(self) -> None:
        base_dir = self.fixture["base_dir"]
        patch_path = self.fixture["patch_path"]
        output_dir = self.fixture["datasets_dir"] / "shwd_lineage_unlisted_train_fail"

        prepare_train_image_revision(
            dataset=base_dir,
            baseline=base_dir,
            review=patch_path,
            output=output_dir,
            root=self.root,
        )

        # Mutate unlisted train image img_train_02
        unlisted_img = output_dir / "images/train/img_train_02.png"
        _create_png(unlisted_img, 64, 64, (0, 255, 0))
        with self.assertRaisesRegex(ValueError, "Unreviewed train image bytes changed on disk"):
            validate_training_dataset(output_dir, base_dir)

    def test_validation_rejects_manifest_group_drift(self) -> None:
        base_dir = self.fixture["base_dir"]
        patch_path = self.fixture["patch_path"]
        output_dir = self.fixture["datasets_dir"] / "shwd_lineage_group_drift"

        prepare_train_image_revision(
            dataset=base_dir,
            baseline=base_dir,
            review=patch_path,
            output=output_dir,
            root=self.root,
        )

        # Mutate group in candidate manifest
        cand_manifest_file = output_dir / "manifest.json"
        rows = json.loads(cand_manifest_file.read_text(encoding="utf-8"))
        rows[0]["group"] = "drifted_group"
        cand_manifest_file.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "changed invariant attribute 'group'"):
            validate_training_dataset(output_dir, base_dir)

    def test_validation_rejects_wrong_crop_in_review(self) -> None:
        base_dir = self.fixture["base_dir"]
        patch_path = self.fixture["patch_path"]
        output_dir = self.fixture["datasets_dir"] / "shwd_lineage_wrong_crop"

        prepare_train_image_revision(
            dataset=base_dir,
            baseline=base_dir,
            review=patch_path,
            output=output_dir,
            root=self.root,
        )

        # Mutate crop in image-review.json
        review_file = output_dir / "image-review.json"
        rev_data = json.loads(review_file.read_text(encoding="utf-8"))
        rev_data["records"][0]["crop_xyxy"] = [0, 0, 64, 64]
        review_file.write_text(json.dumps(rev_data, indent=2) + "\n", encoding="utf-8")

        # Update revision summary hash so it reaches image-review record replay
        rev_sum_file = output_dir / "revision-summary.json"
        rev_sum = json.loads(rev_sum_file.read_text(encoding="utf-8"))
        rev_sum["image_review_sha256"] = sha256_file(review_file)
        rev_sum_file.write_text(json.dumps(rev_sum, indent=2) + "\n", encoding="utf-8")

        with self.assertRaises(ValueError):
            validate_training_dataset(output_dir, base_dir)

    def test_validation_rejects_unknown_revision_kind(self) -> None:
        base_dir = self.fixture["base_dir"]
        patch_path = self.fixture["patch_path"]
        output_dir = self.fixture["datasets_dir"] / "shwd_lineage_unknown_kind"

        prepare_train_image_revision(
            dataset=base_dir,
            baseline=base_dir,
            review=patch_path,
            output=output_dir,
            root=self.root,
        )

        rev_sum_file = output_dir / "revision-summary.json"
        rev_sum = json.loads(rev_sum_file.read_text(encoding="utf-8"))
        rev_sum["revision_kind"] = "unsupported_revision_v9"
        rev_sum_file.write_text(json.dumps(rev_sum, indent=2) + "\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unknown revision_kind disallowed"):
            validate_training_dataset(output_dir, base_dir)

    def _build_audit_candidate(self, name: str) -> Path:
        output = self.fixture["datasets_dir"] / name
        prepare_train_image_revision(
            self.fixture["base_dir"], self.fixture["base_dir"],
            self.fixture["patch_path"], output, root=self.root,
        )
        return output

    def _refresh_review_hashes(self, output: Path) -> None:
        source = output / "image-review-source.json"
        review = output / "image-review.json"
        summary = output / "revision-summary.json"
        review_data = json.loads(review.read_text(encoding="utf-8"))
        review_data["review_patch_sha256"] = sha256_file(source)
        review.write_text(json.dumps(review_data), encoding="utf-8")
        summary_data = json.loads(summary.read_text(encoding="utf-8"))
        summary_data["review_patch_sha256"] = sha256_file(source)
        summary_data["image_review_sha256"] = sha256_file(review)
        summary.write_text(json.dumps(summary_data), encoding="utf-8")

    def test_review_must_match_original_approval_after_hash_refresh(self) -> None:
        for index, change_source in enumerate((True, False)):
            with self.subTest(change_source=change_source):
                output = self._build_audit_candidate(f"approval_guard_{index}")
                path = output / ("image-review-source.json" if change_source else "image-review.json")
                data = json.loads(path.read_text(encoding="utf-8"))
                field = "replacement_sha256" if change_source else "reason"
                data["records"][0][field] = "0" * 64 if change_source else "unapproved replacement reason"
                path.write_text(json.dumps(data), encoding="utf-8")
                self._refresh_review_hashes(output)
                with self.assertRaisesRegex(ValueError, "mismatch between image-review-source"):
                    validate_training_dataset(output, self.fixture["base_dir"])

    def test_changed_row_cannot_add_fields_or_change_approved_reason(self) -> None:
        for index, extra_field in enumerate((True, False)):
            with self.subTest(extra_field=extra_field):
                output = self._build_audit_candidate(f"row_guard_{index}")
                path = output / "manifest.json"
                rows = json.loads(path.read_text(encoding="utf-8"))
                if extra_field:
                    rows[0]["unapproved_metadata"] = "must be rejected"
                else:
                    rows[0]["geometry_revision"]["reason"] = "unapproved reason"
                path.write_text(json.dumps(rows), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "expected row reconstruction"):
                    validate_training_dataset(output, self.fixture["base_dir"])

    def test_yaml_cannot_redirect_training_to_frozen_dataset(self) -> None:
        import yaml

        output = self._build_audit_candidate("yaml_root_guard")
        path = output / "data.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["path"] = self.fixture["base_dir"].as_posix()
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must match candidate dataset root"):
            validate_training_dataset(output, self.fixture["base_dir"])

    def test_cycle_detection(self) -> None:
        base_dir = self.fixture["base_dir"]
        with self.assertRaisesRegex(ValueError, "Lineage cycle detected"):
            validate_training_dataset(base_dir, base_dir, _seen=(base_dir,))

    def test_bounded_relative_path_rejects_traversal_and_backslash(self) -> None:
        from scripts.prepare_train_image_revision import resolve_bounded_relative_path
        base = self.fixture["base_dir"]
        with self.assertRaisesRegex(ValueError, "Path traversal"):
            resolve_bounded_relative_path(base, "images/train/../val/img.png", "images/train", "test")
        with self.assertRaisesRegex(ValueError, "Backslash disallowed"):
            resolve_bounded_relative_path(base, "images\\train\\img.png", "images/train", "test")
        with self.assertRaisesRegex(ValueError, "must start with"):
            resolve_bounded_relative_path(base, "other/train/img.png", "images/train", "test")


if __name__ == "__main__":
    unittest.main()
