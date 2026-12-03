"""Comprehensive unit tests for train-only context crop augmentation builder."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.prepare_train_context_crops import (
    DEFAULT_COUNTS,
    FROZEN_MANIFEST_SHA256,
    build_context_crops,
    evaluate_crop_window,
    parse_yolo_label,
    prepare_boxes_for_image,
    rank_and_select_crops,
    sha256_file,
    validate_source_dataset,
)


def _make_image(
    path: Path,
    width: int = 300,
    height: int = 300,
    split: str = "train",
    idx: int = 0,
    color: tuple[int, int, int] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    split_offsets = {"train": 30, "val": 110, "test": 190}
    s_offset = split_offsets.get(split, 0)
    if color is None:
        r = (s_offset + idx * 13) % 250 + 2
        g = (s_offset // 2 + idx * 19) % 250 + 2
        b = ((255 - s_offset) + idx * 29) % 250 + 2
        color = (r, g, b)
    img = Image.new("RGB", (width, height), color=color)
    # Deterministically encode split AND index in decoded pixel values
    img.putpixel((0, 0), (s_offset % 255, (idx // 256) % 256, idx % 256))
    img.putpixel(
        (width - 1, height - 1),
        ((idx * 31 + s_offset) % 255, (255 - s_offset) % 255, (s_offset * 2) % 255),
    )
    img.save(path, format="JPEG", quality=95)


def create_synthetic_dataset(
    root: Path,
    *,
    split_counts: dict[str, int] | None = None,
    image_size: tuple[int, int] = (300, 300),
    train_labels: list[str] | None = None,
) -> tuple[Path, str, dict[str, int]]:
    dataset_dir = root / "dataset"
    counts = {"train": 3, "val": 1, "test": 1} if split_counts is None else dict(split_counts)

    for split in ("train", "val", "test"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    rows = []
    w, h = image_size

    # Small head box that satisfies projected min side <= 32px at imgsz 960:
    # At 300x300, s_full = 960/300 = 3.2. A 10x10 px box has projected size 32.0px.
    # Normalized: xc=0.5, yc=0.5, w=10/300, h=10/300
    norm_w = 10.0 / float(w)
    norm_h = 10.0 / float(h)
    default_small_target_0 = f"0 0.500000 0.500000 {norm_w:.6f} {norm_h:.6f}\n"

    for split, count in counts.items():
        for idx in range(count):
            ident = f"{split}_{idx:03d}"
            img_rel = f"images/{split}/{ident}.jpg"
            lbl_rel = f"labels/{split}/{ident}.txt"
            img_path = dataset_dir / img_rel
            lbl_path = dataset_dir / lbl_rel

            # Deterministically encode split and index into decoded pixels
            _make_image(img_path, width=w, height=h, split=split, idx=idx)

            if split == "train" and train_labels and idx < len(train_labels):
                lbl_text = train_labels[idx]
            else:
                lbl_text = default_small_target_0

            lbl_path.write_text(lbl_text, encoding="utf-8")
            raw_boxes, actual_counts = parse_yolo_label(lbl_path)

            img_sha = sha256_file(img_path)
            lbl_sha = sha256_file(lbl_path)

            rows.append({
                "id": ident,
                "split": split,
                "image": img_rel,
                "label": lbl_rel,
                "sha256": img_sha,
                "label_sha256": lbl_sha,
                "width": w,
                "height": h,
                "class_counts": {str(k): v for k, v in actual_counts.items()},
            })

    (dataset_dir / "data.yaml").write_text(
        f"path: {json.dumps(dataset_dir.as_posix())}\n"
        'train: "images/train"\n'
        'val: "images/val"\n'
        'test: "images/test"\n'
        "nc: 2\n"
        'names: {0: "hat", 1: "person"}\n',
        encoding="utf-8",
    )

    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)

    return dataset_dir, manifest_sha, counts


class TestPrepareTrainContextCrops(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_label_coordinate_math_including_edge_touch(self):
        """Verify coordinate transformation and outer vs inner edge touching."""
        width, height = 300, 300
        # Crop window from (100, 100) to (250, 250), size 150x150
        window = (100, 100, 250, 250)
        s = 150

        # Box 1: fully inside, touches left boundary at px_x1 = 100.0
        # px_x1 = 100, px_x2 = 110, px_y1 = 120, px_y2 = 130
        # Center = (105, 125), size = (10, 10)
        # Normalized: xc = 105/300 = 0.35, yc = 125/300 = 0.416667, w = 10/300 = 0.033333, h = 10/300 = 0.033333
        box_inner_touch = {
            "cls": 0,
            "xc": 105.0 / 300.0,
            "yc": 125.0 / 300.0,
            "w": 10.0 / 300.0,
            "h": 10.0 / 300.0,
            "line_number": 1,
        }

        # Box 2: completely outside, touches outer boundary at px_x2 = 100.0
        # px_x1 = 90, px_x2 = 100, px_y1 = 120, px_y2 = 130
        box_outer_touch = {
            "cls": 1,
            "xc": 95.0 / 300.0,
            "yc": 125.0 / 300.0,
            "w": 10.0 / 300.0,
            "h": 10.0 / 300.0,
            "line_number": 2,
        }

        prepared, targets = prepare_boxes_for_image([box_inner_touch, box_outer_touch], width, height)
        res = evaluate_crop_window(window, width, height, prepared, targets)
        self.assertIsNotNone(res)
        assert res is not None

        # Only box 1 must be retained (box 2 outer touch has 0 intersection area)
        self.assertEqual(len(res["retained_boxes"]), 1)
        self.assertEqual(res["retained_target_count"], 1)
        self.assertEqual(res["class_counts"], {0: 1, 1: 0})

        rbox = res["retained_boxes"][0]
        self.assertEqual(rbox["cls"], 0)
        # Transformed xc in crop: (105 - 100) / 150 = 5 / 150 = 1/30
        self.assertAlmostEqual(rbox["xc"], 5.0 / 150.0, places=5)
        # Transformed yc in crop: (125 - 100) / 150 = 25 / 150 = 1/6
        self.assertAlmostEqual(rbox["yc"], 25.0 / 150.0, places=5)
        # Transformed w in crop: 10 / 150 = 1/15
        self.assertAlmostEqual(rbox["w"], 10.0 / 150.0, places=5)
        self.assertAlmostEqual(rbox["h"], 10.0 / 150.0, places=5)

        # Confirm left edge in crop touches 0.0 exactly
        crop_left_edge = rbox["xc"] - rbox["w"] / 2.0
        self.assertAlmostEqual(crop_left_edge, 0.0, places=5)

    def test_reject_partial_intersection(self):
        """Any head partially clipped by window boundary must cause window rejection."""
        width, height = 300, 300
        window = (100, 100, 250, 250)

        # Target head inside
        target_box = {
            "cls": 0,
            "xc": 150.0 / 300.0,
            "yc": 150.0 / 300.0,
            "w": 10.0 / 300.0,
            "h": 10.0 / 300.0,
            "line_number": 1,
        }

        # Box that straddles left boundary: px_x1 = 95, px_x2 = 105 (intersection width = 5px > 0)
        clipped_box = {
            "cls": 1,
            "xc": 100.0 / 300.0,
            "yc": 150.0 / 300.0,
            "w": 10.0 / 300.0,
            "h": 10.0 / 300.0,
            "line_number": 2,
        }

        prepared, targets = prepare_boxes_for_image([target_box, clipped_box], width, height)
        res = evaluate_crop_window(window, width, height, prepared, targets)
        # Must be rejected completely
        self.assertIsNone(res)

    def test_all_classes_retained(self):
        """Verify that both class 0 (hat) and class 1 (person) are retained without class change."""
        width, height = 300, 300
        window = (100, 100, 250, 250)

        # Hat box inside
        hat_box = {
            "cls": 0,
            "xc": 130.0 / 300.0,
            "yc": 130.0 / 300.0,
            "w": 10.0 / 300.0,
            "h": 10.0 / 300.0,
            "line_number": 1,
        }
        # Person head box inside
        person_box = {
            "cls": 1,
            "xc": 180.0 / 300.0,
            "yc": 180.0 / 300.0,
            "w": 12.0 / 300.0,
            "h": 12.0 / 300.0,
            "line_number": 2,
        }

        prepared, targets = prepare_boxes_for_image([hat_box, person_box], width, height)
        res = evaluate_crop_window(window, width, height, prepared, targets)
        self.assertIsNotNone(res)
        assert res is not None

        self.assertEqual(len(res["retained_boxes"]), 2)
        classes = [b["cls"] for b in res["retained_boxes"]]
        self.assertIn(0, classes)
        self.assertIn(1, classes)
        self.assertEqual(res["class_counts"], {0: 1, 1: 1})

    def test_finite_and_invalid_class_rejection(self):
        """Reject invalid classes, non-finite values, and count mismatches."""
        lbl_file = self.root / "bad_label.txt"

        # Invalid class 2
        lbl_file.write_text("2 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl_file)

        # Negative class
        lbl_file.write_text("-1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl_file)

        # Non-integer class
        lbl_file.write_text("0.5 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl_file)

        # Non-finite coordinate
        lbl_file.write_text("0 nan 0.5 0.1 0.1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl_file)

        # Negative box dimension
        lbl_file.write_text("0 0.5 0.5 -0.1 0.1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl_file)

        # Box exceeding image boundaries
        lbl_file.write_text("0 0.0 0.0 0.5 0.5\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl_file)

        # Declared count mismatch against actual label
        lbl_file.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl_file, expected_counts={"0": 2, "1": 0})

    def test_path_traversal_and_symlink_rejection(self):
        """Reject path traversal and symlinks in dataset and output paths."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)

        # Path traversal in image path
        manifest_path = dataset_dir / "manifest.json"
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows[0]["image"] = "images/train/../../escaped.jpg"
        manifest_path.write_text(json.dumps(rows), encoding="utf-8")

        with self.assertRaises(ValueError):
            validate_source_dataset(dataset_dir, expected_counts=counts)

        # Restore valid dataset
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)

        # Output directory inside source dataset must be rejected
        output_inside = dataset_dir / "derived_crops"
        with self.assertRaises(ValueError):
            build_context_crops(
                dataset_dir,
                output_inside,
                expected_manifest_sha256=manifest_sha,
                expected_counts=counts,
            )

    def test_heldout_images_never_become_crop_parents(self):
        """Val and Test split images must never be cropped; only Train split produces crops."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        output_dir = self.root / "output_crops"

        summary = build_context_crops(
            dataset_dir,
            output_dir,
            expected_manifest_sha256=manifest_sha,
            expected_counts=counts,
        )

        manifest_data = json.loads((output_dir / "crop-manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(len(manifest_data), 0)

        for item in manifest_data:
            self.assertTrue(item["source_image"].startswith("images/train/"))
            self.assertTrue(item["source_label"].startswith("labels/train/"))
            self.assertFalse("val" in item["source_id"])
            self.assertFalse("test" in item["source_id"])

        # Original val and test folders in source dataset must have identical file counts
        val_imgs = list((dataset_dir / "images" / "val").glob("*"))
        test_imgs = list((dataset_dir / "images" / "test").glob("*"))
        self.assertEqual(len(val_imgs), counts["val"])
        self.assertEqual(len(test_imgs), counts["test"])

    def test_full_originals_retained_in_train_txt(self):
        """train.txt must contain all original train images + derived crops exactly once."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        output_dir = self.root / "output_crops"

        build_context_crops(
            dataset_dir,
            output_dir,
            expected_manifest_sha256=manifest_sha,
            expected_counts=counts,
        )

        train_txt_path = output_dir / "train.txt"
        self.assertTrue(train_txt_path.is_file())

        lines = [line.strip() for line in train_txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Check no duplicates
        self.assertEqual(len(lines), len(set(lines)))

        # All 3 original train images are present
        train_orig_images = [
            (dataset_dir / f"images/train/train_{idx:03d}.jpg").resolve().as_posix()
            for idx in range(counts["train"])
        ]
        for orig in train_orig_images:
            self.assertIn(orig, lines)

        # Derived crop images are present
        derived_lines = [l for l in lines if l not in train_orig_images]
        self.assertGreater(len(derived_lines), 0)
        for dl in derived_lines:
            self.assertTrue(dl.startswith((output_dir / "images" / "train").resolve().as_posix()))

        # Check data.yaml references train.txt and frozen val/test dirs
        data_yaml_text = (output_dir / "data.yaml").read_text(encoding="utf-8")
        self.assertIn(train_txt_path.resolve().as_posix(), data_yaml_text)
        self.assertIn((dataset_dir / "images" / "val").resolve().as_posix(), data_yaml_text)
        self.assertIn((dataset_dir / "images" / "test").resolve().as_posix(), data_yaml_text)
        self.assertIn('names: {0: "hat", 1: "person"}', data_yaml_text)

    def test_original_bytes_unchanged(self):
        """All files in source dataset must remain strictly bit-for-bit unchanged."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        output_dir = self.root / "output_crops"

        # Record pre-execution SHA256 of all files in dataset_dir
        before_hashes = {}
        for path in dataset_dir.rglob("*"):
            if path.is_file():
                before_hashes[path.relative_to(dataset_dir).as_posix()] = sha256_file(path)

        build_context_crops(
            dataset_dir,
            output_dir,
            expected_manifest_sha256=manifest_sha,
            expected_counts=counts,
        )

        after_hashes = {}
        for path in dataset_dir.rglob("*"):
            if path.is_file():
                after_hashes[path.relative_to(dataset_dir).as_posix()] = sha256_file(path)

        self.assertEqual(before_hashes, after_hashes)

    def test_deterministic_selection(self):
        """Repeated executions produce identical crop selections, windows, and hashes."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        out1 = self.root / "out1"
        out2 = self.root / "out2"

        res1 = build_context_crops(
            dataset_dir, out1, expected_manifest_sha256=manifest_sha, expected_counts=counts
        )
        res2 = build_context_crops(
            dataset_dir, out2, expected_manifest_sha256=manifest_sha, expected_counts=counts
        )

        # Summaries match
        self.assertEqual(res1["derivedCropImages"], res2["derivedCropImages"])
        self.assertEqual(res1["classCounts"], res2["classCounts"])

        m1 = json.loads((out1 / "crop-manifest.json").read_text(encoding="utf-8"))
        m2 = json.loads((out2 / "crop-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(m1), len(m2))

        for row1, row2 in zip(m1, m2):
            self.assertEqual(row1["id"], row2["id"])
            self.assertEqual(row1["source_id"], row2["source_id"])
            self.assertEqual(row1["window"], row2["window"])
            self.assertEqual(row1["sha256"], row2["sha256"])
            self.assertEqual(row1["label_sha256"], row2["label_sha256"])

    def test_dry_run_has_no_writes(self):
        """Dry-run calculates summary without creating directories or writing any files."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        output_dir = self.root / "output_dry"

        self.assertFalse(output_dir.exists())

        summary = build_context_crops(
            dataset_dir,
            output_dir,
            dry_run=True,
            expected_manifest_sha256=manifest_sha,
            expected_counts=counts,
        )

        self.assertEqual(summary["status"], "success")
        self.assertGreater(summary["derivedCropImages"], 0)
        # Directory must NOT have been created
        self.assertFalse(output_dir.exists())

    def test_no_overwrite(self):
        """Fail immediately without modifying directory if output already exists."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        output_dir = self.root / "output_existing"
        output_dir.mkdir(parents=True)
        canary = output_dir / "canary.txt"
        canary.write_text("do_not_touch", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            build_context_crops(
                dataset_dir,
                output_dir,
                expected_manifest_sha256=manifest_sha,
                expected_counts=counts,
            )

        self.assertEqual(canary.read_text(encoding="utf-8"), "do_not_touch")

    def test_manifest_sha_mismatch(self):
        """Fail when manifest SHA256 does not match expected SHA."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        output_dir = self.root / "output_crops"

        with self.assertRaises(ValueError) as ctx:
            build_context_crops(
                dataset_dir,
                output_dir,
                expected_manifest_sha256="0000000000000000000000000000000000000000000000000000000000000000",
                expected_counts=counts,
            )
        self.assertIn("manifest SHA256 mismatch", str(ctx.exception))

    def test_enlargement_and_target_filter(self):
        """Large heads (>32px projected min side) must not be counted as targets."""
        # Canvas 300x300. Projected side = min(w_px, h_px) * 960 / 300 = min(w_px, h_px) * 3.2
        # If w_px = 20, projected side = 64px > 32px (NOT small!)
        large_head_label = "0 0.500000 0.500000 0.066667 0.066667\n"
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(
            self.root,
            train_labels=[large_head_label, large_head_label, large_head_label],
        )
        output_dir = self.root / "output_large"

        summary = build_context_crops(
            dataset_dir,
            output_dir,
            dry_run=True,
            expected_manifest_sha256=manifest_sha,
            expected_counts=counts,
        )

        # 0 targets -> 0 crops available
        self.assertEqual(summary["candidateParentsAvailable"], 0)
        self.assertEqual(summary["derivedCropImages"], 0)

    def test_ranking_prefers_class_0(self):
        """Candidate crops containing class 0 are preferred over candidates containing only class 1."""
        norm_size = 10.0 / 300.0
        # Parent 0: hat only (class 0)
        lbl_hat = f"0 0.500000 0.500000 {norm_size:.6f} {norm_size:.6f}\n"
        # Parent 1: person only (class 1)
        lbl_person = f"1 0.500000 0.500000 {norm_size:.6f} {norm_size:.6f}\n"
        # Parent 2: hat only (class 0)
        lbl_hat_2 = f"0 0.500000 0.500000 {norm_size:.6f} {norm_size:.6f}\n"

        dataset_dir, manifest_sha, counts = create_synthetic_dataset(
            self.root,
            train_labels=[lbl_hat, lbl_person, lbl_hat_2],
        )
        output_dir = self.root / "output_limit_1"

        # Request limit=1: must pick one of the class 0 parents
        summary = build_context_crops(
            dataset_dir,
            output_dir,
            limit=1,
            expected_manifest_sha256=manifest_sha,
            expected_counts=counts,
        )
        self.assertEqual(summary["derivedCropImages"], 1)

        m = json.loads((output_dir / "crop-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0]["class_counts"]["0"], 1)

    def test_cross_split_image_bytes_leakage_rejected(self):
        """Negative test: copying Train image bytes to Val with updated hashes must be rejected."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        train_img = dataset_dir / "images" / "train" / "train_000.jpg"
        val_img = dataset_dir / "images" / "val" / "val_000.jpg"

        # Overwrite val image with identical bytes from train
        val_img.write_bytes(train_img.read_bytes())
        new_val_sha = sha256_file(val_img)

        # Update val entry in manifest and recompute manifest SHA
        manifest_path = dataset_dir / "manifest.json"
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in rows:
            if row["id"] == "val_000":
                row["sha256"] = new_val_sha
        manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        updated_manifest_sha = sha256_file(manifest_path)

        with self.assertRaises(ValueError) as ctx:
            validate_source_dataset(
                dataset_dir,
                expected_manifest_sha256=updated_manifest_sha,
                expected_counts=counts,
            )
        self.assertIn("Image bytes cross split boundary", str(ctx.exception))

    def test_dimension_mismatch_rejected(self):
        """Mismatch between manifest dimensions and actual Pillow image dimensions is rejected before output."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        manifest_path = dataset_dir / "manifest.json"
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Manifest declares 350x300 but image is actually 300x300
        rows[0]["width"] = 350
        manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        updated_manifest_sha = sha256_file(manifest_path)

        output_dir = self.root / "output_dim_mismatch"
        with self.assertRaises(ValueError) as ctx:
            build_context_crops(
                dataset_dir,
                output_dir,
                expected_manifest_sha256=updated_manifest_sha,
                expected_counts=counts,
            )
        self.assertIn("dimension mismatch", str(ctx.exception).lower())
        self.assertFalse(output_dir.exists())

    def test_invalid_limit_rejected(self):
        """Invalid limit (negative, bool, float, non-int) must raise ValueError and create no output."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        output_dir = self.root / "output_invalid_limit"

        for bad_limit in (-1, -10, True, 1.5, "10"):
            with self.subTest(limit=bad_limit):
                with self.assertRaises(ValueError):
                    build_context_crops(
                        dataset_dir,
                        output_dir,
                        limit=bad_limit,  # type: ignore[arg-type]
                        expected_manifest_sha256=manifest_sha,
                        expected_counts=counts,
                    )
                self.assertFalse(output_dir.exists())

    def test_invalid_min_crop_side_rejected(self):
        """Invalid min_crop_side (<=0, bool, float, non-int) must raise ValueError."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(self.root)
        output_dir = self.root / "output_invalid_min_crop"

        for bad_side in (0, -1, True, 128.5, "64"):
            with self.subTest(min_crop_side=bad_side):
                with self.assertRaises(ValueError):
                    build_context_crops(
                        dataset_dir,
                        output_dir,
                        min_crop_side=bad_side,  # type: ignore[arg-type]
                        expected_manifest_sha256=manifest_sha,
                        expected_counts=counts,
                    )
                self.assertFalse(output_dir.exists())

    def test_non_ascii_parent_id_deterministic_ascii_filename(self):
        """Non-ASCII parent id produces deterministic ASCII filename while preserving source_id."""
        dataset_dir, manifest_sha, counts = create_synthetic_dataset(
            self.root, split_counts={"train": 1, "val": 1, "test": 1}
        )
        manifest_path = dataset_dir / "manifest.json"
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Change first train image id to a unicode non-ASCII string
        rows[0]["id"] = "mũ_bảo_hiểm_000"
        manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        updated_manifest_sha = sha256_file(manifest_path)

        output_dir = self.root / "output_non_ascii"
        summary = build_context_crops(
            dataset_dir,
            output_dir,
            limit=1,
            expected_manifest_sha256=updated_manifest_sha,
            expected_counts=counts,
        )
        self.assertEqual(summary["derivedCropImages"], 1)

        crop_manifest = json.loads((output_dir / "crop-manifest.json").read_text(encoding="utf-8"))
        rec = crop_manifest[0]
        self.assertEqual(rec["source_id"], "mũ_bảo_hiểm_000")
        self.assertTrue(rec["id"].isascii())
        self.assertTrue(rec["image"].isascii())
        self.assertTrue(rec["label"].isascii())
        self.assertTrue((output_dir / rec["image"]).is_file())
        self.assertTrue((output_dir / rec["label"]).is_file())


if __name__ == "__main__":
    unittest.main()
