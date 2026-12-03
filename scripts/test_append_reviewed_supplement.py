"""
Comprehensive test suite for scripts/append_reviewed_supplement.py.

Verifies:
1) Exact 20 base + 20 additions gives 40 total with 28/6/6 splits (exact 70/15/15).
2) All original records, bytes, and splits remain unchanged.
3) Audit state remains pending_independent_audit.
4) Invalid review booleans and false human review claims fail.
5) Missing attribution and invalid provenance hashes fail.
6) Wrong source hashes fail.
7) Invalid, NaN, and out-of-bounds YOLO labels fail.
8) Wrong 14/3/3 ratios and non-divisible counts fail.
9) Group leakage within additions or between base and additions fails.
10) Duplicate image SHA and duplicate decoded RGB with different PNG encoding fail.
11) Output overlap, existing output, and input preservation fail safely.
12) Base manifest and audit mismatch fail.
"""

import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import unittest

from PIL import Image, PngImagePlugin

from scripts.append_reviewed_supplement import (
    OutputExistsError,
    build,
    compute_decoded_rgb_hash,
    compute_file_sha256,
)


def _create_test_png(
    path: Path,
    width: int = 16,
    height: int = 16,
    color: Tuple[int, int, int] = (10, 20, 30),
    comment: Optional[str] = None,
) -> Tuple[str, str]:
    """Create a real PNG image and return (file_sha256, decoded_rgb_sha256)."""
    img = Image.new("RGB", (width, height), color=color)
    if comment is not None:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("comment", comment)
        img.save(path, format="PNG", pnginfo=meta)
    else:
        img.save(path, format="PNG")
    file_sha = compute_file_sha256(path)
    rgb_sha, _, _ = compute_decoded_rgb_hash(path, width, height)
    return file_sha, rgb_sha


def _create_yolo_label(
    path: Path,
    annotations: Optional[List[Tuple[Any, ...]]] = None,
    raw_text: Optional[str] = None,
) -> Tuple[str, Dict[str, int]]:
    """Create a YOLO label file and return (file_sha256, class_counts)."""
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        raw_bytes = path.read_bytes()
        file_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        return file_sha, {"0": 0, "1": 0}

    if annotations is None:
        # Default: 1 hat (class 0) and 1 person head (class 1)
        annotations = [(0, 0.5, 0.5, 0.2, 0.2), (1, 0.3, 0.3, 0.1, 0.1)]

    lines = [f"{cls_idx} {xc} {yc} {w} {h}" for cls_idx, xc, yc, w, h in annotations]
    text = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(text, encoding="utf-8")
    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
    counts = {
        "0": sum(1 for a in annotations if str(a[0]) in ("0", "0.0")),
        "1": sum(1 for a in annotations if str(a[0]) in ("1", "1.0")),
    }
    return file_sha, counts


def _create_base_fixture(
    base_dir: Path, count: int = 20, include_reviewed: bool = False
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Populate a valid base dataset directory with exact 70/15/15 splits.
    For count=20: 14 train, 3 val, 3 test.
    If include_reviewed is True, rows include visual_review_passed=True simulating base v7.
    """
    manifest_records: List[Dict[str, Any]] = []
    n_train = count * 14 // 20
    n_val = count * 3 // 20

    for i in range(count):
        if i < n_train:
            split = "train"
        elif i < n_train + n_val:
            split = "val"
        else:
            split = "test"

        img_rel = f"images/{split}/base_{i:03d}.png"
        lbl_rel = f"labels/{split}/base_{i:03d}.txt"

        img_path = base_dir / img_rel
        lbl_path = base_dir / lbl_rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)

        # Unique color per base image to avoid internal collisions
        img_sha, _ = _create_test_png(img_path, color=(i * 10 % 256, 10, 100))
        lbl_sha, counts = _create_yolo_label(lbl_path)

        rec = {
            "id": f"base_{i:03d}",
            "split": split,
            "image": img_rel,
            "label": lbl_rel,
            "sha256": img_sha,
            "label_sha256": lbl_sha,
            "width": 16,
            "height": 16,
            "class_counts": counts,
            "synthetic": False,
            "group": f"base_group_{i}",
            "source_group": f"base_src_group_{i}",
            "provenance": {"source": "base_archive", "index": i},
            "historical_marker": f"audit_v6_{i}",
        }
        if include_reviewed:
            rec.update({
                "accepted": True,
                "visual_review_passed": True,
                "annotation_review_passed": True,
                "duplicate_review_passed": True,
                "construction_scene": True,
                "reviewer": "coordinator_visual_review",
                "review_notes": f"Base sample {i} visually reviewed.",
                "provenance": {
                    "source_url": "https://example.org/dataset/base",
                    "license": "CC-BY-4.0",
                    "source_id": f"base_src_{i:03d}",
                    "archive_sha256": "c" * 64,
                    "source_annotation_sha256": "d" * 64,
                    "modifications": "Original base annotation.",
                },
            })
        manifest_records.append(rec)

    manifest_bytes = json.dumps(manifest_records, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest().lower()
    (base_dir / "manifest.json").write_bytes(manifest_bytes)

    summary_data = {
        "complete": True,
        "manifestSha": manifest_sha,
        "totalImages": count,
        "counts": {
            "train": n_train,
            "val": n_val,
            "test": count - n_train - n_val,
            "total": count,
        },
    }
    if include_reviewed:
        summary_data["reviewedImages"] = count
    (base_dir / "summary.json").write_text(json.dumps(summary_data, indent=2) + "\n", encoding="utf-8")

    audit_data = {
        "state": "passed",
        "manifestSha": manifest_sha,
    }
    if include_reviewed:
        audit_data["reviewedImages"] = count
    (base_dir / "audit.json").write_text(json.dumps(audit_data, indent=2) + "\n", encoding="utf-8")

    return manifest_sha, manifest_records


def _create_reviewed_fixture(
    source_dir: Path, count: int = 20
) -> Tuple[Path, Dict[str, Any]]:
    """
    Populate a valid reviewed additions catalog with exact 70/15/15 splits.
    For count=20: 14 train, 3 val, 3 test.
    """
    records: List[Dict[str, Any]] = []
    n_train = count * 14 // 20
    n_val = count * 3 // 20

    for i in range(count):
        if i < n_train:
            split = "train"
        elif i < n_train + n_val:
            split = "val"
        else:
            split = "test"

        img_path = source_dir / f"rev_img_{i:03d}.png"
        lbl_path = source_dir / f"rev_lbl_{i:03d}.txt"

        # Unique color distinct from base (green channel varied)
        img_sha, _ = _create_test_png(img_path, color=(5, (i + 1) * 11 % 256, 180))
        lbl_sha, counts = _create_yolo_label(lbl_path)

        rec = {
            "id": f"shel5k_v4_hard_hat_workers_{i:03d}",
            "split": split,
            "source_image": str(img_path.resolve()),
            "source_label": str(lbl_path.resolve()),
            "sha256": img_sha,
            "label_sha256": lbl_sha,
            "width": 16,
            "height": 16,
            "class_counts": counts,
            "scene_group": f"rev_scene_group_{i}",
            "accepted": True,
            "visual_review_passed": True,
            "annotation_review_passed": True,
            "duplicate_review_passed": True,
            "construction_scene": True,
            "reviewer": "coordinator_visual_review",
            "review_notes": f"Reviewed sample {i} for worn hardhat and person head boxes.",
            "provenance": {
                "source_url": "https://example.org/dataset/shel5k",
                "doi": "10.1000/182",
                "license": "CC-BY-4.0",
                "source_id": f"source_img_{i:03d}",
                "archive_sha256": "a" * 64,
                "source_annotation_sha256": "b" * 64,
                "modifications": "Cropped and standardized annotations.",
            },
        }
        records.append(rec)

    reviewed_obj = {
        "schema_version": 1,
        "review_method": "local_visual_review",
        "human_reviewed": False,
        "records": records,
    }
    json_path = source_dir / "reviewed_input.json"
    json_path.write_text(json.dumps(reviewed_obj, indent=2) + "\n", encoding="utf-8")
    return json_path, reviewed_obj


class TestAppendReviewedSupplement(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir_obj = tempfile.TemporaryDirectory()
        self.test_root = Path(self.temp_dir_obj.name)
        self.base_dir = self.test_root / "base_dataset"
        self.source_dir = self.test_root / "reviewed_sources"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.source_dir.mkdir(parents=True, exist_ok=True)

        self.base_manifest_sha, self.base_records = _create_base_fixture(self.base_dir, count=20)
        self.reviewed_json_path, self.reviewed_data = _create_reviewed_fixture(self.source_dir, count=20)

    def tearDown(self) -> None:
        self.temp_dir_obj.cleanup()

    def test_01_exact_20_base_plus_20_additions(self) -> None:
        """Requirement 1: 20 base + 20 additions gives 40 total with exact 28/6/6 splits."""
        output_dir = self.test_root / "output_v7"
        summary = build(
            base=self.base_dir,
            reviewed=self.reviewed_json_path,
            output=output_dir,
            expected_base_sha=self.base_manifest_sha,
        )

        # Verify summary stats
        self.assertEqual(summary["totalImages"], 40)
        self.assertEqual(summary["baseImages"], 20)
        self.assertEqual(summary["addedImages"], 20)
        self.assertEqual(summary["reviewedImages"], 20)
        self.assertEqual(summary["counts"], {"train": 28, "val": 6, "test": 6})
        self.assertEqual(summary["ratios"]["train"], 0.7)
        self.assertEqual(summary["ratios"]["val"], 0.15)
        self.assertEqual(summary["ratios"]["test"], 0.15)
        self.assertTrue(summary["complete"])

        # Verify all output artifacts exist
        for expected_file in (
            "manifest.json",
            "summary.json",
            "audit.json",
            "statistics.json",
            "metadata.json",
            "data.yaml",
            "reports/split_manifest.csv",
            "reports/image_inventory.csv",
            "README.md",
        ):
            target = output_dir / expected_file
            self.assertTrue(target.exists(), f"Missing artifact: {expected_file}")
            self.assertFalse(target.is_symlink(), f"Artifact must not be symlink: {expected_file}")

        # Verify physical copies (not symlinks) for images and labels
        for img_file in output_dir.glob("images/*/*.*"):
            self.assertFalse(img_file.is_symlink(), f"Image must be physical copy: {img_file}")
        for lbl_file in output_dir.glob("labels/*/*.txt"):
            self.assertFalse(lbl_file.is_symlink(), f"Label must be physical copy: {lbl_file}")

        # Verify statistics.json
        stats_path = output_dir / "statistics.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(len(stats), 4)
        splits = {s["split"]: s for s in stats}
        self.assertIn("train", splits)
        self.assertIn("val", splits)
        self.assertIn("test", splits)
        self.assertIn("combined", splits)
        self.assertEqual(splits["combined"]["images"], 40)
        self.assertEqual(splits["combined"]["total_objects"], 80)  # 2 objects per image * 40

        # Verify data.yaml contents
        yaml_content = (output_dir / "data.yaml").read_text(encoding="utf-8")
        self.assertIn(output_dir.resolve().as_posix(), yaml_content)
        self.assertIn("nc: 2", yaml_content)
        self.assertIn("0: hat", yaml_content)
        self.assertIn("1: person", yaml_content)

        # Verify reports headers and row counts
        with open(output_dir / "reports" / "split_manifest.csv", encoding="utf-8") as f:
            reader = list(csv.reader(f))
            self.assertEqual(reader[0], ["id", "split", "output_image", "output_label"])
            self.assertEqual(len(reader), 41)  # header + 40 rows

        with open(output_dir / "reports" / "image_inventory.csv", encoding="utf-8") as f:
            reader = list(csv.reader(f))
            self.assertEqual(reader[0], ["id", "width", "height", "hat_objects", "person_objects"])
            self.assertEqual(len(reader), 41)

        # Verify metadata.json frontend type expectations
        meta_path = output_dir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta.get("seed"), 42)
        self.assertEqual(meta.get("seed42"), 42)
        self.assertEqual(meta.get("splitMode"), "append_preserve_base_70_15_15")

    def test_02_all_original_records_bytes_splits_unchanged(self) -> None:
        """Requirement 2: Every base record, file, label, and split is preserved unchanged."""
        output_dir = self.test_root / "output_preserved"
        build(
            base=self.base_dir,
            reviewed=self.reviewed_json_path,
            output=output_dir,
            expected_base_sha=self.base_manifest_sha,
        )

        out_manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(out_manifest), 40)

        # Old rows must remain exactly equal to base manifest rows
        for i in range(20):
            orig = self.base_records[i]
            cur = out_manifest[i]
            self.assertEqual(cur, orig, f"Base record {i} was altered in output manifest")

            # Check original bytes match exactly
            orig_img_bytes = (self.base_dir / orig["image"]).read_bytes()
            out_img_bytes = (output_dir / cur["image"]).read_bytes()
            self.assertEqual(orig_img_bytes, out_img_bytes)

            orig_lbl_bytes = (self.base_dir / orig["label"]).read_bytes()
            out_lbl_bytes = (output_dir / cur["label"]).read_bytes()
            self.assertEqual(orig_lbl_bytes, out_lbl_bytes)

            # Check split unchanged
            self.assertEqual(orig["split"], cur["split"])

    def test_03_audit_remains_pending(self) -> None:
        """Requirement 3: audit.json MUST state pending_independent_audit, never self-certify passed."""
        output_dir = self.test_root / "output_audit_check"
        build(
            base=self.base_dir,
            reviewed=self.reviewed_json_path,
            output=output_dir,
            expected_base_sha=self.base_manifest_sha,
        )

        audit_data = json.loads((output_dir / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit_data.get("state"), "pending_independent_audit")
        self.assertNotEqual(audit_data.get("state"), "passed")
        self.assertEqual(audit_data.get("reviewedImages"), 20)

        manifest_sha = hashlib.sha256((output_dir / "manifest.json").read_bytes()).hexdigest().lower()
        self.assertEqual(audit_data.get("manifestSha"), manifest_sha)

    def test_04_invalid_review_booleans(self) -> None:
        """Requirement 4: Invalid review booleans or false human_reviewed claims must fail."""
        boolean_fields = [
            "accepted",
            "visual_review_passed",
            "annotation_review_passed",
            "duplicate_review_passed",
            "construction_scene",
        ]

        for field in boolean_fields:
            with self.subTest(f"Reject record with {field}=False"):
                bad_obj = copy.deepcopy(self.reviewed_data)
                bad_obj["records"][0][field] = False
                bad_json_path = self.source_dir / f"bad_{field}.json"
                bad_json_path.write_text(json.dumps(bad_obj), encoding="utf-8")

                out_dir = self.test_root / f"out_bad_{field}"
                with self.assertRaises(ValueError):
                    build(self.base_dir, bad_json_path, out_dir, self.base_manifest_sha)
                self.assertFalse(out_dir.exists())

        with self.subTest("Reject false human_reviewed=True claim"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            bad_obj["human_reviewed"] = True
            bad_json_path = self.source_dir / "bad_human_review.json"
            bad_json_path.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_bad_human_review"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json_path, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

    def test_05_missing_attribution(self) -> None:
        """Requirement 5: Missing license, source_url, or invalid provenance hashes must fail."""
        cases = [
            ("empty_license", lambda rec: rec["provenance"].update({"license": ""})),
            ("missing_source_url", lambda rec: rec["provenance"].update({"source_url": "   "})),
            ("missing_source_id", lambda rec: rec["provenance"].update({"source_id": ""})),
            ("invalid_archive_sha", lambda rec: rec["provenance"].update({"archive_sha256": "bad_hex"})),
            ("short_annotation_sha", lambda rec: rec["provenance"].update({"source_annotation_sha256": "1234"})),
            ("missing_modifications", lambda rec: rec["provenance"].pop("modifications")),
            ("missing_provenance", lambda rec: rec.pop("provenance")),
        ]

        for case_name, modifier in cases:
            with self.subTest(case_name=case_name):
                bad_obj = copy.deepcopy(self.reviewed_data)
                modifier(bad_obj["records"][0])
                bad_json = self.source_dir / f"bad_prov_{case_name}.json"
                bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

                out_dir = self.test_root / f"out_prov_{case_name}"
                with self.assertRaises(ValueError):
                    build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
                self.assertFalse(out_dir.exists())

    def test_06_wrong_source_hashes(self) -> None:
        """Requirement 6: Mismatches between file bytes and declared hashes must fail."""
        with self.subTest("Image SHA mismatch"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            bad_obj["records"][0]["sha256"] = "f" * 64
            bad_json = self.source_dir / "bad_img_sha.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_bad_img_sha"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

        with self.subTest("Label SHA mismatch"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            bad_obj["records"][0]["label_sha256"] = "0" * 64
            bad_json = self.source_dir / "bad_lbl_sha.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_bad_lbl_sha"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

    def test_07_invalid_nan_out_of_bounds_labels(self) -> None:
        """Requirement 7: Invalid, NaN, out-of-bounds, or empty YOLO labels must fail."""
        cases = [
            ("nan_coordinate", "0 nan 0.5 0.2 0.2\n"),
            ("inf_coordinate", "0 0.5 inf 0.2 0.2\n"),
            ("class_2_person_fullbody", "2 0.5 0.5 0.2 0.2\n"),
            ("negative_dimension", "0 0.5 0.5 -0.2 0.2\n"),
            ("zero_dimension", "0 0.5 0.5 0.0 0.2\n"),
            ("out_of_bounds_edge", "0 0.95 0.5 0.2 0.2\n"),  # x2 = 1.05 > 1.0
            ("negative_edge", "0 0.05 0.5 0.2 0.2\n"),       # x1 = -0.05 < 0.0
            ("four_tokens", "0 0.5 0.5 0.2\n"),
            ("empty_label", ""),
        ]

        for case_name, label_text in cases:
            with self.subTest(case_name=case_name):
                lbl_file = self.source_dir / f"invalid_lbl_{case_name}.txt"
                lbl_file.write_text(label_text, encoding="utf-8")
                lbl_sha = compute_file_sha256(lbl_file)

                bad_obj = copy.deepcopy(self.reviewed_data)
                bad_obj["records"][0]["source_label"] = str(lbl_file.resolve())
                bad_obj["records"][0]["label_sha256"] = lbl_sha
                bad_json = self.source_dir / f"bad_lbl_{case_name}.json"
                bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

                out_dir = self.test_root / f"out_lbl_{case_name}"
                with self.assertRaises(ValueError):
                    build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
                self.assertFalse(out_dir.exists())

    def test_08_wrong_14_3_3(self) -> None:
        """Requirement 8: Non-divisible counts or non-exact 70/15/15 splits must fail."""
        with self.subTest("Wrong split balance (15/3/2 instead of 14/3/3)"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            # Change record 19 from test to train
            bad_obj["records"][19]["split"] = "train"
            bad_json = self.source_dir / "bad_split_counts.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_bad_split_counts"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

        with self.subTest("Count not divisible by 20 (19 records)"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            bad_obj["records"] = bad_obj["records"][:19]
            bad_json = self.source_dir / "bad_count_19.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_count_19"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

        with self.subTest("Empty records list"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            bad_obj["records"] = []
            bad_json = self.source_dir / "bad_count_0.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_count_0"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

    def test_09_group_leakage(self) -> None:
        """Requirement 9: Scene group leakage across splits must fail."""
        with self.subTest("Leakage within additions"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            # Record 0 is train, record 14 is val. Give them the same scene_group.
            bad_obj["records"][0]["scene_group"] = "shared_leak_group"
            bad_obj["records"][14]["scene_group"] = "shared_leak_group"
            bad_json = self.source_dir / "group_leak_additions.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_group_leak_additions"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

        with self.subTest("Leakage between addition and base"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            # Base record 0 has group 'base_group_0' in split 'train'.
            # Assign 'base_group_0' to addition record 14 which has split 'val'.
            bad_obj["records"][14]["scene_group"] = "base_group_0"
            bad_json = self.source_dir / "group_leak_base.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_group_leak_base"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

    def test_10_duplicate_image_sha_and_rgb_different_png_encoding(self) -> None:
        """Requirement 10: Reject duplicate image SHA and duplicate decoded RGB across encodings."""
        with self.subTest("Identical file SHA duplicate within additions"):
            bad_obj = copy.deepcopy(self.reviewed_data)
            # Record 1 references image of Record 0
            bad_obj["records"][1]["source_image"] = bad_obj["records"][0]["source_image"]
            bad_obj["records"][1]["sha256"] = bad_obj["records"][0]["sha256"]
            bad_json = self.source_dir / "dup_file_sha.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_dup_file_sha"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

        with self.subTest("Identical decoded RGB with different PNG encoding (within additions)"):
            # Create second image with exact same RGB pixels as addition 0, but different PNG chunk
            img0_path = Path(self.reviewed_data["records"][0]["source_image"])
            with Image.open(img0_path) as im:
                rgb_color = im.getpixel((0, 0))

            variant_img_path = self.source_dir / "variant_encoding_addition.png"
            var_file_sha, var_rgb_sha = _create_test_png(
                variant_img_path, color=rgb_color, comment="different_png_metadata_chunk"
            )

            # Assert file SHA is different, but decoded RGB hash is identical
            self.assertNotEqual(var_file_sha, self.reviewed_data["records"][0]["sha256"])
            orig_rgb_sha, _, _ = compute_decoded_rgb_hash(img0_path, 16, 16)
            self.assertEqual(var_rgb_sha, orig_rgb_sha)

            bad_obj = copy.deepcopy(self.reviewed_data)
            bad_obj["records"][1]["source_image"] = str(variant_img_path.resolve())
            bad_obj["records"][1]["sha256"] = var_file_sha
            bad_json = self.source_dir / "dup_rgb_variant.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_dup_rgb_variant"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

        with self.subTest("Identical decoded RGB matching a base image"):
            # Addition 0 matches base image 0 pixels
            base_img0_path = self.base_dir / self.base_records[0]["image"]
            with Image.open(base_img0_path) as im:
                base_color = im.getpixel((0, 0))

            base_match_img_path = self.source_dir / "match_base_pixels.png"
            m_file_sha, _ = _create_test_png(
                base_match_img_path, color=base_color, comment="chunk_matches_base_rgb"
            )

            bad_obj = copy.deepcopy(self.reviewed_data)
            bad_obj["records"][0]["source_image"] = str(base_match_img_path.resolve())
            bad_obj["records"][0]["sha256"] = m_file_sha
            bad_json = self.source_dir / "dup_rgb_matches_base.json"
            bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

            out_dir = self.test_root / "out_dup_rgb_matches_base"
            with self.assertRaises(ValueError):
                build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

    def test_11_output_overlap_and_existing_output(self) -> None:
        """Requirement 11: Output must not exist, overlap with base or sources, or delete inputs."""
        with self.subTest("Output path already exists"):
            existing_dir = self.test_root / "existing_output"
            existing_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises((OutputExistsError, FileExistsError, ValueError)):
                build(self.base_dir, self.reviewed_json_path, existing_dir, self.base_manifest_sha)

        with self.subTest("Output equals base directory"):
            with self.assertRaises((OutputExistsError, FileExistsError, ValueError)):
                build(self.base_dir, self.reviewed_json_path, self.base_dir, self.base_manifest_sha)

        with self.subTest("Output inside base directory"):
            nested_output = self.base_dir / "nested_out"
            with self.assertRaises(ValueError):
                build(self.base_dir, self.reviewed_json_path, nested_output, self.base_manifest_sha)

        with self.subTest("Output inside source directory"):
            nested_source_out = self.source_dir / "nested_out"
            with self.assertRaises(ValueError):
                build(self.base_dir, self.reviewed_json_path, nested_source_out, self.base_manifest_sha)

        with self.subTest("Inputs preserved on build error"):
            # Ensure base and source directories are intact after all error scenarios
            self.assertTrue(self.base_dir.exists())
            self.assertEqual(len(list(self.base_dir.glob("images/*/*.png"))), 20)
            self.assertTrue(self.source_dir.exists())
            self.assertEqual(len(list(self.source_dir.glob("rev_img_*.png"))), 20)

    def test_12_base_manifest_audit_mismatch(self) -> None:
        """Requirement 12: Base manifest SHA, audit state, or ratio mismatch must fail."""
        with self.subTest("Wrong expected base SHA"):
            out_dir = self.test_root / "out_wrong_expected_sha"
            with self.assertRaises(ValueError):
                build(self.base_dir, self.reviewed_json_path, out_dir, "0" * 64)
            self.assertFalse(out_dir.exists())

        with self.subTest("Base summary manifestSha mismatch"):
            bad_base = self.test_root / "base_bad_summary"
            shutil.copytree(self.base_dir, bad_base)
            sum_data = json.loads((bad_base / "summary.json").read_text(encoding="utf-8"))
            sum_data["manifestSha"] = "e" * 64
            (bad_base / "summary.json").write_text(json.dumps(sum_data), encoding="utf-8")

            out_dir = self.test_root / "out_bad_base_summary"
            with self.assertRaises(ValueError):
                build(bad_base, self.reviewed_json_path, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

        with self.subTest("Base audit state not passed"):
            bad_base = self.test_root / "base_audit_pending"
            shutil.copytree(self.base_dir, bad_base)
            audit_data = json.loads((bad_base / "audit.json").read_text(encoding="utf-8"))
            audit_data["state"] = "pending_audit"
            (bad_base / "audit.json").write_text(json.dumps(audit_data), encoding="utf-8")

            out_dir = self.test_root / "out_base_audit_pending"
            with self.assertRaises(ValueError):
                build(bad_base, self.reviewed_json_path, out_dir, self.base_manifest_sha)
            self.assertFalse(out_dir.exists())

        with self.subTest("Base synthetic row in test split"):
            bad_base = self.test_root / "base_bad_synthetic"
            shutil.copytree(self.base_dir, bad_base)
            manifest = json.loads((bad_base / "manifest.json").read_text(encoding="utf-8"))
            # Make a test row synthetic
            manifest[19]["synthetic"] = True
            new_m_bytes = json.dumps(manifest, indent=2).encode("utf-8") + b"\n"
            new_sha = hashlib.sha256(new_m_bytes).hexdigest().lower()
            (bad_base / "manifest.json").write_bytes(new_m_bytes)
            (bad_base / "summary.json").write_text(json.dumps({"complete": True, "manifestSha": new_sha}), encoding="utf-8")
            (bad_base / "audit.json").write_text(json.dumps({"state": "passed", "manifestSha": new_sha}), encoding="utf-8")

            out_dir = self.test_root / "out_base_bad_synthetic"
            with self.assertRaises(ValueError):
                build(bad_base, self.reviewed_json_path, out_dir, new_sha)
            self.assertFalse(out_dir.exists())

    def test_13_output_creation_race_preserves_marker(self) -> None:
        """Requirement: Output creation race condition must preserve preexisting marker and not recursively delete."""
        from unittest.mock import patch

        race_dir = self.test_root / "race_output_dir"
        marker_file = race_dir / "race_marker.txt"

        orig_mkdir = Path.mkdir

        def fake_mkdir(path_self, *args, **kwargs):
            if Path(path_self).resolve() == race_dir.resolve():
                orig_mkdir(path_self, parents=True, exist_ok=True)
                marker_file.write_text("preexisting_race_data", encoding="utf-8")
                raise FileExistsError("Simulated race: directory created by competing process")
            return orig_mkdir(path_self, *args, **kwargs)

        with patch.object(Path, "mkdir", autospec=True, side_effect=fake_mkdir):
            with self.assertRaises((OutputExistsError, FileExistsError, ValueError)):
                build(self.base_dir, self.reviewed_json_path, race_dir, self.base_manifest_sha)

        # Preexisting race marker and directory must NOT be deleted
        self.assertTrue(race_dir.exists())
        self.assertTrue(marker_file.exists())
        self.assertEqual(marker_file.read_text(encoding="utf-8"), "preexisting_race_data")
        # Ensure no complete summary was emitted
        self.assertFalse((race_dir / "summary.json").exists())

    def test_14_late_copy_failure_leaves_no_complete_catalog(self) -> None:
        """Requirement: On late copy failure, leave incomplete output for inspection with no complete summary/audit passed."""
        from unittest.mock import patch

        out_dir = self.test_root / "out_late_failure"
        copy_count = 0
        orig_copy2 = shutil.copy2

        def failing_copy2(src, dst, *args, **kwargs):
            nonlocal copy_count
            copy_count += 1
            if copy_count >= 10:
                raise OSError("Simulated late I/O error during file copy")
            return orig_copy2(src, dst, *args, **kwargs)

        with patch("shutil.copy2", side_effect=failing_copy2):
            with self.assertRaises(OSError):
                build(self.base_dir, self.reviewed_json_path, out_dir, self.base_manifest_sha)

        # Incomplete directory is left for inspection (not deleted via rmtree)
        self.assertTrue(out_dir.exists())
        # summary.json must either not exist or have complete: False
        summary_file = out_dir / "summary.json"
        if summary_file.exists():
            sum_data = json.loads(summary_file.read_text(encoding="utf-8"))
            self.assertFalse(sum_data.get("complete", False))
        # audit.json must not state passed
        audit_file = out_dir / "audit.json"
        if audit_file.exists():
            aud_data = json.loads(audit_file.read_text(encoding="utf-8"))
            self.assertNotEqual(aud_data.get("state"), "passed")
        # Inputs must remain completely intact
        self.assertTrue(self.base_dir.exists())
        self.assertTrue(self.source_dir.exists())

    def test_15_incorrect_declared_base_counts(self) -> None:
        """Requirement: Reject base summary with mismatched declared counts or totalImages."""
        cases = [
            ("wrong_totalImages", {"totalImages": 99}),
            ("wrong_train_count", {"counts": {"train": 10, "val": 3, "test": 3, "total": 20}}),
            ("wrong_val_count", {"counts": {"train": 14, "val": 9, "test": 3, "total": 20}}),
            ("wrong_test_count", {"counts": {"train": 14, "val": 3, "test": 9, "total": 20}}),
            ("wrong_counts_total", {"counts": {"total": 99, "train": 14, "val": 3, "test": 3}}),
        ]

        for case_name, patch_dict in cases:
            with self.subTest(case_name=case_name):
                bad_base = self.test_root / f"base_counts_{case_name}"
                shutil.copytree(self.base_dir, bad_base)
                sum_path = bad_base / "summary.json"
                sum_data = json.loads(sum_path.read_text(encoding="utf-8"))
                sum_data.update(patch_dict)
                sum_path.write_text(json.dumps(sum_data, indent=2), encoding="utf-8")

                out_dir = self.test_root / f"out_{case_name}"
                with self.assertRaises(ValueError):
                    build(bad_base, self.reviewed_json_path, out_dir, self.base_manifest_sha)
                self.assertFalse(out_dir.exists())

    def test_16_optional_phash_evidence_preservation(self) -> None:
        """Requirement: Preserve reviewed row phash, phash_mirror, review_index, nearest_frozen_phash, and duplicate evidence without fabrication."""
        rev_data_copy = copy.deepcopy(self.reviewed_data)
        # Add evidence fields to first record
        rec0 = rev_data_copy["records"][0]
        rec0["phash"] = "a1b2c3d4e5f60718"
        rec0["phash_mirror"] = "81706f5e4d3c2b1a"
        rec0["review_index"] = 42
        rec0["nearest_frozen_phash"] = "f0f0f0f0f0f0f0f0"
        rec0["duplicate_evidence"] = "phash distance 12"
        rec0["duplicate_of"] = "dup_sample_1"

        # Record 1 omits them (ensure no fabrication)
        rec1 = rev_data_copy["records"][1]
        rec1.pop("phash", None)
        rec1.pop("phash_mirror", None)
        rec1.pop("review_index", None)
        rec1.pop("nearest_frozen_phash", None)
        rec1.pop("duplicate_evidence", None)
        rec1.pop("duplicate_of", None)

        phash_json = self.source_dir / "reviewed_with_phash.json"
        phash_json.write_text(json.dumps(rev_data_copy, indent=2), encoding="utf-8")

        out_dir = self.test_root / "out_phash_preserved"
        build(self.base_dir, phash_json, out_dir, self.base_manifest_sha)

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        added_rec0 = next(r for r in manifest if r["id"] == rec0["id"])
        self.assertEqual(added_rec0.get("phash"), "a1b2c3d4e5f60718")
        self.assertEqual(added_rec0.get("phash_mirror"), "81706f5e4d3c2b1a")
        self.assertEqual(added_rec0.get("review_index"), 42)
        self.assertEqual(added_rec0.get("nearest_frozen_phash"), "f0f0f0f0f0f0f0f0")
        self.assertEqual(added_rec0.get("duplicate_evidence"), "phash distance 12")
        self.assertEqual(added_rec0.get("duplicate_of"), "dup_sample_1")

        added_rec1 = next(r for r in manifest if r["id"] == rec1["id"])
        self.assertNotIn("phash", added_rec1)
        self.assertNotIn("phash_mirror", added_rec1)
        self.assertNotIn("review_index", added_rec1)
        self.assertNotIn("nearest_frozen_phash", added_rec1)
        self.assertNotIn("duplicate_evidence", added_rec1)
        self.assertNotIn("duplicate_of", added_rec1)

    def test_17_reject_intermediate_symlink(self) -> None:
        """Requirement: Reject intermediate symlink or junction in base or source path."""
        try:
            symlink_src_dir = self.test_root / "symlink_sources"
            symlink_src_dir.symlink_to(self.source_dir, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks not permitted in this environment")

        bad_json = symlink_src_dir / "reviewed_input.json"
        out_dir = self.test_root / "out_symlink_test"
        with self.assertRaises(ValueError):
            build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
        self.assertFalse(out_dir.exists())

    def test_18_reject_whitespace_id(self) -> None:
        """Requirement: Reject unsafe whitespace-normalized id values; enforce raw token equality."""
        cases = [
            ("leading_space", " id_with_space"),
            ("trailing_space", "id_with_space "),
            ("tab_space", "\tid_tab"),
        ]
        for name, bad_id in cases:
            with self.subTest(case_name=name):
                bad_obj = copy.deepcopy(self.reviewed_data)
                bad_obj["records"][0]["id"] = bad_id
                bad_json = self.source_dir / f"bad_id_{name}.json"
                bad_json.write_text(json.dumps(bad_obj), encoding="utf-8")

                out_dir = self.test_root / f"out_bad_id_{name}"
                with self.assertRaises(ValueError):
                    build(self.base_dir, bad_json, out_dir, self.base_manifest_sha)
                self.assertFalse(out_dir.exists())

    def test_19_second_batch_inherits_reviewed_history_without_counting_as_additions(self) -> None:
        """
        Requirement: Second reviewed batch builder keeps base rows exactly unchanged,
        derives metadata version and README version from output suffix _vN (e.g. v8),
        tracks cumulative reviewedImages=40, while addedImages=20 (current additions count),
        and leaves audit pending.
        """
        v7_base_dir = self.test_root / "v7_base_dataset"
        v7_base_dir.mkdir(parents=True, exist_ok=True)
        # Create base fixture where all 20 rows are already reviewed (simulating base v7)
        v7_sha, v7_recs = _create_base_fixture(v7_base_dir, count=20, include_reviewed=True)

        output_v8_dir = self.test_root / "shwd_reviewed_v8"
        summary = build(
            base=v7_base_dir,
            reviewed=self.reviewed_json_path,
            output=output_v8_dir,
            expected_base_sha=v7_sha,
        )

        # 1. Exact count separation
        self.assertEqual(summary["totalImages"], 40)
        self.assertEqual(summary["baseImages"], 20)
        self.assertEqual(summary["addedImages"], 20)  # ONLY new additions
        self.assertEqual(summary["reviewedImages"], 40)  # Cumulative: 20 inherited + 20 new
        self.assertEqual(summary["counts"], {"train": 28, "val": 6, "test": 6})
        self.assertTrue(summary["complete"])

        # 2. Version derivation
        meta = json.loads((output_v8_dir / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], "v8")
        self.assertEqual(meta["source"], "shwd_reviewed_v8")

        readme = (output_v8_dir / "README.md").read_text(encoding="utf-8")
        self.assertIn("# Audited YOLO Head Dataset (v8 Expansion)", readme)

        # 3. Audit remains pending with reviewedImages count
        audit = json.loads((output_v8_dir / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["state"], "pending_independent_audit")
        self.assertEqual(audit["reviewedImages"], 40)

        # 4. Base records exactly preserved
        out_manifest = json.loads((output_v8_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(out_manifest), 40)
        for i in range(20):
            orig = v7_recs[i]
            cur = out_manifest[i]
            self.assertEqual(cur, orig)
            self.assertTrue(cur.get("visual_review_passed"))


if __name__ == "__main__":
    unittest.main()
