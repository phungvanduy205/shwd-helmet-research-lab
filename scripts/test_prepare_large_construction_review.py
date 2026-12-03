#!/usr/bin/env python3
"""
scripts/test_prepare_large_construction_review.py

Unit test suite for scripts/prepare_large_construction_review.py using synthetic temporary fixtures.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import unittest.mock

import cv2
import numpy as np
from PIL import Image, ImageOps

import scripts.prepare_large_construction_review
from scripts.prepare_large_construction_review import (
    box_iou,
    compute_decoded_rgb_hashes_from_bgr,
    compute_file_sha256,
    compute_phash_from_bgr,
    compute_phash_mirror_from_bgr,
    prepare,
    source_filename_group,
)


class TestPrepareLargeConstructionReview(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.img_dir = self.root / "images"
        self.lbl_dir = self.root / "labels"
        self.lic_dir = self.root / "licenses"
        self.img_dir.mkdir(parents=True)
        self.lbl_dir.mkdir(parents=True)
        self.lic_dir.mkdir(parents=True)

        # Create dummy license evidence file
        self.lic_file = self.lic_dir / "license.txt"
        self.lic_file.write_text("MIT License synthetic fixture", encoding="utf-8")
        self.lic_sha = compute_file_sha256(self.lic_file)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _create_synthetic_image(
        self,
        name: str,
        width: int = 128,
        height: int = 128,
        pattern: str = "solid",
        color: tuple[int, int, int] = (120, 120, 120),
    ) -> tuple[Path, str, str, str, str, str]:
        """Create a synthetic image and return (path, file_sha, legacy_psha, canon_psha, phash, phash_m)."""
        p = self.img_dir / name
        arr = np.full((height, width, 3), color, dtype=np.uint8)
        if pattern == "checker":
            step = 16
            for y in range(0, height, step):
                for x in range(0, width, step):
                    if ((x // step) + (y // step)) % 2 == 0:
                        arr[y : y + step, x : x + step] = (240, 240, 240)
                    else:
                        arr[y : y + step, x : x + step] = (20, 20, 20)
        elif pattern == "gradient_h":
            for x in range(width):
                val = int((x / width) * 255)
                arr[:, x] = (val, val, 255 - val)
        elif pattern == "gradient_v":
            for y in range(height):
                val = int((y / height) * 255)
                arr[y, :] = (255 - val, val, val)
        elif pattern == "stripes":
            for y in range(0, height, 8):
                arr[y : y + 4, :] = (10, 240, 10)
        elif pattern == "circles":
            cv2.circle(arr, (width // 2, height // 2), width // 4, (255, 0, 0), -1)
        elif pattern.startswith("noise_"):
            seed = int(pattern.split("_", 1)[1])
            rng = np.random.RandomState(seed)
            arr = rng.randint(0, 256, (height, width, 3), dtype=np.uint8)
        elif pattern == "quadrants":
            half_w, half_h = width // 2, height // 2
            arr[:half_h, :half_w] = (255, 0, 0)
            arr[:half_h, half_w:] = (0, 255, 0)
            arr[half_h:, :half_w] = (0, 0, 255)
            arr[half_h:, half_w:] = (255, 255, 0)
        elif pattern == "diagonal":
            for y in range(height):
                for x in range(width):
                    arr[y, x] = ((x + y) * 2 % 256, (x * 3) % 256, (y * 5) % 256)

        Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)).save(p, format="PNG")
        fsha = compute_file_sha256(p)
        legacy_psha, canon_psha = compute_decoded_rgb_hashes_from_bgr(arr)
        phash = compute_phash_from_bgr(arr)
        phash_m = compute_phash_mirror_from_bgr(arr)
        return p, fsha, legacy_psha, canon_psha, phash, phash_m

    def _create_synthetic_label(
        self,
        name: str,
        lines: list[tuple[int, float, float, float, float]],
        crlf: bool = False,
    ) -> tuple[Path, str, str, dict[str, int]]:
        """Create YOLO label file, return (path, raw_sha, lf_sha, class_counts)."""
        p = self.lbl_dir / name
        line_strs = [f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls_id, xc, yc, w, h in lines]
        sep = "\r\n" if crlf else "\n"
        content = sep.join(line_strs) + sep
        raw_bytes = content.encode("utf-8")
        p.write_bytes(raw_bytes)
        raw_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        lf_bytes = raw_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        lf_sha = hashlib.sha256(lf_bytes).hexdigest().lower()

        counts = {"0": sum(1 for c, *_ in lines if c == 0), "1": sum(1 for c, *_ in lines if c == 1)}
        return p, raw_sha, lf_sha, counts

    def _build_minimal_candidate(
        self,
        cid: str,
        img_name: str,
        lbl_name: str,
        pattern: str = "checker",
        color: tuple[int, int, int] = (100, 100, 100),
        boxes: list[tuple[int, float, float, float, float]] | None = None,
        crlf_label: bool = False,
        use_lf_hash: bool = False,
        source_filename: str | None = None,
        width: int = 128,
        height: int = 128,
    ) -> dict:
        img_p, fsha, legacy_psha, canon_psha, phash, phash_m = self._create_synthetic_image(
            img_name, width=width, height=height, pattern=pattern, color=color
        )
        if boxes is None:
            # 2 heads: 1 hat (0), 1 person (1)
            # Both boxes > 8px (e.g. 0.2 * 128 = 25.6px)
            boxes = [
                (0, 0.3, 0.3, 0.2, 0.2),
                (1, 0.7, 0.7, 0.2, 0.2),
            ]
        lbl_p, raw_lsha, lf_lsha, counts = self._create_synthetic_label(lbl_name, boxes, crlf=crlf_label)

        lsha_to_declare = lf_lsha if use_lf_hash else raw_lsha

        mapped_boxes = [{"class_id": c, "bbox": [xc, yc, w, h]} for c, xc, yc, w, h in boxes]

        return {
            "id": cid,
            "image": str(img_p),
            "label": str(lbl_p),
            "file_sha256": fsha,
            "pixel_sha256": legacy_psha,
            "label_sha256": lsha_to_declare,
            "width": width,
            "height": height,
            "source_filename": source_filename or img_name,
            "source_split": "train",
            "source_page": "https://example.org/page",
            "source_url": "https://example.org/image.jpg",
            "license": "CC-BY-4.0",
            "license_evidence": {"path": str(self.lic_file), "sha256": self.lic_sha},
            "mapped_boxes": mapped_boxes,
            "class_counts": counts,
        }

    def _write_json(self, path: Path, data: Any) -> Path:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def test_deterministic_selection(self) -> None:
        """Verify deterministic selection ordering across multiple runs."""
        cands = [
            self._build_minimal_candidate("cand_b", "img_b.png", "lbl_b.txt", pattern="gradient_h"),
            self._build_minimal_candidate("cand_a", "img_a.png", "lbl_a.txt", pattern="checker"),
            self._build_minimal_candidate("cand_c", "img_c.png", "lbl_c.txt", pattern="stripes"),
        ]
        cands_file = self._write_json(self.root / "cands.json", cands)
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        excl_file = self._write_json(self.root / "excl.json", [])

        out1 = self.root / "out1"
        out2 = self.root / "out2"

        res1 = prepare(cands_file, base_man, base_idx, prot_idx, excl_file, out1, limit=10)
        res2 = prepare(cands_file, base_man, base_idx, prot_idx, excl_file, out2, limit=10)

        self.assertEqual(res1["selected_count"], res2["selected_count"])
        rec1 = json.loads((out1 / "records.json").read_text(encoding="utf-8"))
        rec2 = json.loads((out2 / "records.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"] for r in rec1], [r["id"] for r in rec2])

    def test_raw_byte_hash_mismatch_rejected(self) -> None:
        """Candidate with wrong declared file_sha256 is rejected."""
        cand = self._build_minimal_candidate("cand_bad_fsha", "img_bad_fsha.png", "lbl_bad_fsha.txt")
        cand["file_sha256"] = "a" * 64  # mismatch

        cands_file = self._write_json(self.root / "cands.json", [cand])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_bad_fsha"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertIn("raw_byte_hash_mismatch", summary["rejection_reasons"])

        rej = json.loads((out / "rejected.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rej), 1)
        self.assertEqual(rej[0]["reason"], "raw_byte_hash_mismatch")

    def test_lf_normalized_labels_accepted_with_recorded_actual_digest(self) -> None:
        """Label with CRLF bytes whose declared hash is LF-normalized is accepted with actual SHA recorded."""
        cand = self._build_minimal_candidate(
            "cand_crlf",
            "img_crlf.png",
            "lbl_crlf.txt",
            crlf_label=True,
            use_lf_hash=True,
        )

        cands_file = self._write_json(self.root / "cands.json", [cand])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_crlf"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 1)

        records = json.loads((out / "records.json").read_text(encoding="utf-8"))
        self.assertEqual(len(records), 1)
        # Declared hash is LF-normalized, actual_label_sha256 is the CRLF raw hash
        self.assertNotEqual(records[0]["label_sha256"], records[0]["actual_label_sha256"])
        actual_on_disk = compute_file_sha256(Path(cand["label"]))
        self.assertEqual(records[0]["actual_label_sha256"], actual_on_disk)

    def test_invalid_label_geometry_rejected(self) -> None:
        """Labels with out-of-bounds coords or heads < 8px are rejected."""
        # 1. Out of bounds box
        cand_oob = self._build_minimal_candidate(
            "cand_oob",
            "img_oob.png",
            "lbl_oob.txt",
            boxes=[(0, 1.2, 0.5, 0.2, 0.2), (1, 0.5, 0.5, 0.2, 0.2)],
        )
        # 2. Head < 8px (0.02 * 128 = 2.56px < 8px)
        cand_tiny = self._build_minimal_candidate(
            "cand_tiny",
            "img_tiny.png",
            "lbl_tiny.txt",
            boxes=[(0, 0.5, 0.5, 0.02, 0.02), (1, 0.2, 0.2, 0.3, 0.3)],
        )

        cands_file = self._write_json(self.root / "cands.json", [cand_oob, cand_tiny])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_geom"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertIn("invalid_label_geometry", summary["rejection_reasons"])
        self.assertIn("head_box_side_too_small_under_8px", summary["rejection_reasons"])

    def test_exact_base_or_protected_duplicate_excluded(self) -> None:
        """Candidate matching exact file or pixel SHA in base or protected index is excluded."""
        cand_base_dup = self._build_minimal_candidate("cand_bdup", "img_bdup.png", "lbl_bdup.txt")
        cand_prot_dup = self._build_minimal_candidate(
            "cand_pdup", "img_pdup.png", "lbl_pdup.txt", pattern="gradient_v"
        )

        base_man = self._write_json(
            self.root / "base_man.json",
            [{"id": "base_001", "sha256": cand_base_dup["file_sha256"]}],
        )
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(
            self.root / "prot_idx.json",
            [{"image_sha256": cand_prot_dup["file_sha256"]}],
        )
        cands_file = self._write_json(self.root / "cands.json", [cand_base_dup, cand_prot_dup])
        out = self.root / "out_dups"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertEqual(summary["rejection_reasons"].get("exact_file_sha_duplicate"), 2)

    def test_mirrored_phash_hold(self) -> None:
        """Candidate whose mirror is <= 10 hamming bits from base/protected is held."""
        # Create base image
        _, _, _, _, base_phash, base_phash_m = self._create_synthetic_image(
            "base_img.png", pattern="stripes"
        )
        base_man = self._write_json(
            self.root / "base_man.json",
            [{"id": "base_striped", "phash": base_phash, "phash_mirror": base_phash_m}],
        )

        # Create candidate image that is horizontal flip of base image
        base_pil = Image.open(self.img_dir / "base_img.png")
        flipped_pil = ImageOps.mirror(base_pil)
        cand_img_path = self.img_dir / "cand_mirror.png"
        flipped_pil.save(cand_img_path)

        cand_arr = cv2.imread(str(cand_img_path))
        c_fsha = compute_file_sha256(cand_img_path)
        c_legacy, _ = compute_decoded_rgb_hashes_from_bgr(cand_arr)

        lbl_p, raw_lsha, _, counts = self._create_synthetic_label(
            "cand_mirror.txt", [(0, 0.3, 0.3, 0.2, 0.2), (1, 0.7, 0.7, 0.2, 0.2)]
        )

        cand = {
            "id": "cand_mirror",
            "image": str(cand_img_path),
            "label": str(lbl_p),
            "file_sha256": c_fsha,
            "pixel_sha256": c_legacy,
            "label_sha256": raw_lsha,
            "width": 128,
            "height": 128,
            "source_filename": "cand_mirror.png",
            "source_split": "train",
            "source_page": "https://example.org/page",
            "source_url": "https://example.org/cand_mirror.png",
            "license": "CC-BY-4.0",
            "license_evidence": {"path": str(self.lic_file), "sha256": self.lic_sha},
            "mapped_boxes": [{"class_id": 0, "bbox": [0.3, 0.3, 0.2, 0.2]}, {"class_id": 1, "bbox": [0.7, 0.7, 0.2, 0.2]}],
            "class_counts": counts,
        }

        cands_file = self._write_json(self.root / "cands.json", [cand])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_mirror_hold"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertIn("HOLD_phash_near_reference", summary["rejection_reasons"])

    def test_same_original_filename_variants_not_both_selected(self) -> None:
        """Two candidates sharing source_filename stem before '.rf.' are not both selected."""
        cand1 = self._build_minimal_candidate(
            "cand_rf1",
            "img_rf1.png",
            "lbl_rf1.txt",
            pattern="checker",
            source_filename="building_scene_101.rf.a1b2c3.jpg",
        )
        cand2 = self._build_minimal_candidate(
            "cand_rf2",
            "img_rf2.png",
            "lbl_rf2.txt",
            pattern="gradient_h",
            source_filename="building_scene_101.rf.d4e5f6.jpg",
        )

        cands_file = self._write_json(self.root / "cands.json", [cand1, cand2])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_rf_group"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 1)
        self.assertIn(
            "same_original_source_filename_variant_already_selected",
            summary["rejection_reasons"],
        )

    def test_exclusion_ids_respected(self) -> None:
        """Exclusion IDs from excluded JSON array/dict are excluded."""
        cand1 = self._build_minimal_candidate("cand_keep", "img_keep.png", "lbl_keep.txt", pattern="checker")
        cand2 = self._build_minimal_candidate("cand_excl", "img_excl.png", "lbl_excl.txt", pattern="stripes")

        excl_file = self._write_json(
            self.root / "excl.json",
            {"records": [{"id": "cand_excl", "curation": {"holdReasons": ["prior_cohort"]}}]},
        )
        cands_file = self._write_json(self.root / "cands.json", [cand1, cand2])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_excl"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [excl_file], out)
        self.assertEqual(summary["selected_count"], 1)
        self.assertIn("excluded_id", summary["rejection_reasons"])
        records = json.loads((out / "records.json").read_text(encoding="utf-8"))
        self.assertEqual(records[0]["id"], "cand_keep")

    def test_opposite_class_duplicate_boxes_rejected(self) -> None:
        """Opposite-class boxes overlapping at IoU >= 0.8 are rejected."""
        # Two identical overlapping boxes: one class 0, one class 1 => IoU = 1.0
        cand = self._build_minimal_candidate(
            "cand_dup_box",
            "img_dup_box.png",
            "lbl_dup_box.txt",
            boxes=[
                (0, 0.5, 0.5, 0.25, 0.25),
                (1, 0.5, 0.5, 0.25, 0.25),
            ],
        )
        cands_file = self._write_json(self.root / "cands.json", [cand])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_dup_box"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertIn("opposite_class_overlap_iou_ge_0_8", summary["rejection_reasons"])

    def test_no_import_split_accept_assertions(self) -> None:
        """Verify no semantic acceptance or automatic split assertions."""
        cand = self._build_minimal_candidate("cand_safe", "img_safe.png", "lbl_safe.txt")
        cands_file = self._write_json(self.root / "cands.json", [cand])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_safe"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 1)
        self.assertFalse(summary["model_improvement_proven"])

        records = json.loads((out / "records.json").read_text(encoding="utf-8"))
        rec = records[0]
        self.assertFalse(rec["accepted"])
        self.assertFalse(rec["imported"])
        self.assertIsNone(rec["project_split"])
        self.assertEqual(rec["annotation_review_status"], "PENDING")
        self.assertEqual(rec["scene_review_status"], "PENDING")
        self.assertTrue(rec["pending_visual_review"])

    def test_source_bytes_unchanged_and_refuse_output_reuse(self) -> None:
        """Verifies input source files are unmodified and existing output directory is refused."""
        cand = self._build_minimal_candidate("cand_immut", "img_immut.png", "lbl_immut.txt")
        cands_file = self._write_json(self.root / "cands.json", [cand])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_immut"

        hash_before = compute_file_sha256(cands_file)
        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        hash_after = compute_file_sha256(cands_file)
        self.assertEqual(hash_before, hash_after)
        self.assertTrue(summary["source_immutability_verified"])

        # Re-running on existing output must raise FileExistsError
        with self.assertRaises(FileExistsError):
            prepare(cands_file, base_man, base_idx, prot_idx, [], out)

    def test_end_to_end_small_dataset_with_sheets(self) -> None:
        """End-to-end test with multiple distinct images generating sheets, records, and summary."""
        patterns = ["checker", "noise_111", "noise_222", "quadrants", "diagonal"]
        cands = []
        for idx, pat in enumerate(patterns):
            c = self._build_minimal_candidate(
                f"cand_{idx:03d}",
                f"img_{idx:03d}.png",
                f"lbl_{idx:03d}.txt",
                pattern=pat,
                color=(50 + idx * 30, 50 + idx * 30, 50 + idx * 30),
            )
            cands.append(c)

        cands_file = self._write_json(self.root / "cands.json", cands)
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_e2e"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out, limit=10)
        self.assertEqual(summary["selected_count"], 5)
        self.assertEqual(summary["achieved_count"], 5)

        # Check contact sheets generated
        raw_sheet = out / "raw-01.jpg"
        overlay_sheet = out / "overlay-01.jpg"
        self.assertTrue(raw_sheet.is_file())
        self.assertTrue(overlay_sheet.is_file())
        self.assertGreater(raw_sheet.stat().st_size, 0)
        self.assertGreater(overlay_sheet.stat().st_size, 0)

        # Check summary, records, rejected
        self.assertTrue((out / "records.json").is_file())
        self.assertTrue((out / "summary.json").is_file())
        self.assertTrue((out / "rejected.json").is_file())

    def test_contact_sheet_pagination(self) -> None:
        """Verify contact sheet pagination creates multiple paired raw/overlay files when > 8 candidates."""
        cands = []
        for idx in range(9):
            c = self._build_minimal_candidate(
                f"cand_pg_{idx:02d}",
                f"img_pg_{idx:02d}.png",
                f"lbl_pg_{idx:02d}.txt",
                pattern=f"noise_{idx * 77 + 1}",
            )
            cands.append(c)

        cands_file = self._write_json(self.root / "cands_pg.json", cands)
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_pagination"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out, limit=20)
        self.assertEqual(summary["selected_count"], 9)

        # 9 items at 8/page => 2 pages
        self.assertTrue((out / "raw-01.jpg").is_file())
        self.assertTrue((out / "overlay-01.jpg").is_file())
        self.assertTrue((out / "raw-02.jpg").is_file())
        self.assertTrue((out / "overlay-02.jpg").is_file())
        self.assertFalse((out / "raw-03.jpg").exists())

    def test_relative_paths_resolution(self) -> None:
        """Candidate image, label, and license_evidence with relative paths resolve relative to candidate file."""
        cand = self._build_minimal_candidate(
            "cand_rel",
            "img_rel.png",
            "lbl_rel.txt",
            pattern="noise_54321",
        )
        # Convert to paths relative to cands.json location (self.root)
        cand["image"] = "images/img_rel.png"
        cand["label"] = "labels/lbl_rel.txt"
        cand["license_evidence"] = {"path": "licenses/license.txt", "sha256": self.lic_sha}

        cands_file = self._write_json(self.root / "cands_rel.json", [cand])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_rel"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 1)

    def test_missing_license_evidence_triggers_hold(self) -> None:
        """Missing license evidence dictionary or missing evidence file triggers HOLD."""
        cand_no_ev = self._build_minimal_candidate("cand_no_ev", "img_no_ev.png", "lbl_no_ev.txt")
        cand_no_ev["license_evidence"] = None

        cand_bad_ev = self._build_minimal_candidate("cand_bad_ev", "img_bad_ev.png", "lbl_bad_ev.txt")
        cand_bad_ev["license_evidence"] = {"path": "licenses/nonexistent.txt", "sha256": "a" * 64}

        cands_file = self._write_json(self.root / "cands_no_ev.json", [cand_no_ev, cand_bad_ev])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_no_ev"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertIn("HOLD_missing_license_evidence", summary["rejection_reasons"])
        self.assertIn("HOLD_license_evidence_file_missing", summary["rejection_reasons"])

    def test_missing_or_invalid_declared_license_evidence_sha(self) -> None:
        """Declared license evidence SHA missing or malformed triggers HOLD."""
        cand_missing_sha = self._build_minimal_candidate("cand_no_sha", "img_no_sha.png", "lbl_no_sha.txt")
        cand_missing_sha["license_evidence"] = {"path": str(self.lic_file)}

        cand_bad_sha = self._build_minimal_candidate("cand_bad_sha", "img_bad_sha.png", "lbl_bad_sha.txt")
        cand_bad_sha["license_evidence"] = {"path": str(self.lic_file), "sha256": "not_a_valid_64_hex_hash"}

        cands_file = self._write_json(self.root / "cands_lic_sha.json", [cand_missing_sha, cand_bad_sha])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_lic_sha"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertEqual(
            summary["rejection_reasons"].get("HOLD_missing_or_invalid_declared_license_evidence_sha256"),
            2,
        )

    def test_laziness_after_limit_reached(self) -> None:
        """Verify candidate pixels past limit are never decoded; patch imdecode to raise if called on lower-ranked candidate."""
        # cand1 has 2 small heads (min side 25.6px in 128x128) -> ranks higher
        cand1 = self._build_minimal_candidate(
            "cand_rank1",
            "img_rank1.png",
            "lbl_rank1.txt",
            pattern="noise_1001",
            boxes=[(0, 0.3, 0.3, 0.2, 0.2), (1, 0.7, 0.7, 0.2, 0.2)],
        )
        # cand2 has 0 small heads (min side 51.2px in 128x128 > 32px) -> ranks lower
        cand2 = self._build_minimal_candidate(
            "cand_rank2",
            "img_rank2.png",
            "lbl_rank2.txt",
            pattern="noise_1002",
            boxes=[(0, 0.3, 0.3, 0.4, 0.4), (1, 0.7, 0.7, 0.4, 0.4)],
        )

        cands_file = self._write_json(self.root / "cands_lazy.json", [cand2, cand1])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_lazy"

        cand2_bytes = Path(cand2["image"]).read_bytes()
        real_imdecode = cv2.imdecode

        def guarded_imdecode(buf, flags):
            if bytes(buf) == cand2_bytes:
                raise AssertionError("cv2.imdecode must not be called on lower-ranked candidate beyond limit!")
            return real_imdecode(buf, flags)

        with unittest.mock.patch("cv2.imdecode", side_effect=guarded_imdecode):
            summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out, limit=1)

        self.assertEqual(summary["selected_count"], 1)
        self.assertEqual(summary["inspected_images_count"], 1)
        records = json.loads((out / "records.json").read_text(encoding="utf-8"))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["id"], "cand_rank1")

    def test_missing_or_invalid_declared_hashes(self) -> None:
        """Missing or malformed file_sha256, pixel_sha256, or label_sha256 reject candidates."""
        cand_bad_fsha = self._build_minimal_candidate("cand_bad_fsha", "img_bfsha.png", "lbl_bfsha.txt")
        cand_bad_fsha["file_sha256"] = "invalid_hash"

        cand_bad_psha = self._build_minimal_candidate("cand_bad_psha", "img_bpsha.png", "lbl_bpsha.txt")
        cand_bad_psha["pixel_sha256"] = None

        cand_bad_lsha = self._build_minimal_candidate("cand_bad_lsha", "img_blsha.png", "lbl_blsha.txt")
        cand_bad_lsha["label_sha256"] = 12345

        cands_file = self._write_json(self.root / "cands_bad_shas.json", [cand_bad_fsha, cand_bad_psha, cand_bad_lsha])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_bad_shas"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertIn("missing_or_invalid_declared_file_sha256", summary["rejection_reasons"])
        self.assertIn("missing_or_invalid_declared_pixel_sha256", summary["rejection_reasons"])
        self.assertIn("missing_or_invalid_declared_label_sha256", summary["rejection_reasons"])

    def test_bool_and_fractional_class_counts_rejected(self) -> None:
        """Class counts with bool, float, or string values are rejected as invalid."""
        cand_bool = self._build_minimal_candidate("cand_bool", "img_bool.png", "lbl_bool.txt")
        cand_bool["class_counts"] = {"0": True, "1": 1}

        cand_float = self._build_minimal_candidate("cand_float", "img_float.png", "lbl_float.txt")
        cand_float["class_counts"] = {"0": 1.5, "1": 1}

        cand_str = self._build_minimal_candidate("cand_str", "img_str.png", "lbl_str.txt")
        cand_str["class_counts"] = {"0": "1", "1": 1}

        cands_file = self._write_json(self.root / "cands_counts.json", [cand_bool, cand_float, cand_str])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_counts"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 0)
        self.assertEqual(summary["metadata_rejects_count"], 3)
        self.assertEqual(summary["rejection_reasons"].get("invalid_class_counts"), 3)

    def test_unsupported_json_container_and_invalid_limit(self) -> None:
        """Fail clearly on unsupported JSON container, non-dict entries, and invalid limit."""
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])

        # Non-dict/non-array container
        bad_cand1 = self._write_json(self.root / "bad_cand1.json", "not_a_container")
        with self.assertRaises(ValueError):
            prepare(bad_cand1, base_man, base_idx, prot_idx, [], self.root / "out_bad1")

        # Container is dict without 'records'
        bad_cand2 = self._write_json(self.root / "bad_cand2.json", {"foo": "bar"})
        with self.assertRaises(ValueError):
            prepare(bad_cand2, base_man, base_idx, prot_idx, [], self.root / "out_bad2")

        # Non-dict entry in array
        bad_cand3 = self._write_json(self.root / "bad_cand3.json", ["not_a_dict"])
        with self.assertRaises(ValueError):
            prepare(bad_cand3, base_man, base_idx, prot_idx, [], self.root / "out_bad3")

        # Invalid limit: 0, negative, bool, string, float
        valid_cand = self._write_json(
            self.root / "valid_cand.json",
            [self._build_minimal_candidate("cand_lim", "img_lim.png", "lbl_lim.txt")],
        )
        for bad_limit in (0, -1, True, False, "100", 1.5):
            with self.assertRaises(ValueError):
                prepare(valid_cand, base_man, base_idx, prot_idx, [], self.root / f"out_lim_{bad_limit}", limit=bad_limit)

    def test_selected_source_mutation_during_rendering_causes_failure(self) -> None:
        """Verify selected label source mutation during rendering triggers readback failure."""
        cand = self._build_minimal_candidate(
            "cand_mut",
            "img_mut.png",
            "lbl_mut.txt",
            pattern="noise_3333",
        )
        cands_file = self._write_json(self.root / "cands_mut.json", [cand])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_mut"

        lbl_path = Path(cand["label"])
        real_render = scripts.prepare_large_construction_review.render_contact_sheets

        def mutating_render(selected, output_dir):
            real_render(selected, output_dir)
            # Mutate label file on disk after rendering
            with open(lbl_path, "ab") as f:
                f.write(b"\n# mutated byte")

        with unittest.mock.patch("scripts.prepare_large_construction_review.render_contact_sheets", side_effect=mutating_render):
            with self.assertRaises(RuntimeError) as ctx:
                prepare(cands_file, base_man, base_idx, prot_idx, [], out)
            self.assertIn("Selected label file mutated on disk", str(ctx.exception))

    def test_resolved_absolute_paths_and_source_provenance_retained(self) -> None:
        """Output records must retain resolved absolute paths and provenance fields."""
        cand = self._build_minimal_candidate(
            "cand_prov",
            "img_prov.png",
            "lbl_prov.txt",
            pattern="noise_4444",
        )
        cand["mirror_page"] = "https://mirror.example.org/page/1"
        cand["mirror_revision"] = "rev-42"
        # Relative paths
        cand["image"] = "images/img_prov.png"
        cand["label"] = "labels/lbl_prov.txt"
        cand["license_evidence"] = {"path": "licenses/license.txt", "sha256": self.lic_sha}

        cands_file = self._write_json(self.root / "cands_prov.json", [cand])
        base_man = self._write_json(self.root / "base_man.json", [])
        base_idx = self._write_json(self.root / "base_idx.json", [])
        prot_idx = self._write_json(self.root / "prot_idx.json", [])
        out = self.root / "out_prov"

        summary = prepare(cands_file, base_man, base_idx, prot_idx, [], out)
        self.assertEqual(summary["selected_count"], 1)

        records = json.loads((out / "records.json").read_text(encoding="utf-8"))
        self.assertEqual(len(records), 1)
        rec = records[0]

        # Verify absolute paths
        self.assertTrue(Path(rec["image"]).is_absolute())
        self.assertTrue(Path(rec["label"]).is_absolute())
        self.assertTrue(Path(rec["license_evidence"]["path"]).is_absolute())
        self.assertTrue(Path(rec["image"]).is_file())
        self.assertTrue(Path(rec["label"]).is_file())
        self.assertTrue(Path(rec["license_evidence"]["path"]).is_file())

        # Verify provenance retained
        self.assertEqual(rec["mirror_page"], "https://mirror.example.org/page/1")
        self.assertEqual(rec["mirror_revision"], "rev-42")
        self.assertEqual(rec["source_filename"], "img_prov.png")
        self.assertEqual(rec["source_page"], "https://example.org/page")
        self.assertEqual(rec["source_url"], "https://example.org/image.jpg")
        self.assertEqual(rec["source_split"], "train")


if __name__ == "__main__":
    unittest.main()
