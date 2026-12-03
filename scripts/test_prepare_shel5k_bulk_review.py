#!/usr/bin/env python3
"""
scripts/test_prepare_shel5k_bulk_review.py

Comprehensive tests for prepare_shel5k_bulk_review.py.
Validates:
- Established convention pHash (PIL LANCZOS grayscale, 63 DCT coeffs excluding DC, median threshold, 0x hex)
- Established convention RGB hash (width x height prefix)
- Exact RGB duplicate detection with different PNG metadata/bytes against base record
- Bbox consistency check (agrees within 1e-6), non-finite/bool validation, strict bounds (0..width/height)
- Safe ASCII ID validation [A-Za-z0-9_-]+, rejection of directory traversal and duplicate source IDs
- Deterministic 1 mixed : 2 helmet global ranking with head-count shuffle and bare-only fallback
- Robust JPEG sheet generation on Unicode Windows paths
- No auto-acceptance or automated import (all review/accepted flags false)
- Byte-level image preservation and label formatting
- Pre-mutation failures on bad paths, collisions, and hash mismatches
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

try:
    from scripts.prepare_shel5k_bulk_review import (
        compute_phash_from_bgr,
        compute_phash_mirror_from_bgr,
        compute_rgb_hash_from_bgr,
        hamming_distance,
        is_safe_id,
        load_excluded_ids,
        min_mirror_distance,
        parse_hash_int,
        prepare,
        rank_candidates,
        validate_box,
        validate_candidate_row,
    )
except ImportError:
    from prepare_shel5k_bulk_review import (
        compute_phash_from_bgr,
        compute_phash_mirror_from_bgr,
        compute_rgb_hash_from_bgr,
        hamming_distance,
        is_safe_id,
        load_excluded_ids,
        min_mirror_distance,
        parse_hash_int,
        prepare,
        rank_candidates,
        validate_box,
        validate_candidate_row,
    )


def make_box(cid: int, x1: float, y1: float, x2: float, y2: float, w: int = 416, h: int = 416) -> dict:
    """Create mapped box with exact floating point normalized bbox consistent within 1e-6."""
    xc = (x1 + x2) / (2.0 * w)
    yc = (y1 + y2) / (2.0 * h)
    nw = (x2 - x1) / float(w)
    nh = (y2 - y1) / float(h)
    return {
        "class_id": cid,
        "source_xyxy": [float(x1), float(y1), float(x2), float(y2)],
        "bbox": [xc, yc, nw, nh],
    }


def make_pattern_image(index: int, width: int = 416, height: int = 416) -> bytes:
    """Create a unique synthetic image with distinct patterns and colors to ensure varied pHashes."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    base_b = (index * 47) % 256
    base_g = (index * 89) % 256
    base_r = (index * 131) % 256
    img[:, :] = (base_b, base_g, base_r)

    np.random.seed(index + 1000)
    for _ in range(8):
        x1 = int(np.random.randint(0, width - 20))
        y1 = int(np.random.randint(0, height - 20))
        x2 = int(np.random.randint(x1 + 10, width))
        y2 = int(np.random.randint(y1 + 10, height))
        color = (
            int(np.random.randint(0, 256)),
            int(np.random.randint(0, 256)),
            int(np.random.randint(0, 256)),
        )
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

    success, buf = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError("Failed to encode synthetic test image")
    return buf.tobytes()


def make_png_with_metadata(img_bgr: np.ndarray, comment: str) -> bytes:
    """Create PNG encoded bytes with metadata text chunk to produce different file SHA-256 with identical RGB."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("comment", comment)
    bio = io.BytesIO()
    pil_img.save(bio, format="PNG", pnginfo=pnginfo)
    return bio.getvalue()


class TestPrepareShel5kBulkReview(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp_dir_obj.name)

    def tearDown(self) -> None:
        self.temp_dir_obj.cleanup()

    def _create_test_environment(self) -> dict:
        """Create a complete fixture with archive zip, source index, base manifest, and excluded list."""
        archive_path = self.tmp / "source.zip"
        index_path = self.tmp / "source-index.json"
        base_manifest_path = self.tmp / "base-manifest.json"
        excluded_review_path = self.tmp / "previous-review.json"

        # Generate 10 images with distinct content
        image_bytes_map = {}
        for i in range(1, 11):
            image_bytes_map[f"img_{i:02d}.png"] = make_pattern_image(i)

        # Create zip archive
        with zipfile.ZipFile(archive_path, "w") as zf:
            for name, b in image_bytes_map.items():
                zf.writestr(f"images/{name}", b)
                xml_content = f"<annotation><filename>{name}</filename></annotation>".encode("utf-8")
                zf.writestr(f"annotations/{name.replace('.png', '.xml')}", xml_content)

        # Base manifest with 1 existing image
        base_img_bytes = make_pattern_image(999)
        base_arr = np.frombuffer(base_img_bytes, np.uint8)
        base_bgr = cv2.imdecode(base_arr, cv2.IMREAD_COLOR)
        base_ph = compute_phash_from_bgr(base_bgr)
        base_ph_m = compute_phash_mirror_from_bgr(base_bgr)
        base_sha = hashlib.sha256(base_img_bytes).hexdigest()
        base_rgb_h = compute_rgb_hash_from_bgr(base_bgr)

        base_manifest = [
            {
                "id": "shel5k_v4_imported_cand",
                "sha256": base_sha,
                "rgb_hash": base_rgb_h,
                "phash": base_ph,
                "phash_mirror": base_ph_m,
                "image": "images/base_01.png",
                "label": "labels/base_01.txt",
                "split": "train",
            }
        ]
        base_manifest_path.write_text(json.dumps(base_manifest, indent=2), encoding="utf-8")

        # Excluded review records
        excluded_records = [
            {"id": "cand_excluded_01", "status": "REJECTED"}
        ]
        excluded_review_path.write_text(json.dumps(excluded_records, indent=2), encoding="utf-8")

        # Build source index rows:
        # cand_01: Mixed classes (0 and 1), 3 heads, valid
        # cand_02: Helmet only (0), 2 heads, valid
        # cand_03: Mixed classes (0 and 1), 4 heads, valid
        # cand_04: Helmet only (0), 1 head, valid
        # cand_05: Excluded ID (cand_excluded_01)
        # cand_06: Imported ID (imported_cand)
        # cand_07: Box side < 12 (w=8, h=8)
        # cand_08: Non-finite coordinate (NaN)
        # cand_09: Bool coordinate (True)
        # cand_10: Head count = 0 (empty boxes)
        source_rows = [
            {
                "id": "cand_01",
                "archive_image_member": "images/img_01.png",
                "archive_annotation_member": "annotations/img_01.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    make_box(0, 50, 50, 90, 90),
                    make_box(1, 150, 150, 190, 190),
                    make_box(0, 250, 250, 290, 290),
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 32},
            },
            {
                "id": "cand_02",
                "archive_image_member": "images/img_02.png",
                "archive_annotation_member": "annotations/img_02.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    make_box(0, 40, 40, 80, 80),
                    make_box(0, 140, 140, 180, 180),
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 28},
            },
            {
                "id": "cand_03",
                "archive_image_member": "images/img_03.png",
                "archive_annotation_member": "annotations/img_03.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    make_box(0, 30, 30, 70, 70),
                    make_box(1, 100, 100, 140, 140),
                    make_box(0, 180, 180, 220, 220),
                    make_box(1, 260, 260, 300, 300),
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 30},
            },
            {
                "id": "cand_04",
                "archive_image_member": "images/img_04.png",
                "archive_annotation_member": "annotations/img_04.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    make_box(0, 60, 60, 100, 100),
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 25},
            },
            {
                "id": "cand_excluded_01",
                "archive_image_member": "images/img_05.png",
                "archive_annotation_member": "annotations/img_05.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    make_box(0, 50, 50, 90, 90),
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 30},
            },
            {
                "id": "imported_cand",
                "archive_image_member": "images/img_06.png",
                "archive_annotation_member": "annotations/img_06.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    make_box(0, 50, 50, 90, 90),
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 30},
            },
            {
                "id": "cand_07_small_box",
                "archive_image_member": "images/img_07.png",
                "archive_annotation_member": "annotations/img_07.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    make_box(0, 50, 50, 58, 58),
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 30},
            },
            {
                "id": "cand_08_nan_coord",
                "archive_image_member": "images/img_08.png",
                "archive_annotation_member": "annotations/img_08.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    {"class_id": 0, "source_xyxy": [50, float("nan"), 90, 90], "bbox": [0.168, 0.168, 0.096, 0.096]},
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 30},
            },
            {
                "id": "cand_09_bool_coord",
                "archive_image_member": "images/img_09.png",
                "archive_annotation_member": "annotations/img_09.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [
                    {"class_id": 0, "source_xyxy": [True, 50, 90, 90], "bbox": [0.168, 0.168, 0.096, 0.096]},
                ],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 30},
            },
            {
                "id": "cand_10_empty_boxes",
                "archive_image_member": "images/img_10.png",
                "archive_annotation_member": "annotations/img_10.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [],
                "ignored_classes": {},
                "issues": [],
                "needs_near_duplicate_review": False,
                "nearest_frozen_phash": {"id": "none", "distance": 30},
            },
        ]
        index_path.write_text(json.dumps(source_rows, indent=2), encoding="utf-8")

        return {
            "archive": archive_path,
            "index": index_path,
            "base": base_manifest_path,
            "excluded": excluded_review_path,
            "image_bytes_map": image_bytes_map,
        }

    def test_phash_established_convention_and_mirror_behavior(self) -> None:
        """Verify BASE pHash convention: PIL LANCZOS, 63 DCT coeffs excluding DC, median, 0x hex, bit_count."""
        # 1. Asymmetric synthetic image
        img_bgr = np.zeros((416, 416, 3), dtype=np.uint8)
        img_bgr[:, :] = (35, 75, 115)
        cv2.rectangle(img_bgr, (25, 40), (130, 220), (255, 200, 100), -1)
        cv2.circle(img_bgr, (70, 320), 45, (0, 255, 255), -1)

        # 2. Independent inline calculation matching established convention
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        gray = pil_img.convert("L")
        resized = gray.resize((32, 32), Image.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.float32)
        dct = cv2.dct(arr)
        coeff = dct[:8, :8].flatten()[1:]  # 63 coefficients excluding DC
        self.assertEqual(len(coeff), 63)
        diff = coeff > np.median(coeff)
        expected_val = int.from_bytes(np.packbits(diff).tobytes(), "big")
        expected_hex = hex(expected_val)

        actual_phash = compute_phash_from_bgr(img_bgr)
        self.assertEqual(actual_phash, expected_hex)
        self.assertTrue(actual_phash.startswith("0x"))

        # 3. Native vs Mirrored behavior
        mirror_phash = compute_phash_mirror_from_bgr(img_bgr)
        self.assertNotEqual(actual_phash, mirror_phash, "Asymmetric image must have different native and mirror hashes")

        flipped_bgr = cv2.flip(img_bgr, 1)
        flipped_native = compute_phash_from_bgr(flipped_bgr)
        flipped_mirror = compute_phash_mirror_from_bgr(flipped_bgr)

        self.assertEqual(flipped_native, mirror_phash, "Native hash of flipped must equal mirror hash of original")
        self.assertEqual(flipped_mirror, actual_phash, "Mirror hash of flipped must equal native hash of original")

        # Symmetric image must have identical native and mirror
        rng = np.random.RandomState(42)
        left_half = rng.randint(0, 256, size=(416, 208, 3), dtype=np.uint8)
        sym_bgr = np.ascontiguousarray(np.concatenate([left_half, cv2.flip(left_half, 1)], axis=1))
        self.assertTrue(np.array_equal(sym_bgr, cv2.flip(sym_bgr, 1)))
        self.assertEqual(compute_phash_from_bgr(sym_bgr), compute_phash_mirror_from_bgr(sym_bgr))

        # 4. Regression: ensure standard 64-bit DC-included cv2 hash CANNOT pass
        old_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        old_resized = cv2.resize(old_gray, (32, 32), interpolation=cv2.INTER_AREA)
        old_dct = cv2.dct(np.float32(old_resized))
        old_coeff = old_dct[:8, :8]  # Includes DC
        old_diff = old_coeff > np.median(old_coeff)
        old_val = 0
        for b in old_diff.flatten():
            old_val = (old_val << 1) | int(b)
        old_hex = f"{old_val:016x}"
        self.assertNotEqual(actual_phash, old_hex, "New pHash convention must not match old DC-included cv2 hash")

        # 5. Hamming distance and fast bit_count
        dist = hamming_distance(actual_phash, mirror_phash)
        expected_dist = (int(actual_phash, 16) ^ int(mirror_phash, 16)).bit_count()
        self.assertEqual(dist, expected_dist)
        self.assertGreater(dist, 0)

        # 6. Cache string->int behavior
        self.assertEqual(parse_hash_int(actual_phash), int(actual_phash, 16))
        self.assertEqual(parse_hash_int(int(actual_phash, 16)), int(actual_phash, 16))

    def test_rgb_hash_established_convention(self) -> None:
        """Verify RGB hash convention = sha256(f'{width}x{height}:'.encode('ascii') + RGB_bytes)."""
        img_bgr = np.zeros((300, 400, 3), dtype=np.uint8)
        img_bgr[:, :] = (10, 20, 30)

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        expected = hashlib.sha256(b"400x300:" + rgb.tobytes()).hexdigest()
        actual = compute_rgb_hash_from_bgr(img_bgr)
        self.assertEqual(actual, expected)

        # Confirm naked RGB sha256 does NOT match
        naked_rgb_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
        self.assertNotEqual(actual, naked_rgb_hash)

        # Confirm dimensions disambiguate same total byte counts
        img_transposed = np.zeros((400, 300, 3), dtype=np.uint8)
        img_transposed[:, :] = (10, 20, 30)
        self.assertNotEqual(
            compute_rgb_hash_from_bgr(img_bgr),
            compute_rgb_hash_from_bgr(img_transposed),
        )

    def test_exact_and_near_duplicates_filtering(self) -> None:
        """Verify duplicate filtering: encoded PNG with different file bytes/metadata but same RGB against base."""
        archive_path = self.tmp / "dup_archive.zip"
        index_path = self.tmp / "dup_index.json"
        base_manifest_path = self.tmp / "dup_base.json"
        output_dir = self.tmp / "dup_output"

        img_bytes_1 = make_pattern_image(11)
        raw_bgr_base = np.zeros((416, 416, 3), dtype=np.uint8)
        raw_bgr_base[:, :] = (88, 122, 200)
        cv2.circle(raw_bgr_base, (208, 208), 80, (255, 0, 0), -1)

        # Base image PNG with comment A
        base_png_bytes = make_png_with_metadata(raw_bgr_base, "base_metadata_comment_A")
        # Candidate C PNG with identical RGB but comment C -> different file SHA-256!
        cand_c_png_bytes = make_png_with_metadata(raw_bgr_base, "cand_c_metadata_comment_C")

        self.assertNotEqual(
            hashlib.sha256(base_png_bytes).hexdigest(),
            hashlib.sha256(cand_c_png_bytes).hexdigest(),
            "File bytes must differ due to metadata",
        )

        with zipfile.ZipFile(archive_path, "w") as zf:
            zf.writestr("images/dup1.png", img_bytes_1)
            zf.writestr("annotations/dup1.xml", b"<xml/>")
            zf.writestr("images/dup2.png", img_bytes_1)  # Exact file copy of dup1
            zf.writestr("annotations/dup2.xml", b"<xml/>")
            zf.writestr("images/dup3.png", cand_c_png_bytes)  # Different file bytes, same RGB as base!
            zf.writestr("annotations/dup3.xml", b"<xml/>")

        base_manifest = [
            {
                "id": "base_img_sample",
                "sha256": hashlib.sha256(base_png_bytes).hexdigest(),
                "rgb_hash": compute_rgb_hash_from_bgr(raw_bgr_base),
                "phash": compute_phash_from_bgr(raw_bgr_base),
                "phash_mirror": compute_phash_mirror_from_bgr(raw_bgr_base),
                "image": "images/b2.png",
                "label": "labels/b2.txt",
                "split": "train",
            }
        ]
        base_manifest_path.write_text(json.dumps(base_manifest, indent=2), encoding="utf-8")

        source_rows = [
            {
                "id": "cand_a",
                "archive_image_member": "images/dup1.png",
                "archive_annotation_member": "annotations/dup1.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [make_box(0, 50, 50, 90, 90)],
            },
            {
                "id": "cand_b_exact_dup_of_a",
                "archive_image_member": "images/dup2.png",
                "archive_annotation_member": "annotations/dup2.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [make_box(0, 50, 50, 90, 90)],
            },
            {
                "id": "cand_c_same_rgb_diff_bytes",
                "archive_image_member": "images/dup3.png",
                "archive_annotation_member": "annotations/dup3.xml",
                "width": 416,
                "height": 416,
                "mapped_boxes": [make_box(0, 50, 50, 90, 90)],
            },
        ]
        index_path.write_text(json.dumps(source_rows, indent=2), encoding="utf-8")

        summary = prepare(
            index=index_path,
            archive=archive_path,
            base_manifest=base_manifest_path,
            excluded_review=None,
            output=output_dir,
            limit=10,
        )

        # cand_c file SHA differed from base, but RGB hash was caught!
        self.assertEqual(summary["filter_counts"]["exact_image_duplicates_base"], 0)
        self.assertEqual(summary["filter_counts"]["exact_rgb_duplicates_base"], 1)
        # cand_b is filtered against cand_a
        self.assertEqual(summary["filter_counts"]["exact_duplicates_selected"], 1)
        self.assertEqual(summary["selected_count"], 1)

    def test_box_and_id_validations(self) -> None:
        """Verify strict box validation (1e-6 consistency, non-finite/bool, strict bounds) and safe IDs."""
        # 1. Valid box
        box = make_box(0, 50, 50, 100, 100, 416, 416)
        ok, reason = validate_box(box, 416, 416)
        self.assertTrue(ok)
        self.assertIsNone(reason)

        # 2. Bbox inconsistent (> 1e-6 deviation)
        bad_box = {
            "class_id": 0,
            "source_xyxy": [50.0, 50.0, 100.0, 100.0],
            "bbox": [0.5, 0.5, 0.2, 0.2],  # Clearly does not match [50, 50, 100, 100]
        }
        ok, reason = validate_box(bad_box, 416, 416)
        self.assertFalse(ok)
        self.assertEqual(reason, "bbox_inconsistent")

        # Slight deviation of 1e-4 (> 1e-6)
        expected_xc = 150.0 / 832.0
        bad_box_slight = {
            "class_id": 0,
            "source_xyxy": [50.0, 50.0, 100.0, 100.0],
            "bbox": [expected_xc + 0.0001, 150.0 / 832.0, 50.0 / 416.0, 50.0 / 416.0],
        }
        ok, reason = validate_box(bad_box_slight, 416, 416)
        self.assertFalse(ok)
        self.assertEqual(reason, "bbox_inconsistent")

        # 3. Inf and NaN in source_xyxy and bbox
        for bad_val in (float("inf"), float("-inf"), float("nan")):
            b_inf1 = {"class_id": 0, "source_xyxy": [50, bad_val, 100, 100], "bbox": [0.18, 0.18, 0.12, 0.12]}
            ok, reason = validate_box(b_inf1, 416, 416)
            self.assertFalse(ok)
            self.assertEqual(reason, "non_finite_xyxy")

            b_inf2 = {"class_id": 0, "source_xyxy": [50, 50, 100, 100], "bbox": [0.18, bad_val, 0.12, 0.12]}
            ok, reason = validate_box(b_inf2, 416, 416)
            self.assertFalse(ok)
            self.assertEqual(reason, "non_finite_bbox")

        # 4. Bool coordinates and class_id
        b_bool1 = {"class_id": 0, "source_xyxy": [True, 50, 100, 100], "bbox": [0.18, 0.18, 0.12, 0.12]}
        ok, reason = validate_box(b_bool1, 416, 416)
        self.assertFalse(ok)
        self.assertEqual(reason, "non_finite_xyxy")

        b_bool2 = {"class_id": 0, "source_xyxy": [50, 50, 100, 100], "bbox": [0.18, False, 0.12, 0.12]}
        ok, reason = validate_box(b_bool2, 416, 416)
        self.assertFalse(ok)
        self.assertEqual(reason, "non_finite_bbox")

        b_bool3 = {"class_id": True, "source_xyxy": [50, 50, 100, 100], "bbox": [0.18, 0.18, 0.12, 0.12]}
        ok, reason = validate_box(b_bool3, 416, 416)
        self.assertFalse(ok)
        self.assertEqual(reason, "invalid_class_id")

        # 5. Out of bounds coordinates (strictly 0..width/height)
        b_neg = {"class_id": 0, "source_xyxy": [-0.5, 50, 100, 100], "bbox": [0.18, 0.18, 0.12, 0.12]}
        ok, reason = validate_box(b_neg, 416, 416)
        self.assertFalse(ok)
        self.assertEqual(reason, "box_out_of_bounds")

        b_high = {"class_id": 0, "source_xyxy": [50, 50, 416.5, 100], "bbox": [0.18, 0.18, 0.12, 0.12]}
        ok, reason = validate_box(b_high, 416, 416)
        self.assertFalse(ok)
        self.assertEqual(reason, "box_out_of_bounds")

        # 6. ID safe ASCII [A-Za-z0-9_-]+ and traversal protection
        valid_row = {
            "id": "cand_01-VALID_id",
            "archive_image_member": "images/1.png",
            "archive_annotation_member": "annotations/1.xml",
            "width": 416,
            "height": 416,
            "mapped_boxes": [make_box(0, 50, 50, 100, 100, 416, 416)],
        }
        ok, reason = validate_candidate_row(valid_row)
        self.assertTrue(ok)

        for bad_id in ("../traversal", "cand/sub", "cand\\win", "cand:1", "cand 01", "cand@home", ""):
            bad_row = dict(valid_row)
            bad_row["id"] = bad_id
            ok, reason = validate_candidate_row(bad_row)
            self.assertFalse(ok, f"ID {bad_id} should be rejected")
            self.assertEqual(reason, "invalid_id")

    def test_duplicate_source_ids_rejected_before_writes(self) -> None:
        """Duplicate source IDs in index must be rejected before any disk writes."""
        env = self._create_test_environment()
        output_dir = self.tmp / "dup_id_output"

        rows = json.loads(env["index"].read_text(encoding="utf-8"))
        dup_row = dict(rows[0])
        rows.append(dup_row)
        dup_index_path = self.tmp / "dup_id_index.json"
        dup_index_path.write_text(json.dumps(rows), encoding="utf-8")

        with self.assertRaises(ValueError) as ctx:
            prepare(
                index=dup_index_path,
                archive=env["archive"],
                base_manifest=env["base"],
                excluded_review=env["excluded"],
                output=output_dir,
            )
        self.assertIn("Duplicate source ID", str(ctx.exception))
        self.assertFalse(output_dir.exists())

    def test_path_traversal_id_rejected_in_pipeline(self) -> None:
        """Path traversal IDs in candidate rows must be filtered out as malformed and never written."""
        env = self._create_test_environment()
        output_dir = self.tmp / "traversal_output"

        rows = json.loads(env["index"].read_text(encoding="utf-8"))
        traversal_row = dict(rows[0])
        traversal_row["id"] = "../evil_traversal"
        rows.append(traversal_row)
        traversal_index_path = self.tmp / "traversal_index.json"
        traversal_index_path.write_text(json.dumps(rows), encoding="utf-8")

        summary = prepare(
            index=traversal_index_path,
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=env["excluded"],
            output=output_dir,
        )

        self.assertGreater(summary["filter_counts"]["malformed_record"], 0)
        outside_file = self.tmp / "evil_traversal.png"
        self.assertFalse(outside_file.exists())

    def test_rank_candidates_distribution_and_fallback(self) -> None:
        """Verify 1 mixed : 2 helmet mix with head-count shuffle and bare-only fallback."""
        candidates = []
        # Create 10 mixed candidates with different head counts (2 to 8)
        for i in range(10):
            cnt = (i % 7) + 2
            boxes = [make_box(0, 20, 20, 60, 60)] + [make_box(1, 100, 100, 140, 140)]
            for b_i in range(cnt - 2):
                boxes.append(make_box(0, 150 + b_i * 20, 150, 170 + b_i * 20, 170))
            candidates.append({"id": f"cand_m_{i:02d}", "mapped_boxes": boxes})

        # Create 20 helmet candidates with different head counts (1 to 8)
        for i in range(20):
            cnt = (i % 8) + 1
            boxes = [make_box(0, 30 + b_i * 30, 30, 50 + b_i * 30, 50) for b_i in range(cnt)]
            candidates.append({"id": f"cand_h_{i:02d}", "mapped_boxes": boxes})

        # Create 5 bare-only candidates
        for i in range(5):
            cnt = (i % 4) + 1
            boxes = [make_box(1, 30 + b_i * 30, 30, 50 + b_i * 30, 50) for b_i in range(cnt)]
            candidates.append({"id": f"cand_bare_{i:02d}", "mapped_boxes": boxes})

        ranked = rank_candidates(candidates, seed=20261031)
        self.assertEqual(len(ranked), 35)

        # 1. Global mix: 1 mixed : 2 helmet until mixed pool is exhausted
        for step in range(10):
            m_item = ranked[step * 3]
            h_item_1 = ranked[step * 3 + 1]
            h_item_2 = ranked[step * 3 + 2]
            self.assertTrue(m_item["id"].startswith("cand_m_"), f"Item {step*3} should be mixed, got {m_item['id']}")
            self.assertTrue(h_item_1["id"].startswith("cand_h_"), f"Item {step*3+1} should be helmet, got {h_item_1['id']}")
            self.assertTrue(h_item_2["id"].startswith("cand_h_"), f"Item {step*3+2} should be helmet, got {h_item_2['id']}")

        # 2. Bare-only fallback comes last
        last_5 = ranked[-5:]
        for item in last_5:
            self.assertTrue(item["id"].startswith("cand_bare_"), f"Trailing item should be bare-only fallback, got {item['id']}")

        # 3. Head counts are shuffled across categories, NOT all 8-head first
        head_counts = [len(c["mapped_boxes"]) for c in ranked[:10]]
        is_strictly_descending = all(head_counts[i] >= head_counts[i + 1] for i in range(len(head_counts) - 1))
        self.assertFalse(is_strictly_descending, "Candidates should be shuffled across head counts, not strictly descending from 8")

    def test_unicode_windows_path_jpeg_sheets(self) -> None:
        """Verify JPEG review sheets save properly to Unicode Windows paths using PIL without silent failure."""
        env = self._create_test_environment()
        unicode_out = self.tmp / "thư_mục_visual_review_chuẩn_2026"

        summary = prepare(
            index=env["index"],
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=env["excluded"],
            output=unicode_out,
            limit=5,
        )

        self.assertTrue(unicode_out.is_dir())
        orig_sheet = unicode_out / "originals-001.jpg"
        label_sheet = unicode_out / "labels-001.jpg"
        self.assertTrue(orig_sheet.is_file())
        self.assertTrue(label_sheet.is_file())
        self.assertGreater(orig_sheet.stat().st_size, 0)
        self.assertGreater(label_sheet.stat().st_size, 0)

        with Image.open(orig_sheet) as im:
            self.assertEqual(im.size, (1664, 1768))
        with Image.open(label_sheet) as im:
            self.assertEqual(im.size, (1664, 1768))

    def test_pipeline_success_and_verifications(self) -> None:
        """Test full preparation pipeline, file creations, byte preservation, and schema contracts."""
        env = self._create_test_environment()
        output_dir = self.tmp / "review_output"

        summary = prepare(
            index=env["index"],
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=env["excluded"],
            output=output_dir,
            limit=10,
            seed=20261031,
        )

        # 1. Output directory created
        self.assertTrue(output_dir.is_dir())

        # 2. Images and labels created
        images_dir = output_dir / "images"
        labels_dir = output_dir / "labels"
        self.assertTrue(images_dir.is_dir())
        self.assertTrue(labels_dir.is_dir())

        # 3. Check selected candidates (cand_01, cand_02, cand_03, cand_04 should be selected)
        selected_ids = {"cand_01", "cand_02", "cand_03", "cand_04"}
        for cid in selected_ids:
            img_path = images_dir / f"{cid}.png"
            lbl_path = labels_dir / f"{cid}.txt"
            self.assertTrue(img_path.is_file(), f"Missing image for {cid}")
            self.assertTrue(lbl_path.is_file(), f"Missing label for {cid}")

            with zipfile.ZipFile(env["archive"], "r") as zf:
                member = f"images/img_{int(cid.split('_')[1]):02d}.png"
                archive_bytes = zf.read(member)
            self.assertEqual(img_path.read_bytes(), archive_bytes)

            lbl_raw = lbl_path.read_bytes()
            self.assertNotIn(b"\r", lbl_raw, f"Label {cid} contains CR byte (CRLF detected)")
            self.assertTrue(all(b != 0x0D for b in lbl_raw))

            lbl_lines = lbl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreater(len(lbl_lines), 0)
            for line in lbl_lines:
                parts = line.split()
                self.assertEqual(len(parts), 5)
                self.assertIn(parts[0], ("0", "1"))

        # 4. Check pending-review.json
        pending_file = output_dir / "pending-review.json"
        self.assertTrue(pending_file.is_file())
        with open(pending_file, "r", encoding="utf-8") as f:
            pending_data = json.load(f)

        self.assertEqual(len(pending_data), 4)
        for cand in pending_data:
            self.assertEqual(cand["status"], "PENDING_VISUAL_REVIEW")
            self.assertFalse(cand["accepted"])
            self.assertFalse(cand["annotation_review_passed"])
            self.assertFalse(cand["visual_review_passed"])
            self.assertFalse(cand["construction_scene"])

            self.assertIsInstance(cand["review_index"], int)
            self.assertIn("image_sha256", cand)
            self.assertIn("source_annotation_sha256", cand)
            self.assertIn("label_sha256", cand)
            path = labels_dir / f"{cand['id']}.txt"
            self.assertEqual(
                cand["label_sha256"],
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            self.assertIn("rgb_hash", cand)
            self.assertIn("phash", cand)
            self.assertIn("phash_mirror", cand)
            self.assertIsInstance(cand["nearest_base_phash"], list)
            self.assertLessEqual(len(cand["nearest_base_phash"]), 3)
            self.assertIn("nearest_selected_phash", cand)

        # 5. Check visual review sheets
        orig_sheet = output_dir / "originals-001.jpg"
        label_sheet = output_dir / "labels-001.jpg"
        self.assertTrue(orig_sheet.is_file())
        self.assertTrue(label_sheet.is_file())

        orig_img = cv2.imread(str(orig_sheet))
        label_img = cv2.imread(str(label_sheet))
        self.assertEqual(orig_img.shape, (1768, 1664, 3))
        self.assertEqual(label_img.shape, (1768, 1664, 3))

        # 6. Check packet-summary.json
        summary_file = output_dir / "packet-summary.json"
        self.assertTrue(summary_file.is_file())
        with open(summary_file, "r", encoding="utf-8") as f:
            sum_data = json.load(f)

        self.assertFalse(sum_data["reviewed_by_human"])
        self.assertFalse(sum_data["annotation_review_passed"])
        self.assertFalse(sum_data["visual_review_passed"])
        self.assertFalse(sum_data["construction_scene"])
        self.assertEqual(sum_data["limitations"]["source_resolution"], "source416px")
        self.assertTrue(sum_data["limitations"]["no_import_claims"])
        self.assertEqual(sum_data["selected_count"], 4)
        self.assertEqual(sum_data["filter_counts"]["excluded_source_ids"], 1)
        self.assertEqual(sum_data["filter_counts"]["imported_base_ids"], 1)
        self.assertEqual(sum_data["filter_counts"]["box_side_too_small"], 1)
        self.assertEqual(sum_data["filter_counts"]["geometry_or_box_issues"], 2)
        self.assertEqual(sum_data["filter_counts"]["head_count_out_of_range"], 1)
        self.assertTrue(sum_data["not_semantically_reviewed"])
        self.assertEqual(sum_data["min_box_side"], 12.0)
        self.assertEqual(sum_data["max_heads"], 8)

    def test_no_auto_accept_contract(self) -> None:
        """Ensure no candidate is auto-accepted or imported under any circumstances."""
        env = self._create_test_environment()
        output_dir = self.tmp / "no_auto_accept_dir"

        summary = prepare(
            index=env["index"],
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=env["excluded"],
            output=output_dir,
            limit=5,
        )

        self.assertFalse(summary["reviewed_by_human"])
        self.assertFalse(summary["annotation_review_passed"])
        self.assertFalse(summary["visual_review_passed"])
        self.assertFalse(summary["construction_scene"])

        pending_file = output_dir / "pending-review.json"
        with open(pending_file, "r", encoding="utf-8") as f:
            records = json.load(f)
        for r in records:
            self.assertEqual(r["status"], "PENDING_VISUAL_REVIEW")
            self.assertFalse(r["accepted"])

    def test_excludes_imported_and_excluded_ids(self) -> None:
        """Verify candidate filtering by excluded review and base manifest imported IDs."""
        env = self._create_test_environment()
        output_dir = self.tmp / "exclusion_dir"

        summary = prepare(
            index=env["index"],
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=env["excluded"],
            output=output_dir,
            limit=10,
        )

        with open(output_dir / "pending-review.json", "r", encoding="utf-8") as f:
            pending = json.load(f)
        ids = {r["id"] for r in pending}
        self.assertNotIn("cand_excluded_01", ids)
        self.assertNotIn("imported_cand", ids)
        self.assertEqual(summary["filter_counts"]["excluded_source_ids"], 1)
        self.assertEqual(summary["filter_counts"]["imported_base_ids"], 1)

    def test_output_exists_fails_without_mutation(self) -> None:
        """Fail immediately before mutation if output path already exists."""
        env = self._create_test_environment()
        preexisting_output = self.tmp / "preexisting_output"
        preexisting_output.mkdir()
        marker = preexisting_output / "canary.txt"
        marker.write_text("should_not_be_touched", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            prepare(
                index=env["index"],
                archive=env["archive"],
                base_manifest=env["base"],
                excluded_review=env["excluded"],
                output=preexisting_output,
            )

        self.assertTrue(marker.is_file())
        self.assertEqual(marker.read_text(encoding="utf-8"), "should_not_be_touched")

    def test_path_overlap_fails_before_mutation(self) -> None:
        """Reject overlapping paths before any disk mutation."""
        env = self._create_test_environment()
        bad_output = env["archive"]

        with self.assertRaises(ValueError):
            prepare(
                index=env["index"],
                archive=env["archive"],
                base_manifest=env["base"],
                excluded_review=env["excluded"],
                output=bad_output,
            )
        self.assertTrue(bad_output.is_file(), "Archive must not be mutated or deleted on failure")

    def test_label_serialization_windows_lf_only_and_hash_regression(self) -> None:
        """Regression test: label bytes must be LF only and hash equals hashlib.sha256(path.read_bytes()).hexdigest()."""
        env = self._create_test_environment()
        output_dir = self.tmp / "label_regression_output"

        prepare(
            index=env["index"],
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=env["excluded"],
            output=output_dir,
            limit=5,
        )

        labels_dir = output_dir / "labels"
        pending_file = output_dir / "pending-review.json"
        with open(pending_file, "r", encoding="utf-8") as f:
            pending_data = json.load(f)

        self.assertGreater(len(pending_data), 0)
        for cand in pending_data:
            path = labels_dir / f"{cand['id']}.txt"
            raw_bytes = path.read_bytes()
            self.assertNotIn(b"\r", raw_bytes, f"Label {path} contains CR byte (CRLF detected)")
            self.assertTrue(all(b != 0x0D for b in raw_bytes))
            self.assertEqual(
                cand["label_sha256"],
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )

    def test_archive_hash_mismatch_fails_before_mutation(self) -> None:
        """Fail before processing if archive sha does not match pinned hash."""
        env = self._create_test_environment()
        output_dir = self.tmp / "hash_fail_out"
        wrong_sha = "0000000000000000000000000000000000000000000000000000000000000000"

        with self.assertRaises(ValueError):
            prepare(
                index=env["index"],
                archive=env["archive"],
                base_manifest=env["base"],
                excluded_review=env["excluded"],
                output=output_dir,
                archive_sha=wrong_sha,
            )

        self.assertFalse(output_dir.exists())

    def test_corrupt_zip_fails_before_output_creation(self) -> None:
        """Fail on corrupt zip archive before creating output directory."""
        env = self._create_test_environment()
        corrupt_zip = self.tmp / "corrupt.zip"
        corrupt_zip.write_bytes(b"not a real zip archive")
        output_dir = self.tmp / "corrupt_out"

        with self.assertRaises(ValueError):
            prepare(
                index=env["index"],
                archive=corrupt_zip,
                base_manifest=env["base"],
                excluded_review=None,
                output=output_dir,
            )
        self.assertFalse(output_dir.exists())

    def test_deterministic_seed(self) -> None:
        """Ensure selection and ordering are completely deterministic with the same seed."""
        env = self._create_test_environment()
        out1 = self.tmp / "det_out_1"
        out2 = self.tmp / "det_out_2"

        sum1 = prepare(
            index=env["index"],
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=env["excluded"],
            output=out1,
            limit=10,
            seed=20261031,
        )

        sum2 = prepare(
            index=env["index"],
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=env["excluded"],
            output=out2,
            limit=10,
            seed=20261031,
        )

        self.assertEqual(sum1["selection_counts"], sum2["selection_counts"])

        data1 = json.loads((out1 / "pending-review.json").read_text(encoding="utf-8"))
        data2 = json.loads((out2 / "pending-review.json").read_text(encoding="utf-8"))
        self.assertEqual([d["id"] for d in data1], [d["id"] for d in data2])

    def test_cli_execution(self) -> None:
        """Test script execution via command-line interface."""
        env = self._create_test_environment()
        output_dir = self.tmp / "cli_output"

        hasher = hashlib.sha256()
        with open(env["archive"], "rb") as f:
            hasher.update(f.read())
        valid_sha = hasher.hexdigest()

        script_path = Path(__file__).resolve().parent / "prepare_shel5k_bulk_review.py"
        cmd = [
            sys.executable,
            str(script_path),
            "--index",
            str(env["index"]),
            "--archive",
            str(env["archive"]),
            "--base-manifest",
            str(env["base"]),
            "--excluded-review",
            str(env["excluded"]),
            "--output",
            str(output_dir),
            "--limit",
            "10",
            "--seed",
            "20261031",
            "--archive-sha",
            valid_sha,
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"CLI stderr: {res.stderr}")
        self.assertTrue((output_dir / "pending-review.json").is_file())
        self.assertTrue((output_dir / "packet-summary.json").is_file())

    def test_dense_candidate_override_and_default_rejection(self) -> None:
        """Dense candidate (>8 boxes) is rejected under default max_heads=8 but eligible when overridden."""
        # 1. Direct unit test of validate_candidate_row
        boxes_10 = [make_box(0, 10 + i * 35, 10, 30 + i * 35, 30) for i in range(10)]
        dense_row = {
            "id": "cand_dense_10",
            "archive_image_member": "images/dense.png",
            "archive_annotation_member": "annotations/dense.xml",
            "width": 416,
            "height": 416,
            "mapped_boxes": boxes_10,
        }
        # Rejected under default max_heads=8
        ok_def, reason_def = validate_candidate_row(dense_row)
        self.assertFalse(ok_def)
        self.assertEqual(reason_def, "head_count_out_of_range")

        # Eligible when overridden with max_heads=16
        ok_override, reason_override = validate_candidate_row(dense_row, max_heads=16)
        self.assertTrue(ok_override)
        self.assertIsNone(reason_override)

        # 2. End-to-end pipeline test
        archive_path = self.tmp / "dense_archive.zip"
        index_path = self.tmp / "dense_index.json"
        base_manifest_path = self.tmp / "dense_base.json"
        img_bytes = make_pattern_image(1)

        with zipfile.ZipFile(archive_path, "w") as zf:
            zf.writestr("images/dense.png", img_bytes)
            zf.writestr("annotations/dense.xml", b"<xml/>")

        base_manifest_path.write_text(json.dumps([]), encoding="utf-8")
        index_path.write_text(json.dumps([dense_row]), encoding="utf-8")

        # Under default max_heads=8: rejected
        out_def = self.tmp / "out_dense_default"
        summary_def = prepare(
            index=index_path,
            archive=archive_path,
            base_manifest=base_manifest_path,
            excluded_review=None,
            output=out_def,
        )
        self.assertEqual(summary_def["selected_count"], 0)
        self.assertEqual(summary_def["filter_counts"]["head_count_out_of_range"], 1)
        self.assertEqual(summary_def["max_heads"], 8)
        self.assertTrue(summary_def["not_semantically_reviewed"])

        # Under override max_heads=16: eligible and selected
        out_override = self.tmp / "out_dense_override"
        summary_override = prepare(
            index=index_path,
            archive=archive_path,
            base_manifest=base_manifest_path,
            excluded_review=None,
            output=out_override,
            max_heads=16,
        )
        self.assertEqual(summary_override["selected_count"], 1)
        self.assertEqual(summary_override["filter_counts"]["head_count_out_of_range"], 0)
        self.assertEqual(summary_override["max_heads"], 16)
        self.assertTrue(summary_override["not_semantically_reviewed"])

        pending = json.loads((out_override / "pending-review.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], "cand_dense_10")
        self.assertEqual(len(pending[0]["mapped_boxes"]), 10)
        self.assertFalse(pending[0]["accepted"])

    def test_small_head_override_and_default_rejection(self) -> None:
        """Valid 6px head is rejected under default min_box_side=12.0 but eligible at min_box_side=4.0."""
        # 6px box (50, 50, 56, 56) -> bw = 6.0, bh = 6.0
        box_6px = make_box(0, 50, 50, 56, 56)
        small_row = {
            "id": "cand_small_6px",
            "archive_image_member": "images/small.png",
            "archive_annotation_member": "annotations/small.xml",
            "width": 416,
            "height": 416,
            "mapped_boxes": [box_6px],
        }

        # 1. Direct validation checks
        ok_box_def, reason_box_def = validate_box(box_6px, 416, 416)
        self.assertFalse(ok_box_def)
        self.assertEqual(reason_box_def, "box_side_too_small")

        ok_box_over, reason_box_over = validate_box(box_6px, 416, 416, min_box_side=4.0)
        self.assertTrue(ok_box_over)
        self.assertIsNone(reason_box_over)

        ok_row_def, reason_row_def = validate_candidate_row(small_row)
        self.assertFalse(ok_row_def)
        self.assertEqual(reason_row_def, "box_side_too_small")

        ok_row_over, reason_row_over = validate_candidate_row(small_row, min_box_side=4.0)
        self.assertTrue(ok_row_over)
        self.assertIsNone(reason_row_over)

        # 2. End-to-end pipeline checks
        archive_path = self.tmp / "small_archive.zip"
        index_path = self.tmp / "small_index.json"
        base_manifest_path = self.tmp / "small_base.json"
        img_bytes = make_pattern_image(2)

        with zipfile.ZipFile(archive_path, "w") as zf:
            zf.writestr("images/small.png", img_bytes)
            zf.writestr("annotations/small.xml", b"<xml/>")

        base_manifest_path.write_text(json.dumps([]), encoding="utf-8")
        index_path.write_text(json.dumps([small_row]), encoding="utf-8")

        # Under default min_box_side=12.0: rejected
        out_def = self.tmp / "out_small_default"
        summary_def = prepare(
            index=index_path,
            archive=archive_path,
            base_manifest=base_manifest_path,
            excluded_review=None,
            output=out_def,
        )
        self.assertEqual(summary_def["selected_count"], 0)
        self.assertEqual(summary_def["filter_counts"]["box_side_too_small"], 1)
        self.assertEqual(summary_def["min_box_side"], 12.0)

        # Under override min_box_side=4.0: eligible and selected
        out_over = self.tmp / "out_small_override"
        summary_over = prepare(
            index=index_path,
            archive=archive_path,
            base_manifest=base_manifest_path,
            excluded_review=None,
            output=out_over,
            min_box_side=4.0,
        )
        self.assertEqual(summary_over["selected_count"], 1)
        self.assertEqual(summary_over["filter_counts"]["box_side_too_small"], 0)
        self.assertEqual(summary_over["min_box_side"], 4.0)

        pending = json.loads((out_over / "pending-review.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], "cand_small_6px")
        self.assertFalse(pending[0]["accepted"])

    def test_override_must_not_bypass_geometry_or_accepted_false(self) -> None:
        """Overrides (4px, 128 heads) must NOT bypass geometry checks, must keep accepted=false and not drop boxes."""
        # 1. Inverted coords still rejected under override
        bad_geom_row = {
            "id": "cand_inverted",
            "archive_image_member": "images/bad.png",
            "archive_annotation_member": "annotations/bad.xml",
            "width": 416,
            "height": 416,
            "mapped_boxes": [
                {"class_id": 0, "source_xyxy": [100, 50, 50, 100], "bbox": [0.18, 0.18, 0.12, 0.12]}
            ],
        }
        ok, reason = validate_candidate_row(bad_geom_row, min_box_side=4.0, max_heads=128)
        self.assertFalse(ok)
        self.assertEqual(reason, "inverted_coords")

        # 2. Out-of-bounds still rejected under override
        oob_row = {
            "id": "cand_oob",
            "archive_image_member": "images/bad.png",
            "archive_annotation_member": "annotations/bad.xml",
            "width": 416,
            "height": 416,
            "mapped_boxes": [make_box(0, 50, 50, 420, 100, 416, 416)],
        }
        ok, reason = validate_candidate_row(oob_row, min_box_side=4.0, max_heads=128)
        self.assertFalse(ok)
        self.assertEqual(reason, "box_out_of_bounds")

        # 3. Inconsistent bbox still rejected under override
        bad_bbox_row = {
            "id": "cand_bad_bbox",
            "archive_image_member": "images/bad.png",
            "archive_annotation_member": "annotations/bad.xml",
            "width": 416,
            "height": 416,
            "mapped_boxes": [
                {"class_id": 0, "source_xyxy": [50.0, 50.0, 60.0, 60.0], "bbox": [0.5, 0.5, 0.1, 0.1]}
            ],
        }
        ok, reason = validate_candidate_row(bad_bbox_row, min_box_side=4.0, max_heads=128)
        self.assertFalse(ok)
        self.assertEqual(reason, "bbox_inconsistent")

        # 4. Never drop individual small boxes: candidate with 1 valid 6px box and 1 invalid 2px box (<4px)
        mixed_box_row = {
            "id": "cand_mixed_boxes",
            "archive_image_member": "images/bad.png",
            "archive_annotation_member": "annotations/bad.xml",
            "width": 416,
            "height": 416,
            "mapped_boxes": [
                make_box(0, 50, 50, 56, 56),  # 6px box (passes min 4px)
                make_box(0, 100, 100, 102, 102),  # 2px box (fails min 4px)
            ],
        }
        # The entire candidate is rejected - individual boxes are never dropped to force passage
        ok, reason = validate_candidate_row(mixed_box_row, min_box_side=4.0, max_heads=128)
        self.assertFalse(ok)
        self.assertEqual(reason, "box_side_too_small")

        # 5. Full pipeline check with overrides: accepted remains False, not_semantically_reviewed is True
        archive_path = self.tmp / "geom_archive.zip"
        index_path = self.tmp / "geom_index.json"
        base_manifest_path = self.tmp / "geom_base.json"
        out_dir = self.tmp / "geom_override_out"

        valid_dense_6px_row = {
            "id": "cand_dense_6px",
            "archive_image_member": "images/dense_6px.png",
            "archive_annotation_member": "annotations/dense_6px.xml",
            "width": 416,
            "height": 416,
            "mapped_boxes": [make_box(0, 10 + i * 25, 10, 16 + i * 25, 16) for i in range(12)],
        }
        with zipfile.ZipFile(archive_path, "w") as zf:
            zf.writestr("images/dense_6px.png", make_pattern_image(3))
            zf.writestr("annotations/dense_6px.xml", b"<xml/>")
            zf.writestr("images/bad.png", make_pattern_image(4))
            zf.writestr("annotations/bad.xml", b"<xml/>")

        base_manifest_path.write_text(json.dumps([]), encoding="utf-8")
        index_path.write_text(
            json.dumps([valid_dense_6px_row, bad_geom_row, mixed_box_row]),
            encoding="utf-8",
        )

        summary = prepare(
            index=index_path,
            archive=archive_path,
            base_manifest=base_manifest_path,
            excluded_review=None,
            output=out_dir,
            min_box_side=4.0,
            max_heads=128,
        )

        self.assertEqual(summary["selected_count"], 1)
        self.assertEqual(summary["filter_counts"]["geometry_or_box_issues"], 1)
        self.assertEqual(summary["filter_counts"]["box_side_too_small"], 1)
        self.assertTrue(summary["not_semantically_reviewed"])
        self.assertFalse(summary["reviewed_by_human"])
        self.assertEqual(summary["limitations"]["accuracy_claims"], "none")
        self.assertTrue(summary["limitations"]["not_semantically_reviewed"])

        pending = json.loads((out_dir / "pending-review.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], "cand_dense_6px")
        self.assertFalse(pending[0]["accepted"])
        self.assertEqual(pending[0]["status"], "PENDING_VISUAL_REVIEW")
        self.assertFalse(pending[0]["annotation_review_passed"])
        self.assertFalse(pending[0]["visual_review_passed"])
        self.assertFalse(pending[0]["construction_scene"])
        # Exactly 12 boxes preserved (no boxes dropped)
        self.assertEqual(len(pending[0]["mapped_boxes"]), 12)

    def test_union_two_excluded_lists_both_ids_omitted(self) -> None:
        """Union multiple excluded review lists: all IDs from all lists omitted from candidate selection."""
        env = self._create_test_environment()
        out_python = self.tmp / "union_out_python"
        out_cli = self.tmp / "union_out_cli"

        # Excluded file 1: list format
        ex1_path = self.tmp / "ex1.json"
        ex1_path.write_text(
            json.dumps([{"id": "cand_01", "status": "REJECTED"}]),
            encoding="utf-8",
        )

        # Excluded file 2: dict format with 'records'
        ex2_path = self.tmp / "ex2.json"
        ex2_path.write_text(
            json.dumps({"records": [{"id": "cand_02", "status": "PENDING_VISUAL_REVIEW"}]}),
            encoding="utf-8",
        )

        # 1. Test via Python prepare with list[Path]
        summary = prepare(
            index=env["index"],
            archive=env["archive"],
            base_manifest=env["base"],
            excluded_review=[ex1_path, ex2_path],
            output=out_python,
        )

        pending = json.loads((out_python / "pending-review.json").read_text(encoding="utf-8"))
        selected_ids = {c["id"] for c in pending}
        self.assertNotIn("cand_01", selected_ids)
        self.assertNotIn("cand_02", selected_ids)
        # cand_03 and cand_04 should remain
        self.assertIn("cand_03", selected_ids)
        self.assertIn("cand_04", selected_ids)
        # Both cand_01 and cand_02 excluded via excluded_source_ids
        self.assertEqual(summary["filter_counts"]["excluded_source_ids"], 2)

        # 2. Test via CLI repeatable --excluded-review
        script_path = Path(__file__).resolve().parent / "prepare_shel5k_bulk_review.py"
        cmd = [
            sys.executable,
            str(script_path),
            "--index",
            str(env["index"]),
            "--archive",
            str(env["archive"]),
            "--base-manifest",
            str(env["base"]),
            "--excluded-review",
            str(ex1_path),
            "--excluded-review",
            str(ex2_path),
            "--output",
            str(out_cli),
            "--limit",
            "10",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"CLI stderr: {res.stderr}")
        cli_pending = json.loads((out_cli / "pending-review.json").read_text(encoding="utf-8"))
        cli_ids = {c["id"] for c in cli_pending}
        self.assertNotIn("cand_01", cli_ids)
        self.assertNotIn("cand_02", cli_ids)
        self.assertIn("cand_03", cli_ids)
        self.assertIn("cand_04", cli_ids)

    def test_invalid_threshold_and_maxheads_rejection_before_output(self) -> None:
        """Invalid threshold NaN/nonpositive/bool and maxheads invalid rejects before creating output."""
        env = self._create_test_environment()

        # 1. Invalid min_box_side values
        invalid_min_sides = [
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            0,
            -1.0,
            -10,
            True,
            False,
            "12.0",
        ]

        for idx, val in enumerate(invalid_min_sides):
            out_dir = self.tmp / f"out_bad_min_{idx}"
            self.assertFalse(out_dir.exists())
            with self.assertRaises(ValueError, msg=f"min_box_side={val!r} should raise ValueError"):
                prepare(
                    index=env["index"],
                    archive=env["archive"],
                    base_manifest=env["base"],
                    excluded_review=env["excluded"],
                    output=out_dir,
                    min_box_side=val,
                )
            self.assertFalse(out_dir.exists(), f"Output dir {out_dir} must not be created on invalid min_box_side")

        # 2. Invalid max_heads values
        invalid_max_heads = [
            0,
            -1,
            -10,
            True,
            False,
            8.5,
            float("nan"),
            float("inf"),
            "8",
        ]

        for idx, val in enumerate(invalid_max_heads):
            out_dir = self.tmp / f"out_bad_heads_{idx}"
            self.assertFalse(out_dir.exists())
            with self.assertRaises(ValueError, msg=f"max_heads={val!r} should raise ValueError"):
                prepare(
                    index=env["index"],
                    archive=env["archive"],
                    base_manifest=env["base"],
                    excluded_review=env["excluded"],
                    output=out_dir,
                    max_heads=val,
                )
            self.assertFalse(out_dir.exists(), f"Output dir {out_dir} must not be created on invalid max_heads")

        # 3. Direct function checks
        with self.assertRaises(ValueError):
            validate_box(
                {"class_id": 0, "source_xyxy": [0, 0, 10, 10], "bbox": [0.5, 0.5, 0.1, 0.1]},
                100,
                100,
                min_box_side=float("nan"),
            )
        with self.assertRaises(ValueError):
            validate_box(
                {"class_id": 0, "source_xyxy": [0, 0, 10, 10], "bbox": [0.5, 0.5, 0.1, 0.1]},
                100,
                100,
                min_box_side=-2.0,
            )
        with self.assertRaises(ValueError):
            validate_box(
                {"class_id": 0, "source_xyxy": [0, 0, 10, 10], "bbox": [0.5, 0.5, 0.1, 0.1]},
                100,
                100,
                min_box_side=True,
            )
        with self.assertRaises(ValueError):
            validate_candidate_row({}, min_box_side=True)
        with self.assertRaises(ValueError):
            validate_candidate_row({}, min_box_side=float("nan"))
        with self.assertRaises(ValueError):
            validate_candidate_row({}, max_heads=0)
        with self.assertRaises(ValueError):
            validate_candidate_row({}, max_heads=-1)
        with self.assertRaises(ValueError):
            validate_candidate_row({}, max_heads=False)


if __name__ == "__main__":
    unittest.main()
